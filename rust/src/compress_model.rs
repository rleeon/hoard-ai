//! Pure-Rust inference engine for `hoard_compress.bin` (`HCMP` v1, schema v3, < 22 KB RAM).

use std::mem::size_of;

use crate::compress_features::{
    extract_compress_features, CompressAction, FileProbe, COMPRESS_FEATURE_COUNT,
    COMPRESS_SCHEMA_VERSION, DELTA_MAX_BYTES, DELTA_MIN_BYTES, FASTCDC_MIN_BYTES,
    SMALL_FILE_FLOOR, SOLID_PACK_MAX_BYTES,
};
use crate::core::{read_ensemble, read_u16, read_u32, validate_ensemble, FlatEnsemble};

pub const HCMP_NUM_CLASSES: usize = 7;

#[derive(Debug, Clone, Copy)]
pub struct CompressCapabilities {
    pub allow_solid_pack: bool,
    pub allow_fastcdc: bool,
    pub allow_unwrap: bool,
}

impl Default for CompressCapabilities {
    fn default() -> Self {
        Self {
            allow_solid_pack: true,
            allow_fastcdc: true,
            allow_unwrap: true,
        }
    }
}

impl CompressCapabilities {
    pub fn single_file_only() -> Self {
        Self {
            allow_solid_pack: false,
            allow_fastcdc: false,
            allow_unwrap: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompressModel {
    pub schema_version: u32,
    pub build_id: u32,
    pub ensembles: [FlatEnsemble; HCMP_NUM_CLASSES],
}

fn softmax_classes(logits: [f64; HCMP_NUM_CLASSES]) -> [f32; HCMP_NUM_CLASSES] {
    let mut m = f64::NEG_INFINITY;
    for &x in &logits {
        if x > m {
            m = x;
        }
    }
    let mut exps = [0.0f64; HCMP_NUM_CLASSES];
    let mut sum = 0.0f64;
    for i in 0..HCMP_NUM_CLASSES {
        let e = (logits[i] - m).exp();
        exps[i] = e;
        sum += e;
    }
    let mut out = [0.0f32; HCMP_NUM_CLASSES];
    for i in 0..HCMP_NUM_CLASSES {
        out[i] = (exps[i] / sum) as f32;
    }
    out
}

impl CompressModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 76 || &bytes[0..4] != b"HCMP" {
            return Err("invalid hoard_compress.bin magic header".into());
        }
        let mut off = 4usize;
        let format_version = read_u32(bytes, &mut off)?;
        if format_version != 1 {
            return Err(format!(
                "unsupported HCMP format_version {format_version} (expected 1)"
            ));
        }
        let schema_version = read_u32(bytes, &mut off)?;
        if schema_version != COMPRESS_SCHEMA_VERSION {
            return Err(format!(
                "incompatible compress schema_version {schema_version} (expected {COMPRESS_SCHEMA_VERSION})"
            ));
        }
        let build_id = read_u32(bytes, &mut off)?;
        let feat_cnt = read_u16(bytes, &mut off)? as usize;
        let num_classes = read_u16(bytes, &mut off)? as usize;
        if feat_cnt != COMPRESS_FEATURE_COUNT || num_classes != HCMP_NUM_CLASSES {
            return Err(format!(
                "compress model shape mismatch: ({feat_cnt}, {num_classes}) vs ({COMPRESS_FEATURE_COUNT}, {HCMP_NUM_CLASSES})"
            ));
        }

        let mut metas = [(0usize, 0usize); HCMP_NUM_CLASSES];
        for meta in &mut metas {
            let nt = read_u32(bytes, &mut off)? as usize;
            let nn = read_u32(bytes, &mut off)? as usize;
            *meta = (nt, nn);
        }

        let mut vec_ens = Vec::with_capacity(HCMP_NUM_CLASSES);
        for (nt, nn) in metas {
            let ens = read_ensemble(bytes, &mut off, nt, nn)?;
            validate_ensemble(&ens, COMPRESS_FEATURE_COUNT)?;
            vec_ens.push(ens);
        }
        let ensembles: [FlatEnsemble; HCMP_NUM_CLASSES] = vec_ens
            .try_into()
            .map_err(|_| "failed converting compress ensembles".to_string())?;

        Ok(Self {
            schema_version,
            build_id,
            ensembles,
        })
    }

    pub fn memory_bytes(&self) -> usize {
        size_of::<Self>()
            + self
                .ensembles
                .iter()
                .map(|e| e.memory_bytes())
                .sum::<usize>()
    }

    pub fn predict_probs_raw(
        &self,
        features: &[f32; COMPRESS_FEATURE_COUNT],
    ) -> [f32; HCMP_NUM_CLASSES] {
        let mut logits = [0.0f64; HCMP_NUM_CLASSES];
        for i in 0..HCMP_NUM_CLASSES {
            logits[i] = self.ensembles[i].predict_raw(features);
        }
        softmax_classes(logits)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn choose_cold_action(
        &self,
        probe: &FileProbe,
        has_similar_base: bool,
        base_size_bytes: f32,
        is_constrained_device: bool,
        batch_small_siblings: usize,
        base_similarity: f32,
        caps: CompressCapabilities,
    ) -> (CompressAction, [f32; HCMP_NUM_CLASSES]) {
        if probe.size_bytes < SMALL_FILE_FLOOR
            && (!caps.allow_solid_pack || batch_small_siblings < 2)
        {
            let mut out = [0.0f32; HCMP_NUM_CLASSES];
            out[CompressAction::Raw as usize] = 1.0;
            return (CompressAction::Raw, out);
        }
        let feats = extract_compress_features(
            probe,
            has_similar_base,
            base_size_bytes,
            is_constrained_device,
            batch_small_siblings,
            base_similarity,
        );
        let probs = self.predict_probs_raw(&feats);
        let can_delta =
            has_similar_base && (DELTA_MIN_BYTES..=DELTA_MAX_BYTES).contains(&probe.size_bytes);
        let can_solid = caps.allow_solid_pack
            && probe.size_bytes < SOLID_PACK_MAX_BYTES
            && batch_small_siblings >= 2;
        let can_cdc = caps.allow_fastcdc && probe.size_bytes >= FASTCDC_MIN_BYTES;
        let can_unwrap = caps.allow_unwrap
            && probe.has_embedded_deflate
            && probe.size_bytes >= SMALL_FILE_FLOOR;

        let mut masked = probs;
        if !can_solid {
            masked[CompressAction::SolidPack as usize] = -1.0;
        }
        if !can_delta {
            masked[CompressAction::DeltaRaw as usize] = -1.0;
        }
        if !can_cdc {
            masked[CompressAction::FastCdc as usize] = -1.0;
        }
        if !can_unwrap {
            masked[CompressAction::UnwrapPreflate as usize] = -1.0;
        }

        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in masked.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        let mut action = CompressAction::from_index(best_idx);
        let ent_min = probe
            .entropy_head
            .min(probe.entropy_mid)
            .min(probe.entropy_tail);
        if action == CompressAction::Raw
            && !can_unwrap
            && probs[CompressAction::UnwrapPreflate as usize] > 0.50
            && (ent_min < 7.50 || probe.fast_probe_ratio < 0.92)
        {
            action = CompressAction::ZstdFast;
        }
        if action == CompressAction::HighRatio
            && (is_constrained_device
                || probe.size_bytes < 512 * 1024
                || probe.fast_probe_ratio > 0.58)
        {
            action = CompressAction::ZstdFast;
        }
        (action, probs)
    }
}
