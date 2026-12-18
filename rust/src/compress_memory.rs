//! Standalone bounded local recipe memory for AI #3 (Unified Compression + Dedupe).
//!
//! Keys recipes by `(save_id, ext, magic_kind, ent_bucket, size_class)` so mixed
//! formats sharing one extension (e.g. compressible and pre-compressed blobs under
//! the same extension, or small vs multi-megabyte files) never collide or thrash
//! each other's assigned strategy.

use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::compress_features::{
    size_class, CompressAction, DELTA_MAX_BYTES, DELTA_MIN_BYTES, FASTCDC_MIN_BYTES, MAGIC_ZIP,
    SMALL_FILE_FLOOR, SOLID_PACK_MAX_BYTES,
};

pub const MAX_RECIPES: usize = 1024;
pub const RECHECK_EVERY_N: u32 = 20;
pub const FAILURES_BEFORE_COOLDOWN: u32 = 2;
pub const COOLDOWN_UPLOADS: u32 = 20;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionRecipe {
    pub assigned_action: CompressAction,
    pub verified: bool,
    pub cycles_since_check: u32,
    pub deflate_hint_raw: Option<(u8, u8)>,
    pub deflate_hint_zlib: Option<(u8, u8)>,
    pub ewma_zstd_ratio: f32,
    pub ewma_patch_ratio: f32,
    pub raw_failures: u32,
    pub patch_failures: u32,
    pub inflate_failures: u32,
    pub inflate_cooldown: u32,
    pub patch_cooldown: u32,
    pub zstd_cooldown: u32,
    pub last_size_bytes: u64,
    pub runs: u32,
    #[serde(default)]
    pub patch_runs: u32,
    #[serde(default)]
    pub zstd_runs: u32,
    pub updated_at_secs: u64,
}

impl Default for CompressionRecipe {
    fn default() -> Self {
        Self {
            assigned_action: CompressAction::ZstdFast,
            verified: false,
            cycles_since_check: 0,
            deflate_hint_raw: None,
            deflate_hint_zlib: None,
            ewma_zstd_ratio: 1.0,
            ewma_patch_ratio: 0.0,
            raw_failures: 0,
            patch_failures: 0,
            inflate_failures: 0,
            inflate_cooldown: 0,
            patch_cooldown: 0,
            zstd_cooldown: 0,
            last_size_bytes: 0,
            runs: 0,
            patch_runs: 0,
            zstd_runs: 0,
            updated_at_secs: 0,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct AssignedLookup {
    pub action: Option<CompressAction>,
    pub hint_raw: Option<(u8, u8)>,
    pub hint_zlib: Option<(u8, u8)>,
    pub needs_cold_probe: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressionMemory {
    pub max_entries: usize,
    pub recheck_every: u32,
    pub recipes: HashMap<String, CompressionRecipe>,
}

impl Default for CompressionMemory {
    fn default() -> Self {
        Self::new(MAX_RECIPES, RECHECK_EVERY_N)
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl CompressionMemory {
    pub fn new(max_entries: usize, recheck_every: u32) -> Self {
        Self {
            max_entries,
            recheck_every,
            recipes: HashMap::new(),
        }
    }

    pub fn make_key(
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
    ) -> String {
        let e = ext.trim_start_matches('.').to_ascii_lowercase();
        let e_str = if e.is_empty() { "_" } else { e.as_str() };
        let sc = size_class(size_bytes);
        format!("{save_id}|{e_str}|m{magic_kind}|e{ent_bucket}|s{sc}")
    }

    /// Size-aware delta acceptance bar: 50% under 10 MiB, 35% for 10-50 MiB, 25% above 50 MiB.
    #[allow(dead_code)]
    pub fn patch_worthwhile(patch_bytes: u64, plain_bytes: u64, raw_bytes: u64) -> bool {
        if plain_bytes == 0 || patch_bytes >= plain_bytes {
            return false;
        }
        if raw_bytes >= 50 * 1024 * 1024 {
            patch_bytes.saturating_mul(100) < plain_bytes.saturating_mul(75)
        } else if raw_bytes >= 10 * 1024 * 1024 {
            patch_bytes.saturating_mul(100) < plain_bytes.saturating_mul(65)
        } else {
            patch_bytes.saturating_mul(2) < plain_bytes
        }
    }

    fn size_drifted(rec: &CompressionRecipe, size_bytes: u64) -> bool {
        if rec.last_size_bytes == 0 || size_bytes == 0 {
            return false;
        }
        let a = size_bytes as f64;
        let b = rec.last_size_bytes as f64;
        (a / b).max(b / a) >= 4.0
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_assigned(
        &mut self,
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
        has_similar_base: bool,
        is_constrained_device: bool,
        allow_solid_pack: bool,
        allow_fastcdc: bool,
        allow_unwrap: bool,
    ) -> AssignedLookup {
        if size_bytes < SMALL_FILE_FLOOR && !allow_solid_pack {
            return AssignedLookup {
                action: Some(CompressAction::Raw),
                hint_raw: None,
                hint_zlib: None,
                needs_cold_probe: false,
                reason: "short_circuit_lt_16k",
            };
        }

        let key = Self::make_key(save_id, ext, magic_kind, ent_bucket, size_bytes);
        let Some(rec) = self.recipes.get_mut(&key) else {
            return AssignedLookup {
                action: None,
                hint_raw: None,
                hint_zlib: None,
                needs_cold_probe: true,
                reason: "unassigned_cold",
            };
        };

        if !rec.verified {
            return AssignedLookup {
                action: None,
                hint_raw: rec.deflate_hint_raw,
                hint_zlib: rec.deflate_hint_zlib,
                needs_cold_probe: true,
                reason: "unverified_cold",
            };
        }

        if Self::size_drifted(rec, size_bytes) {
            rec.verified = false;
            rec.cycles_since_check = 0;
            rec.inflate_cooldown = 0;
            rec.patch_cooldown = 0;
            rec.zstd_cooldown = 0;
            rec.inflate_failures = 0;
            rec.patch_failures = 0;
            rec.raw_failures = 0;
            return AssignedLookup {
                action: None,
                hint_raw: rec.deflate_hint_raw,
                hint_zlib: rec.deflate_hint_zlib,
                needs_cold_probe: true,
                reason: "size_drift_recheck",
            };
        }

        let can_delta =
            has_similar_base && (DELTA_MIN_BYTES..=DELTA_MAX_BYTES).contains(&size_bytes);
        if can_delta
            && !matches!(
                rec.assigned_action,
                CompressAction::DeltaRaw
                    | CompressAction::UnwrapPreflate
                    | CompressAction::FastCdc
            )
            && rec.patch_cooldown == 0
            && rec.inflate_cooldown == 0
            && rec.patch_failures == 0
            && rec.inflate_failures == 0
        {
            return AssignedLookup {
                action: None,
                hint_raw: rec.deflate_hint_raw,
                hint_zlib: rec.deflate_hint_zlib,
                needs_cold_probe: true,
                reason: "first_base_available",
            };
        }

        if rec.cycles_since_check >= self.recheck_every {
            rec.cycles_since_check = 0;
            return AssignedLookup {
                action: None,
                hint_raw: rec.deflate_hint_raw,
                hint_zlib: rec.deflate_hint_zlib,
                needs_cold_probe: true,
                reason: "periodic_recheck",
            };
        }

        rec.cycles_since_check += 1;
        let mut act = rec.assigned_action;
        if act == CompressAction::DeltaRaw && !can_delta {
            act = if rec.zstd_cooldown > 0 {
                CompressAction::Raw
            } else {
                CompressAction::ZstdFast
            };
        }
        if act == CompressAction::UnwrapPreflate && !allow_unwrap {
            act = if rec.zstd_cooldown > 0 {
                CompressAction::Raw
            } else {
                CompressAction::ZstdFast
            };
        }
        if act == CompressAction::FastCdc && (!allow_fastcdc || size_bytes < FASTCDC_MIN_BYTES) {
            act = if rec.zstd_cooldown > 0 {
                CompressAction::Raw
            } else {
                CompressAction::ZstdFast
            };
        }
        if act == CompressAction::SolidPack
            && (!allow_solid_pack || size_bytes >= SOLID_PACK_MAX_BYTES)
        {
            act = if size_bytes < SMALL_FILE_FLOOR {
                CompressAction::Raw
            } else {
                CompressAction::ZstdFast
            };
        }
        if is_constrained_device && act == CompressAction::HighRatio {
            act = CompressAction::ZstdFast;
        }
        AssignedLookup {
            action: Some(act),
            hint_raw: rec.deflate_hint_raw,
            hint_zlib: rec.deflate_hint_zlib,
            needs_cold_probe: false,
            reason: "assigned_fast_path",
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn refine_cold_with_memory(
        &mut self,
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
        cold_action: CompressAction,
        has_similar_base: bool,
        is_constrained_device: bool,
    ) -> (
        CompressAction,
        Option<(u8, u8)>,
        Option<(u8, u8)>,
        &'static str,
    ) {
        let key = Self::make_key(save_id, ext, magic_kind, ent_bucket, size_bytes);
        let Some(rec) = self.recipes.get_mut(&key) else {
            return (cold_action, None, None, "cold_model");
        };

        rec.inflate_cooldown = rec.inflate_cooldown.saturating_sub(1);
        rec.patch_cooldown = rec.patch_cooldown.saturating_sub(1);
        rec.zstd_cooldown = rec.zstd_cooldown.saturating_sub(1);

        if cold_action == CompressAction::UnwrapPreflate && rec.inflate_cooldown > 0 {
            let fallback = if has_similar_base && rec.patch_cooldown == 0 {
                CompressAction::DeltaRaw
            } else if rec.zstd_cooldown > 0 {
                CompressAction::Raw
            } else {
                CompressAction::ZstdFast
            };
            return (fallback, None, None, "cooldown_skip_unwrap");
        }
        if cold_action == CompressAction::DeltaRaw && rec.patch_cooldown > 0 {
            let fallback = if rec.zstd_cooldown > 0 {
                CompressAction::Raw
            } else if !is_constrained_device && rec.ewma_zstd_ratio < 0.50 {
                CompressAction::HighRatio
            } else {
                CompressAction::ZstdFast
            };
            return (fallback, None, None, "cooldown_skip_delta");
        }
        if matches!(
            cold_action,
            CompressAction::ZstdFast | CompressAction::HighRatio
        ) && rec.zstd_cooldown > 0
        {
            return (CompressAction::Raw, None, None, "cooldown_skip_zstd");
        }
        (
            cold_action,
            rec.deflate_hint_raw,
            rec.deflate_hint_zlib,
            "cold_with_hints",
        )
    }

    #[allow(dead_code)]
    pub fn should_keep_base(
        &self,
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
    ) -> bool {
        let key = Self::make_key(save_id, ext, magic_kind, ent_bucket, size_bytes);
        let Some(rec) = self.recipes.get(&key) else {
            return true;
        };
        if magic_kind == MAGIC_ZIP {
            !(rec.inflate_cooldown > 0
                || (rec.verified
                    && rec.assigned_action == CompressAction::Raw
                    && rec.inflate_failures > 0))
        } else {
            !(rec.patch_cooldown > 0
                || (rec.verified
                    && rec.assigned_action == CompressAction::Raw
                    && rec.patch_failures > 0))
        }
    }

    #[allow(dead_code)]
    pub fn should_refresh_keyframe(
        &self,
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
    ) -> bool {
        let key = Self::make_key(save_id, ext, magic_kind, ent_bucket, size_bytes);
        let Some(rec) = self.recipes.get(&key) else {
            return false;
        };
        rec.patch_runs >= 3
            && matches!(
                rec.assigned_action,
                CompressAction::DeltaRaw | CompressAction::UnwrapPreflate
            )
            && rec.ewma_patch_ratio > 0.38
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_outcome(
        &mut self,
        save_id: &str,
        ext: &str,
        magic_kind: u8,
        ent_bucket: u8,
        size_bytes: u64,
        attempted: CompressAction,
        succeeded: CompressAction,
        ratio: f32,
        hint_raw: Option<(u8, u8)>,
        hint_zlib: Option<(u8, u8)>,
    ) {
        let key = Self::make_key(save_id, ext, magic_kind, ent_bucket, size_bytes);
        let rec = self.recipes.entry(key).or_default();
        rec.runs = rec.runs.saturating_add(1);
        rec.last_size_bytes = size_bytes;
        rec.updated_at_secs = now_secs();

        let alpha = 0.4f32;
        match attempted {
            CompressAction::UnwrapPreflate => {
                if succeeded == CompressAction::UnwrapPreflate {
                    rec.inflate_failures = 0;
                    rec.inflate_cooldown = 0;
                    rec.assigned_action = CompressAction::UnwrapPreflate;
                    rec.verified = true;
                    rec.patch_runs = rec.patch_runs.saturating_add(1);
                    rec.ewma_patch_ratio = if rec.patch_runs == 1 {
                        ratio
                    } else {
                        alpha * ratio + (1.0 - alpha) * rec.ewma_patch_ratio
                    };
                    if hint_raw.is_some() {
                        rec.deflate_hint_raw = hint_raw;
                    }
                    if hint_zlib.is_some() {
                        rec.deflate_hint_zlib = hint_zlib;
                    }
                } else {
                    rec.inflate_failures = rec.inflate_failures.saturating_add(1);
                    if rec.inflate_failures >= FAILURES_BEFORE_COOLDOWN {
                        rec.inflate_cooldown = COOLDOWN_UPLOADS;
                        rec.assigned_action = succeeded;
                        rec.verified = true;
                    }
                }
            }
            CompressAction::DeltaRaw => {
                if succeeded == CompressAction::DeltaRaw {
                    rec.patch_failures = 0;
                    rec.patch_cooldown = 0;
                    rec.assigned_action = CompressAction::DeltaRaw;
                    rec.verified = true;
                    rec.patch_runs = rec.patch_runs.saturating_add(1);
                    rec.ewma_patch_ratio = if rec.patch_runs == 1 {
                        ratio
                    } else {
                        alpha * ratio + (1.0 - alpha) * rec.ewma_patch_ratio
                    };
                } else {
                    rec.patch_failures = rec.patch_failures.saturating_add(1);
                    if rec.patch_failures >= FAILURES_BEFORE_COOLDOWN {
                        rec.patch_cooldown = COOLDOWN_UPLOADS;
                        rec.assigned_action = succeeded;
                        rec.verified = true;
                    }
                }
            }
            _ => {}
        }

        match succeeded {
            CompressAction::ZstdFast
            | CompressAction::HighRatio
            | CompressAction::SolidPack
            | CompressAction::FastCdc => {
                rec.raw_failures = 0;
                rec.zstd_cooldown = 0;
                rec.assigned_action = succeeded;
                rec.verified = true;
                rec.zstd_runs = rec.zstd_runs.saturating_add(1);
                rec.ewma_zstd_ratio = if rec.zstd_runs == 1 {
                    ratio
                } else {
                    alpha * ratio + (1.0 - alpha) * rec.ewma_zstd_ratio
                };
            }
            CompressAction::Raw => {
                if matches!(
                    attempted,
                    CompressAction::ZstdFast | CompressAction::HighRatio
                ) {
                    rec.raw_failures = rec.raw_failures.saturating_add(1);
                    rec.zstd_runs = rec.zstd_runs.saturating_add(1);
                    rec.ewma_zstd_ratio = if rec.zstd_runs == 1 {
                        ratio
                    } else {
                        alpha * ratio + (1.0 - alpha) * rec.ewma_zstd_ratio
                    };
                    if rec.raw_failures >= FAILURES_BEFORE_COOLDOWN {
                        rec.zstd_cooldown = COOLDOWN_UPLOADS;
                        rec.assigned_action = CompressAction::Raw;
                        rec.verified = true;
                    }
                } else if attempted == CompressAction::Raw {
                    rec.assigned_action = CompressAction::Raw;
                    rec.verified = true;
                }
            }
            _ => {}
        }

        self.evict_if_needed();
    }

    fn evict_if_needed(&mut self) {
        if self.recipes.len() <= self.max_entries {
            return;
        }
        let mut by_age: Vec<(String, u64)> = self
            .recipes
            .iter()
            .map(|(k, v)| (k.clone(), v.updated_at_secs))
            .collect();
        by_age.sort_by_key(|(_, t)| *t);
        let remove_n = self.recipes.len() - self.max_entries;
        for (k, _) in by_age.into_iter().take(remove_n) {
            self.recipes.remove(&k);
        }
    }

    #[allow(dead_code)]
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let txt = serde_json::to_string_pretty(self).map_err(|e| format!("serialize: {e}"))?;
        std::fs::write(path, txt).map_err(|e| format!("write {}: {e}", path.display()))
    }

    #[allow(dead_code)]
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compress_features::MAGIC_UNKNOWN;

    #[test]
    fn assigned_fast_path_skips_probe_and_rechecks_every_n_cycles() {
        let mut mem = CompressionMemory::new(64, 3);
        let l0 = mem.lookup_assigned(
            "demo",
            "sav",
            MAGIC_UNKNOWN,
            2,
            110_000,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(l0.needs_cold_probe);

        mem.record_outcome(
            "demo",
            "sav",
            MAGIC_UNKNOWN,
            2,
            110_000,
            CompressAction::Raw,
            CompressAction::Raw,
            1.0,
            None,
            None,
        );

        for _ in 0..3 {
            let hit = mem.lookup_assigned(
                "demo",
                "sav",
                MAGIC_UNKNOWN,
                2,
                112_000,
                false,
                false,
                false,
                false,
                false,
            );
            assert!(!hit.needs_cold_probe);
            assert_eq!(hit.action, Some(CompressAction::Raw));
            assert_eq!(hit.reason, "assigned_fast_path");
        }

        let recheck = mem.lookup_assigned(
            "demo",
            "sav",
            MAGIC_UNKNOWN,
            2,
            112_000,
            false,
            false,
            false,
            false,
            false,
        );
        assert!(recheck.needs_cold_probe);
        assert_eq!(recheck.reason, "periodic_recheck");
    }

    #[test]
    fn mixed_format_files_same_ext_never_collide() {
        let mut mem = CompressionMemory::new(64, 20);
        // Extensionless compressible file (ent_bucket = 0) vs extensionless pre-compressed blob (ent_bucket = 2).
        mem.record_outcome(
            "mixed",
            "",
            MAGIC_UNKNOWN,
            0,
            40_000,
            CompressAction::ZstdFast,
            CompressAction::ZstdFast,
            0.30,
            None,
            None,
        );
        mem.record_outcome(
            "mixed",
            "",
            MAGIC_UNKNOWN,
            2,
            40_000,
            CompressAction::Raw,
            CompressAction::Raw,
            1.0,
            None,
            None,
        );
        // Different size class (1.5 MiB vs 40 KiB) also keeps its own recipe without size-drift thrashing.
        mem.record_outcome(
            "mixed",
            "",
            MAGIC_UNKNOWN,
            0,
            1_500_000,
            CompressAction::HighRatio,
            CompressAction::HighRatio,
            0.22,
            None,
            None,
        );

        let hit_comp = mem.lookup_assigned("mixed", "", MAGIC_UNKNOWN, 0, 50_000, false, false, false, false, false);
        let hit_raw = mem.lookup_assigned("mixed", "", MAGIC_UNKNOWN, 2, 50_000, false, false, false, false, false);
        let hit_big = mem.lookup_assigned("mixed", "", MAGIC_UNKNOWN, 0, 1_800_000, false, false, false, false, false);
        assert_eq!(hit_comp.action, Some(CompressAction::ZstdFast));
        assert_eq!(hit_raw.action, Some(CompressAction::Raw));
        assert_eq!(hit_big.action, Some(CompressAction::HighRatio));
        assert!(!hit_comp.needs_cold_probe);
        assert!(!hit_raw.needs_cold_probe);
        assert!(!hit_big.needs_cold_probe);

        // Single transient compression failure must NOT flip an established compressible recipe to RAW.
        mem.record_outcome(
            "mixed",
            "",
            MAGIC_UNKNOWN,
            0,
            50_000,
            CompressAction::ZstdFast,
            CompressAction::Raw,
            0.99,
            None,
            None,
        );
        let still_comp = mem.lookup_assigned("mixed", "", MAGIC_UNKNOWN, 0, 55_000, false, false, false, false, false);
        assert_eq!(still_comp.action, Some(CompressAction::ZstdFast));
    }

    #[test]
    fn size_drift_and_short_circuit_and_dual_hints_work() {
        let mut mem = CompressionMemory::new(64, 20);
        let tiny = mem.lookup_assigned("repo", "es3", MAGIC_UNKNOWN, 0, 4_000, false, false, false, false, false);
        assert!(!tiny.needs_cold_probe);
        assert_eq!(tiny.action, Some(CompressAction::Raw));

        mem.record_outcome(
            "archive",
            "zip",
            MAGIC_ZIP,
            2,
            40_000_000,
            CompressAction::UnwrapPreflate,
            CompressAction::UnwrapPreflate,
            0.08,
            Some((6, 8)),
            Some((1, 8)),
        );
        let hit = mem.lookup_assigned("archive", "zip", MAGIC_ZIP, 2, 42_000_000, true, false, false, false, true);
        assert!(!hit.needs_cold_probe);
        assert_eq!(hit.action, Some(CompressAction::UnwrapPreflate));
        assert_eq!(hit.hint_raw, Some((6, 8)));
        assert_eq!(hit.hint_zlib, Some((1, 8)));

        let drift = mem.lookup_assigned("archive", "zip", MAGIC_ZIP, 2, 180_000_000, true, false, false, false, true);
        assert!(drift.needs_cold_probe);
        assert_eq!(drift.reason, "size_drift_recheck");
    }

    #[test]
    fn futile_unwrap_enters_cooldown_and_stops_basestore_pollution() {
        let mut mem = CompressionMemory::new(64, 20);
        for _ in 0..2 {
            mem.record_outcome(
                "container",
                "v3",
                MAGIC_ZIP,
                2,
                14_000_000,
                CompressAction::UnwrapPreflate,
                CompressAction::Raw,
                1.0,
                None,
                None,
            );
        }
        assert!(!mem.should_keep_base("container", "v3", MAGIC_ZIP, 2, 14_000_000));
        let hit = mem.lookup_assigned("container", "v3", MAGIC_ZIP, 2, 14_100_000, true, false, false, false, true);
        assert!(!hit.needs_cold_probe);
        assert_eq!(hit.action, Some(CompressAction::Raw));
    }

    #[test]
    fn size_aware_patch_bar_and_keyframe_refresh_work() {
        assert!(!CompressionMemory::patch_worthwhile(550_000, 1_000_000, 4_000_000));
        assert!(CompressionMemory::patch_worthwhile(600_000, 1_000_000, 20_000_000));
        assert!(CompressionMemory::patch_worthwhile(700_000, 1_000_000, 80_000_000));

        let mut mem = CompressionMemory::new(64, 20);
        for ratio in [0.10f32, 0.30, 0.55, 0.60] {
            mem.record_outcome(
                "struct",
                "fos",
                MAGIC_UNKNOWN,
                1,
                12_000_000,
                CompressAction::DeltaRaw,
                CompressAction::DeltaRaw,
                ratio,
                None,
                None,
            );
        }
        assert!(mem.should_refresh_keyframe("struct", "fos", MAGIC_UNKNOWN, 1, 12_000_000));
        let path = std::env::temp_dir().join("hoard_ai3_mem_test.json");
        mem.save(&path).expect("save json");
        let reloaded = CompressionMemory::load(&path);
        let _ = std::fs::remove_file(&path);
        assert!(reloaded.should_refresh_keyframe("struct", "fos", MAGIC_UNKNOWN, 1, 12_000_000));
    }

    #[test]
    fn custom_binary_headers_never_collide_in_memory() {
        use crate::compress_features::head_sig_bytes;
        let mut head_a = vec![b'F', b'O', b'4', b'_'];
        let mut head_b = vec![b'H', b'e', b'a', b'd'];
        for i in 4..4096 {
            let b = ((i * 37) & 0xFF) as u8;
            head_a.push(b);
            head_b.push(b);
        }
        let (tag_a, eb_a) = head_sig_bytes(&head_a);
        let (tag_b, eb_b) = head_sig_bytes(&head_b);
        assert_ne!(tag_a, MAGIC_UNKNOWN);
        assert_ne!(tag_b, MAGIC_UNKNOWN);
        assert_ne!(tag_a, tag_b);
        assert_eq!(eb_a, eb_b);

        let mut mem = CompressionMemory::new(64, 20);
        mem.record_outcome(
            "mixed",
            "",
            tag_a,
            eb_a,
            10_000_000,
            CompressAction::ZstdFast,
            CompressAction::ZstdFast,
            0.35,
            None,
            None,
        );
        mem.record_outcome(
            "mixed",
            "",
            tag_b,
            eb_b,
            10_000_000,
            CompressAction::Raw,
            CompressAction::Raw,
            1.0,
            None,
            None,
        );
        let hit_a = mem.lookup_assigned("mixed", "", tag_a, eb_a, 10_000_000, false, false, false, false, false);
        let hit_b = mem.lookup_assigned("mixed", "", tag_b, eb_b, 10_000_000, false, false, false, false, false);
        assert_eq!(hit_a.action, Some(CompressAction::ZstdFast));
        assert_eq!(hit_b.action, Some(CompressAction::Raw));
    }
}
