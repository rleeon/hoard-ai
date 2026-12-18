//! CLI subcommands for AI #3 (`hoard_compress.bin`): parity, micro-benchmarks,
//! real on-disk comparison against `backup.rs`, and the `space-lab` benchmark
//! (delegating to `space_lab.rs` when built with `--features space-lab`).

#[cfg(not(feature = "space-lab"))]
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::Deserialize;

use crate::compress_features::{
    head_sig_bytes, is_known_compressed_ext, probe_bytes, probe_file, read_head_sig,
    CompressAction, COMPRESS_FEATURE_COUNT, MAGIC_UNKNOWN, SMALL_FILE_FLOOR,
};
use crate::compress_memory::{CompressionMemory, RECHECK_EVERY_N};
use crate::compress_model::{CompressCapabilities, CompressModel, HCMP_NUM_CLASSES};

const DEFAULT_COMPRESS_BYTES: &[u8] = include_bytes!("../../models/hoard_compress.bin");

#[derive(Debug, Deserialize)]
struct CompressFixture {
    kind: String,
    #[serde(default)]
    features: Vec<Option<f32>>,
    #[serde(default)]
    ext: String,
    #[serde(default)]
    sample_hex: String,
    #[serde(default)]
    size_bytes: u64,
    #[serde(default)]
    has_similar_base: bool,
    #[serde(default)]
    base_size_bytes: Option<f32>,
    #[serde(default)]
    is_constrained_device: bool,
    #[serde(default)]
    batch_small_siblings: usize,
    #[serde(default)]
    base_similarity: Option<f32>,
    #[serde(default = "default_true")]
    full_caps: bool,
    #[serde(default)]
    expected_fast_ratio: Option<f64>,
    #[serde(default)]
    expected_entropy_head: Option<f64>,
    #[serde(default)]
    expected_embedded_deflate: Option<bool>,
    expected_probs: Vec<f32>,
    expected_action: usize,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct DetectionFile {
    report: DetectionReport,
}

#[derive(Debug, Deserialize)]
struct DetectionReport {
    games: Vec<DetectedGame>,
}

#[derive(Debug, Deserialize)]
struct DetectedGame {
    slug: String,
    #[serde(default)]
    found_paths: Vec<PathBuf>,
}

pub fn load_compress_model(override_path: Option<&str>) -> Result<CompressModel, String> {
    match override_path {
        Some(p) => {
            let bytes = fs::read(p).map_err(|e| format!("reading {p}: {e}"))?;
            CompressModel::from_bytes(&bytes)
        }
        None => CompressModel::from_bytes(DEFAULT_COMPRESS_BYTES),
    }
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("invalid hex byte: {c}")),
        }
    };
    for pair in bytes.chunks_exact(2) {
        out.push((val(pair[0])? << 4) | val(pair[1])?);
    }
    Ok(out)
}

// ---- zstd backend (in-process when built with `--features bench-zstd`, CLI fallback otherwise)

#[cfg(feature = "bench-zstd")]
pub(crate) fn zstd_compress_len(
    _zstd_bin: &str,
    data: &[u8],
    level: i32,
) -> Result<(usize, f64), String> {
    use std::cell::RefCell;
    use zstd::zstd_safe::{compress_bound, CCtx, CParameter, ResetDirective};
    thread_local! {
        static ZSTD_CCTX: RefCell<CCtx<'static>> = RefCell::new(CCtx::create());
    }
    let t0 = Instant::now();
    let zerr = |code| format!("zstd: {}", zstd::zstd_safe::get_error_name(code));
    let out_len = ZSTD_CCTX.with(|cell| -> Result<usize, String> {
        let mut cctx = cell.borrow_mut();
        cctx.reset(ResetDirective::SessionAndParameters)
            .map_err(zerr)?;
        cctx.set_parameter(CParameter::CompressionLevel(level))
            .map_err(zerr)?;
        let mut out = Vec::with_capacity(compress_bound(data.len()));
        cctx.compress2(&mut out, data).map_err(zerr)?;
        Ok(out.len())
    })?;
    Ok((out_len, t0.elapsed().as_secs_f64() * 1000.0))
}

#[cfg(not(feature = "bench-zstd"))]
pub(crate) fn zstd_compress_len(
    zstd_bin: &str,
    data: &[u8],
    level: i32,
) -> Result<(usize, f64), String> {
    use std::io::Write;
    use std::process::{Command, Stdio};
    let t0 = Instant::now();
    let mut child = Command::new(zstd_bin)
        .args([&format!("-{level}"), "-q", "-c", "--no-progress"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| {
            format!(
                "failed spawning `{zstd_bin}` (hint: build with `--features bench-zstd`): {e}"
            )
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(data)
            .map_err(|e| format!("writing to zstd stdin: {e}"))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| format!("waiting for zstd: {e}"))?;
    if !out.status.success() {
        return Err(format!("zstd exited with {}", out.status));
    }
    Ok((out.stdout.len(), t0.elapsed().as_secs_f64() * 1000.0))
}

#[cfg(feature = "bench-zstd")]
pub(crate) fn zstd_patch_len(
    base: &[u8],
    new_data: &[u8],
    level: i32,
) -> Result<(usize, f64), String> {
    use zstd::zstd_safe::{compress_bound, CCtx, CParameter};
    let t0 = Instant::now();
    let mut cctx = CCtx::create();
    let zerr = |code| format!("zstd: {}", zstd::zstd_safe::get_error_name(code));
    let total = (base.len() + new_data.len()).max(1 << 10);
    let wlog = (usize::BITS - total.saturating_sub(1).leading_zeros()).clamp(10, 30);
    let use_ldm = total >= 256 * 1024;
    cctx.set_parameter(CParameter::CompressionLevel(level))
        .map_err(zerr)?;
    cctx.set_parameter(CParameter::WindowLog(wlog))
        .map_err(zerr)?;
    if use_ldm {
        cctx.set_parameter(CParameter::EnableLongDistanceMatching(true))
            .map_err(zerr)?;
    }
    cctx.ref_prefix(base).map_err(zerr)?;
    let mut out = Vec::with_capacity(compress_bound(new_data.len()));
    cctx.compress2(&mut out, new_data).map_err(zerr)?;
    Ok((out.len(), t0.elapsed().as_secs_f64() * 1000.0))
}

#[cfg(not(feature = "bench-zstd"))]
pub(crate) fn zstd_patch_len(
    _base: &[u8],
    new_data: &[u8],
    _level: i32,
) -> Result<(usize, f64), String> {
    Ok((new_data.len(), 0.0))
}

// ---- compress-parity

pub fn cmd_compress_parity(args: &[String], model: &CompressModel) -> Result<(), String> {
    let path = args
        .first()
        .map(String::as_str)
        .unwrap_or("models/compress_parity_fixtures.json");
    let raw = fs::read_to_string(path).map_err(|e| format!("reading {path}: {e}"))?;
    let fixtures: Vec<CompressFixture> =
        serde_json::from_str(&raw).map_err(|e| format!("parsing {path}: {e}"))?;

    let mut max_prob_diff = 0.0f32;
    let mut max_ratio_diff = 0.0f64;
    let mut max_ent_diff = 0.0f64;
    let mut emb_mismatches = 0usize;
    let mut action_mismatches = 0usize;

    for (i, fx) in fixtures.iter().enumerate() {
        let (probs, act) = if fx.kind == "vector" {
            if fx.features.len() != COMPRESS_FEATURE_COUNT {
                return Err(format!("fixture #{i} has {} features", fx.features.len()));
            }
            let mut arr = [f32::NAN; COMPRESS_FEATURE_COUNT];
            for (j, v) in fx.features.iter().enumerate() {
                arr[j] = v.unwrap_or(f32::NAN);
            }
            let p = model.predict_probs_raw(&arr);
            let mut best = 0usize;
            for k in 1..HCMP_NUM_CLASSES {
                if p[k] > p[best] {
                    best = k;
                }
            }
            (p, best)
        } else {
            let sample = decode_hex(&fx.sample_hex)?;
            let mut probe = probe_bytes(&sample, &fx.ext);
            probe.size_bytes = fx.size_bytes;
            if let Some(exp_r) = fx.expected_fast_ratio {
                max_ratio_diff = max_ratio_diff.max((probe.fast_probe_ratio - exp_r).abs());
            }
            if let Some(exp_e) = fx.expected_entropy_head {
                max_ent_diff = max_ent_diff.max((probe.entropy_head - exp_e).abs());
            }
            if let Some(exp_emb) = fx.expected_embedded_deflate {
                if probe.has_embedded_deflate != exp_emb {
                    emb_mismatches += 1;
                }
            }
            let caps = if fx.full_caps {
                CompressCapabilities::default()
            } else {
                CompressCapabilities::single_file_only()
            };
            let (a, p) = model.choose_cold_action(
                &probe,
                fx.has_similar_base,
                fx.base_size_bytes.unwrap_or(f32::NAN),
                fx.is_constrained_device,
                fx.batch_small_siblings,
                fx.base_similarity.unwrap_or(f32::NAN),
                caps,
            );
            (p, a as usize)
        };

        for k in 0..HCMP_NUM_CLASSES {
            let d = (probs[k] - fx.expected_probs[k]).abs();
            max_prob_diff = max_prob_diff.max(d);
        }
        if act != fx.expected_action {
            action_mismatches += 1;
            eprintln!(
                "ACTION MISMATCH #{i} ({}): got {act}, expected {}",
                fx.kind, fx.expected_action
            );
        }
    }

    println!(
        "Compress parity across {} fixtures: max|prob|={:.2e}, max|lz_ratio|={:.2e}, max|ent|={:.2e}, emb_mismatches={}, action_mismatches={}",
        fixtures.len(),
        max_prob_diff,
        max_ratio_diff,
        max_ent_diff,
        emb_mismatches,
        action_mismatches
    );
    if max_prob_diff > 1e-4
        || max_ratio_diff > 1e-6
        || max_ent_diff > 1e-6
        || emb_mismatches > 0
        || action_mismatches > 0
    {
        return Err("compress parity check failed".into());
    }
    println!("COMPRESS PARITY OK");
    Ok(())
}

// ---- compress-bench

pub fn cmd_compress_bench(model: &CompressModel) -> Result<(), String> {
    let total_trees: usize = model.ensembles.iter().map(|e| e.tree_offsets.len()).sum();
    let total_nodes: usize = model.ensembles.iter().map(|e| e.nodes.len()).sum();
    println!(
        "Compress model (HCMP v1): schema={}, build={}",
        model.schema_version, model.build_id
    );
    println!(
        "RAM footprint:            {} bytes ({:.2} KB) | {} trees, {} nodes",
        model.memory_bytes(),
        model.memory_bytes() as f64 / 1024.0,
        total_trees,
        total_nodes
    );

    let mut sample = Vec::with_capacity(12 * 1024);
    for i in 0..384u32 {
        sample.extend_from_slice(
            format!("{{\"slot\":{i},\"hp\":100,\"zone\":\"sector_{}\"}}\n", i % 16).as_bytes(),
        );
    }
    sample.truncate(12 * 1024);

    let iters_cold = 5_000usize;
    let t0 = Instant::now();
    let mut acc = 0usize;
    let caps = CompressCapabilities::default();
    for _ in 0..iters_cold {
        let mut p = probe_bytes(&sample, "sav");
        p.size_bytes = 512 * 1024;
        let (act, _) = model.choose_cold_action(&p, false, f32::NAN, false, 0, f32::NAN, caps);
        acc += act as usize;
    }
    let cold_us = t0.elapsed().as_secs_f64() * 1e6 / iters_cold as f64;

    let mut mem = CompressionMemory::new(1024, 1_000_000);
    mem.record_outcome(
        "demo",
        "sav",
        MAGIC_UNKNOWN,
        0,
        512 * 1024,
        CompressAction::HighRatio,
        CompressAction::HighRatio,
        0.22,
        None,
        None,
    );
    let iters_hot = 100_000usize;
    let t1 = Instant::now();
    for _ in 0..iters_hot {
        let hit = mem.lookup_assigned(
            "demo",
            "sav",
            MAGIC_UNKNOWN,
            0,
            512 * 1024,
            false,
            false,
            false,
            false,
            false,
        );
        acc += hit.action.map(|a| a as usize).unwrap_or(0);
    }
    let hot_ns = t1.elapsed().as_secs_f64() * 1e9 / iters_hot as f64;

    println!(
        "Cold probe + inference:   {:.2} us/file ({:.0} files/sec)",
        cold_us,
        1e6 / cold_us
    );
    println!(
        "Assigned-memory lookup:   {:.1} ns/file ({:.0}M lookups/sec, checksum={})",
        hot_ns,
        1e3 / hot_ns,
        acc
    );
    Ok(())
}

// ---- shared folder / detection loader & FastCDC helpers

fn collect_files(root: &Path, max_file_bytes: u64, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if let Ok(meta) = fs::symlink_metadata(&p) {
            if meta.file_type().is_symlink() {
                continue;
            }
            if meta.is_dir() {
                collect_files(&p, max_file_bytes, out);
            } else if meta.is_file() && meta.len() > 0 && meta.len() <= max_file_bytes {
                out.push(p);
            }
        }
    }
}

pub(crate) fn load_target_groups(
    target_dir: Option<PathBuf>,
    det_override: Option<PathBuf>,
    default_det_paths: Vec<PathBuf>,
    max_bytes: u64,
    include_zips: bool,
) -> Result<Vec<(String, Vec<PathBuf>)>, String> {
    let mut groups: Vec<(String, Vec<PathBuf>)> = Vec::new();
    if let Some(dir) = target_dir {
        let mut files = Vec::new();
        collect_files(&dir, max_bytes, &mut files);
        let slug = dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("target")
            .to_string();
        groups.push((slug, files));
        return Ok(groups);
    }
    let det_path = det_override
        .or_else(|| default_det_paths.into_iter().find(|p| p.is_file()))
        .ok_or_else(|| {
            "no detection.json found; pass a folder path or --detection <path>".to_string()
        })?;
    let text = fs::read_to_string(&det_path)
        .map_err(|e| format!("reading {}: {e}", det_path.display()))?;
    let parsed: DetectionFile =
        serde_json::from_str(&text).map_err(|e| format!("parsing {}: {e}", det_path.display()))?;
    for g in parsed.report.games {
        let mut files = Vec::new();
        for p in g.found_paths {
            if p.is_dir() {
                collect_files(&p, max_bytes, &mut files);
            }
        }
        if !include_zips {
            files.retain(|f| {
                f.extension()
                    .and_then(|e| e.to_str())
                    .map(|e| !e.eq_ignore_ascii_case("zip"))
                    .unwrap_or(true)
            });
        }
        if !files.is_empty() {
            groups.push((g.slug, files));
        }
    }
    Ok(groups)
}

pub(crate) fn pct_reduction(baseline: f64, adaptive: f64) -> f64 {
    if baseline <= 0.0 {
        0.0
    } else {
        (1.0 - adaptive / baseline) * 100.0
    }
}

#[cfg(not(feature = "space-lab"))]
fn hash64(data: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Deterministic Gear-hash FastCDC chunker (min=8 KiB, avg=32 KiB, max=128 KiB).
pub(crate) fn fastcdc_chunks(data: &[u8]) -> Vec<&[u8]> {
    const MIN_CHUNK: usize = 8 * 1024;
    const AVG_MASK_S: u64 = 0x0000_0000_0000_FFFF;
    const AVG_MASK_L: u64 = 0x0000_0000_0000_3FFF;
    const NORMAL_SIZE: usize = 32 * 1024;
    const MAX_CHUNK: usize = 128 * 1024;

    let mut gear = [0u64; 256];
    let mut x = 0x9e3779b97f4a7c15u64;
    for g in &mut gear {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *g = x ^ (x >> 33);
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    let n = data.len();
    while start < n {
        let rem = n - start;
        if rem <= MIN_CHUNK {
            chunks.push(&data[start..n]);
            break;
        }
        let mut fp = 0u64;
        let max_end = (start + MAX_CHUNK).min(n);
        let normal_end = (start + NORMAL_SIZE).min(max_end);
        let mut pos = start + MIN_CHUNK;
        let mut cut = max_end;

        while pos < normal_end {
            fp = (fp << 1).wrapping_add(gear[data[pos] as usize]);
            if (fp & AVG_MASK_S) == 0 {
                cut = pos + 1;
                break;
            }
            pos += 1;
        }
        if cut == max_end {
            while pos < max_end {
                fp = (fp << 1).wrapping_add(gear[data[pos] as usize]);
                if (fp & AVG_MASK_L) == 0 {
                    cut = pos + 1;
                    break;
                }
                pos += 1;
            }
        }
        chunks.push(&data[start..cut]);
        start = cut;
    }
    chunks
}

// ---- compress-test (real head-to-head on disk: baseline backup.rs vs AI #3)

#[derive(Default)]
struct RunTotals {
    raw_bytes: u64,
    stored_bytes: u64,
    cpu_ms: f64,
    probe_ms: f64,
    zstd_runs: usize,
    sample_runs: usize,
    wasted_zstd: usize,
    temp_disk_bytes: u64,
    fast_path_hits: usize,
    cold_probes: usize,
}

pub fn cmd_compress_test(
    args: &[String],
    model: &CompressModel,
    default_det_paths: Vec<PathBuf>,
) -> Result<(), String> {
    let mut target_dir: Option<PathBuf> = None;
    let mut det_override: Option<PathBuf> = None;
    let mut cycles: usize = 5;
    let mut include_zips = false;
    let mut max_mb: u64 = 50;
    let mut zstd_bin = "zstd".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--detection" if i + 1 < args.len() => {
                det_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cycles" if i + 1 < args.len() => {
                cycles = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            "--max-mb" if i + 1 < args.len() => {
                max_mb = args[i + 1].parse().unwrap_or(50).max(1);
                i += 2;
            }
            "--include-zips" => {
                include_zips = true;
                i += 1;
            }
            "--zstd-bin" if i + 1 < args.len() => {
                zstd_bin = args[i + 1].clone();
                i += 2;
            }
            a if !a.starts_with("--") && target_dir.is_none() => {
                target_dir = Some(PathBuf::from(a));
                i += 1;
            }
            _ => i += 1,
        }
    }

    let groups = load_target_groups(
        target_dir,
        det_override,
        default_det_paths,
        max_mb * 1024 * 1024,
        include_zips,
    )?;
    let total_unique_files: usize = groups.iter().map(|(_, v)| v.len()).sum();
    if total_unique_files == 0 {
        return Err("no eligible files found to benchmark".into());
    }

    let mut base_tot = RunTotals::default();
    let mut ai_tot = RunTotals::default();
    let mut mem = CompressionMemory::new(1024, RECHECK_EVERY_N);
    let single_caps = CompressCapabilities::single_file_only();

    let backend = if cfg!(feature = "bench-zstd") {
        "in-process zstd"
    } else {
        zstd_bin.as_str()
    };
    println!(
        "AI #3 on-disk benchmark: {} games, {} files x {} cycles (pure Rust probe + {})",
        groups.len(),
        total_unique_files,
        cycles,
        backend
    );

    for (slug, files) in &groups {
        let mut g_base = RunTotals::default();
        let mut g_ai = RunTotals::default();

        let loaded: Vec<(PathBuf, String, Vec<u8>)> = files
            .iter()
            .filter_map(|p| {
                let data = fs::read(p).ok()?;
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                Some((p.clone(), ext, data))
            })
            .collect();

        for _cycle in 0..cycles {
            for (path, ext, data) in &loaded {
                let len = data.len() as u64;
                g_base.raw_bytes += len;
                g_ai.raw_bytes += len;

                // ---- Baseline (`backup.rs` today)
                if len >= SMALL_FILE_FLOOR && !is_known_compressed_ext(ext) {
                    let mut sample_ok = true;
                    if len > 128 * 1024 {
                        let (sz, dt_s) = zstd_compress_len(&zstd_bin, &data[..128 * 1024], 3)?;
                        g_base.cpu_ms += dt_s;
                        g_base.probe_ms += dt_s;
                        g_base.sample_runs += 1;
                        sample_ok = (sz as u64).saturating_add((sz as u64) / 33) < 128 * 1024;
                    }
                    if sample_ok {
                        let (zlen, dt_z) = zstd_compress_len(&zstd_bin, data, 3)?;
                        g_base.cpu_ms += dt_z;
                        g_base.zstd_runs += 1;
                        g_base.temp_disk_bytes += zlen as u64;
                        if (zlen as u64).saturating_add((zlen as u64) / 20) < len {
                            g_base.stored_bytes += zlen as u64;
                        } else {
                            g_base.stored_bytes += len;
                            g_base.wasted_zstd += 1;
                        }
                    } else {
                        g_base.stored_bytes += len;
                    }
                } else {
                    g_base.stored_bytes += len;
                }

                // ---- AI #3 (HCMP v1 schema v3 + Memory keyed by magic_kind + ent_bucket + size_class)
                if len < SMALL_FILE_FLOOR {
                    g_ai.stored_bytes += len;
                    g_ai.fast_path_hits += 1;
                    continue;
                }

                // In `hoard-agent`, the first 4 KiB is already in memory from the CAS hash pass.
                let t_p0 = Instant::now();
                let (magic_k, ent_b) = head_sig_bytes(data);
                let lookup = mem.lookup_assigned(
                    slug,
                    ext,
                    magic_k,
                    ent_b,
                    len,
                    false,
                    false,
                    false,
                    false,
                    false,
                );
                let action = if lookup.needs_cold_probe {
                    let probe = probe_file(path).unwrap_or_else(|_| probe_bytes(data, ext));
                    let (cold_act, _) = model.choose_cold_action(
                        &probe,
                        false,
                        f32::NAN,
                        false,
                        0,
                        f32::NAN,
                        single_caps,
                    );
                    let (refined, _, _, _) = mem.refine_cold_with_memory(
                        slug,
                        ext,
                        magic_k,
                        ent_b,
                        len,
                        cold_act,
                        false,
                        false,
                    );
                    g_ai.cold_probes += 1;
                    refined
                } else {
                    let _ = read_head_sig; // keep public helper referenced
                    g_ai.fast_path_hits += 1;
                    lookup.action.unwrap_or(CompressAction::Raw)
                };
                let dt_probe = t_p0.elapsed().as_secs_f64() * 1000.0;
                g_ai.cpu_ms += dt_probe;
                g_ai.probe_ms += dt_probe;

                if let Some(lvl) = action.zstd_level() {
                    let (zlen, dt_z) = zstd_compress_len(&zstd_bin, data, lvl)?;
                    g_ai.cpu_ms += dt_z;
                    g_ai.zstd_runs += 1;
                    g_ai.temp_disk_bytes += zlen as u64;
                    if (zlen as u64).saturating_add((zlen as u64) / 20) < len {
                        g_ai.stored_bytes += zlen as u64;
                        mem.record_outcome(
                            slug,
                            ext,
                            magic_k,
                            ent_b,
                            len,
                            action,
                            action,
                            (zlen as f32) / (len as f32),
                            None,
                            None,
                        );
                    } else {
                        g_ai.stored_bytes += len;
                        g_ai.wasted_zstd += 1;
                        mem.record_outcome(
                            slug,
                            ext,
                            magic_k,
                            ent_b,
                            len,
                            action,
                            CompressAction::Raw,
                            1.0,
                            None,
                            None,
                        );
                    }
                } else {
                    g_ai.stored_bytes += len;
                    mem.record_outcome(
                        slug,
                        ext,
                        magic_k,
                        ent_b,
                        len,
                        action,
                        CompressAction::Raw,
                        1.0,
                        None,
                        None,
                    );
                }
            }
        }

        println!(
            "  {:<28} ({:3} files) | CPU {:6.1}->{:6.1}ms ({:+5.1}%) | TempDisk {:7.1}->{:7.1} KiB | Wasted {:3}->{:3} | Space {:7.1}->{:7.1} KiB ({:+5.1}%)",
            slug,
            loaded.len(),
            g_base.cpu_ms,
            g_ai.cpu_ms,
            pct_reduction(g_base.cpu_ms, g_ai.cpu_ms),
            g_base.temp_disk_bytes as f64 / 1024.0,
            g_ai.temp_disk_bytes as f64 / 1024.0,
            g_base.wasted_zstd,
            g_ai.wasted_zstd,
            g_base.stored_bytes as f64 / 1024.0,
            g_ai.stored_bytes as f64 / 1024.0,
            pct_reduction(g_base.stored_bytes as f64, g_ai.stored_bytes as f64),
        );

        base_tot.raw_bytes += g_base.raw_bytes;
        base_tot.stored_bytes += g_base.stored_bytes;
        base_tot.cpu_ms += g_base.cpu_ms;
        base_tot.probe_ms += g_base.probe_ms;
        base_tot.zstd_runs += g_base.zstd_runs;
        base_tot.sample_runs += g_base.sample_runs;
        base_tot.wasted_zstd += g_base.wasted_zstd;
        base_tot.temp_disk_bytes += g_base.temp_disk_bytes;

        ai_tot.raw_bytes += g_ai.raw_bytes;
        ai_tot.stored_bytes += g_ai.stored_bytes;
        ai_tot.cpu_ms += g_ai.cpu_ms;
        ai_tot.probe_ms += g_ai.probe_ms;
        ai_tot.zstd_runs += g_ai.zstd_runs;
        ai_tot.wasted_zstd += g_ai.wasted_zstd;
        ai_tot.temp_disk_bytes += g_ai.temp_disk_bytes;
        ai_tot.fast_path_hits += g_ai.fast_path_hits;
        ai_tot.cold_probes += g_ai.cold_probes;
    }

    println!("\n---- Summary ({cycles} cycles) ----");
    println!(
        "  CPU time:       {:.1} ms -> {:.1} ms ({:+.1}% faster; AI probe overhead={:.2} ms)",
        base_tot.cpu_ms,
        ai_tot.cpu_ms,
        pct_reduction(base_tot.cpu_ms, ai_tot.cpu_ms),
        ai_tot.probe_ms
    );
    println!(
        "  Temp disk I/O:  {:.1} KiB -> {:.1} KiB ({:+.1}% less scratch written)",
        base_tot.temp_disk_bytes as f64 / 1024.0,
        ai_tot.temp_disk_bytes as f64 / 1024.0,
        pct_reduction(base_tot.temp_disk_bytes as f64, ai_tot.temp_disk_bytes as f64)
    );
    println!(
        "  zstd passes:    {} (+{} samples) -> {} ({:+.1}% fewer); wasted: {} -> {} ({:+.1}%)",
        base_tot.zstd_runs,
        base_tot.sample_runs,
        ai_tot.zstd_runs,
        pct_reduction(
            (base_tot.zstd_runs + base_tot.sample_runs) as f64,
            ai_tot.zstd_runs as f64
        ),
        base_tot.wasted_zstd,
        ai_tot.wasted_zstd,
        pct_reduction(base_tot.wasted_zstd as f64, ai_tot.wasted_zstd as f64)
    );
    println!(
        "  Stored space:   {:.1} KiB -> {:.1} KiB ({:+.1}% vs baseline; {:.1}% vs raw {:.1} KiB)",
        base_tot.stored_bytes as f64 / 1024.0,
        ai_tot.stored_bytes as f64 / 1024.0,
        pct_reduction(base_tot.stored_bytes as f64, ai_tot.stored_bytes as f64),
        pct_reduction(ai_tot.raw_bytes as f64, ai_tot.stored_bytes as f64),
        ai_tot.raw_bytes as f64 / 1024.0
    );
    println!(
        "  Memory hits:    {} assigned fast-path vs {} cold probes ({} recipes stored)",
        ai_tot.fast_path_hits,
        ai_tot.cold_probes,
        mem.recipes.len()
    );
    Ok(())
}

// ---- space-lab dispatch

#[cfg(feature = "space-lab")]
pub fn cmd_space_lab(args: &[String], default_det_paths: Vec<PathBuf>) -> Result<(), String> {
    crate::space_lab::run_space_lab(args, default_det_paths)
}

#[cfg(not(feature = "space-lab"))]
pub fn cmd_space_lab(args: &[String], default_det_paths: Vec<PathBuf>) -> Result<(), String> {
    let mut target_dir: Option<PathBuf> = None;
    let mut det_override: Option<PathBuf> = None;
    let mut max_mb: u64 = 50;
    let mut max_files_per_game: usize = 120;
    let mut zstd_bin = "zstd".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--detection" if i + 1 < args.len() => {
                det_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--max-mb" if i + 1 < args.len() => {
                max_mb = args[i + 1].parse().unwrap_or(50).max(1);
                i += 2;
            }
            "--max-files" if i + 1 < args.len() => {
                max_files_per_game = args[i + 1].parse().unwrap_or(120).max(1);
                i += 2;
            }
            "--zstd-bin" if i + 1 < args.len() => {
                zstd_bin = args[i + 1].clone();
                i += 2;
            }
            a if !a.starts_with("--") && target_dir.is_none() => {
                target_dir = Some(PathBuf::from(a));
                i += 1;
            }
            _ => i += 1,
        }
    }

    println!("Note: build with `--features space-lab` for bit-exact preflate, SimHash, Brotli, LZMA2, and BLAKE3.");
    let groups = load_target_groups(
        target_dir,
        det_override,
        default_det_paths,
        max_mb * 1024 * 1024,
        true,
    )?;

    let mut tot_raw = 0u64;
    let mut tot_cas_z3 = 0u64;
    let mut tot_best = 0u64;

    for (slug, mut files) in groups {
        files.sort_by_key(|p| {
            std::cmp::Reverse(fs::metadata(p).and_then(|m| m.modified()).ok())
        });
        files.truncate(max_files_per_game);
        let mut seen_whole: HashSet<(u64, usize)> = HashSet::new();
        let mut unique_files: Vec<(String, Vec<u8>)> = Vec::new();
        for p in &files {
            let Ok(data) = fs::read(p) else { continue };
            tot_raw += data.len() as u64;
            if seen_whole.insert((hash64(&data), data.len())) {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                unique_files.push((ext, data));
            }
        }
        let mut g_base = 0u64;
        let mut g_cdc = 0u64;
        let mut by_ext: HashMap<&str, Vec<&[u8]>> = HashMap::new();
        let mut seen_ch: HashSet<(u64, usize)> = HashSet::new();
        for (ext, d) in &unique_files {
            let len = d.len() as u64;
            if len >= SMALL_FILE_FLOOR && !is_known_compressed_ext(ext) {
                let (z3, _) = zstd_compress_len(&zstd_bin, d, 3)?;
                g_base += if (z3 as u64) + (z3 as u64) / 20 < len {
                    z3 as u64
                } else {
                    len
                };
            } else {
                g_base += len;
            }
            by_ext.entry(ext.as_str()).or_default().push(d.as_slice());
            for ch in fastcdc_chunks(d) {
                if seen_ch.insert((hash64(ch), ch.len())) {
                    let (zc, _) = zstd_compress_len(&zstd_bin, ch, 6)?;
                    g_cdc += (zc as u64).min(ch.len() as u64);
                }
            }
        }
        let mut g_delta = 0u64;
        for (_, list) in by_ext {
            let anchor = list[0];
            let (za, _) = zstd_compress_len(&zstd_bin, anchor, 6)?;
            g_delta += (za as u64).min(anchor.len() as u64);
            for &sib in &list[1..] {
                let (zp, _) = zstd_patch_len(anchor, sib, 6)?;
                let (zs, _) = zstd_compress_len(&zstd_bin, sib, 6)?;
                g_delta += (zp as u64).min(zs as u64).min(sib.len() as u64);
            }
        }
        let b = g_base.min(g_cdc).min(g_delta);
        if g_base >= 64 * 1024 {
            println!(
                "  {:<26} | Base {:7.1}K | Delta {:7.1}K | CDC {:7.1}K | Best {:+5.1}%",
                slug,
                g_base as f64 / 1024.0,
                g_delta as f64 / 1024.0,
                g_cdc as f64 / 1024.0,
                pct_reduction(g_base as f64, b as f64)
            );
        }
        tot_cas_z3 += g_base;
        tot_best += b;
    }
    println!(
        "\nSummary: Raw {:.2} MiB | Base {:.2} MiB | Best {:.2} MiB ({:+.1}% vs today)",
        tot_raw as f64 / 1_048_576.0,
        tot_cas_z3 as f64 / 1_048_576.0,
        tot_best as f64 / 1_048_576.0,
        pct_reduction(tot_cas_z3 as f64, tot_best as f64)
    );
    Ok(())
}
