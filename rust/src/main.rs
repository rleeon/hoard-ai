//! Standalone CLI for evaluating Hoard's save-path triage model on Linux, Windows, and macOS.

mod cloud_match;
mod collect;
mod compress_cli;
mod compress_features;
mod compress_memory;
mod compress_model;
mod core;
mod explore;
mod features;
mod model;
mod names;
#[cfg(feature = "space-lab")]
mod space_lab;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::features::{
    canonicalize_path, host_os_kind, scan_disk_features, CatalogContext, DiskFeatures,
    DISK_FEATURE_COUNT, OS_LINUX, OS_MACOS, OS_UNKNOWN, OS_WINDOWS,
};
use crate::model::{Decision, TriageModel};

const DEFAULT_MODEL_BYTES: &[u8] = include_bytes!("../../models/hoard_triage.bin");

#[derive(Debug, Deserialize)]
struct CachedDetectionFile {
    report: DetectionReportJson,
}

#[derive(Debug, Deserialize)]
struct DetectionReportJson {
    games: Vec<DetectedGameJson>,
}

#[derive(Debug, Deserialize)]
struct DetectedGameJson {
    slug: String,
    #[serde(default)]
    found_paths: Vec<PathBuf>,
    #[serde(default)]
    confidence: String,
    #[serde(default)]
    path_confidences: Vec<String>,
    #[serde(default)]
    path_reasons: Vec<String>,
    #[serde(default)]
    source: String,
    #[serde(default)]
    catalog_exact: Vec<PathBuf>,
}

#[derive(Debug, Deserialize)]
struct CorrelationFile {
    #[serde(default)]
    observations: HashMap<String, CorrelationObs>,
}

#[derive(Debug, Deserialize)]
struct CorrelationObs {
    #[serde(default)]
    hits: u32,
}

#[derive(Debug, Deserialize)]
struct ContextFile {
    #[serde(default)]
    saves: HashMap<String, ContextSave>,
}

#[derive(Debug, Deserialize)]
struct ContextSave {
    #[serde(default)]
    local_path: String,
    #[serde(default)]
    last_version_num: Option<u64>,
    #[serde(default)]
    paused: bool,
}

#[derive(Debug, Deserialize)]
struct ParityFixture {
    path: String,
    slug: String,
    os_kind: u8,
    catalog_confidence: Option<f32>,
    is_catalog_exact: Option<f32>,
    disk: Vec<Option<f32>>,
    /// Path below the folder and size, for a model that reads the names.
    #[serde(default)]
    files: Vec<(String, u64)>,
    expected_p_text: f32,
    expected_p_route: f32,
    expected_p_full: f32,
    #[serde(default)]
    expected_p_descend: Option<f32>,
}

#[derive(Debug, Serialize)]
struct DumpedFeatureRow {
    canonical_path: String,
    slug: String,
    os_kind: u8,
    hoard_confidence: Option<String>,
    hoard_source: Option<String>,
    catalog_confidence: Option<f32>,
    is_catalog_exact: Option<f32>,
    p_text: f32,
    p_route: f32,
    p_full: Option<f32>,
    ai_decision: String,
    hard_guard: Option<String>,
    disk_files: usize,
    disk_subdirs: usize,
    disk_total_bytes: u64,
    disk_features: Vec<f32>,
    notes: Vec<String>,
    // Leave `label` null for human/semi-supervised labeling before Colab retraining
    label: Option<i32>,
}

fn confidence_to_f32(s: &str) -> f32 {
    match s.to_ascii_lowercase().as_str() {
        "high" => 1.0,
        "medium" => 0.5,
        "low" => 0.0,
        _ => f32::NAN,
    }
}

fn source_to_f32(s: &str) -> f32 {
    match s.to_ascii_lowercase().as_str() {
        "both" | "steam_library" | "launcher" => 1.0,
        "filesystem_heuristic" => 2.0,
        "proton" | "wine" => 3.0,
        "steam_cloud" => 4.0,
        "wrapper" => 5.0,
        "aggressive" | "phase4" => 6.0,
        "manual_override" => 7.0,
        _ => f32::NAN,
    }
}

fn default_detection_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if cfg!(target_os = "windows") {
        if let Ok(roam) = env::var("APPDATA") {
            out.push(PathBuf::from(&roam).join("hoard").join("hoard").join("data").join("detection.json"));
            out.push(PathBuf::from(&roam).join("hoard").join("detection.json"));
        }
        if let Ok(local) = env::var("LOCALAPPDATA") {
            out.push(PathBuf::from(&local).join("hoard").join("hoard").join("data").join("detection.json"));
            out.push(PathBuf::from(&local).join("hoard").join("detection.json"));
        }
    } else if cfg!(target_os = "macos") {
        // `ProjectDirs::from("dev", "hoard", "hoard")` names the folder after the
        // whole bundle id on macOS, unlike Linux where it is just `hoard`.
        if let Ok(home) = env::var("HOME") {
            let support = PathBuf::from(&home).join("Library/Application Support");
            out.push(support.join("dev.hoard.hoard/detection.json"));
            out.push(support.join("hoard/detection.json"));
        }
    } else {
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            out.push(PathBuf::from(&xdg).join("hoard/detection.json"));
        }
        if let Ok(home) = env::var("HOME") {
            out.push(PathBuf::from(&home).join(".local/share/hoard/detection.json"));
        }
    }
    out
}

/// `HOARD_TRIAGE_MODEL` runs the whole test suite with another model than the built-in one.
fn load_model(override_path: Option<&str>) -> Result<TriageModel, String> {
    let from_env = env::var("HOARD_TRIAGE_MODEL").ok();
    if let Some(p) = override_path.or(from_env.as_deref()) {
        let bytes = fs::read(p).map_err(|e| format!("failed to read model {p}: {e}"))?;
        TriageModel::from_bytes(&bytes)
    } else {
        TriageModel::from_bytes(DEFAULT_MODEL_BYTES)
    }
}

fn load_correlation_hits(corr_path: Option<&Path>) -> HashMap<String, u32> {
    let mut map = HashMap::new();
    let Some(p) = corr_path else { return map };
    let Ok(txt) = fs::read_to_string(p) else { return map };
    let Ok(parsed) = serde_json::from_str::<CorrelationFile>(&txt) else {
        return map;
    };
    for (k, v) in parsed.observations {
        map.insert(k.replace('\\', "/").to_lowercase(), v.hits);
    }
    map
}

fn load_tracked_contexts(data_dir: Option<&Path>) -> HashMap<String, (u64, bool)> {
    let mut map: HashMap<String, (u64, bool)> = HashMap::new();
    let Some(dir) = data_dir.map(|d| d.join("contexts")) else {
        return map;
    };
    let Ok(read) = fs::read_dir(dir) else { return map };
    for entry in read.flatten() {
        if entry.path().extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(txt) = fs::read_to_string(entry.path()) else { continue };
        let Ok(ctx) = serde_json::from_str::<ContextFile>(&txt) else { continue };
        for s in ctx.saves.values() {
            if s.local_path.is_empty() {
                continue;
            }
            let key = s.local_path.replace('\\', "/").trim_end_matches('/').to_lowercase();
            let v = s.last_version_num.unwrap_or(0);
            let cur = map.entry(key).or_insert((0, s.paused));
            if v > cur.0 {
                cur.0 = v;
            }
            cur.1 = cur.1 && s.paused;
        }
    }
    map
}

fn lookup_corr(corr: &HashMap<String, u32>, path: &Path) -> u32 {
    let norm = path.to_string_lossy().replace('\\', "/").to_lowercase();
    if let Some(&h) = corr.get(&norm) {
        return h;
    }
    0
}

fn print_usage() {
    eprintln!(
        "hoard-triage: pure-Rust save-path triage CLI\n\n\
         USAGE:\n\
           hoard-triage collect [--catalog path] [--out dir] [--no-open]\n\
           hoard-triage explore [--detection path] [--catalog path] [--no-catalog] [--sandbox dir] [--os win|linux|mac] [--json] [--all] [--model path]\n\
           hoard-triage cloud-match --cloud <cloud_saves.json> [--existing-links <links.json>] [--catalog path] [--sandbox dir] [--os win|linux|mac] [--json] [--model path]\n\
           hoard-triage from-detection [detection.json] [--corr correlation.json] [--model path]\n\
           hoard-triage scan <dir> [--depth N] [--model path]\n\
           hoard-triage eval <path> [--slug SLUG] [--confidence low|medium|high] [--catalog-exact] [--no-disk] [--os win|linux|mac] [--model path]\n\
           hoard-triage dump-features <out.jsonl> [--from-detection path] [--scan-dir dir] [--model path]\n\
           hoard-triage parity <parity_fixtures.json> [--model path]\n\
           hoard-triage bench [--model path]\n\
           hoard-triage compress-parity [models/compress_parity_fixtures.json] [--compress-model path]\n\
           hoard-triage compress-bench [--compress-model path]\n\
           hoard-triage compress-test [<dir> | --detection path] [--cycles N] [--include-zips] [--compress-model path]\n\
           hoard-triage space-lab [<dir> | --detection path] [--max-files N] [--max-mb N]\n"
    );
}

fn cmd_from_detection(args: &[String], model: &TriageModel) -> Result<(), String> {
    let mut det_path: Option<PathBuf> = None;
    let mut corr_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--corr" if i + 1 < args.len() => {
                corr_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model" => i += 2,
            s if !s.starts_with("--") && det_path.is_none() => {
                det_path = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    let det_path = match det_path {
        Some(p) => p,
        None => default_detection_paths()
            .into_iter()
            .find(|p| p.exists())
            .ok_or_else(|| "could not find Hoard detection.json automatically; pass its path explicitly".to_string())?,
    };
    if corr_path.is_none() {
        if let Some(parent) = det_path.parent() {
            let cand = parent.join("correlation.json");
            if cand.exists() {
                corr_path = Some(cand);
            }
        }
    }

    let raw = fs::read_to_string(&det_path)
        .map_err(|e| format!("failed to read {}: {e}", det_path.display()))?;
    let parsed: CachedDetectionFile = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", det_path.display()))?;
    let corr = load_correlation_hits(corr_path.as_deref());
    let live_tracked = load_tracked_contexts(det_path.parent());
    let os_k = host_os_kind();

    println!(
        "Loaded {} ({} detected games, {} live-tracked paths in contexts/) | Model RAM: {:.1} KB | Thresholds full=[rej<={:.2}, trk>={:.2}] route=[rej<={:.2}, trk>={:.2}]\n",
        det_path.display(),
        parsed.report.games.len(),
        live_tracked.len(),
        model.memory_bytes() as f64 / 1024.0,
        model.full_tau_reject,
        model.full_tau_track,
        model.route_tau_reject,
        model.route_tau_track,
    );

    let mut counts = (0usize, 0usize, 0usize); // track, review, reject
    let mut diffs = 0usize;
    let mut live_agree = (0usize, 0usize, 0usize); // for currently-tracked paths with >=1 backup: track, review, reject
    let mut med_low_rescued = 0usize;
    let mut high_flagged = 0usize;

    for g in &parsed.report.games {
        if g.found_paths.is_empty() {
            continue;
        }
        let n_cand = g.found_paths.len();
        for (idx, p) in g.found_paths.iter().enumerate() {
            let conf_str = g
                .path_confidences
                .get(idx)
                .map(String::as_str)
                .unwrap_or(g.confidence.as_str());
            let hoard_action = if idx == 0 && conf_str.eq_ignore_ascii_case("high") {
                "TRACK"
            } else {
                "PROBE"
            };
            let norm_p = p.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_lowercase();
            let live_state = live_tracked.get(&norm_p).copied();

            let is_exact = g.catalog_exact.iter().any(|ce| ce == p);
            let ctx = CatalogContext {
                slug: Some(g.slug.clone()),
                os_kind: os_k,
                catalog_confidence: confidence_to_f32(conf_str),
                is_catalog_exact: if is_exact { 1.0 } else { 0.0 },
                source_kind: source_to_f32(&g.source),
                num_candidates: n_cand as f32,
                candidate_rank: idx as f32,
                in_dangerous_zone: f32::NAN,
            };
            let cp = canonicalize_path(&p.to_string_lossy());
            let hits = lookup_corr(&corr, p);
            let disk = scan_disk_features(p, hits);
            let out = model.triage(&cp, &ctx, disk.as_ref());

            match out.decision {
                Decision::Track => counts.0 += 1,
                Decision::Review => counts.1 += 1,
                Decision::Reject => counts.2 += 1,
            }
            if let Some((vnum, _paused)) = live_state {
                if vnum > 0 {
                    match out.decision {
                        Decision::Track => live_agree.0 += 1,
                        Decision::Review => live_agree.1 += 1,
                        Decision::Reject => live_agree.2 += 1,
                    }
                }
            }
            if hoard_action == "PROBE" && out.decision == Decision::Track {
                med_low_rescued += 1;
            }
            if hoard_action == "TRACK" && out.decision != Decision::Track {
                high_flagged += 1;
            }
            let diff_mark = if (hoard_action == "TRACK") != (out.decision == Decision::Track) {
                diffs += 1;
                "*"
            } else {
                " "
            };

            let pf_str = out
                .p_full
                .map(|v| format!("{v:.3}"))
                .unwrap_or_else(|| "  n/a".into());
            let guard = out
                .used_hard_guard
                .map(|s| format!(" [GUARD:{s}]"))
                .unwrap_or_default();
            let live_tag = match live_state {
                Some((v, true)) => format!(" [PAUSED v{v}]"),
                Some((v, false)) => format!(" [LIVE v{v}]"),
                None => String::new(),
            };
            let disk_info = disk
                .as_ref()
                .map(|d| format!("{}f/{}d/{:.1}KB", d.files, d.subdirs, d.total_bytes as f64 / 1024.0))
                .unwrap_or_else(|| "missing".into());
            let notes = if out.notes.is_empty() {
                String::new()
            } else {
                format!(" | {}", out.notes.join(", "))
            };
            let hoard_why = g
                .path_reasons
                .get(idx)
                .filter(|s| !s.is_empty())
                .map(|s| format!(" | hoard: {s}"))
                .unwrap_or_default();

            println!(
                "{diff_mark} [{:6}] (Hoard {:5}/{:6}) p_full={} p_route={:.3} p_txt={:.3} | {} ({}) -> {}{}{}{}{}",
                out.decision.as_str(),
                hoard_action,
                conf_str,
                pf_str,
                out.p_route,
                out.p_text,
                g.slug,
                disk_info,
                p.display(),
                live_tag,
                guard,
                notes,
                hoard_why,
            );
        }
    }

    println!(
        "\nSummary: TRACK={}, REVIEW={}, REJECT={} | Diffs vs Hoard High-only: {} (Med/Low rescued to TRACK: {}, High held/rejected: {})",
        counts.0, counts.1, counts.2, diffs, med_low_rescued, high_flagged
    );
    let live_tot = live_agree.0 + live_agree.1 + live_agree.2;
    if live_tot > 0 {
        println!(
            "Live-tracked saves with backups (n={}): AI TRACK={}, REVIEW={}, REJECT={}",
            live_tot, live_agree.0, live_agree.1, live_agree.2
        );
    }
    Ok(())
}

fn walk_scan(
    dir: &Path,
    depth: usize,
    max_depth: usize,
    os_k: u8,
    model: &TriageModel,
    results: &mut Vec<(PathBuf, model::TriageOutput, DiskFeatures)>,
) {
    if depth > max_depth || results.len() >= 500 {
        return;
    }
    let Ok(read) = fs::read_dir(dir) else { return };
    for entry in read.flatten().take(200) {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let path = entry.path();
        if let Some(disk) = scan_disk_features(&path, 0) {
            let cp = canonicalize_path(&path.to_string_lossy());
            let mut ctx = CatalogContext::empty(os_k);
            // Derive a sensible game slug from the nearest non-generic segment (so `Fallout4\Saves`
            // gets slug `fallout4` instead of `saves`, and `Surviving Mars\<steamid>` gets `surviving mars`)
            let derived_slug = cp
                .segments
                .iter()
                .rev()
                .find(|s| {
                    !matches!(
                        s.as_str(),
                        "<uid>" | "<guid>" | "<numid>" | "save" | "saves" | "savegames" | "savegame"
                            | "save games" | "saved" | "savedata" | "remote" | "autosave" | "profiles"
                    )
                })
                .cloned();
            ctx.slug = derived_slug;
            let out = model.triage(&cp, &ctx, Some(&disk));
            results.push((path.clone(), out, disk));
        }
        walk_scan(&path, depth + 1, max_depth, os_k, model, results);
    }
}

fn cmd_scan(args: &[String], model: &TriageModel) -> Result<(), String> {
    let mut root: Option<PathBuf> = None;
    let mut max_depth = 2usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--depth" if i + 1 < args.len() => {
                max_depth = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            "--model" => i += 2,
            s if !s.starts_with("--") && root.is_none() => {
                root = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }
    let root = root.ok_or("missing <dir> for scan")?;
    let mut results = Vec::new();
    let t0 = Instant::now();
    walk_scan(&root, 1, max_depth, host_os_kind(), model, &mut results);
    let elapsed = t0.elapsed();

    results.sort_by(|a, b| {
        let pa = a.1.p_full.unwrap_or(a.1.p_route);
        let pb = b.1.p_full.unwrap_or(b.1.p_route);
        pb.partial_cmp(&pa).unwrap_or(std::cmp::Ordering::Equal)
    });

    println!(
        "Scanned {} directories under {} in {:.1} ms (depth <= {})\n",
        results.len(),
        root.display(),
        elapsed.as_secs_f64() * 1000.0,
        max_depth,
    );
    let mut counts = (0usize, 0usize, 0usize);
    for (p, out, d) in &results {
        match out.decision {
            Decision::Track => counts.0 += 1,
            Decision::Review => counts.1 += 1,
            Decision::Reject => counts.2 += 1,
        }
        // Print all TRACK and REVIEW plus top 15 REJECT so terminal output stays readable
        if out.decision != Decision::Reject || counts.2 <= 15 {
            let guard = out
                .used_hard_guard
                .map(|s| format!(" [GUARD:{s}]"))
                .unwrap_or_default();
            let notes = if out.notes.is_empty() {
                String::new()
            } else {
                format!(" | {}", out.notes.join(", "))
            };
            println!(
                "[{:6}] p_full={:.3} p_route={:.3} p_txt={:.3} ({}f/{}d/{:.1}KB) -> {}{}{}",
                out.decision.as_str(),
                out.p_full.unwrap_or(out.p_route),
                out.p_route,
                out.p_text,
                d.files,
                d.subdirs,
                d.total_bytes as f64 / 1024.0,
                p.display(),
                guard,
                notes,
            );
        }
    }
    println!(
        "\nSummary: TRACK={}, REVIEW={}, REJECT={}",
        counts.0, counts.1, counts.2
    );
    Ok(())
}

fn cmd_eval(args: &[String], model: &TriageModel) -> Result<(), String> {
    let mut path_str: Option<String> = None;
    let mut virtual_path: Option<String> = None;
    let mut ctx = CatalogContext::empty(host_os_kind());
    let mut no_disk = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--slug" if i + 1 < args.len() => {
                ctx.slug = Some(args[i + 1].clone());
                i += 2;
            }
            "--virtual-path" if i + 1 < args.len() => {
                virtual_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--confidence" if i + 1 < args.len() => {
                ctx.catalog_confidence = confidence_to_f32(&args[i + 1]);
                i += 2;
            }
            "--catalog-exact" => {
                ctx.is_catalog_exact = 1.0;
                i += 1;
            }
            "--no-disk" => {
                no_disk = true;
                i += 1;
            }
            "--os" if i + 1 < args.len() => {
                ctx.os_kind = match args[i + 1].to_lowercase().as_str() {
                    "win" | "windows" => OS_WINDOWS,
                    "lin" | "linux" => OS_LINUX,
                    "mac" | "macos" => OS_MACOS,
                    _ => OS_UNKNOWN,
                };
                i += 2;
            }
            "--model" => i += 2,
            s if !s.starts_with("--") && path_str.is_none() => {
                path_str = Some(s.to_string());
                i += 1;
            }
            _ => i += 1,
        }
    }
    let path_str = path_str.ok_or("missing <path> for eval")?;
    let canon_input = virtual_path.as_deref().unwrap_or(&path_str);
    let cp = canonicalize_path(canon_input);
    let disk = if no_disk {
        None
    } else {
        scan_disk_features(Path::new(&path_str), 0)
    };
    let out = model.triage(&cp, &ctx, disk.as_ref());
    println!("Input:      {canon_input}");
    println!("Canonical:  {}", out.canonical_path);
    println!("Decision:   {}", out.decision.as_str());
    println!("p_text:     {:.4}", out.p_text);
    println!("p_route:    {:.4} (reject<={:.3}, track>={:.3})", out.p_route, model.route_tau_reject, model.route_tau_track);
    if let Some(pf) = out.p_full {
        println!("p_full:     {:.4} (reject<={:.3}, track>={:.3})", pf, model.full_tau_reject, model.full_tau_track);
    } else {
        println!("p_full:     n/a (route-only mode)");
    }
    if let Some(pd) = out.p_descend {
        println!(
            "p_descend:  {:.4} (descend>={:.3}) | Explorer: {}",
            pd,
            model.descend_tau,
            out.explorer_action.as_str()
        );
    }
    if let Some(g) = out.used_hard_guard {
        println!("Hard guard: {g}");
    }
    if !out.notes.is_empty() {
        println!("Disk notes: {}", out.notes.join(", "));
    }
    Ok(())
}

fn cmd_dump_features(args: &[String], model: &TriageModel) -> Result<(), String> {
    let mut out_file: Option<PathBuf> = None;
    let mut det_path: Option<PathBuf> = None;
    let mut scan_dirs: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from-detection" if i + 1 < args.len() => {
                det_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--scan-dir" if i + 1 < args.len() => {
                scan_dirs.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model" => i += 2,
            s if !s.starts_with("--") && out_file.is_none() => {
                out_file = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }
    let out_file = out_file.ok_or("missing <out.jsonl> for dump-features")?;
    let os_k = host_os_kind();
    let mut rows: Vec<DumpedFeatureRow> = Vec::new();

    // 1. From detection.json (auto-discover if not specified and no scan_dirs given)
    let resolved_det = det_path.or_else(|| {
        if scan_dirs.is_empty() {
            default_detection_paths().into_iter().find(|p| p.exists())
        } else {
            None
        }
    });
    if let Some(dp) = resolved_det {
        let raw = fs::read_to_string(&dp).map_err(|e| format!("failed to read {}: {e}", dp.display()))?;
        let parsed: CachedDetectionFile = serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", dp.display()))?;
        let corr_path = dp.parent().map(|p| p.join("correlation.json"));
        let corr = load_correlation_hits(corr_path.as_deref());
        for g in &parsed.report.games {
            for (idx, p) in g.found_paths.iter().enumerate() {
                let Some(disk) = scan_disk_features(p, lookup_corr(&corr, p)) else { continue };
                let conf_str = g.path_confidences.get(idx).map(String::as_str).unwrap_or(g.confidence.as_str());
                let is_exact = g.catalog_exact.iter().any(|ce| ce == p);
                let ctx = CatalogContext {
                    slug: Some(g.slug.clone()),
                    os_kind: os_k,
                    catalog_confidence: confidence_to_f32(conf_str),
                    is_catalog_exact: if is_exact { 1.0 } else { 0.0 },
                    source_kind: source_to_f32(&g.source),
                    num_candidates: g.found_paths.len() as f32,
                    candidate_rank: idx as f32,
                    in_dangerous_zone: f32::NAN,
                };
                let cp = canonicalize_path(&p.to_string_lossy());
                let out = model.triage(&cp, &ctx, Some(&disk));
                rows.push(DumpedFeatureRow {
                    canonical_path: cp.canonical_str,
                    slug: g.slug.clone(),
                    os_kind: os_k,
                    hoard_confidence: Some(conf_str.to_string()),
                    hoard_source: Some(g.source.clone()),
                    catalog_confidence: if ctx.catalog_confidence.is_nan() { None } else { Some(ctx.catalog_confidence) },
                    is_catalog_exact: Some(ctx.is_catalog_exact),
                    p_text: out.p_text,
                    p_route: out.p_route,
                    p_full: out.p_full,
                    ai_decision: out.decision.as_str().to_string(),
                    hard_guard: out.used_hard_guard.map(String::from),
                    disk_files: disk.files,
                    disk_subdirs: disk.subdirs,
                    disk_total_bytes: disk.total_bytes,
                    disk_features: disk.values.to_vec(),
                    notes: out.notes,
                    label: None,
                });
            }
        }
    }

    // 2. From extra --scan-dir folders
    for sd in scan_dirs {
        let mut scanned = Vec::new();
        walk_scan(&sd, 1, 2, os_k, model, &mut scanned);
        for (p, out, disk) in scanned {
            let cp = canonicalize_path(&p.to_string_lossy());
            let slug = p.file_name().and_then(|s| s.to_str()).unwrap_or("unknown").to_lowercase();
            rows.push(DumpedFeatureRow {
                canonical_path: cp.canonical_str,
                slug,
                os_kind: os_k,
                hoard_confidence: None,
                hoard_source: None,
                catalog_confidence: None,
                is_catalog_exact: None,
                p_text: out.p_text,
                p_route: out.p_route,
                p_full: out.p_full,
                ai_decision: out.decision.as_str().to_string(),
                hard_guard: out.used_hard_guard.map(String::from),
                disk_files: disk.files,
                disk_subdirs: disk.subdirs,
                disk_total_bytes: disk.total_bytes,
                disk_features: disk.values.to_vec(),
                notes: out.notes,
                label: None,
            });
        }
    }

    let mut f = fs::File::create(&out_file).map_err(|e| format!("create {}: {e}", out_file.display()))?;
    for r in &rows {
        let line = serde_json::to_string(r).map_err(|e| e.to_string())?;
        writeln!(f, "{line}").map_err(|e| e.to_string())?;
    }
    println!("Wrote {} redacted feature rows to {}", rows.len(), out_file.display());
    Ok(())
}

fn cmd_parity(args: &[String], model: &TriageModel) -> Result<(), String> {
    let path = args
        .iter()
        .find(|s| !s.starts_with("--"))
        .ok_or("missing <parity_fixtures.json>")?;
    let raw = fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let fixtures: Vec<ParityFixture> = serde_json::from_str(&raw).map_err(|e| e.to_string())?;

    let mut max_dt = 0.0f32;
    let mut max_dr = 0.0f32;
    let mut max_df = 0.0f32;
    let mut max_dd = 0.0f32;

    for (i, fx) in fixtures.iter().enumerate() {
        let cp = canonicalize_path(&fx.path);
        let ctx = CatalogContext {
            slug: Some(fx.slug.clone()),
            os_kind: fx.os_kind,
            catalog_confidence: fx.catalog_confidence.unwrap_or(f32::NAN),
            is_catalog_exact: fx.is_catalog_exact.unwrap_or(f32::NAN),
            source_kind: f32::NAN,
            num_candidates: f32::NAN,
            candidate_rank: f32::NAN,
            in_dangerous_zone: f32::NAN,
        };
        let mut disk = [f32::NAN; DISK_FEATURE_COUNT];
        for (j, v) in fx.disk.iter().take(DISK_FEATURE_COUNT).enumerate() {
            if let Some(val) = v {
                disk[j] = *val;
            }
        }
        let mark = model.names.as_ref().map_or(f32::NAN, |l| l.mark(&fx.files));
        let (pt, pr, pf, pd) = model.evaluate_raw_vectors(&cp, &ctx, Some(&disk), mark);
        let pf = pf.unwrap();
        let pd = pd.unwrap();
        let dt = (pt - fx.expected_p_text).abs();
        let dr = (pr - fx.expected_p_route).abs();
        let df = (pf - fx.expected_p_full).abs();
        let dd = fx.expected_p_descend.map(|e| (pd - e).abs()).unwrap_or(0.0);
        max_dt = max_dt.max(dt);
        max_dr = max_dr.max(dr);
        max_df = max_df.max(df);
        max_dd = max_dd.max(dd);
        if dt > 1e-3 || dr > 1e-3 || df > 1e-3 || dd > 1e-3 {
            eprintln!(
                "MISMATCH #{i} {}: text=({pt:.5} vs {:.5}), route=({pr:.5} vs {:.5}), full=({pf:.5} vs {:.5}), desc=({pd:.5} vs {:?})",
                fx.path, fx.expected_p_text, fx.expected_p_route, fx.expected_p_full, fx.expected_p_descend
            );
        }
    }

    println!(
        "Parity checked across {} fixtures: max|diff| p_text={:.2e}, p_route={:.2e}, p_full={:.2e}, p_descend={:.2e}",
        fixtures.len(),
        max_dt,
        max_dr,
        max_df,
        max_dd
    );
    if max_dt > 1e-3 || max_dr > 1e-3 || max_df > 1e-3 || max_dd > 1e-3 {
        return Err("parity check exceeded 1e-3 tolerance".into());
    }
    println!("PARITY OK");
    Ok(())
}

fn cmd_bench(model: &TriageModel) -> Result<(), String> {
    let mem_bytes = model.memory_bytes();
    println!("Model schema/build: schema v{}, build {}", model.schema_version, model.build_id);
    println!("Model binary size:  {:>7} bytes ({:.2} KB)", DEFAULT_MODEL_BYTES.len(), DEFAULT_MODEL_BYTES.len() as f64 / 1024.0);
    println!("Model RAM footprint:{:>7} bytes ({:.2} KB)  [budget: 1024 KB -> {:.1}x under budget]", mem_bytes, mem_bytes as f64 / 1024.0, 1024.0 / (mem_bytes as f64 / 1024.0));
    println!(
        "Layer A weights:    {} i8 buckets ({:.2} KB)",
        model.text_weights.len(),
        model.text_weights.len() as f64 / 1024.0
    );
    println!(
        "Model 1 (Route):    {} trees, {} nodes ({:.2} KB) | taus=[{:.3}, {:.3}]",
        model.route_ensemble.tree_offsets.len(),
        model.route_ensemble.nodes.len(),
        model.route_ensemble.memory_bytes() as f64 / 1024.0,
        model.route_tau_reject,
        model.route_tau_track,
    );
    println!(
        "Model 2 (Full):     {} trees, {} nodes ({:.2} KB) | taus=[{:.3}, {:.3}]",
        model.full_ensemble.tree_offsets.len(),
        model.full_ensemble.nodes.len(),
        model.full_ensemble.memory_bytes() as f64 / 1024.0,
        model.full_tau_reject,
        model.full_tau_track,
    );
    println!(
        "Model 3 (Descend):  {} trees, {} nodes ({:.2} KB) | tau={:.3}",
        model.descend_ensemble.tree_offsets.len(),
        model.descend_ensemble.nodes.len(),
        model.descend_ensemble.memory_bytes() as f64 / 1024.0,
        model.descend_tau,
    );

    let samples = [
        ("C:\\Users\\Alice\\AppData\\Local\\MortalShell2\\Saved\\SaveGames", "mortalshell2"),
        ("C:\\Users\\Alice\\AppData\\Local\\MortalShell2\\Saved", "mortalshell2"),
        ("F:\\SteamLibrary\\steamapps\\common\\BlackMythWukong\\b1\\Saved\\SaveGamesBackup", "black-myth-wukong"),
        ("C:\\Users\\Alice\\Saved Games\\CD Projekt Red\\Cyberpunk 2077", "cyberpunk-2077"),
        ("/home/alice/.local/share/openttd/save", "openttd"),
    ];
    let dummy_disk = [
        1.0, 0.0, 2.3, 0.7, 13.5, 11.2, 0.8, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0,
    ];
    let n_iters = 5_000usize;
    let t0 = Instant::now();
    let mut acc = 0.0f64;
    for i in 0..n_iters {
        let (p, slug) = samples[i % samples.len()];
        let cp = canonicalize_path(p);
        let mut ctx = CatalogContext::empty(OS_WINDOWS);
        ctx.slug = Some(slug.to_string());
        ctx.catalog_confidence = 0.5;
        let (_, _, pf, pd) = model.evaluate_raw_vectors(&cp, &ctx, Some(&dummy_disk), f32::NAN);
        acc += pf.unwrap_or(0.0) as f64 + pd.unwrap_or(0.0) as f64;
    }
    let dt = t0.elapsed();
    let us_per_eval = dt.as_secs_f64() * 1e6 / n_iters as f64;
    println!(
        "Inference speed:    {:.2} us/candidate ({:.0} candidates/sec, checksum={:.2})",
        us_per_eval,
        1e6 / us_per_eval,
        acc
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        print_usage();
        return;
    }
    let model_override = args
        .windows(2)
        .find(|w| w[0] == "--model")
        .map(|w| w[1].as_str());
    let sub = args[0].as_str();
    let rest = &args[1..];
    if matches!(sub, "compress-parity" | "compress-bench" | "compress-test" | "space-lab") {
        if sub == "space-lab" {
            if let Err(e) = compress_cli::cmd_space_lab(rest, default_detection_paths()) {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
            return;
        }
        let cmp_override = args
            .windows(2)
            .find(|w| w[0] == "--compress-model")
            .map(|w| w[1].as_str());
        let cmp_model = match compress_cli::load_compress_model(cmp_override) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("error loading compress model: {e}");
                std::process::exit(1);
            }
        };
        let res = match sub {
            "compress-parity" => compress_cli::cmd_compress_parity(rest, &cmp_model),
            "compress-bench" => compress_cli::cmd_compress_bench(&cmp_model),
            "compress-test" => {
                compress_cli::cmd_compress_test(rest, &cmp_model, default_detection_paths())
            }
            _ => unreachable!(),
        };
        if let Err(e) = res {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    let model = match load_model(model_override) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error loading model: {e}");
            std::process::exit(1);
        }
    };
    let res = match sub {
        "explore" => explore::cmd_explore(rest, &model, default_detection_paths(), load_tracked_contexts),
        "collect" => collect::cmd_collect(rest),
        "cloud-match" => cloud_match::cmd_cloud_match(rest, &model),
        "from-detection" => cmd_from_detection(rest, &model),
        "scan" => cmd_scan(rest, &model),
        "eval" => cmd_eval(rest, &model),
        "dump-features" => cmd_dump_features(rest, &model),
        "parity" => cmd_parity(rest, &model),
        "bench" => cmd_bench(&model),
        _ => {
            print_usage();
            Err(format!("unknown subcommand: {sub}"))
        }
    };
    if let Err(e) = res {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
