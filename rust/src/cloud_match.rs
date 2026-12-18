//! Cloud-guided local discovery and optimal 1-to-1 N-to-M route matcher.
//!
//! Given a user's cloud library (each entry representing one cloud save route with its
//! slug, role/slot, origin canonical path, and file manifest), this module:
//! 1. Runs the autonomous AI explorer plus targeted cloud-guided probes for every cloud
//!    game on the current OS (Windows, Linux native + Wine/Proton, or macOS).
//! 2. Scores every `(cloud_route, local_candidate)` pair by game identity, semantic slot
//!    role (`saves` vs `remote` vs `config` vs `scenarios`), cross-OS canonical path
//!    equivalence, and file fingerprint overlap (exact filenames + stems + extensions).
//! 3. Solves an exclusive 1-to-1 maximum-weight bipartite assignment with a strict minimum
//!    score bar so incompatible or missing routes stay `UNMATCHED` instead of being forced
//!    onto another folder.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::explore::{
    default_catalog_paths, norm_key, run_explore_scan, virtual_path_for, CatalogBook,
    ExploreFinding,
};
use crate::features::{
    canonicalize_path, enrich_disk_with_peek, host_os_kind, scan_disk_features, CatalogContext,
    OS_LINUX, OS_MACOS, OS_WINDOWS,
};
use crate::model::{Decision, TriageModel};

// ---- wire types

#[derive(Debug, Clone, Deserialize)]
pub struct CloudFileEntry {
    pub rel_path: String,
    #[serde(default)]
    pub size: u64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CloudSaveRoute {
    pub save_id: String,
    pub game_slug: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub steam_app_id: Option<u64>,
    #[serde(default)]
    pub slot_label: Option<String>,
    #[serde(default)]
    #[allow(dead_code)]
    pub origin_os: Option<String>,
    #[serde(default)]
    pub origin_canonical_path: Option<String>,
    #[serde(default)]
    pub files: Vec<CloudFileEntry>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ExistingLink {
    #[serde(default)]
    pub save_id: Option<String>,
    pub local_path: String,
    #[serde(default)]
    #[allow(dead_code)]
    pub game_slug: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
enum CloudInputFile {
    BareList(Vec<CloudSaveRoute>),
    Envelope {
        cloud_saves: Vec<CloudSaveRoute>,
        #[serde(default)]
        existing_links: Vec<ExistingLink>,
    },
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteRole {
    Saves,
    Remote,
    Profiles,
    Config,
    Scenarios,
    Generic,
}

#[derive(Debug, Clone, Serialize)]
pub struct AlternativeCandidateJson {
    pub local_path: String,
    pub virtual_path: String,
    pub canonical_path: String,
    pub score: f32,
    pub role: RouteRole,
    pub ai_decision: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct CloudMatchDecisionJson {
    pub save_id: String,
    pub game_slug: String,
    pub slot_label: Option<String>,
    pub cloud_role: RouteRole,
    pub status: &'static str, // AUTO_LINK | SUGGEST | UNMATCHED
    pub score: f32,
    pub margin: f32,
    pub matched_local_path: Option<String>,
    pub matched_virtual_path: Option<String>,
    pub matched_canonical_path: Option<String>,
    pub matched_local_role: Option<RouteRole>,
    pub reason: String,
    pub suggested_create_path: Option<String>,
    pub alternatives: Vec<AlternativeCandidateJson>,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnmatchedLocalJson {
    pub local_path: String,
    pub virtual_path: String,
    pub canonical_path: String,
    pub slug: String,
    pub role: RouteRole,
    pub ai_decision: &'static str,
    pub files: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct CloudMatchReportJson {
    pub os_kind: &'static str,
    pub cloud_routes_total: usize,
    pub existing_links_preserved: usize,
    pub local_candidates_total: usize,
    pub auto_linked: usize,
    pub suggested: usize,
    pub unmatched_cloud: usize,
    pub unmatched_local_count: usize,
    pub decisions: Vec<CloudMatchDecisionJson>,
    pub unmatched_local: Vec<UnmatchedLocalJson>,
}

// ---- fingerprinting & role classification

#[derive(Debug, Clone, Default)]
struct FileFingerprint {
    filenames: HashSet<String>,
    stems: HashSet<String>,
    exts: HashSet<String>,
    total_files: usize,
    total_bytes: u64,
}

impl FileFingerprint {
    fn from_cloud(entries: &[CloudFileEntry]) -> Self {
        let mut fp = Self::default();
        for e in entries {
            fp.push_name(&e.rel_path, e.size);
        }
        fp
    }

    fn from_disk(dir: &Path) -> Self {
        let mut fp = Self::default();
        fn walk(base: &Path, cur: &Path, depth: usize, fp: &mut FileFingerprint) {
            if fp.total_files >= 256 || depth > 2 {
                return;
            }
            let Ok(rd) = fs::read_dir(cur) else { return };
            for entry in rd.flatten().take(128) {
                if fp.total_files >= 256 {
                    break;
                }
                let Ok(ft) = entry.file_type() else { continue };
                if ft.is_symlink() {
                    continue;
                }
                if ft.is_file() {
                    let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let rel = entry
                        .path()
                        .strip_prefix(base)
                        .map(|r| r.to_string_lossy().replace('\\', "/"))
                        .unwrap_or_else(|_| entry.file_name().to_string_lossy().to_string());
                    fp.push_name(&rel, sz);
                } else if ft.is_dir() && depth < 2 {
                    walk(base, &entry.path(), depth + 1, fp);
                }
            }
        }
        walk(dir, dir, 0, &mut fp);
        fp
    }

    fn push_name(&mut self, rel_path: &str, size: u64) {
        let norm = rel_path.replace('\\', "/").to_lowercase();
        let base = norm.rsplit('/').next().unwrap_or(&norm).trim();
        if base.is_empty() {
            return;
        }
        self.total_files += 1;
        self.total_bytes = self.total_bytes.saturating_add(size);
        self.filenames.insert(base.to_string());
        if let Some((stem, ext)) = base.rsplit_once('.') {
            if !ext.is_empty() && ext.len() <= 10 {
                self.exts.insert(ext.to_string());
            }
            let norm_stem = normalize_stem(stem);
            if norm_stem.len() >= 2 {
                self.stems.insert(norm_stem);
            }
        } else {
            let norm_stem = normalize_stem(base);
            if norm_stem.len() >= 2 {
                self.stems.insert(norm_stem);
            }
        }
    }
}

/// Collapses trailing digits so `autosave1` and `autosave42` share stem `autosave`.
fn normalize_stem(s: &str) -> String {
    let trimmed = s.trim_end_matches(|c: char| c.is_ascii_digit() || matches!(c, '_' | '-' | ' '));
    let src = if trimmed.len() >= 2 { trimmed } else { s };
    src.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f32 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let uni = a.len() + b.len() - inter;
    if uni == 0 {
        0.0
    } else {
        inter as f32 / uni as f32
    }
}

fn classify_role(canon_path: Option<&str>, slot_label: Option<&str>, fp: &FileFingerprint) -> RouteRole {
    let mut tokens: Vec<String> = Vec::new();
    if let Some(lbl) = slot_label {
        tokens.push(lbl.trim().to_lowercase());
    }
    if let Some(cp) = canon_path {
        for seg in cp.to_lowercase().split('/') {
            if !seg.is_empty() {
                tokens.push(seg.to_string());
            }
        }
    }
    let leaf = tokens.last().map(String::as_str).unwrap_or("");
    let has_tok = |needles: &[&str]| tokens.iter().any(|t| needles.contains(&t.as_str()));

    if has_tok(&["scenarios", "scenario", "blueprints", "blueprint", "maps", "presets", "templates", "custom"]) {
        return RouteRole::Scenarios;
    }
    if has_tok(&["config", "configs", "settings", "options", "preferences", "prefs"]) {
        return RouteRole::Config;
    }
    if has_tok(&["<emucloud>", "<steamcloud>", "remote", "steamcloud", "achievements", "achievement", "stats"]) {
        return RouteRole::Remote;
    }
    if has_tok(&["profile", "profiles", "players", "accounts", "localprofiles"]) {
        return RouteRole::Profiles;
    }
    if has_tok(&[
        "save", "saves", "savegame", "savegames", "save games", "save_games",
        "savedata", "savedarkslocal", "worlds", "partidas", "sauvegardes",
    ]) || leaf.contains("save")
    {
        return RouteRole::Saves;
    }
    // Fallback to file contents if path leaf is generic.
    if fp.filenames.iter().any(|f| f.contains("achievement") || f.contains("user_stats"))
        && !fp.exts.iter().any(|e| matches!(e.as_str(), "sav" | "save" | "ess" | "es3" | "sl2"))
    {
        return RouteRole::Remote;
    }
    if fp.exts.iter().any(|e| matches!(e.as_str(), "sav" | "save" | "ess" | "es3" | "sl2" | "zip")) {
        return RouteRole::Saves;
    }
    RouteRole::Generic
}

fn canonical_tail_segments(canon: &str) -> Vec<String> {
    canon
        .to_lowercase()
        .split('/')
        .skip(1) // drop OS root token (<appdata>, <xdgdata>, <macappsupport>, ...)
        .filter(|s| !s.is_empty() && !(s.starts_with('<') && s.ends_with('>')))
        .map(|s| norm_key(s))
        .filter(|s| !s.is_empty())
        .collect()
}

fn extract_appid_from_path(raw: &str) -> Option<u64> {
    let norm = raw.replace('\\', "/").to_lowercase();
    let segs: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    for i in 0..segs.len() {
        if segs[i] == "userdata" && i + 2 < segs.len() {
            if let Ok(id) = segs[i + 2].parse::<u64>() {
                return Some(id);
            }
        }
        if matches!(
            segs[i],
            "rune" | "codex" | "tenoke" | "gse saves" | "goldberg steamemu saves" | "onlinefix"
        ) && i + 1 < segs.len()
        {
            if let Ok(id) = segs[i + 1].parse::<u64>() {
                return Some(id);
            }
        }
        if segs[i] == "compatdata" && i + 1 < segs.len() {
            if let Ok(id) = segs[i + 1].parse::<u64>() {
                return Some(id);
            }
        }
    }
    None
}

// ---- cloud-guided targeted local discovery

#[derive(Debug, Clone)]
struct LocalCandidate {
    path: PathBuf,
    virtual_path: String,
    canonical_path: String,
    slug: String,
    from_catalog: bool,
    is_catalog_exact: bool,
    decision: Decision,
    files: usize,
    appid: Option<u64>,
    role: RouteRole,
    fp: FileFingerprint,
}

fn is_hard_rejection_guard(guard: Option<&str>) -> bool {
    matches!(
        guard,
        Some(
            "dangerous_sync_root"
                | "wrapper_container_root"
                | "emulator_container_root"
                | "os_internal_dir"
                | "nongame_app_dir"
                | "steam_internal_appid"
                | "cache_or_crash_dir"
                | "foreign_content_dir"
                | "backup_mirror_with_sibling"
                | "install_or_prefix_folder"
                | "unreal_saved_without_savegames"
                | "screenshots_only"
                | "empty_non_save_dir"
        )
    )
}

struct OsRoots {
    home_dirs: Vec<PathBuf>,
    steam_userdata_dirs: Vec<PathBuf>,
    wine_user_dirs: Vec<PathBuf>,
    flatpak_data_dirs: Vec<PathBuf>,
    flatpak_config_dirs: Vec<PathBuf>,
}

fn collect_os_roots(os_kind: u8, sandbox: Option<&Path>) -> OsRoots {
    let mut out = OsRoots {
        home_dirs: Vec::new(),
        steam_userdata_dirs: Vec::new(),
        wine_user_dirs: Vec::new(),
        flatpak_data_dirs: Vec::new(),
        flatpak_config_dirs: Vec::new(),
    };

    if let Some(sb) = sandbox {
        if os_kind == OS_WINDOWS {
            if let Ok(rd) = fs::read_dir(sb.join("Users")) {
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir())
                        && !e.file_name().to_string_lossy().eq_ignore_ascii_case("public")
                    {
                        out.home_dirs.push(e.path());
                    }
                }
            }
            for srel in ["Program Files (x86)/Steam/userdata", "Program Files/Steam/userdata"] {
                if let Ok(rd) = fs::read_dir(sb.join(srel)) {
                    for e in rd.flatten() {
                        if e.file_type().is_ok_and(|t| t.is_dir()) {
                            out.steam_userdata_dirs.push(e.path());
                        }
                    }
                }
            }
        } else if os_kind == OS_LINUX {
            if let Ok(rd) = fs::read_dir(sb.join("home")) {
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        let h = e.path();
                        collect_linux_wine_and_steam(&h, &mut out);
                        out.home_dirs.push(h);
                    }
                }
            }
        } else if os_kind == OS_MACOS {
            if let Ok(rd) = fs::read_dir(sb.join("Users")) {
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        let h = e.path();
                        let ud = h.join("Library/Application Support/Steam/userdata");
                        if let Ok(urd) = fs::read_dir(&ud) {
                            for ue in urd.flatten() {
                                if ue.file_type().is_ok_and(|t| t.is_dir()) {
                                    out.steam_userdata_dirs.push(ue.path());
                                }
                            }
                        }
                        out.home_dirs.push(h);
                    }
                }
            }
        }
        return out;
    }

    if os_kind == OS_WINDOWS {
        if let Ok(p) = env::var("USERPROFILE") {
            out.home_dirs.push(PathBuf::from(p));
        }
        for sb in [r"C:\Program Files (x86)\Steam\userdata", r"C:\Program Files\Steam\userdata"] {
            if let Ok(rd) = fs::read_dir(sb) {
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        out.steam_userdata_dirs.push(e.path());
                    }
                }
            }
        }
    } else if os_kind == OS_LINUX {
        if let Ok(h) = env::var("HOME") {
            let hp = PathBuf::from(h);
            collect_linux_wine_and_steam(&hp, &mut out);
            out.home_dirs.push(hp);
        }
    } else if os_kind == OS_MACOS {
        if let Ok(h) = env::var("HOME") {
            let hp = PathBuf::from(h);
            let ud = hp.join("Library/Application Support/Steam/userdata");
            if let Ok(urd) = fs::read_dir(&ud) {
                for ue in urd.flatten() {
                    if ue.file_type().is_ok_and(|t| t.is_dir()) {
                        out.steam_userdata_dirs.push(ue.path());
                    }
                }
            }
            out.home_dirs.push(hp);
        }
    }
    out
}

fn collect_wine_users_under(prefix: &Path, out: &mut Vec<PathBuf>) {
    let udir = prefix.join("drive_c/users");
    if let Ok(rd) = fs::read_dir(&udir) {
        for ue in rd.flatten() {
            if ue.file_type().is_ok_and(|t| t.is_dir())
                && !ue.file_name().to_string_lossy().eq_ignore_ascii_case("public")
            {
                out.push(ue.path());
            }
        }
    }
}

fn collect_linux_wine_and_steam(h: &Path, out: &mut OsRoots) {
    for wp in [h.join(".wine"), h.join(".wine64")] {
        collect_wine_users_under(&wp, &mut out.wine_user_dirs);
    }
    // Heroic, Lutris, custom Wine, and Bottles (native + Flatpak) on Arch, Fedora, Bazzite, SteamOS.
    for hub in [
        h.join("Games/Heroic/Prefixes"),
        h.join("Games/Heroic/Prefixes/default"),
        h.join(".var/app/com.heroicgameslauncher.hgl/Games/Heroic/Prefixes"),
        h.join("Games"),
        h.join("Wine"),
        h.join(".local/share/bottles/bottles"),
        h.join(".var/app/com.usebottles.bottles/data/bottles/bottles"),
    ] {
        if let Ok(rd) = fs::read_dir(&hub) {
            for e in rd.flatten().take(128) {
                if !e.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let p = e.path();
                if p.join("drive_c/users").is_dir() {
                    collect_wine_users_under(&p, &mut out.wine_user_dirs);
                } else if p.join("pfx/drive_c/users").is_dir() {
                    collect_wine_users_under(&p.join("pfx"), &mut out.wine_user_dirs);
                }
            }
        }
    }
    // Flatpak native Linux game XDG sandboxes (`~/.var/app/<app-id>/{data,config}`).
    if let Ok(rd) = fs::read_dir(h.join(".var/app")) {
        for e in rd.flatten().take(200) {
            if !e.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let app_id = e.file_name().to_string_lossy().to_lowercase();
            if app_id.starts_with("org.gnome.")
                || app_id.starts_with("org.kde.")
                || app_id.starts_with("org.freedesktop.")
                || matches!(
                    app_id.as_str(),
                    "com.valvesoftware.steam"
                        | "com.usebottles.bottles"
                        | "com.heroicgameslauncher.hgl"
                )
            {
                continue;
            }
            let d = e.path().join("data");
            if d.is_dir() {
                out.flatpak_data_dirs.push(d);
            }
            let c = e.path().join("config");
            if c.is_dir() {
                out.flatpak_config_dirs.push(c);
            }
        }
    }
    // Steam across Debian/Ubuntu, Arch, Fedora, SteamOS, Flatpak, and Snap.
    for sb in [
        h.join(".steam/steam"),
        h.join(".local/share/Steam"),
        h.join(".var/app/com.valvesoftware.Steam/.local/share/Steam"),
        h.join(".var/app/com.valvesoftware.Steam/.steam/steam"),
        h.join("snap/steam/common/.local/share/Steam"),
    ] {
        if let Ok(rd) = fs::read_dir(sb.join("userdata")) {
            for e in rd.flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    out.steam_userdata_dirs.push(e.path());
                }
            }
        }
        if let Ok(rd) = fs::read_dir(sb.join("steamapps/compatdata")) {
            for e in rd.flatten().take(200) {
                collect_wine_users_under(&e.path().join("pfx"), &mut out.wine_user_dirs);
            }
        }
    }
}

/// Resolves a canonical template (e.g. `<appdata>/factorio/saves`) case-insensitively on disk
/// so targeted cloud probes find exact existing paths (including empty save directories).
fn resolve_case_insensitive(base: &Path, rel_segs: &[&str]) -> Option<PathBuf> {
    let mut cur = base.to_path_buf();
    for seg in rel_segs {
        if seg.starts_with('<') && seg.ends_with('>') {
            return None;
        }
        let direct = cur.join(seg);
        if direct.is_dir() {
            cur = direct;
            continue;
        }
        let Ok(rd) = fs::read_dir(&cur) else { return None };
        let mut found = None;
        for e in rd.flatten() {
            if e.file_type().is_ok_and(|t| t.is_dir())
                && e.file_name().to_string_lossy().eq_ignore_ascii_case(seg)
            {
                found = Some(e.path());
                break;
            }
        }
        cur = found?;
    }
    Some(cur)
}

fn expand_template_bases(root_tok: &str, os_kind: u8, roots: &OsRoots) -> Vec<PathBuf> {
    let mut out = Vec::new();
    match root_tok {
        "<appdata>" => {
            if os_kind == OS_WINDOWS {
                for h in &roots.home_dirs {
                    out.push(h.join("AppData/Roaming"));
                }
            } else if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("AppData/Roaming"));
                }
            }
        }
        "<localappdata>" => {
            if os_kind == OS_WINDOWS {
                for h in &roots.home_dirs {
                    out.push(h.join("AppData/Local"));
                }
            } else if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("AppData/Local"));
                }
            }
        }
        "<locallow>" => {
            if os_kind == OS_WINDOWS {
                for h in &roots.home_dirs {
                    out.push(h.join("AppData/LocalLow"));
                }
            } else if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("AppData/LocalLow"));
                }
            }
        }
        "<mygames>" => {
            for h in &roots.home_dirs {
                for doc in ["Documents", "Documentos", "Dokumente", "Mes documents"] {
                    let cand = h.join(doc).join("My Games");
                    if cand.is_dir() || doc == "Documents" {
                        out.push(cand);
                    }
                }
            }
            if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("Documents/My Games"));
                }
            }
        }
        "<savedgames>" => {
            for h in &roots.home_dirs {
                for sg in ["Saved Games", "Juegos guardados", "Gespeicherte Spiele"] {
                    let cand = h.join(sg);
                    if cand.is_dir() || sg == "Saved Games" {
                        out.push(cand);
                    }
                }
            }
            if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("Saved Games"));
                }
            }
        }
        "<documents>" => {
            for h in &roots.home_dirs {
                for doc in ["Documents", "Documentos", "Dokumente", "Mes documents"] {
                    let cand = h.join(doc);
                    if cand.is_dir() || doc == "Documents" {
                        out.push(cand);
                    }
                }
            }
            if os_kind == OS_LINUX {
                for wu in &roots.wine_user_dirs {
                    out.push(wu.join("Documents"));
                }
            }
        }
        "<xdgdata>" if os_kind == OS_LINUX => {
            for h in &roots.home_dirs {
                out.push(h.join(".local/share"));
            }
            out.extend(roots.flatpak_data_dirs.iter().cloned());
        }
        "<xdgconfig>" if os_kind == OS_LINUX => {
            for h in &roots.home_dirs {
                out.push(h.join(".config"));
            }
            out.extend(roots.flatpak_config_dirs.iter().cloned());
        }
        "<macappsupport>" if os_kind == OS_MACOS => {
            for h in &roots.home_dirs {
                out.push(h.join("Library/Application Support"));
            }
        }
        "<steamcloud>" => {
            out.extend(roots.steam_userdata_dirs.iter().cloned());
        }
        _ => {}
    }
    out
}

fn suggest_create_path_for_cloud(
    cloud: &CloudSaveRoute,
    cloud_role: RouteRole,
    book: &CatalogBook,
    os_kind: u8,
    roots: &OsRoots,
    sandbox: Option<&Path>,
) -> Option<String> {
    let templates = book.by_slug_templates.get(&cloud.game_slug)?;
    let mut best: Option<(i32, String)> = None;
    for tmpl in templates {
        let segs: Vec<&str> = tmpl.split('/').collect();
        if segs.len() < 2 {
            continue;
        }
        let root_tok = segs[0];
        let rel = if root_tok == "<steamcloud>" && segs.len() >= 3 && segs[1] == "<numid>" {
            // Only fill `<steamcloud>` automatically when a single Steam account exists locally.
            if roots.steam_userdata_dirs.len() != 1 {
                continue;
            }
            &segs[2..]
        } else {
            &segs[1..]
        };
        let tmpl_role = classify_role(Some(tmpl), None, &FileFingerprint::default());
        let role_match = if tmpl_role == cloud_role {
            2
        } else if tmpl_role == RouteRole::Generic || cloud_role == RouteRole::Generic {
            1
        } else {
            0
        };
        if role_match == 0 {
            continue;
        }
        let bases = expand_template_bases(root_tok, os_kind, roots);
        if let Some(base) = bases.first() {
            let mut full = base.clone();
            let mut unresolved = false;
            for &s in rel {
                if s == "<uid>" || s == "<numid>" {
                    // If parent already exists with a single numeric/UID dir, reuse it; otherwise mark placeholder.
                    let single_uid = fs::read_dir(&full).ok().and_then(|rd| {
                        let dirs: Vec<PathBuf> = rd
                            .flatten()
                            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
                            .map(|e| e.path())
                            .collect();
                        if dirs.len() == 1 {
                            Some(dirs[0].clone())
                        } else {
                            None
                        }
                    });
                    if let Some(d) = single_uid {
                        full = d;
                    } else if roots.steam_userdata_dirs.len() == 1 {
                        if let Some(uid_name) = roots.steam_userdata_dirs[0].file_name() {
                            full.push(uid_name);
                        } else {
                            unresolved = true;
                            break;
                        }
                    } else {
                        full.push("<user_id>");
                    }
                } else if s.starts_with('<') && s.ends_with('>') {
                    unresolved = true;
                    break;
                } else {
                    full.push(s);
                }
            }
            if unresolved {
                continue;
            }
            let vp = virtual_path_for(&full, sandbox, os_kind);
            if best.as_ref().is_none_or(|(sc, _)| role_match > *sc) {
                best = Some((role_match, vp));
            }
        }
    }
    best.map(|(_, vp)| vp)
}

fn norm_overlap_path(p: &str) -> String {
    let s = p.replace('\\', "/");
    let stripped = s.strip_prefix("//?/").unwrap_or(&s);
    stripped.trim_end_matches('/').to_lowercase()
}

fn paths_overlap(a: &str, b: &str) -> bool {
    let na = norm_overlap_path(a);
    let nb = norm_overlap_path(b);
    if na.is_empty() || nb.is_empty() {
        return false;
    }
    na == nb
        || na.starts_with(&format!("{nb}/"))
        || nb.starts_with(&format!("{na}/"))
}

fn is_occupied_by_existing(path: &Path, virtual_path: &str, existing: &[ExistingLink]) -> bool {
    let raw_s = path.to_string_lossy();
    let canon_s = fs::canonicalize(path)
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| raw_s.to_string());
    existing.iter().any(|ex| {
        paths_overlap(&raw_s, &ex.local_path)
            || paths_overlap(&canon_s, &ex.local_path)
            || paths_overlap(virtual_path, &ex.local_path)
    })
}

fn build_local_candidates(
    explored: Vec<ExploreFinding>,
    cloud_routes: &[CloudSaveRoute],
    existing_links: &[ExistingLink],
    model: &TriageModel,
    book: &CatalogBook,
    os_kind: u8,
    sandbox: Option<&Path>,
    roots: &OsRoots,
) -> Vec<LocalCandidate> {
    let mut out = Vec::new();
    let mut seen_norm: HashSet<String> = HashSet::new();

    for f in explored {
        if is_occupied_by_existing(&f.path, &f.virtual_path, existing_links) {
            continue;
        }
        let norm = fs::canonicalize(&f.path)
            .unwrap_or_else(|_| f.path.clone())
            .to_string_lossy()
            .replace('\\', "/")
            .to_lowercase();
        if !seen_norm.insert(norm) {
            continue;
        }
        let fp = FileFingerprint::from_disk(&f.path);
        let role = classify_role(Some(&f.canonical_path), None, &fp);
        let appid = extract_appid_from_path(&f.virtual_path);
        out.push(LocalCandidate {
            path: f.path,
            virtual_path: f.virtual_path,
            canonical_path: f.canonical_path,
            slug: f.slug,
            from_catalog: f.from_catalog,
            is_catalog_exact: f.is_catalog_exact,
            decision: f.decision,
            files: f.files,
            appid,
            role,
            fp,
        });
    }

    // Cloud-guided targeted probe: explicitly look up catalog templates for every unlinked cloud
    // game on the target OS so empty or freshly-created save folders are never missed.
    let mut cloud_slugs: HashSet<&str> = HashSet::new();
    for cr in cloud_routes {
        cloud_slugs.insert(cr.game_slug.as_str());
    }
    for slug in cloud_slugs {
        let Some(templates) = book.by_slug_templates.get(slug) else {
            continue;
        };
        for tmpl in templates {
            let segs: Vec<&str> = tmpl.split('/').collect();
            if segs.len() < 2 {
                continue;
            }
            let root_tok = segs[0];
            let rel = if root_tok == "<steamcloud>" && segs.len() >= 3 {
                &segs[2..]
            } else {
                &segs[1..]
            };
            for base in expand_template_bases(root_tok, os_kind, roots) {
                let Some(found_path) = resolve_case_insensitive(&base, rel) else {
                    continue;
                };
                let vp = virtual_path_for(&found_path, sandbox, os_kind);
                if is_occupied_by_existing(&found_path, &vp, existing_links) {
                    continue;
                }
                let norm = fs::canonicalize(&found_path)
                    .unwrap_or_else(|_| found_path.clone())
                    .to_string_lossy()
                    .replace('\\', "/")
                    .to_lowercase();
                if !seen_norm.insert(norm) {
                    continue;
                }
                let Some(mut disk) = scan_disk_features(&found_path, 0) else {
                    continue;
                };
                if disk.files > 0 {
                    let _ = enrich_disk_with_peek(&found_path, &mut disk);
                }
                let cp = canonicalize_path(&vp);
                let mut ctx = CatalogContext::empty(os_kind);
                ctx.slug = Some(slug.to_string());
                ctx.is_catalog_exact = 1.0;
                ctx.catalog_confidence = 1.0;
                let triage = model.triage(&cp, &ctx, Some(&disk));
                if is_hard_rejection_guard(triage.used_hard_guard) {
                    continue;
                }
                let fp = FileFingerprint::from_disk(&found_path);
                let role = classify_role(Some(&cp.canonical_str), None, &fp);
                let appid = extract_appid_from_path(&vp);
                out.push(LocalCandidate {
                    path: found_path,
                    virtual_path: vp,
                    canonical_path: cp.canonical_str,
                    slug: slug.to_string(),
                    from_catalog: true,
                    is_catalog_exact: true,
                    decision: triage.decision,
                    files: disk.files,
                    appid,
                    role,
                    fp,
                });
            }
        }
    }

    out
}

// ---- pairwise compatibility scoring

#[derive(Debug, Clone, Copy)]
struct PairEval {
    score: f32,
    role_compatible: bool,
    file_overlap: f32,
}

/// Extracts sequel numbers (`2`, `3`, `ii` -> `2`, `spaceengineers2` -> `2`) and distinct
/// edition/remaster tags so sequels or different editions never cross-link by substring overlap.
fn sequel_edition_signature(raw: &str) -> (Vec<String>, Vec<String>) {
    let mut nums: Vec<String> = Vec::new();
    let mut editions: Vec<String> = Vec::new();

    const EDITION_TAGS: &[&str] = &[
        "remastered",
        "remake",
        "special",
        "definitive",
        "ascended",
        "evolved",
        "anniversary",
        "enhanced",
        "classic",
        "legacy",
        "vr",
        "hd",
        "demo",
        "beta",
        "prologue",
        "ptr",
        "experimental",
        "newvegas",
        "nv",
        "warzone",
    ];

    let low = raw.to_lowercase();
    for tok in low.split(|c: char| !c.is_ascii_alphanumeric()).filter(|t| !t.is_empty()) {
        if EDITION_TAGS.contains(&tok) {
            if !editions.contains(&tok.to_string()) {
                editions.push(tok.to_string());
            }
            continue;
        }
        // Standalone Roman numeral sequel (skip single `i` to avoid pronoun false hits).
        let roman = match tok {
            "ii" => Some("2"),
            "iii" => Some("3"),
            "iv" => Some("4"),
            "v" => Some("5"),
            "vi" => Some("6"),
            "vii" => Some("7"),
            "viii" => Some("8"),
            "ix" => Some("9"),
            "x" => Some("10"),
            _ => None,
        };
        if let Some(n) = roman {
            if !nums.contains(&n.to_string()) {
                nums.push(n.to_string());
            }
            continue;
        }
        if tok.bytes().all(|b| b.is_ascii_digit()) {
            // Skip long Steam/User IDs (> 4 digits); keep sequel numbers and years (2..2099).
            if tok.len() <= 4 && tok != "1" {
                if !nums.contains(&tok.to_string()) {
                    nums.push(tok.to_string());
                }
            }
            continue;
        }
        // Trailing digits attached to word (`spaceengineers2`, `fallout4`, `stalker2`).
        let split_at = tok
            .rfind(|c: char| !c.is_ascii_digit())
            .map(|idx| idx + 1)
            .unwrap_or(0);
        if split_at >= 3 && split_at < tok.len() {
            let tail = &tok[split_at..];
            if tail.len() <= 4 && tail != "1" && !nums.contains(&tail.to_string()) {
                nums.push(tail.to_string());
            }
        }
        // Compact suffixes like `falloutnv`.
        if tok.ends_with("nv") && tok.len() >= 6 && !editions.contains(&"nv".to_string()) {
            editions.push("nv".to_string());
        }
    }
    nums.sort();
    editions.sort();
    (nums, editions)
}

fn has_sequel_or_edition_conflict(cloud: &CloudSaveRoute, local: &LocalCandidate) -> bool {
    let cloud_text = format!("{} {}", cloud.game_slug, cloud.display_name);
    let mut local_text = local.slug.clone();
    for seg in local
        .canonical_path
        .split('/')
        .skip(1)
        .filter(|s| !s.starts_with('<'))
    {
        // Ignore generic save leaf segments when extracting the game's sequel/edition signature.
        if !matches!(
            seg,
            "save" | "saves" | "savegame" | "savegames" | "save games" | "saved" | "remote"
                | "profiles" | "profile" | "config" | "settings" | "win64" | "win32" | "steam"
        ) {
            local_text.push(' ');
            local_text.push_str(seg);
        }
    }
    let (c_nums, c_eds) = sequel_edition_signature(&cloud_text);
    let (l_nums, l_eds) = sequel_edition_signature(&local_text);
    if c_nums != l_nums {
        return true;
    }
    if c_eds != l_eds {
        return true;
    }
    false
}

fn game_identity_affinity(
    cloud: &CloudSaveRoute,
    local: &LocalCandidate,
    book: &CatalogBook,
    file_overlap: f32,
) -> f32 {
    if !cloud.game_slug.is_empty() && cloud.game_slug == local.slug {
        return 1.0;
    }
    if let (Some(c_aid), Some(l_aid)) = (cloud.steam_app_id, local.appid) {
        if c_aid == l_aid {
            return 1.0;
        }
    }
    if let (Some(l_aid), Some(book_aids)) = (local.appid, book.by_slug_appids.get(&cloud.game_slug)) {
        if book_aids.contains(&l_aid) {
            return 1.0;
        }
    }

    // Two distinct catalog games (e.g. `space-engineers` vs `space-engineers-2`,
    // `ark-survival-evolved` vs `ark-survival-ascended`, `fallout-3` vs `fallout-4`)
    // must NEVER cross-link by substring overlap.
    if local.from_catalog && !cloud.game_slug.is_empty() && local.slug != cloud.game_slug {
        return 0.0;
    }

    // Even for unlisted folders, block any sequel number or edition mismatch.
    if has_sequel_or_edition_conflict(cloud, local) {
        return 0.0;
    }

    let mut cloud_keys: Vec<String> = Vec::new();
    let sk = norm_key(&cloud.game_slug);
    if !sk.is_empty() {
        cloud_keys.push(sk);
    }
    let dk = norm_key(&cloud.display_name);
    if !dk.is_empty() && !cloud_keys.contains(&dk) {
        cloud_keys.push(dk);
    }
    if let Some(aliases) = book.by_slug_aliases.get(&cloud.game_slug) {
        for a in aliases {
            if !cloud_keys.contains(a) {
                cloud_keys.push(a.clone());
            }
        }
    }

    let local_slug_key = norm_key(&local.slug);
    let local_segs = canonical_tail_segments(&local.canonical_path);

    for ck in &cloud_keys {
        if ck.len() < 3 {
            continue;
        }
        if ck == &local_slug_key || local_segs.iter().any(|s| s == ck) {
            return 0.90;
        }
    }

    // Allow partial containment only when corroborated by file overlap (protects renamed/unlisted games).
    if file_overlap >= 0.30 {
        for ck in &cloud_keys {
            if ck.len() < 4 {
                continue;
            }
            if (!local_slug_key.is_empty()
                && local_slug_key.len() >= 4
                && (local_slug_key.contains(ck.as_str()) || ck.contains(local_slug_key.as_str())))
                || local_segs
                    .iter()
                    .any(|s| s.len() >= 4 && (s.contains(ck.as_str()) || ck.contains(s.as_str())))
            {
                return 0.72;
            }
        }
    }

    0.0
}

fn score_pair(
    cloud: &CloudSaveRoute,
    cloud_role: RouteRole,
    cloud_fp: &FileFingerprint,
    local: &LocalCandidate,
    book: &CatalogBook,
) -> PairEval {
    let fn_j = jaccard(&cloud_fp.filenames, &local.fp.filenames);
    let stem_j = jaccard(&cloud_fp.stems, &local.fp.stems);
    let ext_j = jaccard(&cloud_fp.exts, &local.fp.exts);
    let file_overlap = 0.55 * fn_j + 0.20 * stem_j + 0.25 * ext_j;

    let affinity = game_identity_affinity(cloud, local, book, file_overlap);
    if affinity <= 0.0 {
        return PairEval {
            score: 0.0,
            role_compatible: false,
            file_overlap: 0.0,
        };
    }

    // 1. Canonical tail similarity across OS roots (`factorio/saves` <-> `factorio/saves`).
    let tail_sim = if let Some(ref orig) = cloud.origin_canonical_path {
        let c_tail = canonical_tail_segments(orig);
        let l_tail = canonical_tail_segments(&local.canonical_path);
        let leaf_match = c_tail.last().is_some() && c_tail.last() == l_tail.last();
        let c_set: HashSet<String> = c_tail.into_iter().collect();
        let l_set: HashSet<String> = l_tail.into_iter().collect();
        let seg_j = jaccard(&c_set, &l_set);
        let leaf_bonus = if leaf_match { 0.35 } else { 0.0 };
        (0.65 * seg_j + leaf_bonus).min(1.0)
    } else {
        0.4
    };

    // 2. Semantic role compatibility (`saves` vs `remote` vs `scenarios` vs `config`).
    let roles_equal = cloud_role == local.role;
    let either_generic = cloud_role == RouteRole::Generic || local.role == RouteRole::Generic;
    let role_compatible = roles_equal
        || either_generic
        // Cross-store saves (`<steamcloud>/remote` <-> `<appdata>/saves`) allowed when files clearly match.
        || (matches!(
            (cloud_role, local.role),
            (RouteRole::Saves, RouteRole::Remote) | (RouteRole::Remote, RouteRole::Saves)
        ) && file_overlap >= 0.45);

    let role_score = if roles_equal && cloud_role != RouteRole::Generic {
        0.26
    } else if roles_equal || either_generic {
        0.12
    } else if role_compatible {
        0.04
    } else {
        -0.40
    };

    // 3. File fingerprint contribution (or neutral baseline when local folder is freshly empty).
    let has_both_files = cloud_fp.total_files > 0 && local.fp.total_files > 0;
    let file_score = if has_both_files {
        0.36 * file_overlap
    } else if local.fp.total_files == 0 && roles_equal {
        0.16
    } else {
        0.08
    };

    // 4. Catalog & Saves AI confidence bonus.
    let ai_bonus = (if local.is_catalog_exact { 0.06 } else { 0.0 })
        + (if local.decision == Decision::Track { 0.04 } else { 0.0 });

    let raw = (0.28 * tail_sim + role_score + file_score + ai_bonus).clamp(0.0, 1.0);
    PairEval {
        score: raw * affinity,
        role_compatible,
        file_overlap,
    }
}

// ---- exact 1-to-1 maximum-weight bipartite assignment (Hungarian algorithm)

/// Solves maximum-weight 1-to-1 matching on an `n_rows x n_cols` score matrix in `[0, 1]`.
/// Entries below `min_score` are treated as ineligible (`0.0`).
/// Returns `assigned[row] = Some(col)` for each matched row.
fn solve_max_weight_bipartite(scores: &[Vec<f32>], min_score: f32) -> Vec<Option<usize>> {
    let n_rows = scores.len();
    if n_rows == 0 {
        return Vec::new();
    }
    let n_cols = scores[0].len();
    if n_cols == 0 {
        return vec![None; n_rows];
    }

    let dim = n_rows.max(n_cols);
    // Convert maximization to minimization over non-negative integer costs (scaled by 1e6).
    const SCALE: f64 = 1_000_000.0;
    let mut cost = vec![vec![0i64; dim + 1]; dim + 1];
    for r in 0..dim {
        for c in 0..dim {
            let s = if r < n_rows && c < n_cols && scores[r][c] >= min_score {
                scores[r][c] as f64
            } else {
                0.0
            };
            cost[r + 1][c + 1] = ((1.0 - s) * SCALE).round() as i64;
        }
    }

    let mut u = vec![0i64; dim + 1];
    let mut v = vec![0i64; dim + 1];
    let mut p = vec![0usize; dim + 1];
    let mut way = vec![0usize; dim + 1];

    for i in 1..=dim {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX / 4; dim + 1];
        let mut used = vec![false; dim + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=dim {
                if !used[j] {
                    let cur = cost[i0][j] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=dim {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut assigned = vec![None; n_rows];
    for c in 1..=dim {
        let r = p[c];
        if r >= 1 && r <= n_rows && c <= n_cols {
            if scores[r - 1][c - 1] >= min_score {
                assigned[r - 1] = Some(c - 1);
            }
        }
    }
    assigned
}

// ---- CLI entry point

pub fn cmd_cloud_match(args: &[String], model: &TriageModel) -> Result<(), String> {
    let mut cloud_path: Option<PathBuf> = None;
    let mut existing_path: Option<PathBuf> = None;
    let mut catalog_override: Option<PathBuf> = None;
    let mut sandbox_override: Option<PathBuf> = None;
    let mut os_override: Option<u8> = None;
    let mut no_catalog = false;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cloud" if i + 1 < args.len() => {
                cloud_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--existing-links" if i + 1 < args.len() => {
                existing_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--catalog" if i + 1 < args.len() => {
                catalog_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--sandbox" if i + 1 < args.len() => {
                sandbox_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--os" if i + 1 < args.len() => {
                os_override = Some(match args[i + 1].to_ascii_lowercase().as_str() {
                    "win" | "windows" => OS_WINDOWS,
                    "linux" => OS_LINUX,
                    "mac" | "macos" => OS_MACOS,
                    other => return Err(format!("unknown --os value: {other}")),
                });
                i += 2;
            }
            "--no-catalog" => {
                no_catalog = true;
                i += 1;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            "--model" => i += 2,
            s if !s.starts_with("--") && cloud_path.is_none() => {
                cloud_path = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    let cloud_path = cloud_path.ok_or("missing --cloud <cloud_saves.json>")?;
    let raw = fs::read_to_string(&cloud_path)
        .map_err(|e| format!("failed to read {}: {e}", cloud_path.display()))?;
    let parsed_input: CloudInputFile = serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse {}: {e}", cloud_path.display()))?;
    let (all_cloud_routes, mut existing_links) = match parsed_input {
        CloudInputFile::BareList(list) => (list, Vec::new()),
        CloudInputFile::Envelope {
            cloud_saves,
            existing_links,
        } => (cloud_saves, existing_links),
    };
    if let Some(ep) = existing_path {
        let eraw = fs::read_to_string(&ep)
            .map_err(|e| format!("failed to read {}: {e}", ep.display()))?;
        let extra: Vec<ExistingLink> = serde_json::from_str(&eraw)
            .map_err(|e| format!("failed to parse {}: {e}", ep.display()))?;
        existing_links.extend(extra);
    }

    let os_kind = os_override.unwrap_or_else(host_os_kind);
    let sandbox_canon = sandbox_override
        .as_ref()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()));

    let book = if no_catalog {
        CatalogBook::default()
    } else {
        let cat_path = catalog_override
            .or_else(|| default_catalog_paths().into_iter().find(|p| p.exists()));
        match cat_path {
            Some(p) => CatalogBook::load(&p, os_kind)?,
            None => CatalogBook::default(),
        }
    };

    // Preserve all already-linked cloud saves untouched; only match new/unlinked ones.
    let mut existing_by_save_id: HashMap<String, &ExistingLink> = HashMap::new();
    for ex in &existing_links {
        if let Some(ref sid) = ex.save_id {
            existing_by_save_id.insert(sid.clone(), ex);
        }
    }

    let mut active_indices: Vec<usize> = Vec::new();
    let mut active_cloud: Vec<CloudSaveRoute> = Vec::new();
    for (idx, cr) in all_cloud_routes.iter().enumerate() {
        if !existing_by_save_id.contains_key(&cr.save_id) {
            active_indices.push(idx);
            active_cloud.push(cr.clone());
        }
    }

    let roots = collect_os_roots(os_kind, sandbox_canon.as_deref());
    let explored = run_explore_scan(model, &book, os_kind, sandbox_canon.as_deref());
    let locals = build_local_candidates(
        explored,
        &active_cloud,
        &existing_links,
        model,
        &book,
        os_kind,
        sandbox_canon.as_deref(),
        &roots,
    );

    let cloud_fps: Vec<FileFingerprint> = active_cloud
        .iter()
        .map(|cr| FileFingerprint::from_cloud(&cr.files))
        .collect();
    let cloud_roles: Vec<RouteRole> = active_cloud
        .iter()
        .enumerate()
        .map(|(i, cr)| {
            classify_role(
                cr.origin_canonical_path.as_deref(),
                cr.slot_label.as_deref(),
                &cloud_fps[i],
            )
        })
        .collect();

    const MIN_MATCH_SCORE: f32 = 0.45;
    const AUTO_LINK_SCORE: f32 = 0.72;
    const AUTO_LINK_MARGIN: f32 = 0.12;

    let mut eval_matrix: Vec<Vec<PairEval>> = Vec::with_capacity(active_cloud.len());
    let mut score_matrix: Vec<Vec<f32>> = Vec::with_capacity(active_cloud.len());
    for (ci, cr) in active_cloud.iter().enumerate() {
        let mut row_e = Vec::with_capacity(locals.len());
        let mut row_s = Vec::with_capacity(locals.len());
        for loc in &locals {
            let pe = score_pair(cr, cloud_roles[ci], &cloud_fps[ci], loc, &book);
            row_s.push(if pe.role_compatible { pe.score } else { 0.0 });
            row_e.push(pe);
        }
        eval_matrix.push(row_e);
        score_matrix.push(row_s);
    }

    let assigned = solve_max_weight_bipartite(&score_matrix, MIN_MATCH_SCORE);
    let mut matched_local_indices: HashSet<usize> = HashSet::new();
    let mut decisions_by_orig: Vec<Option<CloudMatchDecisionJson>> = vec![None; all_cloud_routes.len()];
    let mut existing_links_preserved = 0usize;
    let mut auto_linked = 0usize;
    let mut suggested = 0usize;
    let mut unmatched_cloud = 0usize;

    // Emit preserved ALREADY_LINKED decisions first.
    for (orig_idx, cr) in all_cloud_routes.iter().enumerate() {
        if let Some(ex) = existing_by_save_id.get(&cr.save_id) {
            existing_links_preserved += 1;
            let fp = FileFingerprint::from_cloud(&cr.files);
            let role = classify_role(cr.origin_canonical_path.as_deref(), cr.slot_label.as_deref(), &fp);
            let cp = canonicalize_path(&ex.local_path);
            decisions_by_orig[orig_idx] = Some(CloudMatchDecisionJson {
                save_id: cr.save_id.clone(),
                game_slug: cr.game_slug.clone(),
                slot_label: cr.slot_label.clone(),
                cloud_role: role,
                status: "ALREADY_LINKED",
                score: 1.0,
                margin: 1.0,
                matched_local_path: Some(ex.local_path.clone()),
                matched_virtual_path: Some(ex.local_path.clone()),
                matched_canonical_path: Some(cp.canonical_str),
                matched_local_role: Some(role),
                reason: "preserved_existing_link".to_string(),
                suggested_create_path: None,
                alternatives: Vec::new(),
            });
        }
    }

    for (ci, cr) in active_cloud.iter().enumerate() {
        let orig_idx = active_indices[ci];
        let mut ranked: Vec<(usize, f32)> = score_matrix[ci]
            .iter()
            .enumerate()
            .filter(|(_, &s)| s >= MIN_MATCH_SCORE)
            .map(|(li, &s)| (li, s))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

        let alternatives: Vec<AlternativeCandidateJson> = ranked
            .iter()
            .take(5)
            .map(|&(li, sc)| AlternativeCandidateJson {
                local_path: locals[li].path.to_string_lossy().to_string(),
                virtual_path: locals[li].virtual_path.clone(),
                canonical_path: locals[li].canonical_path.clone(),
                score: (sc * 1000.0).round() / 1000.0,
                role: locals[li].role,
                ai_decision: locals[li].decision.as_str(),
            })
            .collect();

        if let Some(li) = assigned[ci] {
            matched_local_indices.insert(li);
            let sc = score_matrix[ci][li];
            let pe = eval_matrix[ci][li];
            let second_best = ranked
                .iter()
                .find(|&&(idx, _)| idx != li)
                .map(|&(_, s)| s)
                .unwrap_or(0.0);
            let margin = (sc - second_best).max(0.0);
            let loc = &locals[li];

            let cloud_confirmed_review = loc.decision == Decision::Review
                && pe.file_overlap >= 0.50
                && sc >= 0.82;
            let (status, reason) = if sc >= AUTO_LINK_SCORE
                && margin >= AUTO_LINK_MARGIN
                && (loc.decision == Decision::Track || cloud_confirmed_review)
                && loc.files > 0
                && pe.role_compatible
            {
                auto_linked += 1;
                (
                    "AUTO_LINK",
                    format!(
                        "unique route match (score={sc:.2}, margin={margin:.2}, file_overlap={:.2})",
                        pe.file_overlap
                    ),
                )
            } else {
                suggested += 1;
                let why = if loc.files == 0 {
                    "empty_local_folder_ready_to_restore"
                } else if margin < AUTO_LINK_MARGIN {
                    "close_tie_between_multiple_local_candidates"
                } else if loc.decision != Decision::Track {
                    "local_folder_in_review_confirm_before_link"
                } else {
                    "moderate_confidence_confirm_before_link"
                };
                ("SUGGEST", format!("{why} (score={sc:.2}, margin={margin:.2})"))
            };

            decisions_by_orig[orig_idx] = Some(CloudMatchDecisionJson {
                save_id: cr.save_id.clone(),
                game_slug: cr.game_slug.clone(),
                slot_label: cr.slot_label.clone(),
                cloud_role: cloud_roles[ci],
                status,
                score: (sc * 1000.0).round() / 1000.0,
                margin: (margin * 1000.0).round() / 1000.0,
                matched_local_path: Some(loc.path.to_string_lossy().to_string()),
                matched_virtual_path: Some(loc.virtual_path.clone()),
                matched_canonical_path: Some(loc.canonical_path.clone()),
                matched_local_role: Some(loc.role),
                reason,
                suggested_create_path: None,
                alternatives,
            });
        } else {
            unmatched_cloud += 1;
            let create_hint = suggest_create_path_for_cloud(
                cr,
                cloud_roles[ci],
                &book,
                os_kind,
                &roots,
                sandbox_canon.as_deref(),
            );
            let reason = if ranked.is_empty() {
                "no_compatible_local_route".to_string()
            } else {
                "competing_cloud_route_had_stronger_match".to_string()
            };
            decisions_by_orig[orig_idx] = Some(CloudMatchDecisionJson {
                save_id: cr.save_id.clone(),
                game_slug: cr.game_slug.clone(),
                slot_label: cr.slot_label.clone(),
                cloud_role: cloud_roles[ci],
                status: "UNMATCHED",
                score: 0.0,
                margin: 0.0,
                matched_local_path: None,
                matched_virtual_path: None,
                matched_canonical_path: None,
                matched_local_role: None,
                reason,
                suggested_create_path: create_hint,
                alternatives,
            });
        }
    }

    let decisions: Vec<CloudMatchDecisionJson> = decisions_by_orig
        .into_iter()
        .flatten()
        .collect();

    let unmatched_local: Vec<UnmatchedLocalJson> = locals
        .iter()
        .enumerate()
        .filter(|(li, _)| !matched_local_indices.contains(li))
        .map(|(_, loc)| UnmatchedLocalJson {
            local_path: loc.path.to_string_lossy().to_string(),
            virtual_path: loc.virtual_path.clone(),
            canonical_path: loc.canonical_path.clone(),
            slug: loc.slug.clone(),
            role: loc.role,
            ai_decision: loc.decision.as_str(),
            files: loc.files,
        })
        .collect();

    let report = CloudMatchReportJson {
        os_kind: match os_kind {
            OS_WINDOWS => "windows",
            OS_LINUX => "linux",
            OS_MACOS => "macos",
            _ => "unknown",
        },
        cloud_routes_total: all_cloud_routes.len(),
        existing_links_preserved,
        local_candidates_total: locals.len(),
        auto_linked,
        suggested,
        unmatched_cloud,
        unmatched_local_count: unmatched_local.len(),
        decisions,
        unmatched_local,
    };

    if json_out {
        let s = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{s}");
    } else {
        println!("=== HOARD-AI CLOUD-TO-LOCAL ROUTE MATCHER ({}) ===", report.os_kind);
        println!(
            "Cloud routes: {} | Preserved existing: {} | Local candidates: {} | AUTO_LINK={}, SUGGEST={}, UNMATCHED={}, Unmatched local={}",
            report.cloud_routes_total,
            report.existing_links_preserved,
            report.local_candidates_total,
            report.auto_linked,
            report.suggested,
            report.unmatched_cloud,
            report.unmatched_local_count,
        );
        for d in &report.decisions {
            let target = d
                .matched_virtual_path
                .as_deref()
                .or(d.suggested_create_path.as_deref())
                .unwrap_or("(waiting for manual link)");
            println!(
                "  [{:14}] {} ({}) score={:.2} | {} -> {} | {}",
                d.status,
                d.game_slug,
                d.slot_label.as_deref().unwrap_or("default"),
                d.score,
                d.save_id,
                target,
                d.reason,
            );
        }
    }
    Ok(())
}
