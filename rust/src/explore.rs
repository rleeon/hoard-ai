//! Read-only AI-guided save-folder explorer for benchmarking against Hoard's detector.
//!
//! Policy:
//! - Minimum effort is never zero: every non-system depth-1 folder under a save root is
//!   inspected before deciding whether to stop or descend.
//! - Deeper levels (depth 2+) are explored only when the model is uncertain (`REVIEW`),
//!   spots a container/save-subdir clue, or sees a catalog ancestor hint.
//! - Dangerous territory (game install directories, top-level Documents) is visible to
//!   the model with a stricter `TRACK` bar so uncertain cases tend to `REVIEW` while
//!   overwhelming save folders can still reach `TRACK`.
//! - Ambiguous non-empty `REVIEW` folders trigger a bounded 4 KB header peek on up to
//!   2 files to measure the cost and signal of inspecting file contents on demand.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::features::{
    canonicalize_path, enrich_disk_with_peek, host_os_kind, is_dangerous_root_canon,
    scan_disk_features, segment_is_save_named, CanonicalPath, CatalogContext, DiskFeatures,
    PeekIdentity, OS_LINUX, OS_MACOS,
    OS_WINDOWS, ROOT_EMUCLOUD, ROOT_GAMEDIR, ROOT_LOCALAPPDATA, ROOT_MYGAMES, ROOT_SAVEDGAMES,
    ROOT_STEAMCLOUD,
};
use crate::model::{Decision, ExplorerAction, TriageModel, TriageOutput};

// Cycle guard only; depth itself is a soft recommendation inside `decide_descend`.
const SAFETY_MAX_DEPTH: usize = 24;
const MAX_CHILDREN_DEPTH1: usize = 350;
const MAX_CHILDREN_DEEP: usize = 96;
const MAX_TOTAL_VISITS: usize = 4_000;

// ---- catalog reference book

#[derive(Debug, Deserialize)]
struct CatalogEntryJson {
    slug: String,
    #[serde(default)]
    display_name: String,
    #[serde(default)]
    steam_app_id: Option<u64>,
    #[serde(default)]
    steam_extra_ids: Vec<u64>,
    #[serde(default)]
    install_dirs: Vec<String>,
    #[serde(default)]
    paths: CatalogPathsJson,
}

#[derive(Debug, Default, Deserialize)]
struct CatalogPathsJson {
    #[serde(default)]
    windows: Vec<CatalogPathItemJson>,
    #[serde(default)]
    linux: Vec<CatalogPathItemJson>,
    #[serde(default)]
    mac: Vec<CatalogPathItemJson>,
}

#[derive(Debug, Deserialize)]
struct CatalogPathItemJson {
    path: String,
}

#[derive(Debug, Clone)]
struct GameMeta {
    slug: String,
}

#[derive(Debug, Default)]
pub(crate) struct CatalogBook {
    pub(crate) games_loaded: usize,
    by_appid: HashMap<u64, GameMeta>,
    by_install_dir: HashMap<String, GameMeta>,
    by_exact_canon: HashMap<String, GameMeta>,
    ancestor_prefixes: HashSet<String>,
    by_gamedir_exact: HashSet<(String, String)>,
    gamedir_ancestors: HashSet<(String, String)>,
    by_name_key: HashMap<String, Option<GameMeta>>,
    /// Titles only (display name, slug, install dirs), `None` when two games share one.
    /// Unlike `by_name_key` it carries no template segments, so a studio name never reads
    /// as a game when the peek resolves a name found inside a file.
    by_title_key: HashMap<String, Option<GameMeta>>,
    pub(crate) by_slug_templates: HashMap<String, Vec<String>>,
    pub(crate) by_slug_appids: HashMap<String, Vec<u64>>,
    pub(crate) by_slug_aliases: HashMap<String, Vec<String>>,
}

enum PeekIdentityVerdict {
    /// An opaque id folder named by a mapping file: proof, and the game's slug.
    Strong(GameMeta),
    /// A generic `name`/`title`/`appid` field: names the folder, proves nothing.
    Weak(GameMeta),
    /// Two or more different games in one folder's files: a launcher library cache or an
    /// install manifest, never one game's save.
    Listing,
    Nothing,
}

#[derive(Debug, Clone)]
struct CatalogMatch {
    slug: String,
    is_exact: bool,
    from_catalog: bool,
    is_strong_catalog: bool,
}

pub(crate) fn norm_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn is_generic_name_key(k: &str) -> bool {
    k.len() < 3
        || matches!(
            k,
            "save"
                | "saves"
                | "savegame"
                | "savegames"
                | "saved"
                | "savedata"
                | "remote"
                | "data"
                | "game"
                | "games"
                | "config"
                | "settings"
                | "profile"
                | "profiles"
                | "user"
                | "users"
                | "local"
                | "roaming"
                | "documents"
                | "steam"
                | "appdata"
                | "common"
                | "content"
                | "main"
                | "default"
                | "storage"
                | "players"
                | "accounts"
                | "userdata"
        )
}

fn normalize_catalog_template(raw: &str) -> Option<(String, bool)> {
    let mut s = raw.replace('\\', "/");
    while s.ends_with('/') {
        s.pop();
    }
    if s.is_empty() {
        return None;
    }

    // Wildcard globs (`/*`, `/*.sav`) target a directory; concrete filenames target a single file
    // inside a parent that may also hold unrelated game assets.
    let mut parts: Vec<&str> = s.split('/').filter(|p| !p.is_empty()).collect();
    let mut saw_glob = false;
    let mut stripped_concrete_file = false;
    while let Some(&last) = parts.last() {
        if last == "*" || last == "**" || last.contains('*') || last.contains('?') {
            saw_glob = true;
            parts.pop();
            continue;
        }
        if let Some((_, ext)) = last.rsplit_once('.') {
            if !ext.is_empty()
                && ext.len() <= 6
                && ext.chars().all(|c| c.is_ascii_alphanumeric())
                && !last.starts_with('.')
            {
                if !saw_glob {
                    stripped_concrete_file = true;
                }
                parts.pop();
                continue;
            }
        }
        break;
    }
    if parts.is_empty() {
        return None;
    }

    let first = parts[0];
    let (root_tok, rest_start) = match first {
        "<winDocuments>" => {
            if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("my games")) {
                ("<mygames>", 2)
            } else {
                ("<documents>", 1)
            }
        }
        "<winAppData>" => {
            if parts.get(1) == Some(&"..")
                && parts.get(2).is_some_and(|p| p.eq_ignore_ascii_case("locallow"))
            {
                ("<locallow>", 3)
            } else if parts.get(1) == Some(&"..")
                && parts.get(2).is_some_and(|p| p.eq_ignore_ascii_case("local"))
            {
                ("<localappdata>", 3)
            } else {
                ("<appdata>", 1)
            }
        }
        "<winLocalAppData>" => {
            if parts.get(1) == Some(&"..")
                && parts.get(2).is_some_and(|p| p.eq_ignore_ascii_case("locallow"))
            {
                ("<locallow>", 3)
            } else if parts.get(1) == Some(&"..")
                && parts.get(2).is_some_and(|p| p.eq_ignore_ascii_case("roaming"))
            {
                ("<appdata>", 3)
            } else {
                ("<localappdata>", 1)
            }
        }
        "<winLocalAppDataLow>" => ("<locallow>", 1),
        "<winSavedGames>" => ("<savedgames>", 1),
        "<winPublic>" => {
            if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("documents")) {
                ("<publicdocs>", 2)
            } else {
                ("<publicdocs>", 1)
            }
        }
        "<winProgramData>" => ("<programdata>", 1),
        "<xdgData>" => ("<xdgdata>", 1),
        "<xdgConfig>" => ("<xdgconfig>", 1),
        "<home>" => {
            if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("documents"))
                && parts.get(2).is_some_and(|p| p.eq_ignore_ascii_case("my games"))
            {
                ("<mygames>", 3)
            } else if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("saved games")) {
                ("<savedgames>", 2)
            } else if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("library"))
                && parts
                    .get(2)
                    .is_some_and(|p| p.eq_ignore_ascii_case("application support"))
            {
                ("<macappsupport>", 3)
            } else {
                ("<home>", 1)
            }
        }
        "<base>" | "<game>" => ("<gamedir>", 1),
        "<root>" => {
            if parts.get(1).is_some_and(|p| p.eq_ignore_ascii_case("userdata")) {
                ("<steamcloud>", 2)
            } else {
                return None;
            }
        }
        _ => return None,
    };

    let mut out = Vec::with_capacity(parts.len());
    out.push(root_tok.to_string());
    for (seg_idx, seg) in parts[rest_start..].iter().enumerate() {
        let low = seg.to_lowercase();
        let norm = match low.as_str() {
            "<storeuserid>" if root_tok == "<steamcloud>" && seg_idx == 0 => "<numid>".to_string(),
            "<storeuserid>" | "<osusername>" => "<uid>".to_string(),
            s if s.starts_with('<') && s.ends_with('>') => "<uid>".to_string(),
            s if s.len() >= 15 && s.chars().all(|c| c.is_ascii_digit()) => "<uid>".to_string(),
            s if root_tok == "<steamcloud>" && out.len() == 2 && s.chars().all(|c| c.is_ascii_digit()) => {
                // Keep Steam appid literal in <steamcloud>/<numid>/<appid>/...
                s.to_string()
            }
            s => s.to_string(),
        };
        out.push(norm);
    }
    if out.len() < 2 {
        return None;
    }
    Some((out.join("/"), stripped_concrete_file))
}

fn canonical_lookup_key(cp: &CanonicalPath, install_rel: Option<&str>) -> String {
    if let Some(rel) = install_rel {
        return format!("<gamedir>/{rel}");
    }
    cp.canonical_str.clone()
}

impl CatalogBook {
    pub(crate) fn load(path: &Path, os_kind: u8) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("failed to read catalog {}: {e}", path.display()))?;
        let entries: Vec<CatalogEntryJson> = serde_json::from_str(&raw)
            .map_err(|e| format!("failed to parse catalog {}: {e}", path.display()))?;

        let mut book = CatalogBook {
            games_loaded: entries.len(),
            ..Default::default()
        };

        for e in entries {
            let meta = GameMeta {
                slug: e.slug.clone(),
            };

            if let Some(aid) = e.steam_app_id {
                book.by_appid.entry(aid).or_insert_with(|| meta.clone());
                book.by_slug_appids.entry(meta.slug.clone()).or_default().push(aid);
            }
            for aid in e.steam_extra_ids {
                book.by_appid.entry(aid).or_insert_with(|| meta.clone());
                book.by_slug_appids.entry(meta.slug.clone()).or_default().push(aid);
            }
            {
                let aliases = book.by_slug_aliases.entry(meta.slug.clone()).or_default();
                let dk = norm_key(&e.display_name);
                if !dk.is_empty() && !aliases.contains(&dk) {
                    aliases.push(dk);
                }
                for idir in &e.install_dirs {
                    let ik = norm_key(idir);
                    if !ik.is_empty() && !aliases.contains(&ik) {
                        aliases.push(ik);
                    }
                }
            }
            for idir in &e.install_dirs {
                let k = idir.trim().to_lowercase();
                if !k.is_empty() {
                    book.by_install_dir.entry(k).or_insert_with(|| meta.clone());
                }
            }
            for raw in [e.display_name.as_str(), e.slug.as_str()]
                .into_iter()
                .chain(e.install_dirs.iter().map(String::as_str))
            {
                let k = norm_key(raw);
                if k.len() < 4 || is_generic_name_key(&k) {
                    continue;
                }
                match book.by_title_key.get(&k) {
                    None => {
                        book.by_title_key.insert(k, Some(meta.clone()));
                    }
                    Some(Some(m)) if m.slug != meta.slug => {
                        book.by_title_key.insert(k, None);
                    }
                    _ => {}
                }
            }

            let insert_name = |map: &mut HashMap<String, Option<GameMeta>>, raw_name: &str, m: &GameMeta| {
                let k = norm_key(raw_name);
                if is_generic_name_key(&k) {
                    return;
                }
                map.entry(k)
                    .and_modify(|slot| {
                        if let Some(existing) = slot {
                            if existing.slug != m.slug {
                                *slot = None;
                            }
                        }
                    })
                    .or_insert_with(|| Some(m.clone()));
            };

            insert_name(&mut book.by_name_key, &e.slug, &meta);
            insert_name(&mut book.by_name_key, &e.display_name, &meta);

            // On Linux, Proton/Wine games use Windows paths, so load both Windows and Linux paths.
            let mut path_lists: Vec<&[CatalogPathItemJson]> = Vec::new();
            match os_kind {
                OS_WINDOWS => path_lists.push(&e.paths.windows),
                OS_LINUX => {
                    path_lists.push(&e.paths.linux);
                    path_lists.push(&e.paths.windows);
                }
                OS_MACOS => path_lists.push(&e.paths.mac),
                _ => {
                    path_lists.push(&e.paths.windows);
                    path_lists.push(&e.paths.linux);
                }
            }

            for list in path_lists {
                for item in list {
                    let Some((canon, is_single_file)) = normalize_catalog_template(&item.path) else {
                        continue;
                    };
                    if !is_single_file {
                        let tlist = book.by_slug_templates.entry(meta.slug.clone()).or_default();
                        if !tlist.contains(&canon) {
                            tlist.push(canon.clone());
                        }
                    }
                    let segs: Vec<&str> = canon.split('/').collect();
                    if canon.starts_with("<gamedir>/") {
                        // Game-relative templates must stay scoped to their own slug so
                        // `<gamedir>/game` from one title never flags another title's assets dir.
                        if !is_single_file {
                            book.by_gamedir_exact
                                .insert((meta.slug.clone(), canon.clone()));
                        }
                        for end in 2..segs.len() {
                            book.gamedir_ancestors
                                .insert((meta.slug.clone(), segs[..end].join("/")));
                        }
                        continue;
                    }

                    if !is_single_file {
                        book.by_exact_canon
                            .entry(canon.clone())
                            .or_insert_with(|| meta.clone());
                    }

                    // Register ancestor prefixes so the explorer knows a deeper catalog save exists.
                    for end in 2..segs.len() {
                        book.ancestor_prefixes.insert(segs[..end].join("/"));
                    }
                    // Also index non-generic segments under the root if unique.
                    for seg in segs.iter().skip(1) {
                        if !seg.starts_with('<') {
                            insert_name(&mut book.by_name_key, seg, &meta);
                        }
                    }
                }
            }
        }

        Ok(book)
    }

    fn is_ancestor(&self, lookup_key: &str, context_game: Option<&GameMeta>) -> bool {
        if lookup_key.starts_with("<gamedir>/") {
            return context_game.is_some_and(|m| {
                self.gamedir_ancestors
                    .contains(&(m.slug.clone(), lookup_key.to_string()))
            });
        }
        self.ancestor_prefixes.contains(lookup_key)
    }

    fn title_match(&self, raw: &str, allow_spans: bool) -> Option<GameMeta> {
        let full = norm_key(raw);
        if full.len() >= 4 {
            if let Some(Some(m)) = self.by_title_key.get(&full) {
                return Some(m.clone());
            }
        }
        if !allow_spans {
            return None;
        }
        // `Xbox Hollow Knight` -> `Hollow Knight`: the longest run of words that is a title.
        let words: Vec<String> = raw
            .split(|c: char| !c.is_alphanumeric())
            .map(norm_key)
            .filter(|w| !w.is_empty())
            .collect();
        let n = words.len();
        for len in (1..n).rev() {
            for st in 0..=n - len {
                let k: String = words[st..st + len].concat();
                if k.len() < 6 || is_generic_name_key(&k) {
                    continue;
                }
                if let Some(Some(m)) = self.by_title_key.get(&k) {
                    return Some(m.clone());
                }
            }
        }
        None
    }

    fn resolve_identity(&self, id: &PeekIdentity) -> PeekIdentityVerdict {
        let mut strong: Vec<GameMeta> = Vec::new();
        let mut weak: Vec<GameMeta> = Vec::new();
        for t in &id.mapped {
            if let Some(m) = self.title_match(t, true) {
                strong.push(m);
            }
        }
        for t in &id.fields {
            // A one-word `name` such as `python` or `Edge` is everywhere; only a distinctive
            // full title may name a folder.
            let distinctive = norm_key(t).len() >= 8 || t.split_whitespace().count() >= 2;
            if distinctive {
                if let Some(m) = self.title_match(t, false) {
                    weak.push(m);
                }
            }
        }
        for aid in &id.appids {
            if let Some(m) = self.by_appid.get(aid) {
                weak.push(m.clone());
            }
        }
        let slugs: HashSet<&str> = strong.iter().chain(weak.iter()).map(|m| m.slug.as_str()).collect();
        if slugs.len() >= 2 {
            return PeekIdentityVerdict::Listing;
        }
        if let Some(m) = strong.into_iter().next() {
            return PeekIdentityVerdict::Strong(m);
        }
        if let Some(m) = weak.into_iter().next() {
            return PeekIdentityVerdict::Weak(m);
        }
        PeekIdentityVerdict::Nothing
    }

    fn lookup(
        &self,
        cp: &CanonicalPath,
        lookup_key: &str,
        context_appid: Option<u64>,
        context_game: Option<&GameMeta>,
    ) -> CatalogMatch {
        if lookup_key.starts_with("<gamedir>/") {
            if let Some(meta) = context_game {
                let exact = self
                    .by_gamedir_exact
                    .contains(&(meta.slug.clone(), lookup_key.to_string()));
                return CatalogMatch {
                    slug: meta.slug.clone(),
                    is_exact: exact,
                    from_catalog: true,
                    is_strong_catalog: true,
                };
            }
        }
        if let Some(meta) = self.by_exact_canon.get(lookup_key) {
            return CatalogMatch {
                slug: meta.slug.clone(),
                is_exact: true,
                from_catalog: true,
                is_strong_catalog: true,
            };
        }
        // Check Steam Cloud appid at position 1 (supports 2-3 digit Valve appids like 550 L4D2, 400 Portal)
        // and 4-8 digit appids inside wrapper paths.
        if cp.root_kind == ROOT_STEAMCLOUD {
            if let Some(seg) = cp.raw_segments.get(1) {
                if seg.len() >= 2 && seg.len() <= 8 && seg.chars().all(|c| c.is_ascii_digit()) {
                    if let Ok(aid) = seg.parse::<u64>() {
                        if let Some(meta) = self.by_appid.get(&aid) {
                            return CatalogMatch {
                                slug: meta.slug.clone(),
                                is_exact: false,
                                from_catalog: true,
                                is_strong_catalog: true,
                            };
                        }
                    }
                }
            }
        }
        for seg in &cp.raw_segments {
            if seg.len() >= 4 && seg.len() <= 8 && seg.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(aid) = seg.parse::<u64>() {
                    if let Some(meta) = self.by_appid.get(&aid) {
                        return CatalogMatch {
                            slug: meta.slug.clone(),
                            is_exact: false,
                            from_catalog: true,
                            is_strong_catalog: true,
                        };
                    }
                }
            }
        }
        if let Some(aid) = context_appid {
            if let Some(meta) = self.by_appid.get(&aid) {
                return CatalogMatch {
                    slug: meta.slug.clone(),
                    is_exact: false,
                    from_catalog: true,
                    is_strong_catalog: true,
                };
            }
        }
        if let Some(meta) = context_game {
            return CatalogMatch {
                slug: meta.slug.clone(),
                is_exact: false,
                from_catalog: true,
                is_strong_catalog: true,
            };
        }
        // Reverse scan of segments against unique catalog names/aliases (weak hint only).
        for seg in cp.raw_segments.iter().rev() {
            let k = norm_key(seg);
            if let Some(Some(meta)) = self.by_name_key.get(&k) {
                return CatalogMatch {
                    slug: meta.slug.clone(),
                    is_exact: false,
                    from_catalog: true,
                    is_strong_catalog: false,
                };
            }
        }

        let derived = derive_slug_from_canon(cp);
        CatalogMatch {
            slug: derived,
            is_exact: false,
            from_catalog: false,
            is_strong_catalog: false,
        }
    }
}

fn derive_slug_from_canon(cp: &CanonicalPath) -> String {
    cp.segments
        .iter()
        .rev()
        .find(|s| {
            !matches!(
                s.as_str(),
                "<uid>"
                    | "<guid>"
                    | "<numid>"
                    | "save"
                    | "saves"
                    | "savegames"
                    | "savegame"
                    | "save games"
                    | "saved"
                    | "savedata"
                    | "remote"
                    | "autosave"
                    | "profiles"
                    | "config"
                    | "storage"
                    | "main"
            )
        })
        .cloned()
        .unwrap_or_else(|| "unknown".to_string())
}

// ---- root discovery (Linux / Windows / macOS)

#[derive(Debug, Clone)]
struct ExploreRoot {
    path: PathBuf,
    dangerous: bool,
    context_appid: Option<u64>,
    context_game: Option<GameMeta>,
    install_root: Option<PathBuf>,
}

pub(crate) fn default_catalog_paths() -> Vec<PathBuf> {
    let mut out = Vec::new();
    if cfg!(target_os = "windows") {
        if let Ok(local) = env::var("LOCALAPPDATA") {
            out.push(PathBuf::from(&local).join("hoard").join("hoard").join("cache").join("ludusavi-catalog.json"));
            out.push(PathBuf::from(&local).join("hoard").join("cache").join("ludusavi-catalog.json"));
            out.push(PathBuf::from(&local).join("hoard").join("ludusavi-catalog.json"));
        }
        if let Ok(roam) = env::var("APPDATA") {
            out.push(PathBuf::from(&roam).join("hoard").join("hoard").join("cache").join("ludusavi-catalog.json"));
            out.push(PathBuf::from(&roam).join("hoard").join("ludusavi-catalog.json"));
        }
    } else if cfg!(target_os = "macos") {
        // Hoard writes the catalog under the OS cache dir, which on macOS is
        // `~/Library/Caches`, not `~/.cache`.
        if let Ok(home) = env::var("HOME") {
            out.push(PathBuf::from(&home).join("Library/Caches/hoard/ludusavi-catalog.json"));
            out.push(PathBuf::from(&home).join(".cache/hoard/ludusavi-catalog.json"));
        }
    } else {
        if let Ok(xdg) = env::var("XDG_CACHE_HOME") {
            out.push(PathBuf::from(&xdg).join("hoard/ludusavi-catalog.json"));
        }
        if let Ok(home) = env::var("HOME") {
            out.push(PathBuf::from(&home).join(".cache/hoard/ludusavi-catalog.json"));
        }
    }
    out
}

fn parse_steam_library_paths(vdf_path: &Path) -> Vec<PathBuf> {
    let Ok(txt) = fs::read_to_string(vdf_path) else {
        return Vec::new();
    };
    let mut libs = Vec::new();
    for line in txt.lines() {
        let trimmed = line.trim();
        let parts: Vec<&str> = trimmed.split('"').collect();
        if parts.len() >= 4 && parts[1].eq_ignore_ascii_case("path") {
            let p = PathBuf::from(parts[3].replace("\\\\", "\\"));
            if p.is_dir() && !libs.contains(&p) {
                libs.push(p);
            }
        }
    }
    libs
}

fn push_if_dir(roots: &mut Vec<ExploreRoot>, seen: &mut HashSet<PathBuf>, r: ExploreRoot) {
    if !r.path.is_dir() {
        return;
    }
    let key = fs::canonicalize(&r.path).unwrap_or_else(|_| r.path.clone());
    if seen.insert(key) {
        roots.push(r);
    }
}

fn discover_roots(os_kind: u8, book: &CatalogBook) -> Vec<ExploreRoot> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();

    if os_kind == OS_WINDOWS {
        let profile = env::var("USERPROFILE").ok().map(PathBuf::from);
        let appdata = env::var("APPDATA").ok().map(PathBuf::from);
        let local = env::var("LOCALAPPDATA").ok().map(PathBuf::from);

        if let Some(ref home) = profile {
            add_windows_profile_roots(home, &mut roots, &mut seen);
        }
        if let Some(ref ad) = appdata {
            push_if_dir(&mut roots, &mut seen, ExploreRoot {
                path: ad.clone(),
                dangerous: false,
                context_appid: None,
                context_game: None,
                install_root: None,
            });
        }
        if let Some(ref ld) = local {
            push_if_dir(&mut roots, &mut seen, ExploreRoot {
                path: ld.clone(),
                dangerous: false,
                context_appid: None,
                context_game: None,
                install_root: None,
            });
        }
        push_if_dir(&mut roots, &mut seen, ExploreRoot {
            path: PathBuf::from(r"C:\Users\Public\Documents\Steam"),
            dangerous: false,
            context_appid: None,
            context_game: None,
            install_root: None,
        });

        let steam_bases = [
            PathBuf::from(r"C:\Program Files (x86)\Steam"),
            PathBuf::from(r"C:\Program Files\Steam"),
        ];
        let mut steam_libs = Vec::new();
        for sb in &steam_bases {
            if sb.is_dir() {
                let ud = sb.join("userdata");
                if let Ok(rd) = fs::read_dir(&ud) {
                    for e in rd.flatten() {
                        if e.file_type().is_ok_and(|t| t.is_dir()) {
                            push_if_dir(&mut roots, &mut seen, ExploreRoot {
                                path: e.path(),
                                dangerous: false,
                                context_appid: None,
                                context_game: None,
                                install_root: None,
                            });
                        }
                    }
                }
                for lib in parse_steam_library_paths(&sb.join("steamapps").join("libraryfolders.vdf")) {
                    if !steam_libs.contains(&lib) {
                        steam_libs.push(lib);
                    }
                }
                if !steam_libs.contains(sb) {
                    steam_libs.push(sb.clone());
                }
            }
        }
        for lib in steam_libs {
            let common = lib.join("steamapps").join("common");
            if let Ok(rd) = fs::read_dir(&common) {
                for e in rd.flatten().take(200) {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        let p = e.path();
                        let name = e.file_name().to_string_lossy().to_string();
                        let meta = book.by_install_dir.get(&name.to_lowercase()).cloned();
                        push_if_dir(&mut roots, &mut seen, ExploreRoot {
                            path: p.clone(),
                            dangerous: true,
                            context_appid: None,
                            context_game: meta,
                            install_root: Some(p),
                        });
                    }
                }
            }
        }
    } else if os_kind == OS_LINUX {
        let home = env::var("HOME").ok().map(PathBuf::from);
        if let Some(ref h) = home {
            let xdg_data = env::var("XDG_DATA_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| h.join(".local/share"));
            let xdg_cfg = env::var("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|_| h.join(".config"));
            add_linux_home_roots(h, xdg_data, xdg_cfg, book, &mut roots, &mut seen);
        }
    } else if os_kind == OS_MACOS {
        if let Ok(home) = env::var("HOME") {
            add_macos_home_roots(&PathBuf::from(home), book, &mut roots, &mut seen);
        }
    }

    roots
}

fn discover_sandbox_roots(sandbox: &Path, os_kind: u8, book: &CatalogBook) -> Vec<ExploreRoot> {
    let mut roots = Vec::new();
    let mut seen = HashSet::new();

    if os_kind == OS_WINDOWS {
        let users_dir = sandbox.join("Users");
        if let Ok(rd) = fs::read_dir(&users_dir) {
            for ue in rd.flatten() {
                if !ue.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let uname = ue.file_name().to_string_lossy().to_lowercase();
                let upath = ue.path();
                if uname == "public" {
                    push_if_dir(&mut roots, &mut seen, ExploreRoot {
                        path: upath.join("Documents").join("Steam"),
                        dangerous: false,
                        context_appid: None,
                        context_game: None,
                        install_root: None,
                    });
                    continue;
                }
                add_windows_profile_roots(&upath, &mut roots, &mut seen);
                for sub in ["AppData/Roaming", "AppData/Local"] {
                    push_if_dir(&mut roots, &mut seen, ExploreRoot {
                        path: upath.join(sub),
                        dangerous: false,
                        context_appid: None,
                        context_game: None,
                        install_root: None,
                    });
                }
            }
        }

        for steam_rel in [
            "Program Files (x86)/Steam",
            "Program Files/Steam",
            "SteamLibrary",
            "SteamLibrary2",
        ] {
            let sb = sandbox.join(steam_rel);
            if !sb.is_dir() {
                continue;
            }
            let ud = sb.join("userdata");
            if let Ok(rd) = fs::read_dir(&ud) {
                for e in rd.flatten() {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        push_if_dir(&mut roots, &mut seen, ExploreRoot {
                            path: e.path(),
                            dangerous: false,
                            context_appid: None,
                            context_game: None,
                            install_root: None,
                        });
                    }
                }
            }
            let common = sb.join("steamapps").join("common");
            if let Ok(rd) = fs::read_dir(&common) {
                for e in rd.flatten().take(200) {
                    if e.file_type().is_ok_and(|t| t.is_dir()) {
                        let p = e.path();
                        let name = e.file_name().to_string_lossy().to_string();
                        let meta = book.by_install_dir.get(&name.to_lowercase()).cloned();
                        push_if_dir(&mut roots, &mut seen, ExploreRoot {
                            path: p.clone(),
                            dangerous: true,
                            context_appid: None,
                            context_game: meta,
                            install_root: Some(p),
                        });
                    }
                }
            }
        }
    } else if os_kind == OS_LINUX {
        let home_dir = sandbox.join("home");
        if let Ok(rd) = fs::read_dir(&home_dir) {
            for ue in rd.flatten() {
                if !ue.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let h = ue.path();
                add_linux_home_roots(
                    &h,
                    h.join(".local/share"),
                    h.join(".config"),
                    book,
                    &mut roots,
                    &mut seen,
                );
            }
        }
    } else if os_kind == OS_MACOS {
        let users_dir = sandbox.join("Users");
        if let Ok(rd) = fs::read_dir(&users_dir) {
            for ue in rd.flatten() {
                if ue.file_type().is_ok_and(|t| t.is_dir()) {
                    add_macos_home_roots(&ue.path(), book, &mut roots, &mut seen);
                }
            }
        }
    }

    roots
}

fn add_windows_profile_roots(
    home: &Path,
    roots: &mut Vec<ExploreRoot>,
    seen: &mut HashSet<PathBuf>,
) {
    for sg in ["Saved Games", "Juegos guardados", "Gespeicherte Spiele"] {
        push_if_dir(roots, seen, ExploreRoot {
            path: home.join(sg),
            dangerous: false,
            context_appid: None,
            context_game: None,
            install_root: None,
        });
    }
    for doc in ["Documents", "Documentos", "Dokumente", "Mes documents", "Documenti"] {
        push_if_dir(roots, seen, ExploreRoot {
            path: home.join(doc).join("My Games"),
            dangerous: false,
            context_appid: None,
            context_game: None,
            install_root: None,
        });
        push_if_dir(roots, seen, ExploreRoot {
            path: home.join(doc),
            dangerous: true,
            context_appid: None,
            context_game: None,
            install_root: None,
        });
    }
    push_if_dir(roots, seen, ExploreRoot {
        path: home.join("Games"),
        dangerous: false,
        context_appid: None,
        context_game: None,
        install_root: None,
    });
    push_if_dir(roots, seen, ExploreRoot {
        path: home.join("AppData").join("LocalLow"),
        dangerous: false,
        context_appid: None,
        context_game: None,
        install_root: None,
    });
}

fn scan_wine_prefix_collection(
    parent: &Path,
    book: &CatalogBook,
    roots: &mut Vec<ExploreRoot>,
    seen: &mut HashSet<PathBuf>,
) {
    let Ok(rd) = fs::read_dir(parent) else { return };
    for e in rd.flatten().take(128) {
        if !e.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let p = e.path();
        if p.join("drive_c/users").is_dir() {
            add_wine_prefix_roots(&p, None, book, roots, seen);
        } else if p.join("pfx/drive_c/users").is_dir() {
            add_wine_prefix_roots(&p.join("pfx"), None, book, roots, seen);
        }
    }
}

fn add_linux_home_roots(
    h: &Path,
    xdg_data: PathBuf,
    xdg_cfg: PathBuf,
    book: &CatalogBook,
    roots: &mut Vec<ExploreRoot>,
    seen: &mut HashSet<PathBuf>,
) {
    for sub in ["Saved Games", "Documents/My Games", ".renpy"] {
        push_if_dir(roots, seen, ExploreRoot {
            path: h.join(sub),
            dangerous: false,
            context_appid: None,
            context_game: None,
            install_root: None,
        });
    }
    push_if_dir(roots, seen, ExploreRoot {
        path: xdg_data.clone(),
        dangerous: false,
        context_appid: None,
        context_game: None,
        install_root: None,
    });
    push_if_dir(roots, seen, ExploreRoot {
        path: xdg_cfg,
        dangerous: false,
        context_appid: None,
        context_game: None,
        install_root: None,
    });

    // Generic Wine prefixes (~/.wine, ~/.wine64), Heroic, Lutris, and Bottles (native + Flatpak).
    for wp in [h.join(".wine"), h.join(".wine64")] {
        add_wine_prefix_roots(&wp, None, book, roots, seen);
    }
    for prefix_hub in [
        h.join("Games/Heroic/Prefixes"),
        h.join("Games/Heroic/Prefixes/default"),
        h.join(".var/app/com.heroicgameslauncher.hgl/Games/Heroic/Prefixes"),
        h.join("Games"),
        h.join("Wine"),
        xdg_data.join("bottles/bottles"),
        h.join(".var/app/com.usebottles.bottles/data/bottles/bottles"),
    ] {
        scan_wine_prefix_collection(&prefix_hub, book, roots, seen);
    }

    // Native Flatpak game XDG sandboxes (`~/.var/app/<app-id>/{data,config}`) on Fedora, Arch, Bazzite, SteamOS.
    let flatpak_apps = h.join(".var/app");
    if let Ok(rd) = fs::read_dir(&flatpak_apps) {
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
            for sub in ["data", "config"] {
                push_if_dir(roots, seen, ExploreRoot {
                    path: e.path().join(sub),
                    dangerous: false,
                    context_appid: None,
                    context_game: None,
                    install_root: None,
                });
            }
        }
    }

    // Steam libraries across Debian/Ubuntu, Arch, Fedora, SteamOS, Flatpak, and Snap.
    let steam_candidates = [
        h.join(".steam/steam"),
        h.join(".local/share/Steam"),
        h.join(".var/app/com.valvesoftware.Steam/.local/share/Steam"),
        h.join(".var/app/com.valvesoftware.Steam/.steam/steam"),
        h.join("snap/steam/common/.local/share/Steam"),
    ];
    let mut steam_libs = Vec::new();
    for sb in &steam_candidates {
        if !sb.is_dir() {
            continue;
        }
        let ud = sb.join("userdata");
        if let Ok(rd) = fs::read_dir(&ud) {
            for e in rd.flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    push_if_dir(roots, seen, ExploreRoot {
                        path: e.path(),
                        dangerous: false,
                        context_appid: None,
                        context_game: None,
                        install_root: None,
                    });
                }
            }
        }
        for lib in parse_steam_library_paths(&sb.join("steamapps/libraryfolders.vdf")) {
            if !steam_libs.contains(&lib) {
                steam_libs.push(lib);
            }
        }
        if !steam_libs.contains(sb) {
            steam_libs.push(sb.clone());
        }
    }

    for lib in steam_libs {
        let compat = lib.join("steamapps/compatdata");
        if let Ok(rd) = fs::read_dir(&compat) {
            for e in rd.flatten().take(200) {
                if !e.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let name = e.file_name().to_string_lossy().to_string();
                let aid = name.parse::<u64>().ok();
                add_wine_prefix_roots(&e.path().join("pfx"), aid, book, roots, seen);
            }
        }
        let common = lib.join("steamapps/common");
        if let Ok(rd) = fs::read_dir(&common) {
            for e in rd.flatten().take(200) {
                if !e.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let name = e.file_name().to_string_lossy().to_string();
                let low = name.to_lowercase();
                if low.starts_with("proton")
                    || low.starts_with("steamlinuxruntime")
                    || low.contains("steamworks")
                {
                    continue;
                }
                let p = e.path();
                let meta = book.by_install_dir.get(&low).cloned();
                push_if_dir(roots, seen, ExploreRoot {
                    path: p.clone(),
                    dangerous: true,
                    context_appid: None,
                    context_game: meta,
                    install_root: Some(p),
                });
            }
        }
    }
}

fn add_macos_home_roots(
    h: &Path,
    book: &CatalogBook,
    roots: &mut Vec<ExploreRoot>,
    seen: &mut HashSet<PathBuf>,
) {
    for (sub, dangerous) in [
        ("Saved Games", false),
        ("Documents/My Games", false),
        ("Library/Application Support", false),
        // Ren'Py keeps every game's saves here on macOS, outside Application Support.
        ("Library/RenPy", false),
        ("Documents", true),
    ] {
        push_if_dir(roots, seen, ExploreRoot {
            path: h.join(sub),
            dangerous,
            context_appid: None,
            context_game: None,
            install_root: None,
        });
    }

    // Sandboxed Mac App Store / indie containers (`~/Library/Containers/<bundle>/Data/Library/Application Support`).
    let containers = h.join("Library/Containers");
    if let Ok(rd) = fs::read_dir(&containers) {
        for e in rd.flatten().take(200) {
            if !e.file_type().is_ok_and(|t| t.is_dir()) {
                continue;
            }
            let cname = e.file_name().to_string_lossy().to_lowercase();
            if cname.starts_with("com.apple.") {
                continue;
            }
            push_if_dir(roots, seen, ExploreRoot {
                path: e.path().join("Data/Library/Application Support"),
                dangerous: false,
                context_appid: None,
                context_game: None,
                install_root: None,
            });
        }
    }

    // Steam on macOS (`~/Library/Application Support/Steam/{userdata, steamapps/common}`).
    let steam = h.join("Library/Application Support/Steam");
    if steam.is_dir() {
        let ud = steam.join("userdata");
        if let Ok(rd) = fs::read_dir(&ud) {
            for e in rd.flatten() {
                if e.file_type().is_ok_and(|t| t.is_dir()) {
                    push_if_dir(roots, seen, ExploreRoot {
                        path: e.path(),
                        dangerous: false,
                        context_appid: None,
                        context_game: None,
                        install_root: None,
                    });
                }
            }
        }
        let common = steam.join("steamapps/common");
        if let Ok(rd) = fs::read_dir(&common) {
            for e in rd.flatten().take(200) {
                if !e.file_type().is_ok_and(|t| t.is_dir()) {
                    continue;
                }
                let name = e.file_name().to_string_lossy().to_string();
                let low = name.to_lowercase();
                if low.starts_with("steamworks") || low.starts_with("proton") {
                    continue;
                }
                let p = e.path();
                let meta = book.by_install_dir.get(&low).cloned();
                push_if_dir(roots, seen, ExploreRoot {
                    path: p.clone(),
                    dangerous: true,
                    context_appid: None,
                    context_game: meta,
                    install_root: Some(p),
                });
            }
        }
    }
}

fn add_wine_prefix_roots(
    prefix: &Path,
    appid: Option<u64>,
    book: &CatalogBook,
    roots: &mut Vec<ExploreRoot>,
    seen: &mut HashSet<PathBuf>,
) {
    let users_dir = prefix.join("drive_c/users");
    let Ok(rd) = fs::read_dir(&users_dir) else {
        return;
    };
    let meta = appid.and_then(|id| book.by_appid.get(&id).cloned());
    for ue in rd.flatten() {
        if !ue.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let uname = ue.file_name().to_string_lossy().to_string();
        let ulow = uname.to_lowercase();
        let upath = ue.path();
        if ulow == "public" {
            push_if_dir(roots, seen, ExploreRoot {
                path: upath.join("Documents/Steam"),
                dangerous: false,
                context_appid: appid,
                context_game: meta.clone(),
                install_root: None,
            });
            continue;
        }
        for sub in [
            "Saved Games",
            "Documents/My Games",
            "AppData/Roaming",
            "AppData/Local",
            "AppData/LocalLow",
        ] {
            push_if_dir(roots, seen, ExploreRoot {
                path: upath.join(sub),
                dangerous: false,
                context_appid: appid,
                context_game: meta.clone(),
                install_root: None,
            });
        }
    }
}

// ---- file-header peek (effort level 3, ambiguous REVIEW only)

// ---- adaptive explorer (driven by model's native 4-way ExplorerAction + p_descend)

#[derive(Debug, Clone)]
pub(crate) struct ExploreFinding {
    pub(crate) path: PathBuf,
    pub(crate) virtual_path: String,
    pub(crate) canonical_path: String,
    pub(crate) slug: String,
    pub(crate) from_catalog: bool,
    pub(crate) is_catalog_exact: bool,
    pub(crate) dangerous_zone: bool,
    pub(crate) leaf_is_save_named: bool,
    pub(crate) depth: usize,
    pub(crate) decision: Decision,
    pub(crate) p_route: f32,
    pub(crate) p_full: Option<f32>,
    pub(crate) hard_guard: Option<&'static str>,
    pub(crate) peek_tag: Option<String>,
    pub(crate) peek_names: Vec<String>,
    pub(crate) discard_reason: Option<&'static str>,
    pub(crate) files: usize,
    pub(crate) subdirs: usize,
    pub(crate) total_bytes: u64,
}

#[derive(Debug, Default)]
struct ExploreStats {
    visited_total: usize,
    visited_by_depth: [usize; 10],
    max_depth_reached: usize,
    depth1_pruned: usize,
    depth1_descended: usize,
    descend_containers: usize,
    rejected: usize,
    nested_tracks_deduped: usize,
    files_peeked: usize,
    dirs_peeked: usize,
    peek_changed_decision: usize,
    disk_us: f64,
    ai_cpu_us: f64,
    peek_us: f64,
}

fn should_skip_system_trap(name_low: &str) -> bool {
    matches!(
        name_low,
        ".git"
            | ".hg"
            | ".svn"
            | ".gitignore"
            | ".github"
            | ".vscode"
            | ".idea"
            | ".sentry-native"
            | "node_modules"
            | ".venv"
            | "__pycache__"
            | "$recycle.bin"
    )
}

fn is_emulator_path(cp: &CanonicalPath) -> bool {
    const EMU_PARENTS: &[&str] = &[
        "rpcs3", "pcsx2", "duckstation", "shadps4", "vita3k", "ppsspp", "dolphin-emu",
        "dolphin emulator", "cemu", "ryujinx", "yuzu", "eden", "suyu", "citron", "sudachi",
        "citra", "citra-emu", "azahar", "xemu", "flycast", "retroarch", "mgba", "melonds",
        "project64",
    ];
    cp.segments.iter().any(|s| EMU_PARENTS.contains(&s.as_str()))
}

/// Open-world positive game proof gate: inside mixed OS folders (AppData, Documents, .config,
/// .local/share), require at least one concrete proof that a directory belongs to a game before
/// surfacing it as TRACK or REVIEW. Dedicated game roots (My Games, Saved Games, Steam Cloud,
/// game install dirs, Wine/Proton prefixes, emulators) already satisfy this.
fn has_positive_game_proof(
    cp: &CanonicalPath,
    cat_match: &CatalogMatch,
    disk: &DiskFeatures,
) -> bool {
    if matches!(
        cp.root_kind,
        ROOT_MYGAMES | ROOT_SAVEDGAMES | ROOT_STEAMCLOUD | ROOT_EMUCLOUD | ROOT_GAMEDIR
    ) || cp.is_wine_prefix
        || is_emulator_path(cp)
    {
        return true;
    }
    if cat_match.is_strong_catalog {
        return true;
    }
    if disk.leaf_is_save_named {
        return true;
    }
    // Path contains a save-named ancestor with files (e.g. `Saves/Career`, `Saved/SaveGames/slot0`).
    let has_save_parent = cp.segments.iter().any(|s| {
        matches!(
            s.as_str(),
            "save" | "saves" | "savegame" | "savegames" | "save games" | "savedata"
                | "savedarkslocal" | "save_games" | "partidas" | "sauvegardes" | "spielstaende"
        )
    });
    if has_save_parent {
        return true;
    }
    // Unmistakable save extensions, rotating saves, positive save peek, process correlation,
    // or Unity engine `Player.log` alongside game data.
    if disk.values[6] > 0.0
        || disk.values[7] > 0.5
        || disk.values[18] > 0.5
        || disk.values[15] > 0.0
        || disk.has_unity_log
    {
        return true;
    }
    false
}

fn is_install_child_plausible(name_low: &str) -> bool {
    // Inside a game install root, skip obvious multi-GB asset/binary subtrees.
    if matches!(
        name_low,
        "bin"
            | "binaries"
            | "engine"
            | "content"
            | "assets"
            | "audio"
            | "sound"
            | "sounds"
            | "music"
            | "movies"
            | "video"
            | "videos"
            | "textures"
            | "shaders"
            | "locales"
            | "localization"
            | "redist"
            | "_commonredist"
            | "directx"
            | "vcredist"
            | "dotnet"
            | "mono"
            | "monobleedingedge"
            | "easyanticheat"
            | "battleye"
            | "licenses"
            | "renpy"
            | "lib"
            | "plugins"
            | "mods"
            | "setup"
            | "editor"
            | "asseteditor"
            | "bepinex"
            | "fonts"
    ) || name_low.ends_with("_data") || name_low.ends_with(".app")
    {
        return false;
    }
    true
}

fn decide_descend(
    depth: usize,
    out: &TriageOutput,
    disk: &DiskFeatures,
    is_catalog_ancestor: bool,
    dangerous_zone: bool,
) -> bool {
    if depth >= SAFETY_MAX_DEPTH || disk.subdirs == 0 {
        return false;
    }
    // Catalog reference book says a known save path lives deeper inside this branch.
    if is_catalog_ancestor {
        return true;
    }
    // Inside a game install root, allow descending 1-2 steps to find game/saves or ShooterGame/Saved.
    if out.used_hard_guard == Some("install_or_prefix_folder") {
        return dangerous_zone && depth <= 2;
    }
    // Trust Model 3's learned ExplorerAction::Descend, with depth as a soft recommendation:
    // the deeper the branch, the higher `p_descend` must be unless an explicit save-subdir clue fired.
    if out.explorer_action == ExplorerAction::Descend {
        if disk.values[16] > 0.5
            || matches!(
                out.used_hard_guard,
                Some(
                    "has_more_specific_save_subdir"
                        | "wrapper_container_root"
                        | "emulator_container_root"
                )
            )
        {
            return true;
        }
        let pd = out.p_descend.unwrap_or(0.0);
        return match depth {
            1..=2 => true,
            3..=4 => pd >= 0.45,
            _ => pd >= 0.72,
        };
    }
    // Never zero-effort on uncertain depth-1 leaves with subdirs: allow a level-2 look if `p_descend` is non-trivial.
    if depth == 1 && out.explorer_action == ExplorerAction::Review && out.p_descend.unwrap_or(0.0) >= 0.20 {
        return true;
    }
    false
}

struct Explorer<'a> {
    model: &'a TriageModel,
    book: &'a CatalogBook,
    os_kind: u8,
    sandbox_root: Option<PathBuf>,
    visited_paths: HashSet<PathBuf>,
    findings: Vec<ExploreFinding>,
    discarded: Vec<ExploreFinding>,
    /// Every folder the walk evaluated, only with `--all`.
    visited_log: Option<Vec<VisitedRowJson>>,
    stats: ExploreStats,
}

impl<'a> Explorer<'a> {
    fn virtual_path(&self, path: &Path) -> String {
        if let Some(ref sb) = self.sandbox_root {
            if let Ok(rel) = path.strip_prefix(sb) {
                let rel_s = rel.to_string_lossy();
                return if self.os_kind == OS_WINDOWS {
                    format!("C:\\{}", rel_s.replace('/', "\\"))
                } else {
                    format!("/{}", rel_s.replace('\\', "/"))
                };
            }
        }
        path.to_string_lossy().to_string()
    }

    fn walk_root(&mut self, root: &ExploreRoot) {
        self.walk_children(&root.path, root, 1);
    }

    fn walk_children(&mut self, dir: &Path, root: &ExploreRoot, depth: usize) {
        if self.stats.visited_total >= MAX_TOTAL_VISITS {
            return;
        }
        let Ok(rd) = fs::read_dir(dir) else {
            return;
        };
        let cap = if depth == 1 {
            MAX_CHILDREN_DEPTH1
        } else {
            MAX_CHILDREN_DEEP
        };

        for entry in rd.flatten().take(cap) {
            if self.stats.visited_total >= MAX_TOTAL_VISITS {
                break;
            }
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() || !ft.is_dir() {
                continue;
            }
            let name_os = entry.file_name();
            let name_low = name_os.to_string_lossy().to_lowercase();
            if should_skip_system_trap(&name_low) {
                continue;
            }
            // Inside Steam `userdata/<uid>/<appid>/`, skip `ac` (Steam Auto-Cloud internal staging mirror).
            if depth == 2 && name_low == "ac" && dir.parent().and_then(|p| p.parent()).and_then(|p| p.file_name()).is_some_and(|n| n.eq_ignore_ascii_case("userdata")) {
                continue;
            }
            // In Documents (dangerous), skip My Games here since it has its own clean root.
            if root.dangerous && root.install_root.is_none() && depth == 1 && name_low == "my games" {
                continue;
            }
            // On macOS, Steam under Library/Application Support has its own dedicated roots.
            if self.os_kind == OS_MACOS
                && depth == 1
                && name_low == "steam"
                && dir.file_name().is_some_and(|n| n.eq_ignore_ascii_case("Application Support"))
            {
                continue;
            }
            if root.install_root.is_some() && !is_install_child_plausible(&name_low) {
                continue;
            }

            let path = entry.path();
            if !self.visited_paths.insert(path.clone()) {
                continue;
            }

            let install_rel = root.install_root.as_ref().and_then(|ir| {
                path.strip_prefix(ir)
                    .ok()
                    .map(|rel| rel.to_string_lossy().replace('\\', "/").to_lowercase())
            });

            // Minimum effort (never zero): inspect disk features + evaluate model.
            let td0 = Instant::now();
            let Some(mut disk) = scan_disk_features(&path, 0) else {
                continue;
            };
            self.stats.disk_us += td0.elapsed().as_secs_f64() * 1e6;

            let tc0 = Instant::now();
            let vpath = self.virtual_path(&path);
            let cp = canonicalize_path(&vpath);
            let lookup_key = canonical_lookup_key(&cp, install_rel.as_deref());
            let is_anc = self
                .book
                .is_ancestor(&lookup_key, root.context_game.as_ref());

            // Inside Windows `AppData\Local\Packages`, only inspect UWP packages that either hold
            // an Xbox/Store save container (`SystemAppData\wgs`) or match a catalog game.
            if cp.root_kind == ROOT_LOCALAPPDATA
                && cp.segments.len() == 2
                && cp.segments[0] == "packages"
                && !is_anc
                && !path.join("SystemAppData").join("wgs").is_dir()
            {
                continue;
            }
            // Outside game install dirs, never treat source-code repositories as game save containers.
            if root.install_root.is_none() && disk.has_code_repo_marker {
                continue;
            }

            let mut cat_match = self.book.lookup(
                &cp,
                &lookup_key,
                root.context_appid,
                root.context_game.as_ref(),
            );

            let mut ctx = CatalogContext::empty(self.os_kind);
            // Never fabricate `slug = folder_name` for unlisted folders; only pass a slug when
            // backed by a real catalog/install match so `slug_path_overlap` cannot be spoofed.
            ctx.slug = if cat_match.from_catalog {
                Some(cat_match.slug.clone())
            } else {
                None
            };
            ctx.in_dangerous_zone = if root.dangerous { 1.0 } else { 0.0 };
            if cat_match.is_exact {
                ctx.is_catalog_exact = 1.0;
                ctx.catalog_confidence = 1.0;
            } else {
                ctx.is_catalog_exact = 0.0;
            }

            let mut out = self.model.triage(&cp, &ctx, Some(&disk));
            self.stats.ai_cpu_us += tc0.elapsed().as_secs_f64() * 1e6;

            // Effort level 3: selective multi-file 4 KB peek across TRACK, REVIEW, and soft REJECT.
            // - REVIEW: always inspect up to 24 diverse files to resolve ambiguity.
            // - TRACK: verify risky uncataloged/non-save-named dirs (never demoting opaque binary saves).
            // - REJECT: rescue near-miss or game-root/catalog/save-named dirs when concrete save headers exist.
            let should_peek = disk.files > 0
                && !is_dangerous_root_canon(&cp)
                && (out.used_hard_guard.is_none()
                    || out.used_hard_guard == Some("dangerous_zone_tends_review"))
                && match out.explorer_action {
                    ExplorerAction::Review => true,
                    ExplorerAction::Track => {
                        !cat_match.is_exact
                            && (!disk.leaf_is_save_named || root.dangerous || !cat_match.from_catalog)
                    }
                    ExplorerAction::Reject => {
                        !disk.has_code_repo_marker
                            && ((out.p_full.unwrap_or(out.p_route) >= 0.03 && out.p_route >= 0.30)
                                || cat_match.from_catalog
                                || disk.leaf_is_save_named
                                || matches!(
                                    cp.root_kind,
                                    ROOT_SAVEDGAMES | ROOT_MYGAMES | ROOT_STEAMCLOUD | ROOT_EMUCLOUD
                                ))
                    }
                    ExplorerAction::Descend => false,
                };
            // An unlisted save-named TRACK is read only to name it (`launcher/<id>/saves`):
            // its own verdict stays, since a `saves` folder full of JSON reads like config.
            let identity_only = should_peek
                && out.explorer_action == ExplorerAction::Track
                && disk.leaf_is_save_named
                && !root.dangerous;
            let mut identity_strong = false;
            if should_peek {
                let before = identity_only.then(|| (disk.values.clone(), disk.summary_tags.clone()));
                let tp0 = Instant::now();
                let n_peeked = enrich_disk_with_peek(&path, &mut disk);
                if let Some((values, tags)) = before {
                    disk.values = values;
                    disk.summary_tags = tags;
                }
                self.stats.peek_us += tp0.elapsed().as_secs_f64() * 1e6;
                if n_peeked > 0 {
                    self.stats.dirs_peeked += 1;
                    self.stats.files_peeked += n_peeked;
                    let mut identity_changed = false;
                    if !cat_match.is_strong_catalog {
                        match self.book.resolve_identity(&disk.identity) {
                            PeekIdentityVerdict::Strong(meta) => {
                                ctx.slug = Some(meta.slug.clone());
                                cat_match = CatalogMatch {
                                    slug: meta.slug,
                                    is_exact: false,
                                    from_catalog: true,
                                    is_strong_catalog: true,
                                };
                                disk.values[18] = 1.0;
                                disk.summary_tags.retain(|t| !t.starts_with("peek:"));
                                disk.summary_tags.push("peek:game_identity".into());
                                identity_changed = true;
                                identity_strong = true;
                            }
                            PeekIdentityVerdict::Weak(meta) if !cat_match.from_catalog => {
                                ctx.slug = Some(meta.slug.clone());
                                cat_match = CatalogMatch {
                                    slug: meta.slug,
                                    is_exact: false,
                                    from_catalog: true,
                                    is_strong_catalog: false,
                                };
                                identity_changed = true;
                            }
                            PeekIdentityVerdict::Listing if !identity_only => {
                                disk.values[18] = -1.0;
                                disk.summary_tags.retain(|t| !t.starts_with("peek:"));
                                disk.summary_tags.push("peek:multi_game_listing".into());
                                identity_changed = true;
                            }
                            _ => {}
                        }
                    }
                    let prev_dec = out.decision;
                    let apply_recheck = identity_changed || !identity_only && match out.explorer_action {
                        ExplorerAction::Review => true,
                        // Only let concrete negative evidence (logs/code/license/exec) demote a TRACK;
                        // inconclusive opaque binary files stay untouched.
                        ExplorerAction::Track => disk.values[18] < -0.5 || disk.values[11] > 0.5,
                        // Only let concrete positive save evidence rescue a soft REJECT.
                        ExplorerAction::Reject => disk.values[18] > 0.5,
                        ExplorerAction::Descend => false,
                    };
                    if apply_recheck {
                        let tc1 = Instant::now();
                        out = self.model.triage(&cp, &ctx, Some(&disk));
                        self.stats.ai_cpu_us += tc1.elapsed().as_secs_f64() * 1e6;
                        if out.decision != prev_dec {
                            self.stats.peek_changed_decision += 1;
                        }
                    }
                }
            }

            self.stats.visited_total += 1;
            self.stats.visited_by_depth[depth.min(9)] += 1;
            if depth > self.stats.max_depth_reached {
                self.stats.max_depth_reached = depth;
            }

            // Steam Cloud syncs `<appid>/remote` as one unit: a subfolder of it is never the
            // save. A real PC tracked `550/remote/materials/vgui/logos` instead of `remote`.
            let cloud_unit = matches!(cp.root_kind, ROOT_STEAMCLOUD | ROOT_EMUCLOUD)
                && cp.segments.last().is_some_and(|s| s == "remote");
            let descend = !cloud_unit && decide_descend(depth, &out, &disk, is_anc, root.dangerous);
            if depth == 1 {
                if descend {
                    self.stats.depth1_descended += 1;
                } else {
                    self.stats.depth1_pruned += 1;
                }
            }

            let peek_tag = disk
                .summary_tags
                .iter()
                .rev()
                .find(|t| t.starts_with("peek:"))
                .cloned();

            // An opaque id folder named by a file inside, holding a save-named folder: the
            // launcher case the peek exists for. The model has no feature for "named by a
            // mapping file", so it lands just under the bar; the mapping itself is the proof.
            if identity_strong
                && out.decision == Decision::Review
                && out.used_hard_guard.is_none()
                && !root.dangerous
                && (disk.leaf_is_save_named || cp.segments.iter().any(|s| segment_is_save_named(s)))
            {
                out.decision = Decision::Track;
                out.explorer_action = ExplorerAction::Track;
                out.used_hard_guard = Some("peek_game_identity");
            }

            // Only surface leaf TRACK and plausible REVIEW findings backed by positive game proof;
            // pure DESCEND containers stay silent. Anything the model rated TRACK or REVIEW that
            // does not surface is kept as `discarded`, so the report shows it with its reason.
            const EXPLORE_REVIEW_MIN_PROB: f32 = 0.15;
            let proved = has_positive_game_proof(&cp, &cat_match, &disk);
            // Save vocabulary in the files is a reason to ask, never to TRACK alone.
            let words_only = disk.summary_tags.iter().any(|t| t == "peek:save_words");
            if out.decision == Decision::Track && !proved && words_only {
                out.decision = Decision::Review;
                out.used_hard_guard = Some("save_words_only");
            }
            let proved_for_review = proved || words_only;
            // If selective multi-file peek confirmed negative file content (logs/code/license/exec)
            // on an uncataloged non-save-named folder, do not spam REVIEW.
            let peek_vetoed_review = !cat_match.is_exact
                && !disk.leaf_is_save_named
                && disk.values[18] < -0.5;
            let review_plausible = cat_match.is_exact
                || out.used_hard_guard == Some("empty_folder_wait")
                || out.p_full.unwrap_or(out.p_route) >= EXPLORE_REVIEW_MIN_PROB;
            let keep_finding = match out.decision {
                Decision::Track => proved,
                Decision::Review => proved_for_review && !peek_vetoed_review && review_plausible,
                Decision::Reject => false,
            };
            let discard_reason = match out.decision {
                Decision::Reject => None,
                _ if keep_finding => None,
                Decision::Track => Some("no_game_proof"),
                Decision::Review if !proved_for_review => Some("no_game_proof"),
                Decision::Review if peek_vetoed_review => Some("peek_negative_content"),
                Decision::Review => Some("low_probability"),
            };
            let is_container = out.explorer_action == ExplorerAction::Descend && descend;
            let outcome = if is_container {
                "descend"
            } else if keep_finding {
                "listed"
            } else if discard_reason.is_some() {
                "discarded"
            } else {
                "rejected"
            };
            if let Some(log) = self.visited_log.as_mut() {
                log.push(VisitedRowJson {
                    virtual_path: vpath.clone(),
                    canonical_path: cp.canonical_str.clone(),
                    depth,
                    dangerous_zone: root.dangerous,
                    decision: out.decision.as_str(),
                    explorer_action: format!("{:?}", out.explorer_action).to_uppercase(),
                    outcome,
                    p_route: out.p_route,
                    p_full: out.p_full,
                    p_descend: out.p_descend,
                    hard_guard: out.used_hard_guard,
                    peek_tag: peek_tag.clone(),
                    slug: cat_match.slug.clone(),
                    from_catalog: cat_match.from_catalog,
                    files: disk.files,
                    subdirs: disk.subdirs,
                    total_bytes: disk.total_bytes,
                });
            }
            if outcome == "rejected" {
                self.stats.rejected += 1;
            }
            if is_container {
                self.stats.descend_containers += 1;
            } else if keep_finding || discard_reason.is_some() {
                let mut peek_names: Vec<String> = disk
                    .identity
                    .mapped
                    .iter()
                    .chain(disk.identity.fields.iter())
                    .take(6)
                    .cloned()
                    .collect();
                peek_names.extend(disk.identity.appids.iter().take(3).map(|a| format!("appid:{a}")));
                let finding = ExploreFinding {
                    path: path.clone(),
                    virtual_path: vpath,
                    canonical_path: cp.canonical_str.clone(),
                    slug: cat_match.slug,
                    from_catalog: cat_match.from_catalog,
                    is_catalog_exact: cat_match.is_exact,
                    dangerous_zone: root.dangerous,
                    leaf_is_save_named: disk.leaf_is_save_named,
                    depth,
                    decision: out.decision,
                    p_route: out.p_route,
                    p_full: out.p_full,
                    hard_guard: out.used_hard_guard,
                    peek_tag,
                    peek_names,
                    discard_reason,
                    files: disk.files,
                    subdirs: disk.subdirs,
                    total_bytes: disk.total_bytes,
                };
                if keep_finding {
                    self.findings.push(finding);
                } else {
                    self.discarded.push(finding);
                }
            }

            if descend {
                self.walk_children(&path, root, depth + 1);
            }
        }
    }
}

// ---- comparison against Hoard detection.json

#[derive(Debug, Deserialize)]
struct CachedDet {
    report: DetReport,
}

#[derive(Debug, Deserialize)]
struct DetReport {
    games: Vec<DetGame>,
    #[serde(default)]
    stats: Option<DetStats>,
}

#[derive(Debug, Deserialize)]
struct DetStats {
    #[serde(default)]
    duration_ms: u64,
}

#[derive(Debug, Deserialize)]
struct DetGame {
    slug: String,
    #[serde(default)]
    found_paths: Vec<PathBuf>,
    #[serde(default)]
    confidence: String,
    #[serde(default)]
    path_confidences: Vec<String>,
}

fn norm_cmp_path(p: &Path) -> String {
    let s = fs::canonicalize(p)
        .unwrap_or_else(|_| p.to_path_buf())
        .to_string_lossy()
        .replace('\\', "/");
    let stripped = s.strip_prefix("//?/").unwrap_or(&s);
    stripped.trim_end_matches('/').to_lowercase()
}

/// Drops redundant parent/child TRACK pairs belonging to the same game (or an unlisted
/// child slot inside an already-tracked save-named folder). Distinct games nested under
/// a shared folder (e.g. Call of Duty / Warzone SteamCloud) remain separate.
fn dedupe_nested_tracks(findings: &mut Vec<ExploreFinding>) -> usize {
    let track_indices: Vec<(usize, String)> = findings
        .iter()
        .enumerate()
        .filter(|(_, f)| f.decision == Decision::Track)
        .map(|(i, f)| (i, norm_cmp_path(&f.path)))
        .collect();

    let mut drop_set: HashSet<usize> = HashSet::new();
    for (pi, p_norm) in &track_indices {
        let prefix = format!("{p_norm}/");
        for (ci, c_norm) in &track_indices {
            if pi == ci || !c_norm.starts_with(&prefix) {
                continue;
            }
            let parent = &findings[*pi];
            let child = &findings[*ci];
            let same_owner = parent.slug == child.slug || !child.from_catalog;
            if !same_owner {
                continue;
            }
            if parent.leaf_is_save_named {
                // Parent is already the dedicated save folder (e.g. Saves -> Saves/SaveList).
                drop_set.insert(*ci);
            } else if child.leaf_is_save_named {
                // Child is more specific (e.g. GameDir -> GameDir/Saves).
                drop_set.insert(*pi);
            } else {
                drop_set.insert(*ci);
            }
        }
    }

    if drop_set.is_empty() {
        return 0;
    }
    let removed = drop_set.len();
    let mut idx = 0usize;
    findings.retain(|_| {
        let keep = !drop_set.contains(&idx);
        idx += 1;
        keep
    });
    removed
}

/// Prunes redundant REVIEW entries without ever removing a TRACK:
/// 1) Any REVIEW that is a strict parent directory of a more specific TRACK or REVIEW.
/// 2) Empty/stub REVIEW folders (`empty_folder_wait` / `catalog_exact_no_silent_reject`) for
///    a catalog game that already has a live TRACK folder elsewhere.
fn prune_redundant_reviews(findings: &mut Vec<ExploreFinding>) -> usize {
    let norm_paths: Vec<String> = findings.iter().map(|f| norm_cmp_path(&f.path)).collect();
    let tracked_slugs: HashSet<&str> = findings
        .iter()
        .filter(|f| {
            f.decision == Decision::Track
                && f.from_catalog
                && (f.is_catalog_exact || f.leaf_is_save_named)
        })
        .map(|f| f.slug.as_str())
        .collect();

    let mut drop_set: HashSet<usize> = HashSet::new();
    for (i, f) in findings.iter().enumerate() {
        if f.decision != Decision::Review {
            continue;
        }
        let prefix = format!("{}/", norm_paths[i]);
        let has_specific_child = norm_paths
            .iter()
            .enumerate()
            .any(|(j, np)| j != i && np.starts_with(&prefix));
        if has_specific_child {
            drop_set.insert(i);
            continue;
        }
        if f.from_catalog
            && tracked_slugs.contains(f.slug.as_str())
            && matches!(
                f.hard_guard,
                Some("empty_folder_wait" | "catalog_exact_no_silent_reject")
            )
        {
            drop_set.insert(i);
        }
    }

    if drop_set.is_empty() {
        return 0;
    }
    let removed = drop_set.len();
    let mut idx = 0usize;
    findings.retain(|_| {
        let keep = !drop_set.contains(&idx);
        idx += 1;
        keep
    });
    removed
}

#[derive(Debug, Serialize)]
struct ExploreFindingJson {
    path: String,
    virtual_path: String,
    canonical_path: String,
    slug: String,
    from_catalog: bool,
    is_catalog_exact: bool,
    dangerous_zone: bool,
    leaf_is_save_named: bool,
    depth: usize,
    decision: &'static str,
    p_route: f32,
    p_full: Option<f32>,
    hard_guard: Option<&'static str>,
    peek_tag: Option<String>,
    peek_names: Vec<String>,
    discard_reason: Option<&'static str>,
    files: usize,
    subdirs: usize,
    total_bytes: u64,
}

#[derive(Debug, Serialize)]
struct VisitedRowJson {
    virtual_path: String,
    canonical_path: String,
    depth: usize,
    dangerous_zone: bool,
    decision: &'static str,
    explorer_action: String,
    /// `listed`, `discarded`, `descend` or `rejected`.
    outcome: &'static str,
    p_route: f32,
    p_full: Option<f32>,
    p_descend: Option<f32>,
    hard_guard: Option<&'static str>,
    peek_tag: Option<String>,
    slug: String,
    from_catalog: bool,
    files: usize,
    subdirs: usize,
    total_bytes: u64,
}

#[derive(Debug, Serialize)]
struct HoarddCompareJson {
    hoardd_ms: u64,
    total_paths: usize,
    hit_track: usize,
    hit_review: usize,
    missed: usize,
    slug_exact_match: usize,
    live_total: usize,
    live_found: usize,
    live_track: usize,
    extra_tracks_count: usize,
    extra_reviews_count: usize,
}

#[derive(Debug, Serialize)]
struct ExploreReportJson {
    model_schema: u32,
    model_build: u32,
    os_kind: &'static str,
    sandbox: Option<String>,
    catalog_games_loaded: usize,
    roots_count: usize,
    explore_wall_ms: f64,
    disk_ms: f64,
    ai_cpu_ms: f64,
    peek_ms: f64,
    visited_total: usize,
    max_depth_reached: usize,
    descend_containers: usize,
    nested_tracks_deduped: usize,
    pruned_reviews: usize,
    files_peeked: usize,
    dirs_peeked: usize,
    peek_changed_decision: usize,
    rejected_count: usize,
    dangerous_zone_tracks: usize,
    dangerous_zone_reviews: usize,
    dangerous_zone_discarded: usize,
    tracks: Vec<ExploreFindingJson>,
    reviews: Vec<ExploreFindingJson>,
    /// Rated TRACK or REVIEW by the model but not surfaced, with `discard_reason`.
    discarded: Vec<ExploreFindingJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    visited: Option<Vec<VisitedRowJson>>,
    hoardd_compare: Option<HoarddCompareJson>,
}

fn finding_to_json(f: &ExploreFinding) -> ExploreFindingJson {
    ExploreFindingJson {
        path: f.path.to_string_lossy().to_string(),
        virtual_path: f.virtual_path.clone(),
        canonical_path: f.canonical_path.clone(),
        slug: f.slug.clone(),
        from_catalog: f.from_catalog,
        is_catalog_exact: f.is_catalog_exact,
        dangerous_zone: f.dangerous_zone,
        leaf_is_save_named: f.leaf_is_save_named,
        depth: f.depth,
        decision: f.decision.as_str(),
        p_route: f.p_route,
        p_full: f.p_full,
        hard_guard: f.hard_guard,
        peek_tag: f.peek_tag.clone(),
        peek_names: f.peek_names.clone(),
        discard_reason: f.discard_reason,
        files: f.files,
        subdirs: f.subdirs,
        total_bytes: f.total_bytes,
    }
}

pub(crate) fn virtual_path_for(path: &Path, sandbox: Option<&Path>, os_kind: u8) -> String {
    if let Some(sb) = sandbox {
        if let Ok(rel) = path.strip_prefix(sb) {
            let rel_s = rel.to_string_lossy();
            return if os_kind == OS_WINDOWS {
                format!("C:\\{}", rel_s.replace('/', "\\"))
            } else {
                format!("/{}", rel_s.replace('\\', "/"))
            };
        }
    }
    path.to_string_lossy().to_string()
}

pub(crate) fn run_explore_scan(
    model: &TriageModel,
    book: &CatalogBook,
    os_kind: u8,
    sandbox_canon: Option<&Path>,
) -> Vec<ExploreFinding> {
    let roots = match sandbox_canon {
        Some(sb) => discover_sandbox_roots(sb, os_kind, book),
        None => discover_roots(os_kind, book),
    };
    let mut explorer = Explorer {
        model,
        book,
        os_kind,
        sandbox_root: sandbox_canon.map(|p| p.to_path_buf()),
        visited_paths: HashSet::new(),
        findings: Vec::new(),
        discarded: Vec::new(),
        visited_log: None,
        stats: ExploreStats::default(),
    };
    for r in &roots {
        explorer.walk_root(r);
    }
    let _ = dedupe_nested_tracks(&mut explorer.findings);
    let _ = prune_redundant_reviews(&mut explorer.findings);
    explorer.findings
}

pub fn cmd_explore(
    args: &[String],
    model: &TriageModel,
    default_det_paths: Vec<PathBuf>,
    live_tracked_loader: fn(Option<&Path>) -> HashMap<String, (u64, bool)>,
) -> Result<(), String> {
    let mut det_override: Option<PathBuf> = None;
    let mut catalog_override: Option<PathBuf> = None;
    let mut sandbox_override: Option<PathBuf> = None;
    let mut os_override: Option<u8> = None;
    let mut no_catalog = false;
    let mut json_out = false;
    let mut all_out = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--detection" if i + 1 < args.len() => {
                det_override = Some(PathBuf::from(&args[i + 1]));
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
            "--all" => {
                all_out = true;
                i += 1;
            }
            "--model" => i += 2,
            _ => i += 1,
        }
    }

    let os_kind = os_override.unwrap_or_else(host_os_kind);
    let sandbox_canon = sandbox_override
        .as_ref()
        .map(|p| fs::canonicalize(p).unwrap_or_else(|_| p.clone()));

    let t_cat0 = Instant::now();
    let book = if no_catalog {
        CatalogBook::default()
    } else {
        let cat_path = catalog_override.or_else(|| {
            default_catalog_paths().into_iter().find(|p| p.exists())
        });
        match cat_path {
            Some(p) => CatalogBook::load(&p, os_kind)?,
            None => CatalogBook::default(),
        }
    };
    let cat_load_ms = t_cat0.elapsed().as_secs_f64() * 1000.0;

    let t_roots0 = Instant::now();
    let roots = match sandbox_canon.as_deref() {
        Some(sb) => discover_sandbox_roots(sb, os_kind, &book),
        None => discover_roots(os_kind, &book),
    };
    let roots_ms = t_roots0.elapsed().as_secs_f64() * 1000.0;

    let mut explorer = Explorer {
        model,
        book: &book,
        os_kind,
        sandbox_root: sandbox_canon.clone(),
        visited_paths: HashSet::new(),
        findings: Vec::new(),
        discarded: Vec::new(),
        visited_log: if all_out { Some(Vec::new()) } else { None },
        stats: ExploreStats::default(),
    };

    let t_exp0 = Instant::now();
    for r in &roots {
        explorer.walk_root(r);
    }
    explorer.stats.nested_tracks_deduped = dedupe_nested_tracks(&mut explorer.findings);
    let pruned_reviews = prune_redundant_reviews(&mut explorer.findings);
    let explore_wall_ms = t_exp0.elapsed().as_secs_f64() * 1000.0;

    // Sort findings by decision (TRACK first) then highest probability.
    explorer.findings.sort_by(|a, b| {
        let ra = match a.decision {
            Decision::Track => 0,
            Decision::Review => 1,
            Decision::Reject => 2,
        };
        let rb = match b.decision {
            Decision::Track => 0,
            Decision::Review => 1,
            Decision::Reject => 2,
        };
        ra.cmp(&rb).then_with(|| {
            let pa = a.p_full.unwrap_or(a.p_route);
            let pb = b.p_full.unwrap_or(b.p_route);
            pb.total_cmp(&pa)
        })
    });

    let tracks: Vec<&ExploreFinding> = explorer
        .findings
        .iter()
        .filter(|f| f.decision == Decision::Track)
        .collect();
    let reviews: Vec<&ExploreFinding> = explorer
        .findings
        .iter()
        .filter(|f| f.decision == Decision::Review)
        .collect();
    let dz_tracks = tracks.iter().filter(|f| f.dangerous_zone).count();
    let dz_reviews = reviews.iter().filter(|f| f.dangerous_zone).count();
    let dz_discarded = explorer.discarded.iter().filter(|f| f.dangerous_zone).count();

    if json_out {
        let by_norm: HashMap<String, &ExploreFinding> = explorer
            .findings
            .iter()
            .map(|f| (norm_cmp_path(&f.path), f))
            .collect();
        let det_path = if sandbox_canon.is_some() {
            det_override
        } else {
            det_override.or_else(|| default_det_paths.into_iter().find(|p| p.exists()))
        };
        let mut hoardd_compare = None;
        if let Some(dp) = det_path {
            if let Ok(raw) = fs::read_to_string(&dp) {
                if let Ok(parsed) = serde_json::from_str::<CachedDet>(&raw) {
                    let live_tracked = live_tracked_loader(dp.parent());
                    let hoardd_ms = parsed.report.stats.as_ref().map(|s| s.duration_ms).unwrap_or(0);
                    let mut hoardd_norm: HashSet<String> = HashSet::new();
                    let mut total_paths = 0usize;
                    let mut hit_track = 0usize;
                    let mut hit_review = 0usize;
                    let mut missed = 0usize;
                    let mut slug_exact_match = 0usize;
                    let mut live_total = 0usize;
                    let mut live_found = 0usize;
                    let mut live_track = 0usize;
                    for g in &parsed.report.games {
                        for p in &g.found_paths {
                            total_paths += 1;
                            let np = norm_cmp_path(p);
                            hoardd_norm.insert(np.clone());
                            let live_v = live_tracked
                                .get(&p.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_lowercase())
                                .copied();
                            let is_live = live_v.is_some_and(|(v, _)| v > 0);
                            if is_live {
                                live_total += 1;
                            }
                            if let Some(f) = by_norm.get(&np) {
                                match f.decision {
                                    Decision::Track => {
                                        hit_track += 1;
                                        if is_live {
                                            live_found += 1;
                                            live_track += 1;
                                        }
                                    }
                                    Decision::Review => {
                                        hit_review += 1;
                                        if is_live {
                                            live_found += 1;
                                        }
                                    }
                                    Decision::Reject => missed += 1,
                                }
                                if f.slug == g.slug {
                                    slug_exact_match += 1;
                                }
                            } else {
                                missed += 1;
                            }
                        }
                    }
                    let extra_tracks_count = tracks
                        .iter()
                        .filter(|f| !hoardd_norm.contains(&norm_cmp_path(&f.path)))
                        .count();
                    let extra_reviews_count = reviews
                        .iter()
                        .filter(|f| !hoardd_norm.contains(&norm_cmp_path(&f.path)))
                        .count();
                    hoardd_compare = Some(HoarddCompareJson {
                        hoardd_ms,
                        total_paths,
                        hit_track,
                        hit_review,
                        missed,
                        slug_exact_match,
                        live_total,
                        live_found,
                        live_track,
                        extra_tracks_count,
                        extra_reviews_count,
                    });
                }
            }
        }
        let report = ExploreReportJson {
            model_schema: model.schema_version,
            model_build: model.build_id,
            os_kind: match os_kind {
                OS_WINDOWS => "windows",
                OS_LINUX => "linux",
                OS_MACOS => "macos",
                _ => "unknown",
            },
            sandbox: sandbox_canon.as_ref().map(|p| p.to_string_lossy().to_string()),
            catalog_games_loaded: book.games_loaded,
            roots_count: roots.len(),
            explore_wall_ms,
            disk_ms: explorer.stats.disk_us / 1000.0,
            ai_cpu_ms: explorer.stats.ai_cpu_us / 1000.0,
            peek_ms: explorer.stats.peek_us / 1000.0,
            visited_total: explorer.stats.visited_total,
            max_depth_reached: explorer.stats.max_depth_reached,
            descend_containers: explorer.stats.descend_containers,
            nested_tracks_deduped: explorer.stats.nested_tracks_deduped,
            pruned_reviews,
            files_peeked: explorer.stats.files_peeked,
            dirs_peeked: explorer.stats.dirs_peeked,
            peek_changed_decision: explorer.stats.peek_changed_decision,
            rejected_count: explorer.stats.rejected,
            dangerous_zone_tracks: dz_tracks,
            dangerous_zone_reviews: dz_reviews,
            dangerous_zone_discarded: dz_discarded,
            tracks: tracks.iter().map(|f| finding_to_json(f)).collect(),
            reviews: reviews.iter().map(|f| finding_to_json(f)).collect(),
            discarded: explorer.discarded.iter().map(finding_to_json).collect(),
            visited: explorer.visited_log.take(),
            hoardd_compare,
        };
        let s = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        println!("{s}");
        return Ok(());
    }

    println!("=== HOARD-AI AUTONOMOUS EXPLORE (READ-ONLY) ===");
    println!(
        "Catalog book:       {} games ({} exact templates, {} appids) loaded in {:.1} ms{}",
        book.games_loaded,
        book.by_exact_canon.len(),
        book.by_appid.len(),
        cat_load_ms,
        if no_catalog { " [DISABLED]" } else { "" },
    );
    println!(
        "Roots discovered:   {} ({} safe, {} dangerous/install) in {:.1} ms",
        roots.len(),
        roots.iter().filter(|r| !r.dangerous).count(),
        roots.iter().filter(|r| r.dangerous).count(),
        roots_ms,
    );
    println!(
        "Explore wall time:  {:.1} ms (disk={:.1} ms, ai_cpu={:.2} ms, file_peek={:.2} ms across {} files in {} dirs)",
        explore_wall_ms,
        explorer.stats.disk_us / 1000.0,
        explorer.stats.ai_cpu_us / 1000.0,
        explorer.stats.peek_us / 1000.0,
        explorer.stats.files_peeked,
        explorer.stats.dirs_peeked,
    );
    println!(
        "Directories visited:{} (d1={}, d2={}, d3={}, d4={}, d5+={}, max_d={}) | depth-1 pruned={}, descended={}",
        explorer.stats.visited_total,
        explorer.stats.visited_by_depth[1],
        explorer.stats.visited_by_depth[2],
        explorer.stats.visited_by_depth[3],
        explorer.stats.visited_by_depth[4],
        explorer.stats.visited_by_depth[5..].iter().sum::<usize>(),
        explorer.stats.max_depth_reached,
        explorer.stats.depth1_pruned,
        explorer.stats.depth1_descended,
    );
    println!(
        "Decisions:          TRACK={} (deduped {} nested), DESCEND={}, REVIEW={} (pruned {}), DISCARDED={}, REJECT={} | dangerous_zone: {} TRACK, {} REVIEW, {} discarded | peek changed {}",
        tracks.len(),
        explorer.stats.nested_tracks_deduped,
        explorer.stats.descend_containers,
        reviews.len(),
        pruned_reviews,
        explorer.discarded.len(),
        explorer.stats.rejected,
        dz_tracks,
        dz_reviews,
        dz_discarded,
        explorer.stats.peek_changed_decision,
    );

    if let Some(rows) = explorer.visited_log.as_ref() {
        println!("\n=== EVERY VISITED FOLDER (n={}) ===", rows.len());
        for r in rows {
            println!(
                "  {:9} {:6} {:7} d={} pr={:.3} pf={} ({}f/{}d/{:.1}KB){}{}{}{} | {}",
                r.outcome,
                r.decision,
                r.explorer_action,
                r.depth,
                r.p_route,
                r.p_full.map(|v| format!("{v:.3}")).unwrap_or_else(|| "-".into()),
                r.files,
                r.subdirs,
                r.total_bytes as f64 / 1024.0,
                if r.dangerous_zone { " [DANGER]" } else { "" },
                r.hard_guard.map(|g| format!(" [{g}]")).unwrap_or_default(),
                r.peek_tag.as_deref().map(|t| format!(" [{t}]")).unwrap_or_default(),
                if r.from_catalog { format!(" slug={}", r.slug) } else { String::new() },
                r.virtual_path,
            );
        }
    }

    println!(
        "\n=== DISCARDED: RATED TRACK/REVIEW BUT NOT LISTED (n={}) ===",
        explorer.discarded.len()
    );
    for f in &explorer.discarded {
        println!(
            "  [{:6}] d={} pf={:.3} pr={:.3} ({}f/{}d/{:.1}KB) {} | {} -> {}{}{}{}",
            f.decision.as_str(),
            f.depth,
            f.p_full.unwrap_or(f.p_route),
            f.p_route,
            f.files,
            f.subdirs,
            f.total_bytes as f64 / 1024.0,
            f.discard_reason.unwrap_or("-"),
            f.slug,
            f.path.display(),
            if f.dangerous_zone { " [DANGER]" } else { "" },
            f.hard_guard.map(|g| format!(" [{g}]")).unwrap_or_default(),
            f.peek_tag.as_deref().map(|t| format!(" [{t}]")).unwrap_or_default(),
        );
    }

    // Map findings by normalized path for comparison against hoardd detection.json.
    let by_norm: HashMap<String, &ExploreFinding> = explorer
        .findings
        .iter()
        .map(|f| (norm_cmp_path(&f.path), f))
        .collect();

    let det_path = if sandbox_canon.is_some() {
        det_override
    } else {
        det_override.or_else(|| default_det_paths.into_iter().find(|p| p.exists()))
    };
    let mut hoardd_norm_paths: HashSet<String> = HashSet::new();

    if let Some(dp) = det_path {
        if let Ok(raw) = fs::read_to_string(&dp) {
            if let Ok(parsed) = serde_json::from_str::<CachedDet>(&raw) {
                let live_tracked = live_tracked_loader(dp.parent());
                let hoardd_ms = parsed.report.stats.as_ref().map(|s| s.duration_ms).unwrap_or(0);
                println!("\n=== HEAD-TO-HEAD VS HOARDD ({}) ===", dp.display());
                if hoardd_ms > 0 {
                    println!(
                        "Speed:              hoardd={} ms vs AI explore={:.1} ms ({:.1}x faster, excluding catalog load)",
                        hoardd_ms,
                        explore_wall_ms,
                        hoardd_ms as f64 / explore_wall_ms.max(0.1),
                    );
                }

                let mut total_h = 0usize;
                let mut hit_track = 0usize;
                let mut hit_review = 0usize;
                let mut missed = 0usize;
                let mut live_total = 0usize;
                let mut live_found = 0usize;
                let mut live_track = 0usize;
                let mut slug_exact_match = 0usize;

                for g in &parsed.report.games {
                    for (idx, p) in g.found_paths.iter().enumerate() {
                        total_h += 1;
                        let np = norm_cmp_path(p);
                        hoardd_norm_paths.insert(np.clone());
                        let conf = g
                            .path_confidences
                            .get(idx)
                            .map(String::as_str)
                            .unwrap_or(g.confidence.as_str());
                        let live_v = live_tracked
                            .get(&p.to_string_lossy().replace('\\', "/").trim_end_matches('/').to_lowercase())
                            .copied();
                        let is_live_with_backups = live_v.is_some_and(|(v, _)| v > 0);
                        if is_live_with_backups {
                            live_total += 1;
                        }
                        let live_tag = match live_v {
                            Some((v, true)) => format!(" [PAUSED v{v}]"),
                            Some((v, false)) => format!(" [LIVE v{v}]"),
                            None => String::new(),
                        };

                        if let Some(f) = by_norm.get(&np) {
                            match f.decision {
                                Decision::Track => {
                                    hit_track += 1;
                                    if is_live_with_backups {
                                        live_found += 1;
                                        live_track += 1;
                                    }
                                }
                                Decision::Review => {
                                    hit_review += 1;
                                    if is_live_with_backups {
                                        live_found += 1;
                                    }
                                }
                                Decision::Reject => missed += 1,
                            }
                            if f.slug == g.slug {
                                slug_exact_match += 1;
                            }
                            let dz = if f.dangerous_zone { " [DANGER]" } else { "" };
                            let pk = f
                                .peek_tag
                                .as_deref()
                                .map(|s| format!(" [{s}]"))
                                .unwrap_or_default();
                            let slug_note = if f.slug == g.slug {
                                f.slug.clone()
                            } else {
                                format!("{} (ai:{})", g.slug, f.slug)
                            };
                            println!(
                                "  FOUND [{:6}] d={} pf={:.3} (hoard:{:6}) | {} -> {}{}{}{}",
                                f.decision.as_str(),
                                f.depth,
                                f.p_full.unwrap_or(f.p_route),
                                conf,
                                slug_note,
                                p.display(),
                                live_tag,
                                dz,
                                pk,
                            );
                        } else {
                            missed += 1;
                            println!(
                                "  MISSED         (hoard:{:6}) | {} -> {}{}",
                                conf,
                                g.slug,
                                p.display(),
                                live_tag,
                            );
                        }
                    }
                }

                println!(
                    "\nRecall vs hoardd:   {}/{} found ({} TRACK, {} REVIEW, {} MISSED) | exact slug match: {}/{}",
                    hit_track + hit_review,
                    total_h,
                    hit_track,
                    hit_review,
                    missed,
                    slug_exact_match,
                    hit_track + hit_review,
                );
                if live_total > 0 {
                    println!(
                        "Live saves (v>=1):  {}/{} found ({} TRACK, {} REVIEW)",
                        live_found,
                        live_total,
                        live_track,
                        live_found - live_track,
                    );
                }
            }
        }
    }

    let extra_tracks: Vec<&ExploreFinding> = tracks
        .iter()
        .copied()
        .filter(|f| !hoardd_norm_paths.contains(&norm_cmp_path(&f.path)))
        .collect();
    println!(
        "\n=== EXTRA TRACKS FOUND BY AI (NOT IN HOARDD) (n={}) ===",
        extra_tracks.len()
    );
    for f in extra_tracks.iter().take(40) {
        let cat_tag = if f.is_catalog_exact {
            "CAT_EXACT"
        } else if f.from_catalog {
            "CAT_NAME"
        } else {
            "UNLISTED"
        };
        let dz = if f.dangerous_zone { " [DANGER]" } else { "" };
        let pk = f
            .peek_tag
            .as_deref()
            .map(|s| format!(" [{s}]"))
            .unwrap_or_default();
        let names = if f.peek_names.is_empty() {
            String::new()
        } else {
            format!(" names={:?}", f.peek_names)
        };
        println!(
            "  [TRACK ] d={} pf={:.3} pr={:.3} {:9} ({}f/{}d/{:.1}KB) | {} -> {}{}{}{}",
            f.depth,
            f.p_full.unwrap_or(f.p_route),
            f.p_route,
            cat_tag,
            f.files,
            f.subdirs,
            f.total_bytes as f64 / 1024.0,
            f.slug,
            f.path.display(),
            dz,
            pk,
            names,
        );
    }
    if extra_tracks.len() > 40 {
        println!("  ... and {} more", extra_tracks.len() - 40);
    }

    let extra_reviews: Vec<&ExploreFinding> = reviews
        .iter()
        .copied()
        .filter(|f| !hoardd_norm_paths.contains(&norm_cmp_path(&f.path)))
        .collect();
    println!(
        "\n=== TOP 20 EXTRA REVIEWS (OUT OF {}) ===",
        extra_reviews.len()
    );
    for f in extra_reviews.iter().take(20) {
        let pk = f
            .peek_tag
            .as_deref()
            .map(|s| format!(" [{s}]"))
            .unwrap_or_default();
        let grd = f
            .hard_guard
            .map(|s| format!(" [{s}]"))
            .unwrap_or_default();
        println!(
            "  [REVIEW] d={} pf={:.3} pr={:.3} ({}f/{}d/{:.1}KB) | {} -> {}{}{}",
            f.depth,
            f.p_full.unwrap_or(f.p_route),
            f.p_route,
            f.files,
            f.subdirs,
            f.total_bytes as f64 / 1024.0,
            f.slug,
            f.path.display(),
            grd,
            pk,
        );
    }

    Ok(())
}
