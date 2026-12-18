//! Catalog check: which catalog games have saves on this machine, found by expanding the
//! catalog's own save paths, with no AI involved. A tester rarely has Hoard installed, and
//! without this list the results show what the AI found but never what it missed.

use std::collections::{HashMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Value};

use super::{command_text, expand_env_vars, norm_key, steam_libraries, steam_roots};

#[derive(Deserialize)]
struct Entry {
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
    paths: Paths,
}

#[derive(Deserialize, Default)]
struct Paths {
    #[serde(default)]
    windows: Vec<Item>,
    #[serde(default)]
    linux: Vec<Item>,
    #[serde(default)]
    mac: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    path: String,
    #[serde(default)]
    tags: Vec<String>,
}

impl Item {
    fn is_save(&self) -> bool {
        self.tags.is_empty() || self.tags.iter().any(|t| t == "save")
    }
}

// ---- installed games

pub(super) struct Install {
    pub store: &'static str,
    pub name: String,
    pub path: Option<PathBuf>,
    pub appid: Option<u64>,
    /// A Wine or Proton prefix (the folder holding `drive_c`) where the game keeps its
    /// Windows-style saves.
    pub prefix: Option<PathBuf>,
}

fn quoted_value(text: &str, key: &str) -> Option<String> {
    text.lines().find_map(|l| {
        let mut parts = l.split('"').filter(|p| !p.trim().is_empty());
        (parts.next()? == key).then(|| parts.next().map(|v| v.replace("\\\\", "\\")))?
    })
}

fn json_file(path: &Path) -> Option<Value> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

fn folder_name(p: &Path) -> String {
    p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Drive letters past C:. Each is probed on its own thread: a disconnected network drive can
/// block a `stat` for tens of seconds, and the test must not hang on it.
fn other_drives() -> Vec<PathBuf> {
    if !cfg!(windows) {
        return Vec::new();
    }
    let (tx, rx) = mpsc::channel();
    for letter in b'D'..=b'Z' {
        let tx = tx.clone();
        std::thread::spawn(move || {
            let root = PathBuf::from(format!("{}:\\", letter as char));
            if fs::read_dir(&root).is_ok() {
                let _ = tx.send(root);
            }
        });
    }
    drop(tx);
    let deadline = Instant::now() + Duration::from_millis(2500);
    let mut out = Vec::new();
    while let Some(left) = deadline.checked_duration_since(Instant::now()) {
        match rx.recv_timeout(left) {
            Ok(r) => out.push(r),
            Err(_) => break,
        }
    }
    out.sort();
    out
}

fn steam_installs(home: &Path, out: &mut Vec<Install>) {
    for root in steam_roots(home) {
        for lib in steam_libraries(&root) {
            let apps = lib.join("steamapps");
            let mut with_install: HashSet<u64> = HashSet::new();
            let mut manifest_dirs: HashSet<String> = HashSet::new();
            if let Ok(rd) = fs::read_dir(&apps) {
                for e in rd.flatten() {
                    let n = e.file_name().to_string_lossy().into_owned();
                    if !(n.starts_with("appmanifest_") && n.ends_with(".acf")) {
                        continue;
                    }
                    let Ok(acf) = fs::read_to_string(e.path()) else { continue };
                    let appid = quoted_value(&acf, "appid").and_then(|v| v.parse().ok());
                    let name = quoted_value(&acf, "name").unwrap_or_default();
                    let installdir = quoted_value(&acf, "installdir");
                    if let Some(d) = &installdir {
                        manifest_dirs.insert(d.to_lowercase());
                    }
                    let dir = installdir.map(|d| apps.join("common").join(d));
                    let prefix = appid
                        .map(|id: u64| apps.join("compatdata").join(id.to_string()).join("pfx"))
                        .filter(|p| p.join("drive_c").is_dir());
                    if let Some(id) = appid {
                        with_install.insert(id);
                    }
                    out.push(Install { store: "steam", name, path: dir, appid, prefix });
                }
            }
            // A game folder with no manifest: copied in by hand, or left after Steam forgot it.
            if let Ok(rd) = fs::read_dir(apps.join("common")) {
                for e in rd.flatten().filter(|e| e.path().is_dir()) {
                    let name = e.file_name().to_string_lossy().into_owned();
                    if !manifest_dirs.contains(&name.to_lowercase()) {
                        out.push(Install { store: "steam folder", name, path: Some(e.path()), appid: None, prefix: None });
                    }
                }
            }
            // Uninstalling a game leaves its Proton prefix, and the saves inside it.
            if let Ok(rd) = fs::read_dir(apps.join("compatdata")) {
                for e in rd.flatten() {
                    let Ok(id) = e.file_name().to_string_lossy().parse::<u64>() else { continue };
                    let pfx = e.path().join("pfx");
                    if with_install.contains(&id) || !pfx.join("drive_c").is_dir() {
                        continue;
                    }
                    out.push(Install {
                        store: "steam prefix",
                        name: format!("app {id}"),
                        path: None,
                        appid: Some(id),
                        prefix: Some(pfx),
                    });
                }
            }
        }
    }
}

fn epic_installs(home: &Path, out: &mut Vec<Install>) {
    let dir = if cfg!(windows) {
        PathBuf::from(env::var("PROGRAMDATA").unwrap_or_else(|_| "C:\\ProgramData".into()))
            .join("Epic/EpicGamesLauncher/Data/Manifests")
    } else if cfg!(target_os = "macos") {
        home.join("Library/Application Support/Epic/EpicGamesLauncher/Data/Manifests")
    } else {
        return;
    };
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        if !e.file_name().to_string_lossy().ends_with(".item") {
            continue;
        }
        let Some(v) = json_file(&e.path()) else { continue };
        let name = v["DisplayName"].as_str().unwrap_or_default().to_string();
        let path = v["InstallLocation"].as_str().map(PathBuf::from);
        out.push(Install { store: "epic", name, path, appid: None, prefix: None });
    }
}

fn gog_installs(out: &mut Vec<Install>) {
    if !cfg!(windows) {
        return;
    }
    let Some(text) = command_text("reg", &["query", "HKLM\\SOFTWARE\\WOW6432Node\\GOG.com\\Games", "/s"]) else {
        return;
    };
    let mut name: Option<String> = None;
    let mut path: Option<PathBuf> = None;
    let mut flush = |name: &mut Option<String>, path: &mut Option<PathBuf>| {
        if let Some(n) = name.take() {
            out.push(Install { store: "gog", name: n, path: path.take(), appid: None, prefix: None });
        }
        *path = None;
    };
    for line in text.lines() {
        if line.starts_with("HKEY_") {
            flush(&mut name, &mut path);
            continue;
        }
        let mut cols = line.trim().splitn(3, "    ");
        let (Some(k), Some(_), Some(v)) = (cols.next(), cols.next(), cols.next()) else { continue };
        match k.trim() {
            "gameName" => name = Some(v.trim().to_string()),
            "path" => path = Some(PathBuf::from(v.trim())),
            _ => {}
        }
    }
    flush(&mut name, &mut path);
}

/// Heroic and legendary keep their own lists of what they installed, and Heroic one Wine
/// prefix per game.
fn heroic_installs(home: &Path, out: &mut Vec<Install>) {
    let config_roots: Vec<PathBuf> = if cfg!(target_os = "macos") {
        vec![home.join("Library/Application Support")]
    } else if cfg!(windows) {
        return;
    } else {
        vec![home.join(".config"), home.join(".var/app/com.heroicgameslauncher.hgl/config")]
    };
    for cfg in config_roots {
        let mut prefixes: HashMap<String, PathBuf> = HashMap::new();
        if let Ok(rd) = fs::read_dir(cfg.join("heroic/GamesConfig")) {
            for e in rd.flatten() {
                let Some(Value::Object(o)) = json_file(&e.path()) else { continue };
                for (app, conf) in o {
                    if let Some(p) = conf["winePrefix"].as_str() {
                        let p = PathBuf::from(p);
                        // Proton keeps `drive_c` one level down, under `pfx`.
                        let p = if p.join("pfx/drive_c").is_dir() { p.join("pfx") } else { p };
                        prefixes.insert(app, p);
                    }
                }
            }
        }
        for file in ["heroic/legendaryConfig/legendary/installed.json", "legendary/installed.json"] {
            let Some(Value::Object(o)) = json_file(&cfg.join(file)) else { continue };
            for (app, g) in o {
                out.push(Install {
                    store: "heroic epic",
                    name: g["title"].as_str().unwrap_or(&app).to_string(),
                    path: g["install_path"].as_str().map(PathBuf::from),
                    appid: None,
                    prefix: prefixes.get(&app).cloned().filter(|p| p.join("drive_c").is_dir()),
                });
            }
        }
        if let Some(v) = json_file(&cfg.join("heroic/gog_store/installed.json")) {
            for g in v["installed"].as_array().into_iter().flatten() {
                let path = g["install_path"].as_str().map(PathBuf::from);
                let app = g["appName"].as_str().unwrap_or_default();
                out.push(Install {
                    store: "heroic gog",
                    name: path.as_deref().map(folder_name).unwrap_or_default(),
                    path,
                    appid: None,
                    prefix: prefixes.get(app).cloned().filter(|p| p.join("drive_c").is_dir()),
                });
            }
        }
    }
}

fn lutris_installs(home: &Path, out: &mut Vec<Install>) {
    if cfg!(windows) || cfg!(target_os = "macos") {
        return;
    }
    for dir in [home.join(".config/lutris/games"), home.join(".local/share/lutris/games")] {
        let Ok(rd) = fs::read_dir(dir) else { continue };
        for e in rd.flatten() {
            let stem = e.path().file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
            // `celeste-1712345678.yml`: the number is when it was added.
            let name = match stem.rsplit_once('-') {
                Some((n, t)) if t.chars().all(|c| c.is_ascii_digit()) => n.to_string(),
                _ => stem.clone(),
            };
            let yml = fs::read_to_string(e.path()).unwrap_or_default();
            let field = |k: &str| {
                yml.lines()
                    .find_map(|l| l.trim().strip_prefix(k).map(|v| v.trim().trim_matches(['"', '\'']).to_string()))
                    .filter(|v| !v.is_empty())
            };
            let path = field("working_dir:")
                .map(PathBuf::from)
                .or_else(|| field("exe:").map(|x| PathBuf::from(x).parent().map(Path::to_path_buf).unwrap_or_default()));
            let prefix = field("prefix:").map(PathBuf::from).filter(|p| p.join("drive_c").is_dir());
            out.push(Install { store: "lutris", name, path, appid: None, prefix });
        }
    }
}

/// Folders people install games into by hand, on every drive.
fn folder_installs(out: &mut Vec<Install>) {
    if !cfg!(windows) {
        return;
    }
    let mut drives = vec![PathBuf::from("C:\\")];
    drives.extend(other_drives());
    for d in drives {
        for (store, sub) in [
            ("xbox", "XboxGames"),
            ("gog folder", "GOG Games"),
            ("epic folder", "Epic Games"),
            ("epic folder", "Program Files\\Epic Games"),
            ("games folder", "Games"),
        ] {
            let Ok(rd) = fs::read_dir(d.join(sub)) else { continue };
            for e in rd.flatten().filter(|e| e.path().is_dir()) {
                let mut path = e.path();
                // The Xbox app puts the game itself under `Content`.
                if store == "xbox" && path.join("Content").is_dir() {
                    path = path.join("Content");
                }
                out.push(Install {
                    store,
                    name: e.file_name().to_string_lossy().into_owned(),
                    path: Some(path),
                    appid: None,
                    prefix: None,
                });
            }
        }
    }
}

pub(super) fn installed_games(home: &Path) -> Vec<Install> {
    let mut out = Vec::new();
    steam_installs(home, &mut out);
    epic_installs(home, &mut out);
    gog_installs(&mut out);
    heroic_installs(home, &mut out);
    lutris_installs(home, &mut out);
    folder_installs(&mut out);
    out
}

/// Wine prefixes no store list names: the default ones, Bottles, Heroic's and Lutris'
/// default folders, and the Mac Wine wrappers.
fn loose_prefixes(home: &Path) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let push_children = |dir: PathBuf, via: &str, out: &mut Vec<(PathBuf, String)>| {
        let Ok(rd) = fs::read_dir(&dir) else { return };
        for e in rd.flatten() {
            for p in [e.path(), e.path().join("pfx")] {
                if p.join("drive_c").is_dir() {
                    out.push((p, via.to_string()));
                }
            }
        }
    };
    if cfg!(target_os = "macos") {
        push_children(home.join("Library/Application Support/CrossOver/Bottles"), "crossover bottle", &mut out);
        push_children(home.join("Library/Containers/com.isaacmarovitz.Whisky/Bottles"), "whisky bottle", &mut out);
    } else if !cfg!(windows) {
        let mut singles = vec![home.join(".wine"), home.join(".wine64")];
        if let Ok(w) = env::var("WINEPREFIX") {
            singles.push(PathBuf::from(w));
        }
        for p in singles {
            if p.join("drive_c").is_dir() {
                out.push((p, "wine prefix".into()));
            }
        }
        push_children(home.join(".local/share/bottles/bottles"), "bottles", &mut out);
        push_children(home.join(".var/app/com.usebottles.bottles/data/bottles/bottles"), "bottles", &mut out);
        push_children(home.join("Games/Heroic/Prefixes"), "heroic prefix", &mut out);
        push_children(home.join("Games"), "wine prefix", &mut out);
    }
    out
}

pub(super) fn installs_text(installs: &[Install]) -> String {
    let mut s = String::from("== installed games, from each store's own list (store | name -> folder)\n");
    if installs.is_empty() {
        s += "  (none found)\n";
    }
    for i in installs {
        let where_ = i.path.as_deref().or(i.prefix.as_deref()).map(|p| p.display().to_string()).unwrap_or_default();
        let id = i.appid.map(|a| format!(" {a}")).unwrap_or_default();
        s += &format!("  {}{id} | {} -> {where_}\n", i.store, i.name);
    }
    s
}

// ---- expanding catalog paths

#[derive(Clone)]
struct Env {
    vars: HashMap<&'static str, Vec<PathBuf>>,
}

impl Env {
    fn set(&mut self, k: &'static str, p: PathBuf) {
        let v = self.vars.entry(k).or_default();
        if !v.contains(&p) {
            v.push(p);
        }
    }
}

fn reg_shell_folder(value: &str) -> Option<PathBuf> {
    let out = command_text(
        "reg",
        &["query", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\User Shell Folders", "/v", value],
    )?;
    let line = out.lines().find(|l| l.contains("REG_"))?;
    let raw = line.split("REG_EXPAND_SZ").nth(1).or_else(|| line.split("REG_SZ").nth(1))?;
    Some(PathBuf::from(expand_env_vars(raw.trim())))
}

fn native_env(home: &Path) -> Env {
    let mut env_ = Env { vars: HashMap::new() };
    env_.set("home", home.to_path_buf());
    for r in steam_roots(home) {
        env_.set("root", r);
    }
    if cfg!(windows) {
        let var = |k: &str, fallback: PathBuf| env::var(k).map(PathBuf::from).unwrap_or(fallback);
        let local = var("LOCALAPPDATA", home.join("AppData/Local"));
        env_.set("winAppData", var("APPDATA", home.join("AppData/Roaming")));
        env_.set("winLocalAppDataLow", local.parent().unwrap_or(home).join("LocalLow"));
        env_.set("winLocalAppData", local);
        // Documents may be moved, often into OneDrive; the old place can still hold saves.
        if let Some(d) = reg_shell_folder("Personal") {
            env_.set("winDocuments", d);
        }
        env_.set("winDocuments", home.join("Documents"));
        if let Some(d) = reg_shell_folder("{4C5C32FF-BB9D-43b0-B5B4-2D72E54EAAA4}") {
            env_.set("winSavedGames", d);
        }
        env_.set("winSavedGames", home.join("Saved Games"));
        env_.set("winPublic", var("PUBLIC", PathBuf::from("C:\\Users\\Public")));
        env_.set("winProgramData", var("PROGRAMDATA", PathBuf::from("C:\\ProgramData")));
        env_.set("winDir", var("WINDIR", PathBuf::from("C:\\Windows")));
    } else if cfg!(target_os = "macos") {
        env_.set("xdgData", home.join("Library/Application Support"));
        env_.set("xdgConfig", home.join("Library/Application Support"));
        env_.set("xdgConfig", home.join("Library/Preferences"));
    } else {
        let xdg = |k: &str, fallback: &str| {
            env::var(k).ok().filter(|v| !v.is_empty()).map(PathBuf::from).unwrap_or_else(|| home.join(fallback))
        };
        env_.set("xdgData", xdg("XDG_DATA_HOME", ".local/share"));
        env_.set("xdgConfig", xdg("XDG_CONFIG_HOME", ".config"));
    }
    env_
}

fn prefix_env(pfx: &Path) -> Env {
    let c = pfx.join("drive_c");
    let mut users: Vec<PathBuf> = Vec::new();
    for u in ["steamuser", &env::var("USER").unwrap_or_default()] {
        let p = c.join("users").join(u);
        if !u.is_empty() && p.is_dir() && !users.contains(&p) {
            users.push(p);
        }
    }
    let mut e = Env { vars: HashMap::new() };
    for h in users {
        e.set("home", h.clone());
        e.set("winAppData", h.join("AppData/Roaming"));
        e.set("winLocalAppData", h.join("AppData/Local"));
        e.set("winLocalAppDataLow", h.join("AppData/LocalLow"));
        for d in ["Documents", "My Documents"] {
            if h.join(d).is_dir() {
                e.set("winDocuments", h.join(d));
            }
        }
        e.set("winSavedGames", h.join("Saved Games"));
    }
    e.set("winPublic", c.join("users/Public"));
    e.set("winProgramData", c.join("ProgramData"));
    e.set("winDir", c.join("windows"));
    e
}

fn glob_match(pat: &[u8], name: &[u8]) -> bool {
    let (mut p, mut n) = (0, 0);
    let (mut star, mut mark) = (None, 0);
    while n < name.len() {
        if p < pat.len() && (pat[p] == b'?' || pat[p].eq_ignore_ascii_case(&name[n])) {
            p += 1;
            n += 1;
        } else if p < pat.len() && pat[p] == b'*' {
            star = Some(p);
            mark = n;
            p += 1;
        } else if let Some(s) = star {
            p = s + 1;
            mark += 1;
            n = mark;
        } else {
            return false;
        }
    }
    pat[p..].iter().all(|&c| c == b'*')
}

type Listing = Rc<Vec<(String, PathBuf, bool)>>;

struct Walker {
    cache: HashMap<PathBuf, Listing>,
    budget: usize,
}

impl Walker {
    fn list(&mut self, dir: &Path) -> Listing {
        if let Some(l) = self.cache.get(dir) {
            return l.clone();
        }
        let mut v = Vec::new();
        if self.budget > 0 {
            self.budget -= 1;
            if let Ok(rd) = fs::read_dir(dir) {
                for e in rd.flatten() {
                    let is_dir = e.file_type().is_ok_and(|t| t.is_dir() || (t.is_symlink() && e.path().is_dir()));
                    v.push((e.file_name().to_string_lossy().to_lowercase(), e.path(), is_dir));
                }
            }
        }
        let l = Rc::new(v);
        self.cache.insert(dir.to_path_buf(), l.clone());
        l
    }

    /// Segment by segment, case-insensitive everywhere: catalog paths are written for
    /// Windows, and on Linux a Proton prefix or a port keeps the case it likes.
    fn walk(&mut self, cur: &Path, segs: &[String], globstar_depth: usize, out: &mut Vec<PathBuf>) {
        if out.len() > 64 {
            return;
        }
        let Some((seg, rest)) = segs.split_first() else {
            out.push(cur.to_path_buf());
            return;
        };
        match seg.as_str() {
            "." => self.walk(cur, rest, globstar_depth, out),
            ".." => {
                if let Some(p) = cur.parent() {
                    self.walk(p, rest, globstar_depth, out);
                }
            }
            "**" => {
                self.walk(cur, rest, globstar_depth, out);
                if globstar_depth > 0 {
                    for (_, child, is_dir) in self.list(cur).iter() {
                        if *is_dir {
                            self.walk(child, segs, globstar_depth - 1, out);
                        }
                    }
                }
            }
            s if s.contains(['*', '?']) => {
                let pat = s.to_lowercase();
                for (name, child, is_dir) in self.list(cur).iter() {
                    if glob_match(pat.as_bytes(), name.as_bytes()) && (*is_dir || rest.is_empty()) {
                        self.walk(child, rest, globstar_depth, out);
                    }
                }
            }
            s => {
                let low = s.to_lowercase();
                let hit = self.list(cur).iter().find(|(n, _, _)| *n == low).map(|(_, p, d)| (p.clone(), *d));
                if let Some((child, is_dir)) = hit {
                    if is_dir || rest.is_empty() {
                        self.walk(&child, rest, globstar_depth, out);
                    }
                }
            }
        }
    }
}

struct Expansion<'a> {
    env: &'a Env,
    bases: &'a [PathBuf],
    appid: Option<u64>,
    user: &'a str,
}

fn expand(w: &mut Walker, template: &str, x: &Expansion, out: &mut Vec<PathBuf>) -> bool {
    let mut t = template.replace('\\', "/").replace("<winLocalAppData>Low", "<winLocalAppDataLow>");
    t = t.replace("<storeUserId>", "*").replace("<osUserName>", &x.user);
    t = t.replace("<storeGameId>", &x.appid.map(|a| a.to_string()).unwrap_or_else(|| "*".into()));
    let segs: Vec<&str> = t.split('/').collect();
    let first = segs[0];
    let starts: Vec<PathBuf> = if let Some(ph) = first.strip_prefix('<').and_then(|f| f.strip_suffix('>')) {
        match ph {
            "base" | "game" => x.bases.to_vec(),
            _ => x.env.vars.get(ph).cloned().unwrap_or_default(),
        }
    } else if cfg!(windows) && first.len() == 2 && first.ends_with(':') {
        vec![PathBuf::from(format!("{first}\\"))]
    } else if !cfg!(windows) && first.is_empty() && t.starts_with('/') {
        vec![PathBuf::from("/")]
    } else {
        return false;
    };
    let rest: Vec<String> = segs[1..].iter().filter(|s| !s.is_empty()).map(|s| s.to_string()).collect();
    if rest.iter().any(|s| s.contains('<')) {
        return false;
    }
    for s in starts {
        w.walk(&s, &rest, 6, out);
    }
    true
}

// ---- comparing with the AI

pub(super) struct Hit {
    slug: String,
    name: String,
    template: String,
    via: String,
    folder: PathBuf,
    files: usize,
    bytes: u64,
}

fn count_files(dir: &Path, depth: usize, budget: &mut usize, files: &mut usize, bytes: &mut u64) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let Ok(t) = e.file_type() else { continue };
        if t.is_dir() {
            if depth > 0 {
                count_files(&e.path(), depth - 1, budget, files, bytes);
            }
        } else if t.is_file() {
            *files += 1;
            *bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
        }
    }
}

/// Where a path really points: `~/.steam/steam` is a link to `~/.steam/debian-installation`
/// on some systems, and the AI and this check may each have walked a different one.
fn real_path(p: &str) -> String {
    let real = fs::canonicalize(p).map(|c| c.display().to_string()).unwrap_or_else(|_| p.to_string());
    norm_path(real.trim_start_matches("\\\\?\\"))
}

fn norm_path(p: &str) -> String {
    let s = p.replace('\\', "/");
    let s = s.trim_end_matches('/');
    if cfg!(windows) || cfg!(target_os = "macos") {
        s.to_lowercase()
    } else {
        s.to_string()
    }
}

fn human_size(b: u64) -> String {
    match b {
        b if b >= 1 << 30 => format!("{:.1} GB", b as f64 / (1u64 << 30) as f64),
        b if b >= 1 << 20 => format!("{:.1} MB", b as f64 / (1u64 << 20) as f64),
        b => format!("{:.1} KB", b as f64 / 1024.0),
    }
}

struct AiIndex<'a> {
    tracks: Vec<String>,
    reviews: Vec<String>,
    discarded: HashMap<String, &'a Value>,
    visited: HashMap<String, &'a Value>,
}

impl<'a> AiIndex<'a> {
    fn new(ai: &'a Value) -> Self {
        let rows = |key: &str| -> Vec<&'a Value> { ai[key].as_array().into_iter().flatten().collect() };
        let paths = |key: &str| -> Vec<String> {
            rows(key).iter().filter_map(|x| x["path"].as_str()).map(real_path).collect()
        };
        let by_path = |key: &str, field: &str| -> HashMap<String, &'a Value> {
            rows(key).into_iter().filter_map(|v| Some((real_path(v[field].as_str()?), v))).collect()
        };
        AiIndex {
            tracks: paths("tracks"),
            reviews: paths("reviews"),
            discarded: by_path("discarded", "path"),
            visited: by_path("visited", "virtual_path"),
        }
    }
}

/// What the AI decided about one folder the catalog says holds saves.
fn ai_verdict(folder: &str, ai: &AiIndex) -> (&'static str, String) {
    let f = real_path(folder);
    let (tracks, reviews) = (&ai.tracks, &ai.reviews);
    if tracks.contains(&f) {
        return ("FOUND", "TRACK".into());
    }
    if reviews.contains(&f) {
        return ("FOUND", "REVIEW".into());
    }
    for (label, list) in [("TRACK", tracks), ("REVIEW", reviews)] {
        if let Some(p) = list.iter().find(|p| p.starts_with(&format!("{f}/"))) {
            return ("PARTLY", format!("{label} of a subfolder: {}", &p[f.len()..]));
        }
    }
    for (label, list) in [("TRACK", tracks), ("REVIEW", reviews)] {
        if let Some(p) = list.iter().find(|p| f.starts_with(&format!("{p}/"))) {
            return ("WIDER", format!("{label} of a parent folder: {p}"));
        }
    }
    if let Some(d) = ai.discarded.get(&f) {
        return ("MISSED", format!("looked at, kept for review then dropped: {}", d["discard_reason"].as_str().unwrap_or("?")));
    }
    let visited = &ai.visited;
    let describe = |v: &Value| {
        let guard = v["hard_guard"].as_str().map(|g| format!(" [{g}]")).unwrap_or_default();
        format!("{} {}{}", v["decision"].as_str().unwrap_or("?"), v["explorer_action"].as_str().unwrap_or("?"), guard)
    };
    if let Some(v) = visited.get(&f) {
        return ("MISSED", format!("looked at: {}", describe(v)));
    }
    let mut cur = f.as_str();
    while let Some((parent, _)) = cur.rsplit_once('/') {
        if let Some(v) = visited.get(parent) {
            return ("MISSED", format!("not reached, stopped at {parent}: {}", describe(v)));
        }
        cur = parent;
    }
    ("MISSED", "outside every place the AI looked".into())
}

pub(super) struct Report {
    pub text: String,
    pub json: Value,
    pub adult_appids: Vec<(u64, String)>,
}

pub(super) fn run(catalog: &Path, installs: &[Install], ai: &Value) -> Report {
    let t0 = Instant::now();
    let entries: Vec<Entry> = match fs::read_to_string(catalog).map(|s| serde_json::from_str(&s)) {
        Ok(Ok(e)) => e,
        _ => {
            return Report {
                text: format!("Catalog check: could not read the catalog at {}\n", catalog.display()),
                json: json!({ "error": "catalog not readable" }),
                adult_appids: Vec::new(),
            }
        }
    };
    let home = PathBuf::from(env::var("HOME").or_else(|_| env::var("USERPROFILE")).unwrap_or_default());
    let native = native_env(&home);
    let adult_appids: Vec<(u64, String)> = entries
        .iter()
        .filter_map(|e| {
            let name = [e.display_name.as_str(), e.slug.as_str()].into_iter().find(|n| super::is_adult_name(n))?;
            Some(e.steam_app_id.iter().chain(&e.steam_extra_ids).map(move |id| (*id, name.to_string())))
        })
        .flatten()
        .collect();

    let mut by_appid: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut by_key: HashMap<String, Option<usize>> = HashMap::new();
    for (i, e) in entries.iter().enumerate() {
        for id in e.steam_app_id.iter().chain(e.steam_extra_ids.iter()) {
            by_appid.entry(*id).or_default().push(i);
        }
        let keys: HashSet<String> = e
            .install_dirs
            .iter()
            .map(String::as_str)
            .chain([e.display_name.as_str(), e.slug.as_str()])
            .map(norm_key)
            .filter(|k| k.len() >= 3)
            .collect();
        for k in keys {
            by_key.entry(k).and_modify(|v| *v = None).or_insert(Some(i));
        }
    }
    let mut bases: HashMap<usize, Vec<PathBuf>> = HashMap::new();
    // Every prefix is searched for every game: a prefix holds whatever ran in it, and the
    // ones Steam makes for games added by hand carry no catalog app id.
    let mut pfx_list: Vec<(PathBuf, String)> = Vec::new();
    let mut pfx_seen: HashSet<PathBuf> = HashSet::new();
    let labelled = installs.iter().filter_map(|i| {
        let p = i.prefix.clone()?;
        let via = match (i.store, i.appid) {
            ("steam" | "steam prefix", Some(id)) => format!("proton prefix {id}"),
            (store, _) => format!("{store} prefix"),
        };
        Some((p, via))
    });
    for (p, via) in labelled.chain(loose_prefixes(&home)) {
        if pfx_seen.insert(fs::canonicalize(&p).unwrap_or_else(|_| p.clone())) {
            pfx_list.push((p, via));
        }
    }
    let pfx_envs: Vec<(Env, String)> = pfx_list.iter().map(|(p, via)| (prefix_env(p), via.clone())).collect();
    for ins in installs {
        let mut games: Vec<usize> = ins.appid.and_then(|a| by_appid.get(&a).cloned()).unwrap_or_default();
        if games.is_empty() {
            let folder = ins.path.as_deref().map(folder_name).unwrap_or_default();
            for k in [norm_key(&folder), norm_key(&ins.name)] {
                if let Some(Some(i)) = by_key.get(&k) {
                    games = vec![*i];
                    break;
                }
            }
        }
        for g in games {
            if let Some(p) = &ins.path {
                let b = bases.entry(g).or_default();
                if !b.contains(p) {
                    b.push(p.clone());
                }
            }
        }
    }

    let mut walker = Walker { cache: HashMap::new(), budget: 200_000 };
    let mut hits: Vec<Hit> = Vec::new();
    let mut seen: HashSet<(usize, PathBuf)> = HashSet::new();
    let (mut tried, mut skipped) = (0usize, 0usize);
    let no_bases: Vec<PathBuf> = Vec::new();
    let user = env::var("USER").or_else(|_| env::var("USERNAME")).unwrap_or_default();
    for (i, e) in entries.iter().enumerate() {
        let game_bases = bases.get(&i).unwrap_or(&no_bases);
        let mut jobs: Vec<(&str, &Env, String)> = Vec::new();
        let native_list: &[Item] = if cfg!(windows) {
            &e.paths.windows
        } else if cfg!(target_os = "macos") {
            &e.paths.mac
        } else {
            &e.paths.linux
        };
        for it in native_list.iter().filter(|it| it.is_save()) {
            // Windows-style paths in the Linux and Mac lists are for Wine, checked per prefix.
            // Except `Saved Games`: Unity and Unreal ports keep that Windows habit natively.
            if !cfg!(windows) && it.path.starts_with("<win") && !it.path.starts_with("<winSavedGames>") {
                continue;
            }
            jobs.push((it.path.as_str(), &native, "native".into()));
        }
        // Inside a prefix: the Windows list, plus the Windows-style lines of the native list.
        // `<home>` of the native list is the real home, never the prefix's.
        let wine_extra = if cfg!(target_os = "macos") { &e.paths.mac } else { &e.paths.linux };
        let wine_items = e.paths.windows.iter()
            .filter(|it| it.path.starts_with("<win") || it.path.starts_with("<home>"))
            .chain(wine_extra.iter().filter(|it| it.path.starts_with("<win")));
        let mut wine: Vec<&str> = Vec::new();
        for it in wine_items.filter(|it| it.is_save()) {
            if !wine.contains(&it.path.as_str()) {
                wine.push(it.path.as_str());
            }
        }
        for (penv, via) in &pfx_envs {
            for p in &wine {
                jobs.push((p, penv, via.clone()));
            }
        }
        for (template, env_, via) in jobs {
            if template.starts_with("<base>") || template.starts_with("<game>") {
                if game_bases.is_empty() {
                    continue;
                }
            }
            let mut found = Vec::new();
            let x = Expansion { env: env_, bases: game_bases, appid: e.steam_app_id, user: &user };
            if !expand(&mut walker, template, &x, &mut found) {
                skipped += 1;
                continue;
            }
            tried += 1;
            for p in found {
                let folder = if p.is_dir() { p.clone() } else { p.parent().map(Path::to_path_buf).unwrap_or_default() };
                if !seen.insert((i, folder.clone())) {
                    continue;
                }
                let (mut files, mut bytes, mut budget) = (0usize, 0u64, 20_000usize);
                if p.is_dir() {
                    count_files(&p, 8, &mut budget, &mut files, &mut bytes);
                } else {
                    files = 1;
                    bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                }
                hits.push(Hit {
                    slug: e.slug.clone(),
                    name: e.display_name.clone(),
                    template: template.to_string(),
                    via: via.clone(),
                    folder,
                    files,
                    bytes,
                });
            }
        }
    }
    let elapsed = t0.elapsed().as_secs_f64() * 1000.0;

    hits.sort_by(|a, b| a.slug.cmp(&b.slug).then(a.folder.cmp(&b.folder)));
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    let mut lines = String::new();
    let mut rows = Vec::new();
    let mut games_with_saves: HashSet<&str> = HashSet::new();
    let index = AiIndex::new(ai);
    for h in &hits {
        let folder = h.folder.display().to_string();
        let (verdict, detail) = if h.files == 0 { ("EMPTY", String::new()) } else { ai_verdict(&folder, &index) };
        *counts.entry(verdict).or_default() += 1;
        if h.files > 0 {
            games_with_saves.insert(&h.slug);
        }
        let via = if h.via == "native" { String::new() } else { format!(", {}", h.via) };
        lines += &format!(
            "  {verdict:<7} {detail} | {} -> {folder} [{} files, {}{via}]\n",
            h.slug,
            h.files,
            human_size(h.bytes)
        );
        rows.push(json!({
            "slug": h.slug, "name": h.name, "template": h.template, "via": h.via,
            "folder": folder, "files": h.files, "bytes": h.bytes,
            "ai": verdict, "ai_detail": detail,
        }));
    }
    let c = |k: &str| counts.get(k).copied().unwrap_or(0);
    let text = format!(
        "Catalog check:      {} games with saves in {} folders ({} more folders empty), {} installed games known, in {:.0} ms\n\
         AI against it:      {} found, {} partly (a subfolder), {} wider (a parent), {} MISSED\n\
         Paths tried:        {} ({} could not be expanded here)\n{}",
        games_with_saves.len(),
        hits.len() - c("EMPTY"),
        c("EMPTY"),
        installs.len(),
        elapsed,
        c("FOUND"),
        c("PARTLY"),
        c("WIDER"),
        c("MISSED"),
        tried,
        skipped,
        lines
    );
    let json = json!({
        "elapsed_ms": elapsed,
        "games_with_saves": games_with_saves.len(),
        "installed_games": installs.len(),
        "found": c("FOUND"), "partly": c("PARTLY"), "wider": c("WIDER"), "missed": c("MISSED"), "empty": c("EMPTY"),
        "folders": rows,
    });
    Report { text, json, adult_appids }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn globs_are_case_blind() {
        assert!(glob_match(b"*.sav", b"slot1.sav"));
        assert!(glob_match(b"save?", b"save1"));
        assert!(glob_match(b"*", b"anything"));
        assert!(!glob_match(b"*.sav", b"slot1.bak"));
        assert!(glob_match(b"profile*", b"profile"));
    }

    #[test]
    fn templates_expand_against_a_fake_home() {
        let tmp = env::temp_dir().join(format!("hoard-check-{}", std::process::id()));
        let saves = tmp.join("AppData/Roaming/Factorio/saves");
        fs::create_dir_all(&saves).unwrap();
        fs::write(saves.join("world.zip"), b"x").unwrap();
        fs::create_dir_all(tmp.join("Game/Deep/A/Saves")).unwrap();
        fs::write(tmp.join("Game/Deep/A/Saves/1.sav"), b"x").unwrap();

        let mut env_ = Env { vars: HashMap::new() };
        env_.set("winAppData", tmp.join("AppData/Roaming"));
        let bases = vec![tmp.join("Game")];
        let x = Expansion { env: &env_, bases: &bases, appid: None, user: "alice" };
        let mut w = Walker { cache: HashMap::new(), budget: 1000 };

        let mut out = Vec::new();
        assert!(expand(&mut w, "<winAppData>/FACTORIO/saves", &x, &mut out));
        assert_eq!(out, vec![saves.clone()]);

        out.clear();
        assert!(expand(&mut w, "<base>/**/Saves/*.sav", &x, &mut out));
        assert_eq!(out, vec![tmp.join("Game/Deep/A/Saves/1.sav")]);

        out.clear();
        assert!(!expand(&mut w, "HKEY_CURRENT_USER/Software/X", &x, &mut out));
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn the_ai_verdict_reads_paths_either_way() {
        let ai = json!({
            "tracks": [{ "path": "C:\\Users\\a\\AppData\\Roaming\\Factorio\\saves" }],
            "reviews": [], "discarded": [],
            "visited": [{ "virtual_path": "C:\\Users\\a\\AppData\\Roaming\\Other", "decision": "REJECT", "explorer_action": "REJECT", "hard_guard": "nongame_app_dir" }],
        });
        let ai = AiIndex::new(&ai);
        assert_eq!(ai_verdict("C:/Users/a/AppData/Roaming/Factorio/saves", &ai).0, "FOUND");
        assert_eq!(ai_verdict("C:/Users/a/AppData/Roaming/Factorio", &ai).0, "PARTLY");
        assert_eq!(ai_verdict("C:/Users/a/AppData/Roaming/Factorio/saves/x", &ai).0, "WIDER");
        let (v, d) = ai_verdict("C:/Users/a/AppData/Roaming/Other/saves", &ai);
        assert_eq!(v, "MISSED");
        assert!(d.contains("nongame_app_dir"), "{d}");
    }
}
