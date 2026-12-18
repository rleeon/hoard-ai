//! `collect`: the single command a tester runs. It times the model, explores the machine
//! read-only, lists the folder names games usually live in, hides what a tester would not
//! want to share, and leaves one zip on the desktop to send back.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

mod check;

// ---- adult titles

/// Whole words that mark an adult title. Kept to words: `sex` alone would hide Essex.
const ADULT_WORDS: &[&str] = &[
    "sex", "sexy", "xxx", "lewd", "nude", "nudes", "naked", "erotic", "erotica", "milf", "dilf",
    "fetish", "bdsm", "boobs", "tits", "slut", "sluts", "horny", "lust", "lustful", "harem",
    "ntr", "r18", "hgame", "nympho", "stripper", "striptease", "brothel", "camgirl", "futa",
    "porn", "porno", "hentai", "ecchi", "oppai", "eroge", "nsfw", "succubus", "netorare",
    "futanari", "onlyfans",
];
/// Fragments distinctive enough to match inside a run of letters (`KoikatsuParty`).
const ADULT_FRAGMENTS: &[&str] = &[
    "hentai", "porn", "nsfw", "koikatsu", "koikatu", "honeyselect", "aishoujo", "sexybeach",
    "summertimesaga", "nutaku", "fakku", "kaguragames", "mangagamer", "jastusa",
    "treasureofnadia", "beingadik", "milfycity", "lusttheory", "eroge", "futanari", "succubus",
    "netorare", "oppai", "ecchi", "onlyfans", "xxx",
];
const ADULT_RAW: &[&str] = &["エロ", "エッチ", "18禁", "成人向け", "r-18"];

fn words_of(name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut prev_lower = false;
    for c in name.chars() {
        if !c.is_alphanumeric() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur).to_lowercase());
            }
            prev_lower = false;
            continue;
        }
        // `SexyBeach` is two words.
        if c.is_uppercase() && prev_lower && !cur.is_empty() {
            out.push(std::mem::take(&mut cur).to_lowercase());
        }
        prev_lower = c.is_lowercase();
        cur.push(c);
    }
    if !cur.is_empty() {
        out.push(cur.to_lowercase());
    }
    out
}

fn norm_key(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

pub(crate) fn is_adult_name(name: &str) -> bool {
    let low = name.to_lowercase();
    if ADULT_RAW.iter().any(|f| low.contains(f)) {
        return true;
    }
    let key = norm_key(name);
    if ADULT_FRAGMENTS.iter().any(|f| key.contains(f)) {
        return true;
    }
    words_of(name).iter().any(|w| ADULT_WORDS.contains(&w.as_str()))
}

// ---- redaction

/// Case-insensitive (ASCII) replace of whole-word matches: the match must not touch a letter
/// or digit on either side, so hiding a game called `Lust` leaves `Illustrator` alone.
fn ci_replace_bounded(text: &str, needle: &str, repl: &str) -> String {
    if needle.is_empty() {
        return text.to_string();
    }
    let hay = text.as_bytes();
    let nb = needle.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut i = 0usize;
    while i + nb.len() <= hay.len() {
        if hay[i..i + nb.len()].eq_ignore_ascii_case(nb)
            && text.is_char_boundary(i)
            && text.is_char_boundary(i + nb.len())
        {
            // Only a needle edge that is itself a letter or digit needs a boundary: `/alice/`
            // is already delimited by its slashes.
            let edge_alnum = |c: Option<char>| c.is_some_and(char::is_alphanumeric);
            let before_ok = !edge_alnum(needle.chars().next())
                || !edge_alnum(text[..i].chars().next_back());
            let after_ok = !edge_alnum(needle.chars().next_back())
                || !edge_alnum(text[i + nb.len()..].chars().next());
            if before_ok && after_ok {
                out.push_str(&text[last..i]);
                out.push_str(repl);
                i += nb.len();
                last = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&text[last..]);
    out
}

struct Redactor {
    homes: Vec<String>,
    user: Option<String>,
    host: Option<String>,
    adult_names: Vec<String>,
    placeholders: HashMap<String, String>,
    /// Steam app ids of the catalog's adult titles, with the title.
    adult_appids: HashMap<u64, String>,
    homes_hidden: bool,
    steam_ids_hidden: usize,
}

impl Redactor {
    fn new() -> Self {
        let mut homes = Vec::new();
        for var in ["HOME", "USERPROFILE"] {
            if let Ok(h) = env::var(var) {
                let h = h.trim_end_matches(['/', '\\']).to_string();
                if h.len() > 3 {
                    homes.push(h.replace('\\', "\\\\"));
                    homes.push(h.replace('\\', "/"));
                    homes.push(h);
                }
            }
        }
        // Longest first, so the JSON-escaped spelling goes before its plain form.
        homes.sort_by_key(|h| std::cmp::Reverse(h.len()));
        homes.dedup();
        let user = env::var("USER")
            .or_else(|_| env::var("USERNAME"))
            .ok()
            .filter(|u| u.len() >= 2);
        let host = env::var("COMPUTERNAME")
            .or_else(|_| env::var("HOSTNAME"))
            .ok()
            .or_else(|| fs::read_to_string("/etc/hostname").ok())
            .map(|h| h.trim().to_string())
            .filter(|h| h.len() >= 4);
        Redactor {
            homes,
            user,
            host,
            adult_names: Vec::new(),
            placeholders: HashMap::new(),
            adult_appids: HashMap::new(),
            homes_hidden: false,
            steam_ids_hidden: 0,
        }
    }

    fn learn(&mut self, candidate: &str) {
        let c = candidate.trim().trim_matches(['"', '\'']);
        if c.len() < 2 || !is_adult_name(c) {
            return;
        }
        let key = norm_key(c);
        let n = self.placeholders.len() + 1;
        self.placeholders
            .entry(if key.is_empty() { c.to_lowercase() } else { key })
            .or_insert_with(|| format!("adult-game-{n}"));
        if !self.adult_names.iter().any(|a| a == c) {
            self.adult_names.push(c.to_string());
        }
    }

    fn learn_path_like(&mut self, s: &str) {
        self.learn(s);
        for seg in s.split(['/', '\\']) {
            self.learn(seg);
        }
    }

    fn learn_json(&mut self, v: &serde_json::Value) {
        match v {
            serde_json::Value::String(s) => self.learn_path_like(s),
            serde_json::Value::Array(a) => a.iter().for_each(|x| self.learn_json(x)),
            serde_json::Value::Object(o) => o.values().for_each(|x| self.learn_json(x)),
            _ => {}
        }
    }

    /// `| <slug> -> <path> [TAG]` lines of the text report (the hoardd comparison is only
    /// in the text form), and the trailing path of `--all` rows.
    fn learn_text(&mut self, text: &str) {
        for line in text.lines() {
            if let Some((left, right)) = line.split_once(" -> ") {
                if let Some(slug) = left.rsplit(" | ").next() {
                    self.learn(slug);
                }
                let path = right.split(" [").next().unwrap_or(right);
                self.learn_path_like(path);
            } else if let Some((_, path)) = line.rsplit_once(" | ") {
                self.learn_path_like(path);
            }
        }
    }

    fn hide_user_segment(&self, text: &str) -> String {
        let Some(user) = self.user.as_deref() else {
            return text.to_string();
        };
        let mut out = text.to_string();
        // The machine name first: it often contains the user name (`alice-desktop`).
        if let Some(host) = self.host.as_deref() {
            out = ci_replace_bounded(&out, host, "<pc>");
        }
        for pre in ["users", "Users", "USERS", "home"] {
            for sep in ["/", "\\\\", "\\"] {
                out = ci_replace_bounded(&out, &format!("{pre}{sep}{user}"), &format!("{pre}{sep}<user>"));
            }
        }
        // The user name as any whole folder of a path, wherever the home was moved.
        for sep in ["/", "\\\\", "\\"] {
            out = ci_replace_bounded(&out, &format!("{sep}{user}{sep}"), &format!("{sep}<user>{sep}"));
        }
        // Tools bake it into folder names too (`hsperfdata_<user>`, `c-users-<user>-project`).
        // Short names are left to the path rules above: `pc` or `dev` would eat real words.
        if user.len() >= 4 {
            out = ci_replace_bounded(&out, user, "<user>");
        }
        out
    }

    /// Steam's `userdata/<account id>` names a person's Steam account.
    fn hide_steam_ids(&mut self, text: &str) -> String {
        let low = text.to_ascii_lowercase();
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        let mut from = 0usize;
        while let Some(pos) = low[from..].find("userdata") {
            let start = from + pos + "userdata".len();
            let bytes = text.as_bytes();
            let mut j = start;
            while j < bytes.len() && (bytes[j] == b'/' || bytes[j] == b'\\') {
                j += 1;
            }
            let digits_start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > digits_start && j - digits_start >= 3 && digits_start > start {
                out.push_str(&text[last..digits_start]);
                out.push_str("<steamid>");
                last = j;
                self.steam_ids_hidden += 1;
            }
            from = j.max(start);
        }
        out.push_str(&text[last..]);
        self.hide_steam_id64(&out)
    }

    /// The 64-bit form (`7656119...`, 17 digits) opens the person's public Steam profile.
    /// Games put it in their own save folders (`Age of Empires 3 DE/<id>/Savegame`): a real
    /// PC leaked it 58 times outside `userdata`.
    fn hide_steam_id64(&mut self, text: &str) -> String {
        let b = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        let mut i = 0usize;
        while i + 17 <= b.len() {
            let run = &b[i..i + 17];
            let free_before = i == 0 || !b[i - 1].is_ascii_digit();
            let free_after = b.get(i + 17).is_none_or(|c| !c.is_ascii_digit());
            if free_before && free_after && run.starts_with(b"7656119") && run.iter().all(u8::is_ascii_digit) {
                out.push_str(&text[last..i]);
                out.push_str("<steamid>");
                self.steam_ids_hidden += 1;
                i += 17;
                last = i;
                continue;
            }
            i += 1;
        }
        out.push_str(&text[last..]);
        out
    }

    fn placeholder_of(&mut self, name: &str) -> String {
        self.learn(name);
        let key = norm_key(name);
        let key = if key.is_empty() { name.to_lowercase() } else { key };
        self.placeholders.get(&key).cloned().unwrap_or_else(|| "[adult]".into())
    }

    /// An app id names its game as surely as the title: anyone can look it up. Hidden where
    /// it stands as a path folder or inside a quoted string; `loose` also takes one between
    /// spaces or alone on a line, which only plain text has (in JSON that is a number field).
    fn hide_adult_appids(&mut self, text: &str, loose: bool) -> String {
        if self.adult_appids.is_empty() {
            return text.to_string();
        }
        let b = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let (mut last, mut i) = (0usize, 0usize);
        while i < b.len() {
            if !b[i].is_ascii_digit() || (i > 0 && b[i - 1].is_ascii_alphanumeric()) {
                i += 1;
                continue;
            }
            let mut j = i;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let prev = if i == 0 { b'\n' } else { b[i - 1] };
            let next = b.get(j).copied().unwrap_or(b'\n');
            let in_path = matches!(prev, b'/' | b'\\') && !next.is_ascii_alphanumeric();
            let in_string = next == b'"';
            let bare = loose
                && matches!(prev, b' ' | b'\n' | b'\t')
                && matches!(next, b' ' | b'\n' | b'\r' | b']' | b'/' | b'\\');
            let name = text[i..j].parse::<u64>().ok().and_then(|id| self.adult_appids.get(&id)).cloned();
            if let (true, Some(name)) = (in_path || in_string || bare, name) {
                let ph = self.placeholder_of(&name);
                out.push_str(&text[last..i]);
                out.push_str(&ph);
                last = j;
            }
            i = j;
        }
        out.push_str(&text[last..]);
        out
    }

    fn apply(&mut self, text: &str) -> String {
        let mut out = text.to_string();
        for h in &self.homes {
            let replaced = ci_replace_bounded(&out, h, "~");
            if replaced != out {
                self.homes_hidden = true;
                out = replaced;
            }
        }
        out = self.hide_user_segment(&out);
        out = self.hide_steam_ids(&out);
        out = self.hide_adult_appids(&out, false);
        let mut names = self.adult_names.clone();
        names.sort_by_key(|n| std::cmp::Reverse(n.len()));
        for n in &names {
            let key = norm_key(n);
            let key = if key.is_empty() { n.to_lowercase() } else { key };
            if let Some(ph) = self.placeholders.get(&key) {
                out = ci_replace_bounded(&out, n, ph);
            }
        }
        // Anything a name scan missed (a title inside a sentence): hide the word itself.
        let mut tokens: Vec<String> = out
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| !t.is_empty() && is_adult_name(t) && !t.starts_with("adult"))
            .map(str::to_string)
            .collect();
        tokens.sort_by_key(|t| std::cmp::Reverse(t.len()));
        tokens.dedup();
        for t in tokens {
            out = ci_replace_bounded(&out, &t, "[adult]");
        }
        out
    }
}

// ---- what the machine has

fn run_capture(exe: &Path, args: &[String]) -> (String, String) {
    match Command::new(exe).args(args).stdin(Stdio::null()).output() {
        Ok(o) => (
            String::from_utf8_lossy(&o.stdout).into_owned(),
            String::from_utf8_lossy(&o.stderr).into_owned(),
        ),
        Err(e) => (String::new(), format!("could not run {:?}: {e}\n", args)),
    }
}

fn command_text(cmd: &str, args: &[&str]) -> Option<String> {
    let o = Command::new(cmd).args(args).stdin(Stdio::null()).stderr(Stdio::null()).output().ok()?;
    let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

fn system_info() -> String {
    let mut s = format!("os: {} {}\n", env::consts::OS, env::consts::ARCH);
    if cfg!(target_os = "macos") {
        s += &command_text("sw_vers", &[]).unwrap_or_default();
        s += "\n";
        s += &format!("cpu: {}\n", command_text("sysctl", &["-n", "machdep.cpu.brand_string"]).unwrap_or_default());
    } else if cfg!(windows) {
        s += &format!("version: {}\n", command_text("cmd", &["/C", "ver"]).unwrap_or_default());
        s += &format!("cpu: {}\n", env::var("PROCESSOR_IDENTIFIER").unwrap_or_default());
    } else {
        if let Ok(osr) = fs::read_to_string("/etc/os-release") {
            if let Some(l) = osr.lines().find(|l| l.starts_with("PRETTY_NAME=")) {
                s += &format!("distro: {}\n", l.trim_start_matches("PRETTY_NAME=").trim_matches('"'));
            }
        }
        if let Ok(k) = fs::read_to_string("/proc/sys/kernel/osrelease") {
            s += &format!("kernel: {}\n", k.trim());
        }
        if let Ok(ci) = fs::read_to_string("/proc/cpuinfo") {
            if let Some(l) = ci.lines().find(|l| l.starts_with("model name")) {
                s += &format!("cpu: {}\n", l.split(':').nth(1).unwrap_or("").trim());
            }
        }
        for var in ["XDG_CURRENT_DESKTOP", "XDG_SESSION_TYPE"] {
            if let Ok(v) = env::var(var) {
                s += &format!("{}: {v}\n", var.to_lowercase());
            }
        }
    }
    s += &format!(
        "threads: {}\n",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0)
    );
    s
}

/// Folder names only, never files: a game shows up as a folder, a private document as a file.
fn list_dirs(path: &Path) -> String {
    let Ok(rd) = fs::read_dir(path) else {
        return "  (not present)\n".into();
    };
    let mut names: Vec<String> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort_by_key(|n| n.to_lowercase());
    let total = names.len();
    let mut s: String = names.iter().take(500).map(|n| format!("  {n}\n")).collect();
    if total > 500 {
        s += &format!("  ... and {} more\n", total - 500);
    }
    if total == 0 {
        s += "  (empty)\n";
    }
    s
}

fn steam_roots(home: &Path) -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        for var in ["ProgramFiles(x86)", "ProgramFiles"] {
            if let Ok(pf) = env::var(var) {
                roots.push(PathBuf::from(pf).join("Steam"));
            }
        }
    } else if cfg!(target_os = "macos") {
        roots.push(home.join("Library/Application Support/Steam"));
    } else {
        roots.push(home.join(".steam/steam"));
        roots.push(home.join(".local/share/Steam"));
        roots.push(home.join(".var/app/com.valvesoftware.Steam/.local/share/Steam"));
    }
    let mut seen = Vec::new();
    roots.retain(|r| {
        let c = fs::canonicalize(r).unwrap_or_else(|_| r.clone());
        let keep = r.is_dir() && !seen.contains(&c);
        seen.push(c);
        keep
    });
    roots
}

fn steam_libraries(root: &Path) -> Vec<PathBuf> {
    let mut libs = vec![root.to_path_buf()];
    // The list names the root again in its own spelling (`~/.steam/debian-installation`
    // for `~/.steam/steam`), so compare where they really point.
    let mut seen = vec![fs::canonicalize(root).unwrap_or_else(|_| root.to_path_buf())];
    if let Ok(vdf) = fs::read_to_string(root.join("steamapps/libraryfolders.vdf")) {
        for line in vdf.lines() {
            let t = line.trim();
            if let Some(rest) = t.strip_prefix("\"path\"") {
                let p = rest.trim().trim_matches('"').replace("\\\\", "\\");
                let p = PathBuf::from(p);
                let c = fs::canonicalize(&p).unwrap_or_else(|_| p.clone());
                if p.is_dir() && !seen.contains(&c) {
                    seen.push(c);
                    libs.push(p);
                }
            }
        }
    }
    libs
}

fn context_listing() -> String {
    let home = PathBuf::from(env::var("HOME").or_else(|_| env::var("USERPROFILE")).unwrap_or_default());
    let mut places: Vec<(String, PathBuf)> = Vec::new();
    if cfg!(windows) {
        let appdata = env::var("APPDATA").map(PathBuf::from).unwrap_or_else(|_| home.join("AppData/Roaming"));
        let local = env::var("LOCALAPPDATA").map(PathBuf::from).unwrap_or_else(|_| home.join("AppData/Local"));
        places.push(("AppData\\Roaming".into(), appdata));
        places.push(("AppData\\Local".into(), local));
        places.push(("AppData\\LocalLow".into(), home.join("AppData/LocalLow")));
        places.push(("Documents".into(), home.join("Documents")));
        places.push(("Documents\\My Games".into(), home.join("Documents/My Games")));
        places.push(("Saved Games".into(), home.join("Saved Games")));
        for var in ["ProgramFiles", "ProgramFiles(x86)"] {
            if let Ok(pf) = env::var(var) {
                places.push((var.to_string(), PathBuf::from(pf)));
            }
        }
        for extra in ["C:\\XboxGames", "C:\\GOG Games", "C:\\Program Files\\Epic Games"] {
            places.push((extra.to_string(), PathBuf::from(extra)));
        }
    } else if cfg!(target_os = "macos") {
        places.push(("/Applications".into(), PathBuf::from("/Applications")));
        places.push(("~/Applications".into(), home.join("Applications")));
        places.push(("~/Library/Application Support".into(), home.join("Library/Application Support")));
        places.push(("~/Library/Containers".into(), home.join("Library/Containers")));
        places.push(("~/Library/RenPy".into(), home.join("Library/RenPy")));
        places.push(("~/Library/Application Support/Godot/app_userdata".into(), home.join("Library/Application Support/Godot/app_userdata")));
        places.push(("~/Documents".into(), home.join("Documents")));
    } else {
        places.push(("~/.local/share".into(), home.join(".local/share")));
        places.push(("~/.config".into(), home.join(".config")));
        places.push(("~/.renpy".into(), home.join(".renpy")));
        places.push(("~/.local/share/godot/app_userdata".into(), home.join(".local/share/godot/app_userdata")));
        places.push(("~/.var/app".into(), home.join(".var/app")));
        places.push(("~/Games".into(), home.join("Games")));
        places.push(("~/Documents".into(), home.join("Documents")));
    }
    let mut s = String::new();
    for (label, p) in &places {
        s += &format!("== {label}\n");
        let listing = list_dirs(p);
        if cfg!(target_os = "macos") && label == "~/Library/Containers" {
            // Apple's own containers are hundreds of system services.
            s += &listing.lines().filter(|l| !l.trim_start().starts_with("com.apple.")).map(|l| format!("{l}\n")).collect::<String>();
        } else {
            s += &listing;
        }
        s += "\n";
    }
    for (ri, root) in steam_roots(&home).iter().enumerate() {
        for (li, lib) in steam_libraries(root).iter().enumerate() {
            s += &format!("== Steam library {}.{}: installed games\n", ri + 1, li + 1);
            s += &list_dirs(&lib.join("steamapps/common"));
            s += "\n";
        }
        if let Ok(rd) = fs::read_dir(root.join("userdata")) {
            for (ui, acct) in rd.flatten().filter(|e| e.path().is_dir()).enumerate() {
                s += &format!("== Steam account {}: app ids with cloud save folders\n", ui + 1);
                s += &list_dirs(&acct.path());
                s += "\n";
            }
        }
    }
    s
}

// ---- where the zip goes

fn expand_env_vars(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s;
    while let Some(a) = rest.find('%') {
        out.push_str(&rest[..a]);
        let after = &rest[a + 1..];
        match after.find('%') {
            Some(b) => {
                let name = &after[..b];
                out.push_str(&env::var(name).unwrap_or_else(|_| format!("%{name}%")));
                rest = &after[b + 1..];
            }
            None => {
                out.push_str(&rest[a..]);
                rest = "";
            }
        }
    }
    out.push_str(rest);
    out
}

fn desktop_dir() -> Option<PathBuf> {
    if cfg!(windows) {
        // OneDrive often moves the desktop; the shell folder setting says where it really is.
        if let Some(q) = command_text(
            "reg",
            &["query", "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\User Shell Folders", "/v", "Desktop"],
        ) {
            if let Some(line) = q.lines().find(|l| l.contains("REG_")) {
                if let Some(idx) = line.find("REG_") {
                    let val = line[idx..].split_once(char::is_whitespace).map(|(_, v)| v.trim()).unwrap_or("");
                    let p = PathBuf::from(expand_env_vars(val));
                    if p.is_dir() {
                        return Some(p);
                    }
                }
            }
        }
        let profile = PathBuf::from(env::var("USERPROFILE").ok()?);
        return [profile.join("Desktop"), profile.join("OneDrive").join("Desktop")]
            .into_iter()
            .find(|p| p.is_dir());
    }
    let home = PathBuf::from(env::var("HOME").ok()?);
    if !cfg!(target_os = "macos") {
        if let Some(d) = command_text("xdg-user-dir", &["DESKTOP"]) {
            let p = PathBuf::from(d);
            if p.is_dir() && p != home {
                return Some(p);
            }
        }
    }
    Some(home.join("Desktop")).filter(|p| p.is_dir())
}

// ---- zip (stored, no compression: a few MB of text, and no dependency)

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        *slot = c;
    }
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc = table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// UTC (year, month, day, hour, minute, second).
fn now_utc() -> (i64, u32, u32, u32, u32, u32) {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (y, m, d) = civil_from_days(secs.div_euclid(86_400));
    let t = secs.rem_euclid(86_400);
    (y, m, d, (t / 3600) as u32, ((t % 3600) / 60) as u32, (t % 60) as u32)
}

fn write_zip(path: &Path, entries: &[(&str, Vec<u8>)]) -> std::io::Result<()> {
    let (y, mo, d, h, mi, s) = now_utc();
    let dos_time = ((h << 11) | (mi << 5) | (s / 2)) as u16;
    let dos_date = ((((y - 1980).max(0) as u32) << 9) | (mo << 5) | d) as u16;
    let mut buf: Vec<u8> = Vec::new();
    let mut central: Vec<u8> = Vec::new();
    for (name, data) in entries {
        let crc = crc32(data);
        let offset = buf.len() as u32;
        let header = |sig: u32, central_entry: bool, out: &mut Vec<u8>| {
            out.extend_from_slice(&sig.to_le_bytes());
            if central_entry {
                out.extend_from_slice(&20u16.to_le_bytes());
            }
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0x0800u16.to_le_bytes()); // UTF-8 names
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&dos_time.to_le_bytes());
            out.extend_from_slice(&dos_date.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            if central_entry {
                out.extend_from_slice(&[0u8; 6]); // comment length, disk, internal attrs
                out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
                out.extend_from_slice(&offset.to_le_bytes());
            }
            out.extend_from_slice(name.as_bytes());
        };
        header(0x0403_4b50, false, &mut buf);
        buf.extend_from_slice(data);
        header(0x0201_4b50, true, &mut central);
    }
    let cd_offset = buf.len() as u32;
    buf.extend_from_slice(&central);
    buf.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    buf.extend_from_slice(&[0u8; 4]);
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    buf.extend_from_slice(&(central.len() as u32).to_le_bytes());
    buf.extend_from_slice(&cd_offset.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    fs::write(path, buf)
}

fn reveal(path: &Path) {
    let res = if cfg!(windows) {
        Command::new("explorer").arg(format!("/select,{}", path.display())).spawn()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg("-R").arg(path).spawn()
    } else {
        Command::new("xdg-open")
            .arg(path.parent().unwrap_or(path))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
    };
    let _ = res;
}

// ---- the command

pub fn cmd_collect(args: &[String]) -> Result<(), String> {
    let mut catalog: Option<String> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut open_after = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--catalog" if i + 1 < args.len() => {
                catalog = Some(args[i + 1].clone());
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-open" => {
                open_after = false;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let exe = env::current_exe().map_err(|e| e.to_string())?;
    let mut cat_args: Vec<String> = Vec::new();
    if let Some(c) = &catalog {
        cat_args.push("--catalog".into());
        cat_args.push(c.clone());
    }
    let with = |base: &[&str], extra: &[&str]| -> Vec<String> {
        base.iter().map(|s| s.to_string()).chain(cat_args.iter().cloned()).chain(extra.iter().map(|s| s.to_string())).collect()
    };

    println!("Hoard AI test: read-only and offline. It only looks; nothing is changed or uploaded.");
    println!("[1/5] Timing the model...");
    let (bench, bench_err) = run_capture(&exe, &["bench".to_string()]);
    println!("[2/5] Looking for game saves on this computer (a few seconds)...");
    let (explore_all, err_all) = run_capture(&exe, &with(&["explore"], &["--all"]));
    let (explore_warm, err_warm) = run_capture(&exe, &with(&["explore"], &[]));
    let (json, err_json) = run_capture(&exe, &with(&["explore"], &["--json", "--all"]));
    println!("[3/5] Checking where each game says it keeps its saves (without the AI)...");
    let home = PathBuf::from(env::var("HOME").or_else(|_| env::var("USERPROFILE")).unwrap_or_default());
    let installs = check::installed_games(&home);
    let ai: serde_json::Value = serde_json::from_str(&json).unwrap_or_default();
    let catalog_path = catalog
        .as_ref()
        .map(PathBuf::from)
        .or_else(|| crate::explore::default_catalog_paths().into_iter().find(|p| p.is_file()));
    let catalog_check = match &catalog_path {
        Some(p) => check::run(p, &installs, &ai),
        None => check::Report {
            text: "Catalog check: no catalog found on this computer\n".into(),
            json: serde_json::json!({ "error": "no catalog" }),
            adult_appids: Vec::new(),
        },
    };
    println!("[4/5] Listing the folders games usually live in (names only)...");
    let installs_text = check::installs_text(&installs);
    let context = format!("{installs_text}\n{}", context_listing());

    let mut results = String::new();
    results += "hoard-ai collect, format 1\n\n== system\n";
    results += &system_info();
    results += "\n== model speed\n";
    results += &bench;
    results += &bench_err;
    results += "\n== explore: every folder looked at and what was decided (first pass, cold)\n";
    results += &explore_all;
    results += &err_all;
    results += "\n== catalog check: save folders found from the catalog's own paths, and what the AI did with each\n";
    results += &catalog_check.text;
    results += "\n== explore again (second pass, for warm timing)\n";
    results += &explore_warm;
    results += &err_warm;
    if !err_json.trim().is_empty() {
        results += "\n== errors from the json run\n";
        results += &err_json;
    }

    println!("[5/5] Hiding private details and packing the results...");
    let mut red = Redactor::new();
    red.adult_appids = catalog_check.adult_appids.iter().cloned().collect();
    // A store's own title counts too: the catalog does not know every adult game.
    for ins in installs.iter().filter(|i| is_adult_name(&i.name)) {
        if let Some(id) = ins.appid {
            red.adult_appids.insert(id, ins.name.clone());
        }
    }
    red.learn_json(&ai);
    red.learn_json(&catalog_check.json);
    red.learn_text(&results);
    red.learn_text(&context);
    for line in context.lines().filter(|l| !l.contains(" -> ")) {
        red.learn(line);
    }
    let results = red.apply(&results);
    let results = red.hide_adult_appids(&results, true);
    let json = red.apply(&json);
    let context = red.apply(&context);
    let context = red.hide_adult_appids(&context, true);
    let catalog_json = red.apply(&serde_json::to_string_pretty(&catalog_check.json).unwrap_or_default());
    let privacy = format!(
        "What was hidden before packing:\n\
         - your home folder is written as ~ and your user name as <user>: {}\n\
         - Steam account ids written as <steamid>: {}\n\
         - adult game titles written as adult-game-N: {}\n\
         Everything else (game and app folder names, timings, decisions) is kept on purpose:\n\
         it is what lets us see what the AI got right and wrong. You can open the files and\n\
         delete anything you do not want to share before sending.\n",
        if red.homes_hidden { "yes" } else { "nothing found" },
        red.steam_ids_hidden,
        red.placeholders.len(),
    );

    let (y, mo, d, h, mi, s) = now_utc();
    let name = format!("hoard-ai-results-{y:04}{mo:02}{d:02}-{h:02}{mi:02}{s:02}.zip");
    let entries = vec![
        ("results.txt", results.into_bytes()),
        ("results.json", json.into_bytes()),
        ("folders.txt", context.into_bytes()),
        ("catalog.json", catalog_json.into_bytes()),
        ("privacy.txt", privacy.into_bytes()),
    ];
    let mut targets: Vec<PathBuf> = Vec::new();
    if let Some(o) = out_dir {
        targets.push(o);
    } else {
        if let Some(dk) = desktop_dir() {
            targets.push(dk);
        }
        if let Ok(cwd) = env::current_dir() {
            targets.push(cwd);
        }
    }
    for dir in targets {
        let path = dir.join(&name);
        match write_zip(&path, &entries) {
            Ok(()) => {
                println!();
                println!("Done. Your results are in:");
                println!("  {}", path.display());
                println!("Please send that file privately to the Hoard developer (not in a public post).");
                if open_after {
                    reveal(&path);
                }
                return Ok(());
            }
            Err(e) => eprintln!("could not write {}: {e}", path.display()),
        }
    }
    Err("could not write the results zip anywhere".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adult_titles_are_caught_and_lookalikes_are_not() {
        for t in ["Koikatsu Party", "HoneySelect2", "SexyBeach3", "Lust Theory", "Hentai Girl", "NSFW_Game"] {
            assert!(is_adult_name(t), "{t}");
        }
        for t in ["Essex Racing", "Illustrator", "Stardew Valley", "Doki Doki Literature Club", "Adult Swim Games", "yuri"] {
            assert!(!is_adult_name(t), "{t}");
        }
    }

    #[test]
    fn redaction_hides_names_home_and_steam_ids() {
        let mut r = Redactor {
            homes: vec!["/home/alice".into()],
            user: Some("alice".into()),
            host: Some("alice-desktop".into()),
            adult_names: Vec::new(),
            placeholders: HashMap::new(),
            adult_appids: HashMap::new(),
            homes_hidden: false,
            steam_ids_hidden: 0,
        };
        let text = "  FOUND [TRACK ] | koikatsu-party -> /home/alice/.local/share/Koikatsu Party/UserData [LIVE v1]\n\
                    /home/alice/.steam/steam/userdata/12345678/550/remote\n\
                    ~/Games/Age of Empires 3 DE/76561198000000001/Savegame 176561198000000001\n\
                    C:/users/alice/Illustrator/LustTheory\n\
                    ~/Temp/hsperfdata_alice and c-users-alice-project on alice-desktop";
        r.learn_text(text);
        let out = r.apply(text);
        assert!(!out.contains("alice"), "{out}");
        assert!(!out.to_lowercase().contains("koikatsu"), "{out}");
        assert!(out.contains("userdata/<steamid>/550"), "{out}");
        assert!(out.contains("3 DE/<steamid>/Savegame"), "{out}");

        r.adult_appids.insert(1817400, "HoneySelect 2".into());
        let json = r.apply("{\"path\": \"/s/compatdata/1817400/pfx\", \"bytes\": 1817400, \"via\": \"proton prefix 1817400\"}");
        assert!(!json.contains("compatdata/1817400"), "{json}");
        assert!(json.contains("\"bytes\": 1817400"), "a number field stays a number: {json}");
        assert!(!json.contains("prefix 1817400"), "{json}");
        let txt = r.hide_adult_appids("  steam 1817400 | x\n  1817400\n  18174001\n", true);
        assert!(!txt.contains("1817400 |") && !txt.contains("\n  1817400\n"), "{txt}");
        assert!(txt.contains("18174001"), "{txt}");
        assert!(out.contains("176561198000000001"), "an 18-digit number is not a Steam id: {out}");
        assert!(out.contains("Illustrator"), "{out}");
        assert!(!out.contains("LustTheory"), "{out}");
        // Folder and slug spellings of one game share a placeholder.
        assert_eq!(out.matches("adult-game-1").count(), 2, "{out}");
    }

    #[test]
    fn zip_dates_are_civil() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(20_802), (2026, 12, 15));
    }
}
