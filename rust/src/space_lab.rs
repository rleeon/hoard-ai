//! Fast 100% client-side bit-exact storage lab (`--features space-lab`).
//!
//! Zero server-side CPU work, immutable R2 objects, SHA-256 content addressing,
//! and mandatory SHA-256 bit-exact restore verification on every transformed file.
//!
//! Generic CPU optimizations (zero game-specific code):
//! - Reusable `Decompress` and `[Option<Compress>; 10]` pools per file (eliminates
//!   256 KiB/stream heap alloc+zero thrashing on multi-stream containers).
//! - Single-pass inflate: embedded zlib scanner passes already-inflated bytes directly
//!   into the matcher without decompressing twice.
//! - RFC 1950 FLEVEL (`flg >> 6`) and PKWARE ZIP flag bits pick the exact `libz` level
//!   on try #1 with zero brute-force trials.
//! - Generic adaptive throughput guard separates `C4_LIVE` (ultra-low CPU, >= 25 MiB/s
//!   unwrap only) from `C4_BG` (full max-space on 1 low-priority background thread).

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};
use lepton_jpeg::{encode_lepton_verify, EnabledFeatures, DEFAULT_THREAD_POOL};
use preflate_rs::{
    preflate_whole_deflate_stream, recreate_whole_deflate_stream, PreflateConfig,
};
use sha2::{Digest, Sha256};

use crate::compress_cli::{
    fastcdc_chunks, load_target_groups, pct_reduction, zstd_compress_len, zstd_patch_len,
};
use crate::compress_features::{
    entropy_bucket, is_known_compressed_ext, probe_bytes, SMALL_FILE_FLOOR,
};

// ---- checksums and Adler-32

fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize().into()
}

// ---- Dropbox/Microsoft Lepton bit-exact JPEG transcoding

fn try_lepton_jpeg_exact(data: &[u8]) -> Option<(usize, f64)> {
    if data.len() < 4096 || !data.starts_with(&[0xff, 0xd8, 0xff]) {
        return None;
    }
    let t0 = Instant::now();
    let feats = EnabledFeatures::compat_lepton_vector_write();
    let (encoded, _) = encode_lepton_verify(data, &feats, &DEFAULT_THREAD_POOL).ok()?;
    let dt = t0.elapsed().as_secs_f64() * 1000.0;
    if encoded.len() < data.len() {
        Some((encoded.len(), dt))
    } else {
        None
    }
}

// ---- reusable libz pool + fast hybrid bit-exact deflate unwrapper

const TAG_LIBZ: u8 = 1;
const TAG_PREFLATE: u8 = 2;

struct ZlibScratch {
    dec: Decompress,
    encs: [Option<Compress>; 10],
    io_buf: Vec<u8>,
}

impl ZlibScratch {
    fn new() -> Self {
        Self {
            dec: Decompress::new(false),
            encs: [None, None, None, None, None, None, None, None, None, None],
            io_buf: vec![0u8; 32 * 1024],
        }
    }

    fn inflate_raw_exact(&mut self, comp_slice: &[u8], plain_limit: usize) -> Option<Vec<u8>> {
        self.dec.reset(false);
        let mut out = Vec::with_capacity((comp_slice.len() * 3).min(plain_limit).min(4 * 1024 * 1024));
        let mut in_off = 0usize;
        loop {
            let b_in = self.dec.total_in() as usize;
            let b_out = self.dec.total_out() as usize;
            let st = self
                .dec
                .decompress(&comp_slice[in_off..], &mut self.io_buf, FlushDecompress::None)
                .ok()?;
            let g_in = self.dec.total_in() as usize - b_in;
            let g_out = self.dec.total_out() as usize - b_out;
            in_off += g_in;
            if out.len() + g_out > plain_limit {
                return None;
            }
            out.extend_from_slice(&self.io_buf[..g_out]);
            match st {
                Status::StreamEnd => break,
                Status::Ok => {
                    if g_in == 0 && g_out == 0 {
                        return None;
                    }
                }
                Status::BufError => return None,
            }
        }
        if self.dec.total_in() as usize != comp_slice.len() || out.len() < 128 {
            return None;
        }
        Some(out)
    }

    /// Re-deflates `plain` using a reused `Compress` handle, using a tight 512-byte
    /// initial output slice so mismatched levels / non-libz streams abort on block #1.
    fn deflate_raw_matches_exact(&mut self, plain: &[u8], target_comp: &[u8], level: u32) -> bool {
        let idx = (level as usize).min(9);
        if self.encs[idx].is_none() {
            self.encs[idx] = Some(Compress::new(Compression::new(idx as u32), false));
        }
        let enc = self.encs[idx].as_mut().unwrap();
        enc.reset();
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        loop {
            let b_in = enc.total_in() as usize;
            let b_out = enc.total_out() as usize;
            let flush = if in_off >= plain.len() {
                FlushCompress::Finish
            } else {
                FlushCompress::None
            };
            let chunk_cap = if out_off < 512 {
                512.min(self.io_buf.len())
            } else {
                self.io_buf.len()
            };
            let Ok(st) = enc.compress(&plain[in_off..], &mut self.io_buf[..chunk_cap], flush)
            else {
                return false;
            };
            let g_in = enc.total_in() as usize - b_in;
            let g_out = enc.total_out() as usize - b_out;
            in_off += g_in;
            if out_off + g_out > target_comp.len() {
                return false;
            }
            if target_comp[out_off..out_off + g_out] != self.io_buf[..g_out] {
                return false;
            }
            out_off += g_out;
            if st == Status::StreamEnd {
                return out_off == target_comp.len();
            }
        }
    }

    fn deflate_raw_to_vec(&mut self, plain: &[u8], level: u32) -> Result<Vec<u8>, String> {
        let idx = (level as usize).min(9);
        if self.encs[idx].is_none() {
            self.encs[idx] = Some(Compress::new(Compression::new(idx as u32), false));
        }
        let enc = self.encs[idx].as_mut().unwrap();
        enc.reset();
        let mut out = Vec::with_capacity(plain.len() / 2 + 64);
        let mut in_off = 0usize;
        loop {
            let b_in = enc.total_in() as usize;
            let b_out = enc.total_out() as usize;
            let flush = if in_off >= plain.len() {
                FlushCompress::Finish
            } else {
                FlushCompress::None
            };
            let st = enc
                .compress(&plain[in_off..], &mut self.io_buf, flush)
                .map_err(|e| format!("libz compress: {e}"))?;
            let g_in = enc.total_in() as usize - b_in;
            let g_out = enc.total_out() as usize - b_out;
            in_off += g_in;
            out.extend_from_slice(&self.io_buf[..g_out]);
            if st == Status::StreamEnd {
                break;
            }
        }
        Ok(out)
    }

    /// Probes an embedded zlib stream starting at `pos` (`78 xx`), reusing `self.dec`
    /// and returning `(start, end, already_inflated_plain)` with zero double-inflate!
    fn probe_embedded_zlib(
        &mut self,
        data: &[u8],
        pos: usize,
        max_plain: usize,
    ) -> Option<(usize, usize, Vec<u8>)> {
        if pos + 10 >= data.len() {
            return None;
        }
        let b2 = data[pos + 2];
        if (b2 & 0x06) == 0x06 {
            return None;
        }
        self.dec.reset(false);
        let input = &data[pos + 2..];
        let mut out = Vec::with_capacity(4096);
        let mut in_off = 0usize;
        loop {
            let b_in = self.dec.total_in() as usize;
            let b_out = self.dec.total_out() as usize;
            let status = self
                .dec
                .decompress(&input[in_off..], &mut self.io_buf, FlushDecompress::None)
                .ok()?;
            let g_in = self.dec.total_in() as usize - b_in;
            let g_out = self.dec.total_out() as usize - b_out;
            in_off += g_in;
            if out.len() + g_out > max_plain {
                return None;
            }
            out.extend_from_slice(&self.io_buf[..g_out]);
            match status {
                Status::StreamEnd => break,
                Status::Ok => {
                    if g_in == 0 && g_out == 0 {
                        return None;
                    }
                }
                Status::BufError => return None,
            }
        }
        let consumed = self.dec.total_in() as usize;
        if consumed < 96 || out.len() < 512 || pos + 2 + consumed + 4 > data.len() {
            return None;
        }
        let expected = u32::from_be_bytes([
            data[pos + 2 + consumed],
            data[pos + 2 + consumed + 1],
            data[pos + 2 + consumed + 2],
            data[pos + 2 + consumed + 3],
        ]);
        if adler32(&out) != expected {
            return None;
        }
        Some((pos + 2, pos + 2 + consumed, out))
    }
}

#[derive(Default, Clone, Copy)]
struct DeflateHintCache {
    raw_level: Option<u32>,
    zlib_level: Option<u32>,
    raw_libz_consec_fails: u8,
    zlib_libz_consec_fails: u8,
    raw_libz_failed: bool,
    zlib_libz_failed: bool,
    slow_unwrap_detected: bool,
}

struct SpanRecord {
    skel_before: usize,
    plain_len: usize,
    recon_len: usize,
}

struct UnwrappedFile {
    skeleton: Vec<u8>,
    plaintext: Vec<u8>,
    recon_data: Vec<u8>,
    spans: Vec<SpanRecord>,
    skel_tail: usize,
    zlib_fast_streams: usize,
    preflate_streams: usize,
}

impl UnwrappedFile {
    fn pack_meta_blob(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            8 + self.spans.len() * 12 + self.skeleton.len() + self.recon_data.len(),
        );
        out.extend_from_slice(&(self.spans.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.skel_tail as u32).to_le_bytes());
        for s in &self.spans {
            out.extend_from_slice(&(s.skel_before as u32).to_le_bytes());
            out.extend_from_slice(&(s.plain_len as u32).to_le_bytes());
            out.extend_from_slice(&(s.recon_len as u32).to_le_bytes());
        }
        out.extend_from_slice(&self.skeleton);
        out.extend_from_slice(&self.recon_data);
        out
    }
}

fn rebuild_container(uw: &UnwrappedFile, scratch: &mut ZlibScratch) -> Result<Vec<u8>, String> {
    let mut rebuilt = Vec::with_capacity(uw.skeleton.len() + uw.plaintext.len());
    let mut skel_off = 0usize;
    let mut plain_off = 0usize;
    let mut recon_off = 0usize;
    for sp in &uw.spans {
        rebuilt.extend_from_slice(&uw.skeleton[skel_off..skel_off + sp.skel_before]);
        skel_off += sp.skel_before;
        let plain_slice = &uw.plaintext[plain_off..plain_off + sp.plain_len];
        plain_off += sp.plain_len;
        let recon_slice = &uw.recon_data[recon_off..recon_off + sp.recon_len];
        recon_off += sp.recon_len;
        if recon_slice.is_empty() {
            return Err("empty recon_slice".into());
        }
        let comp = match recon_slice[0] {
            TAG_LIBZ if recon_slice.len() >= 2 => {
                scratch.deflate_raw_to_vec(plain_slice, recon_slice[1] as u32)?
            }
            TAG_PREFLATE => recreate_whole_deflate_stream(plain_slice, &recon_slice[1..])
                .map_err(|e| format!("recreate_whole_deflate_stream failed: {e:?}"))?,
            t => return Err(format!("unknown recon tag {t}")),
        };
        rebuilt.extend_from_slice(&comp);
    }
    rebuilt.extend_from_slice(&uw.skeleton[skel_off..skel_off + uw.skel_tail]);
    Ok(rebuilt)
}

fn is_valid_zlib_hdr(b0: u8, b1: u8) -> bool {
    (b0 & 0x0F) == 8
        && (b0 >> 4) <= 7
        && (b1 & 0x20) == 0
        && (((b0 as u16) << 8) | (b1 as u16)) % 31 == 0
}

/// Maps RFC 1950 FLEVEL (`(flg >> 6) & 3`) to exact classic `libz` candidate levels.
fn rfc1950_flevel_candidates(zlib_flg: u8) -> &'static [u32] {
    match (zlib_flg >> 6) & 3 {
        0 => &[1],
        1 => &[4, 5, 3, 2],
        2 => &[6],
        _ => &[9, 8, 7],
    }
}

/// Maps PKWARE ZIP general-purpose flags (`(gp_flags >> 1) & 3`) to ordered `libz` candidates.
fn zip_flag_candidates(gp_flags: u16) -> &'static [u32] {
    match (gp_flags >> 1) & 3 {
        1 => &[9, 8, 7, 6],
        2 => &[4, 3, 2, 1],
        3 => &[1, 2, 3],
        _ => &[6, 1, 9, 5, 4],
    }
}

#[allow(clippy::too_many_arguments)]
fn try_hybrid_unwrap(
    comp_slice: &[u8],
    pre_inflated: Option<Vec<u8>>,
    plain_limit: usize,
    is_zlib_inner: bool,
    zlib_flg: Option<u8>,
    zip_gp_flags: Option<u16>,
    chain_len: u32,
    use_zlib_fastpath: bool,
    hints: &mut DeflateHintCache,
    scratch: &mut ZlibScratch,
) -> Option<(Vec<u8>, Vec<u8>, bool)> {
    if comp_slice.len() < 32 {
        return None;
    }

    if use_zlib_fastpath {
        let already_failed = if is_zlib_inner {
            hints.zlib_libz_failed
        } else {
            hints.raw_libz_failed
        };
        if !already_failed {
            let plain_opt = match pre_inflated {
                Some(p) => Some(p),
                None => scratch.inflate_raw_exact(comp_slice, plain_limit),
            };
            if let Some(plain) = plain_opt {
                let cached = if is_zlib_inner {
                    hints.zlib_level
                } else {
                    hints.raw_level
                };
                // Build exact ordered candidate list: cached hint FIRST (within RFC 1950 FLEVEL
                // when known), so multi-stream containers hit on try #1 without retrying levels.
                let mut order = [0u32; 6];
                let mut n_ord = 0usize;
                let mut push_lvl = |lv: u32| {
                    if !order[..n_ord].contains(&lv) && n_ord < order.len() {
                        order[n_ord] = lv;
                        n_ord += 1;
                    }
                };
                if let Some(flg) = zlib_flg {
                    let f_cands = rfc1950_flevel_candidates(flg);
                    if let Some(lv) = cached {
                        if f_cands.contains(&lv) {
                            push_lvl(lv);
                        }
                    }
                    for &lv in f_cands {
                        push_lvl(lv);
                    }
                } else {
                    if let Some(lv) = cached {
                        push_lvl(lv);
                    }
                    if let Some(gf) = zip_gp_flags {
                        for &lv in zip_flag_candidates(gf) {
                            push_lvl(lv);
                        }
                    } else {
                        for &lv in &[1, 6, 9, 5, 4] {
                            push_lvl(lv);
                        }
                    }
                }
                let max_tries = if cached.is_some() {
                    2.min(n_ord)
                } else {
                    n_ord
                };
                for &lv in order.iter().take(max_tries) {
                    if scratch.deflate_raw_matches_exact(&plain, comp_slice, lv) {
                        if is_zlib_inner {
                            hints.zlib_level = Some(lv);
                            hints.zlib_libz_consec_fails = 0;
                        } else {
                            hints.raw_level = Some(lv);
                            hints.raw_libz_consec_fails = 0;
                        }
                        return Some((plain, vec![TAG_LIBZ, lv as u8], true));
                    }
                }
                // After consecutive misses (even when zlib_flg is known!), stop wasting CPU
                // testing classic libz on non-libz encoders (zlib-ng, miniz, libdeflate, etc.).
                if is_zlib_inner {
                    hints.zlib_libz_consec_fails = hints.zlib_libz_consec_fails.saturating_add(1);
                    let limit = if cached.is_none() { 2 } else { 4 };
                    if hints.zlib_libz_consec_fails >= limit {
                        hints.zlib_libz_failed = true;
                    }
                } else {
                    hints.raw_libz_consec_fails = hints.raw_libz_consec_fails.saturating_add(1);
                    let limit = if cached.is_none() { 2 } else { 4 };
                    if hints.raw_libz_consec_fails >= limit {
                        hints.raw_libz_failed = true;
                    }
                }
            }
        }
    }

    // Avoid allocating a 512 KiB preflate context for tiny embedded fragments (< 512B comp).
    if comp_slice.len() < 512 {
        return None;
    }
    let cfg = PreflateConfig {
        max_chain_length: chain_len,
        plain_text_limit: plain_limit,
        verify_compression: false,
    };
    let (res, plain) = preflate_whole_deflate_stream(comp_slice, &cfg).ok()?;
    if res.compressed_size != comp_slice.len() || plain.text().len() < 256 {
        return None;
    }
    let mut recon = Vec::with_capacity(1 + res.corrections.len());
    recon.push(TAG_PREFLATE);
    recon.extend_from_slice(&res.corrections);
    Some((plain.text().to_vec(), recon, false))
}

fn collect_zip_spans(
    data: &[u8],
    plain_budget: usize,
    chain_len: u32,
    use_zlib_fastpath: bool,
    hints: &mut DeflateHintCache,
    scratch: &mut ZlibScratch,
) -> Vec<(usize, usize, Vec<u8>, Vec<u8>, bool)> {
    if data.len() < 22 {
        return Vec::new();
    }
    let min_pos = data.len().saturating_sub(65_557);
    let mut eocd_pos = None;
    let mut p = data.len() - 22;
    loop {
        if &data[p..p + 4] == b"PK\x05\x06" {
            let comment_len = u16::from_le_bytes([data[p + 20], data[p + 21]]) as usize;
            if p + 22 + comment_len == data.len() {
                eocd_pos = Some(p);
                break;
            }
        }
        if p == min_pos {
            break;
        }
        p -= 1;
    }
    let Some(eocd) = eocd_pos else {
        return Vec::new();
    };
    let mut entries = u16::from_le_bytes([data[eocd + 10], data[eocd + 11]]) as usize;
    let mut cd_size = u32::from_le_bytes([
        data[eocd + 12],
        data[eocd + 13],
        data[eocd + 14],
        data[eocd + 15],
    ]) as usize;
    let mut cd_offset = u32::from_le_bytes([
        data[eocd + 16],
        data[eocd + 17],
        data[eocd + 18],
        data[eocd + 19],
    ]) as usize;
    let mut cd_end = eocd;

    if eocd >= 20 && &data[eocd - 20..eocd - 16] == b"PK\x06\x07" {
        let z64_off = u64::from_le_bytes(data[eocd - 12..eocd - 4].try_into().unwrap()) as usize;
        if z64_off + 56 <= eocd && &data[z64_off..z64_off + 4] == b"PK\x06\x06" {
            entries =
                u64::from_le_bytes(data[z64_off + 32..z64_off + 40].try_into().unwrap()) as usize;
            cd_size =
                u64::from_le_bytes(data[z64_off + 40..z64_off + 48].try_into().unwrap()) as usize;
            cd_offset =
                u64::from_le_bytes(data[z64_off + 48..z64_off + 56].try_into().unwrap()) as usize;
            cd_end = z64_off;
        }
    }
    if entries == 0 || cd_size == 0xFFFF_FFFF || cd_offset == 0xFFFF_FFFF {
        return Vec::new();
    }
    let Some(cd_start) = cd_end.checked_sub(cd_size) else {
        return Vec::new();
    };
    if cd_start + 4 > data.len() || &data[cd_start..cd_start + 4] != b"PK\x01\x02" {
        return Vec::new();
    }
    let Some(base_off) = cd_start.checked_sub(cd_offset) else {
        return Vec::new();
    };

    let mut raw_entries: Vec<(usize, usize, u16, u16)> = Vec::new();
    let mut off = cd_start;
    for _ in 0..entries {
        if off + 46 > eocd || &data[off..off + 4] != b"PK\x01\x02" {
            break;
        }
        let gp_flags = u16::from_le_bytes([data[off + 8], data[off + 9]]);
        let method = u16::from_le_bytes([data[off + 10], data[off + 11]]);
        let comp_size = u32::from_le_bytes([
            data[off + 20],
            data[off + 21],
            data[off + 22],
            data[off + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([data[off + 28], data[off + 29]]) as usize;
        let extra_len = u16::from_le_bytes([data[off + 30], data[off + 31]]) as usize;
        let comment_len = u16::from_le_bytes([data[off + 32], data[off + 33]]) as usize;
        let rel_lh = u32::from_le_bytes([
            data[off + 42],
            data[off + 43],
            data[off + 44],
            data[off + 45],
        ]) as usize;
        off += 46 + name_len + extra_len + comment_len;

        if comp_size == 0 || comp_size == 0xFFFF_FFFF {
            continue;
        }
        let lh = base_off.saturating_add(rel_lh);
        if lh + 30 > cd_start || &data[lh..lh + 4] != b"PK\x03\x04" {
            continue;
        }
        let lh_name = u16::from_le_bytes([data[lh + 26], data[lh + 27]]) as usize;
        let lh_extra = u16::from_le_bytes([data[lh + 28], data[lh + 29]]) as usize;
        let start = lh + 30 + lh_name + lh_extra;
        let end = start.saturating_add(comp_size);
        if end <= cd_start {
            raw_entries.push((start, end, method, gp_flags));
        }
    }
    raw_entries.sort_by_key(|e| e.0);

    let mut spans = Vec::new();
    let mut prev_end = 0usize;
    let mut plain_used = 0usize;
    for (start, end, method, gp_flags) in raw_entries {
        if start < prev_end || plain_used >= plain_budget {
            continue;
        }
        let rem_budget = plain_budget - plain_used;
        if method == 8 && end - start >= 64 {
            if let Some((plain, recon, fast)) = try_hybrid_unwrap(
                &data[start..end],
                None,
                rem_budget,
                false,
                None,
                Some(gp_flags),
                chain_len,
                use_zlib_fastpath,
                hints,
                scratch,
            ) {
                plain_used += plain.len();
                prev_end = end;
                spans.push((start, end, plain, recon, fast));
            }
        } else if method == 0
            && end - start >= 64
            && is_valid_zlib_hdr(data[start], data[start + 1])
        {
            let inner_s = start + 2;
            let inner_e = end - 4;
            let flg = data[start + 1];
            if let Some((plain, recon, fast)) = try_hybrid_unwrap(
                &data[inner_s..inner_e],
                None,
                rem_budget,
                true,
                Some(flg),
                None,
                chain_len,
                use_zlib_fastpath,
                hints,
                scratch,
            ) {
                plain_used += plain.len();
                prev_end = end;
                spans.push((inner_s, inner_e, plain, recon, fast));
            }
        }
    }
    spans
}

fn collect_gzip_span(
    data: &[u8],
    plain_budget: usize,
    chain_len: u32,
    use_zlib_fastpath: bool,
    hints: &mut DeflateHintCache,
    scratch: &mut ZlibScratch,
) -> Vec<(usize, usize, Vec<u8>, Vec<u8>, bool)> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b || data[2] != 8 {
        return Vec::new();
    }
    let flg = data[3];
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        if pos + 2 > data.len() {
            return Vec::new();
        }
        let xlen = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2 + xlen;
    }
    if (flg & 0x08) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while pos < data.len() && data[pos] != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos += 2;
    }
    if pos + 8 >= data.len() {
        return Vec::new();
    }
    let end = data.len() - 8;
    if let Some((plain, recon, fast)) = try_hybrid_unwrap(
        &data[pos..end],
        None,
        plain_budget,
        false,
        None,
        None,
        chain_len,
        use_zlib_fastpath,
        hints,
        scratch,
    ) {
        vec![(pos, end, plain, recon, fast)]
    } else {
        Vec::new()
    }
}

fn collect_embedded_zlib_spans(
    data: &[u8],
    plain_budget: usize,
    chain_len: u32,
    use_zlib_fastpath: bool,
    hints: &mut DeflateHintCache,
    scratch: &mut ZlibScratch,
) -> Vec<(usize, usize, Vec<u8>, Vec<u8>, bool)> {
    let mut spans = Vec::new();
    let mut plain_used = 0usize;
    let mut pos = 0usize;

    let early_lim = data.len().saturating_sub(16).min(64);
    for p in 0..early_lim {
        if is_valid_zlib_hdr(data[p], data[p + 1]) {
            if let Some((s, e, pre_plain)) = scratch.probe_embedded_zlib(data, p, plain_budget) {
                let flg = data[p + 1];
                if let Some((plain, recon, fast)) = try_hybrid_unwrap(
                    &data[s..e],
                    Some(pre_plain),
                    plain_budget,
                    true,
                    Some(flg),
                    None,
                    chain_len,
                    use_zlib_fastpath,
                    hints,
                    scratch,
                ) {
                    plain_used += plain.len();
                    spans.push((s, e, plain, recon, fast));
                    pos = e + 4;
                    break;
                }
            }
        }
    }

    let mut consecutive_misses = 0usize;
    while pos + 16 < data.len() && plain_used < plain_budget {
        if data[pos] == 0x78 && matches!(data[pos + 1], 0x01 | 0x5E | 0x9C | 0xDA) {
            let rem = plain_budget - plain_used;
            if let Some((s, e, pre_plain)) = scratch.probe_embedded_zlib(data, pos, rem) {
                let flg = data[pos + 1];
                if let Some((plain, recon, fast)) = try_hybrid_unwrap(
                    &data[s..e],
                    Some(pre_plain),
                    rem,
                    true,
                    Some(flg),
                    None,
                    chain_len,
                    use_zlib_fastpath,
                    hints,
                    scratch,
                ) {
                    plain_used += plain.len();
                    spans.push((s, e, plain, recon, fast));
                    pos = e + 4;
                    consecutive_misses = 0;
                    continue;
                }
            }
            consecutive_misses += 1;
            if (spans.is_empty() && consecutive_misses >= 48) || consecutive_misses >= 160 {
                break;
            }
        }
        pos += 1;
    }
    spans
}

fn unwrap_container(
    data: &[u8],
    max_plain_bytes: usize,
    chain_len: u32,
    use_zlib_fastpath: bool,
    hints: &mut DeflateHintCache,
    scratch: &mut ZlibScratch,
) -> Option<UnwrappedFile> {
    if data.len() < SMALL_FILE_FLOOR as usize {
        return None;
    }
    if data.starts_with(&[0x28, 0xb5, 0x2f, 0xfd])
        || data.starts_with(&[0xff, 0xd8, 0xff])
        || data.starts_with(b"OggS")
    {
        return None;
    }

    let mut spans = collect_zip_spans(
        data,
        max_plain_bytes,
        chain_len,
        use_zlib_fastpath,
        hints,
        scratch,
    );
    if spans.is_empty() && data.starts_with(&[0x1f, 0x8b, 0x08]) {
        spans = collect_gzip_span(
            data,
            max_plain_bytes,
            chain_len,
            use_zlib_fastpath,
            hints,
            scratch,
        );
    }
    if spans.is_empty() {
        spans = collect_embedded_zlib_spans(
            data,
            max_plain_bytes,
            chain_len,
            use_zlib_fastpath,
            hints,
            scratch,
        );
    }
    if spans.is_empty() {
        return None;
    }

    let mut skeleton = Vec::new();
    let mut plaintext = Vec::new();
    let mut recon_data = Vec::new();
    let mut records = Vec::with_capacity(spans.len());
    let mut cursor = 0usize;
    let mut zlib_fast_streams = 0usize;
    let mut preflate_streams = 0usize;
    for (s, e, plain, recon, is_fast) in spans {
        if is_fast {
            zlib_fast_streams += 1;
        } else {
            preflate_streams += 1;
        }
        let skel_before = s - cursor;
        skeleton.extend_from_slice(&data[cursor..s]);
        plaintext.extend_from_slice(&plain);
        recon_data.extend_from_slice(&recon);
        records.push(SpanRecord {
            skel_before,
            plain_len: plain.len(),
            recon_len: recon.len(),
        });
        cursor = e;
    }
    let skel_tail = data.len() - cursor;
    skeleton.extend_from_slice(&data[cursor..]);
    Some(UnwrappedFile {
        skeleton,
        plaintext,
        recon_data,
        spans: records,
        skel_tail,
        zlib_fast_streams,
        preflate_streams,
    })
}

// ---- Odess + Palantir (ASPLOS '24) 2-tier Hierarchical Super-Features

const NUM_MINHASH: usize = 12;
const NUM_TIER1_SF: usize = 4;
const NUM_TIER2_SF: usize = 6;

#[derive(Clone, Copy)]
struct SimFingerprint {
    mins: [u64; NUM_MINHASH],
    tier1: [u64; NUM_TIER1_SF],
    tier2: [u64; NUM_TIER2_SF],
}

fn gear_table() -> &'static [u64; 256] {
    static GEAR: OnceLock<[u64; 256]> = OnceLock::new();
    GEAR.get_or_init(|| {
        let mut gear = [0u64; 256];
        let mut x = 0x517c_c1b7_2722_0a95u64;
        for g in &mut gear {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *g = x ^ (x >> 33);
        }
        gear
    })
}

fn compute_sim_fingerprint(data: &[u8]) -> SimFingerprint {
    const MULTS: [u64; NUM_MINHASH] = [
        0x9e37_79b9_7f4a_7c15,
        0xbf58_476d_1ce4_e5b9,
        0x94d0_49bb_1331_11eb,
        0xd6e8_feb8_6659_fd93,
        0xa24b_aed4_963e_e407,
        0x9fb2_1c65_1e98_df25,
        0x517c_c1b7_2722_0a95,
        0x2545_f491_4f6c_dd1d,
        0x85eb_ca77_c2b2_ae63,
        0x1656_67b1_9e37_79f9,
        0xc2b2_ae3d_27d4_eb4f,
        0x1405_7b7e_f767_814f,
    ];
    const ADDS: [u64; NUM_MINHASH] = [
        0x1, 0x3, 0x5, 0x7, 0x11, 0x13, 0x17, 0x1d, 0x25, 0x29, 0x31, 0x37,
    ];

    let gear = gear_table();
    let mask: u64 = if data.len() < 48 * 1024 {
        0x003F
    } else if data.len() < 512 * 1024 {
        0x01FF
    } else if data.len() < 8 * 1024 * 1024 {
        0x07FF
    } else {
        0x1FFF
    };

    let mut mins = [u64::MAX; NUM_MINHASH];
    let mut fp = 0u64;
    let mut hits = 0usize;
    for (i, &b) in data.iter().enumerate() {
        fp = (fp << 1).wrapping_add(gear[b as usize]);
        if i >= 24 && (fp & mask) == 0 {
            let mut h = fp ^ (fp >> 29);
            for k in 0..NUM_MINHASH {
                let v = h.wrapping_mul(MULTS[k]).wrapping_add(ADDS[k]);
                if v < mins[k] {
                    mins[k] = v;
                }
                h = h.rotate_left(7) ^ v;
            }
            hits += 1;
        }
    }
    if hits == 0 {
        let h = sha256_bytes(&data[..data.len().min(65_536)]);
        let base = u64::from_le_bytes(h[0..8].try_into().unwrap());
        for k in 0..NUM_MINHASH {
            mins[k] = base.wrapping_mul(MULTS[k]).wrapping_add(ADDS[k]);
        }
    }

    let mut tier1 = [0u64; NUM_TIER1_SF];
    for j in 0..NUM_TIER1_SF {
        tier1[j] = mins[j * 3]
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ mins[j * 3 + 1].rotate_left(21)
            ^ mins[j * 3 + 2].rotate_left(43);
    }
    let mut tier2 = [0u64; NUM_TIER2_SF];
    for j in 0..NUM_TIER2_SF {
        tier2[j] = mins[j * 2]
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ mins[j * 2 + 1].rotate_left(31);
    }
    SimFingerprint { mins, tier1, tier2 }
}

fn sim_overlap(a: &SimFingerprint, b: &SimFingerprint) -> f32 {
    let mut eq = 0u32;
    for k in 0..NUM_MINHASH {
        if a.mins[k] == b.mins[k] {
            eq += 1;
        }
    }
    (eq as f32) / (NUM_MINHASH as f32)
}

// ---- Client-Only Forward Incremental Chain BaseStore

struct ChainEntry {
    fp: SimFingerprint,
    payload: Vec<u8>,
    meta_blob: Option<Vec<u8>>,
    depth: u32,
}

struct ClientBaseWindow {
    max_entries: usize,
    max_ram_bytes: usize,
    max_depth: u32,
    ram_used: usize,
    entries: VecDeque<ChainEntry>,
}

impl ClientBaseWindow {
    fn new(max_entries: usize, max_ram_bytes: usize, max_depth: u32) -> Self {
        Self {
            max_entries,
            max_ram_bytes,
            max_depth,
            ram_used: 0,
            entries: VecDeque::new(),
        }
    }

    fn find_best_neighbor(&self, fp: &SimFingerprint) -> Option<(usize, f32)> {
        let mut best_idx = None;
        let mut best_score = 0.0f32;
        for (idx, ent) in self.entries.iter().enumerate() {
            if ent.depth >= self.max_depth {
                continue;
            }
            let s = sim_overlap(fp, &ent.fp);
            let recency = (idx as f32) / (self.entries.len().max(1) as f32) * 0.02;
            if s > 0.0 && (s + recency) > best_score {
                best_score = s + recency;
                best_idx = Some(idx);
            }
        }
        best_idx.map(|i| (i, sim_overlap(fp, &self.entries[i].fp)))
    }

    fn push(&mut self, fp: SimFingerprint, payload: Vec<u8>, meta_blob: Option<Vec<u8>>, depth: u32) {
        let add_sz = payload.len() + meta_blob.as_ref().map(|m| m.len()).unwrap_or(0);
        if add_sz > self.max_ram_bytes {
            return;
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries || self.ram_used + add_sz > self.max_ram_bytes)
        {
            if let Some(old) = self.entries.pop_front() {
                self.ram_used -=
                    old.payload.len() + old.meta_blob.as_ref().map(|m| m.len()).unwrap_or(0);
            }
        }
        self.ram_used += add_sz;
        self.entries.push_back(ChainEntry {
            fp,
            payload,
            meta_blob,
            depth,
        });
    }
}

// ---- Client-Only Palantir Chunk-Delta Store

struct PalantirChunkStore {
    seen_exact: HashSet<[u8; 32]>,
    base_chunks: Vec<(SimFingerprint, Vec<u8>)>,
    tier1_idx: HashMap<u64, Vec<usize>>,
    tier2_idx: HashMap<u64, Vec<usize>>,
    ram_used: usize,
    max_ram_bytes: usize,
    exact_hits: usize,
    delta_hits: usize,
}

impl PalantirChunkStore {
    fn new(max_ram_bytes: usize) -> Self {
        Self {
            seen_exact: HashSet::new(),
            base_chunks: Vec::new(),
            tier1_idx: HashMap::new(),
            tier2_idx: HashMap::new(),
            ram_used: 0,
            max_ram_bytes,
            exact_hits: 0,
            delta_hits: 0,
        }
    }

    fn ingest_stream(&mut self, data: &[u8]) -> Result<u64, String> {
        let mut stored = 0u64;
        for ch in fastcdc_chunks(data) {
            let h = sha256_bytes(ch);
            if !self.seen_exact.insert(h) {
                self.exact_hits += 1;
                continue;
            }
            let (zc, _) = zstd_compress_len("zstd", ch, 3)?;
            let plain_best = (zc as u64).min(ch.len() as u64);

            let fp = compute_sim_fingerprint(ch);
            let mut best_base: Option<(usize, f32)> = None;
            for &sf in &fp.tier1 {
                if let Some(list) = self.tier1_idx.get(&sf) {
                    for &idx in list.iter().rev().take(3) {
                        let s = sim_overlap(&fp, &self.base_chunks[idx].0);
                        if best_base.map(|b| s > b.1).unwrap_or(true) {
                            best_base = Some((idx, s));
                        }
                    }
                }
            }
            if best_base.map(|b| b.1 < 0.25).unwrap_or(true) {
                for &sf in &fp.tier2 {
                    if let Some(list) = self.tier2_idx.get(&sf) {
                        for &idx in list.iter().rev().take(3) {
                            let s = sim_overlap(&fp, &self.base_chunks[idx].0);
                            if best_base.map(|b| s > b.1).unwrap_or(true) {
                                best_base = Some((idx, s));
                            }
                        }
                    }
                }
            }

            if let Some((base_idx, sim)) = best_base {
                if sim >= 0.16 {
                    let (zp, _) = zstd_patch_len(&self.base_chunks[base_idx].1, ch, 3)?;
                    if (zp as u64) * 100 < plain_best * 85 {
                        self.delta_hits += 1;
                        stored += zp as u64;
                        continue;
                    }
                }
            }

            stored += plain_best;
            if self.ram_used + ch.len() <= self.max_ram_bytes {
                let idx = self.base_chunks.len();
                self.ram_used += ch.len();
                for &sf in &fp.tier1 {
                    self.tier1_idx.entry(sf).or_default().push(idx);
                }
                for &sf in &fp.tier2 {
                    self.tier2_idx.entry(sf).or_default().push(idx);
                }
                self.base_chunks.push((fp, ch.to_vec()));
            }
        }
        Ok(stored)
    }
}

// ---- directory-of-subfolders loader (for multi-save R2 samples!)

fn load_groups_or_subdirs(
    target_dir: Option<PathBuf>,
    det_override: Option<PathBuf>,
    default_det_paths: Vec<PathBuf>,
    max_bytes: u64,
    group_by_subdir: bool,
) -> Result<Vec<(String, Vec<PathBuf>)>, String> {
    if group_by_subdir {
        if let Some(dir) = target_dir {
            let mut out = Vec::new();
            let rd = fs::read_dir(&dir).map_err(|e| format!("reading {}: {e}", dir.display()))?;
            let mut subdirs: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            subdirs.sort();
            for sd in subdirs {
                let sub = load_target_groups(Some(sd), None, Vec::new(), max_bytes, true)?;
                out.extend(sub);
            }
            return Ok(out);
        }
    }
    load_target_groups(target_dir, det_override, default_det_paths, max_bytes, true)
}

// ---- main fast client-only space-lab driver

pub fn run_space_lab(args: &[String], default_det_paths: Vec<PathBuf>) -> Result<(), String> {
    let mut target_dir: Option<PathBuf> = None;
    let mut det_override: Option<PathBuf> = None;
    let mut max_mb: u64 = 50;
    let mut max_files_per_game: usize = 40;
    let mut max_unwrap_plain_mb: usize = 384;
    let mut chain_len: u32 = 32;
    let mut use_zlib_fastpath = true;
    let mut group_by_subdir = false;
    let mut live_min_mib_s: f64 = 20.0;
    let mut max_depth: u32 = 12;
    let mut min_patch_bytes: usize = SMALL_FILE_FLOOR as usize;
    let mut patch_keep_pct: u64 = 100;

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
                max_files_per_game = args[i + 1].parse().unwrap_or(40).max(1);
                i += 2;
            }
            "--max-unwrap-mb" if i + 1 < args.len() => {
                max_unwrap_plain_mb = args[i + 1].parse().unwrap_or(384).max(32);
                i += 2;
            }
            "--chain-len" if i + 1 < args.len() => {
                chain_len = args[i + 1].parse().unwrap_or(32).clamp(4, 4096);
                i += 2;
            }
            "--live-min-mibs" if i + 1 < args.len() => {
                live_min_mib_s = args[i + 1].parse().unwrap_or(20.0);
                i += 2;
            }
            "--max-depth" if i + 1 < args.len() => {
                max_depth = args[i + 1].parse().unwrap_or(12).max(1);
                i += 2;
            }
            "--min-patch-kb" if i + 1 < args.len() => {
                min_patch_bytes = args[i + 1].parse::<usize>().unwrap_or(8) * 1024;
                i += 2;
            }
            "--patch-bar-pct" if i + 1 < args.len() => {
                patch_keep_pct = args[i + 1].parse::<u64>().unwrap_or(100).clamp(10, 100);
                i += 2;
            }
            "--group-subdirs" => {
                group_by_subdir = true;
                i += 1;
            }
            "--no-zlib-fastpath" => {
                use_zlib_fastpath = false;
                i += 1;
            }
            a if !a.starts_with("--") && target_dir.is_none() => {
                target_dir = Some(PathBuf::from(a));
                i += 1;
            }
            _ => i += 1,
        }
    }

    let groups = load_groups_or_subdirs(
        target_dir,
        det_override,
        default_det_paths,
        max_mb * 1024 * 1024,
        group_by_subdir,
    )?;

    let mut tot_raw = 0u64;
    let mut tot_c0_base = 0u64;
    let mut tot_c1_fast = 0u64;
    let mut tot_c2_raw_chain = 0u64;
    let mut tot_c3_raw_pal = 0u64;
    let mut tot_c4_live = 0u64;
    let mut tot_c4_bg = 0u64;
    let mut tot_c5_pal = 0u64;
    let mut tot_best_live = 0u64;
    let mut tot_best_bg = 0u64;

    let mut ms_c0 = 0.0f64;
    let mut ms_c1 = 0.0f64;
    let mut ms_c2_delta = 0.0f64;
    let mut ms_c3_pal = 0.0f64;
    let mut ms_live_total = 0.0f64;
    let mut ms_unwrap_upload = 0.0f64;
    let mut ms_unwrap_restore = 0.0f64;
    let mut ms_c4_delta = 0.0f64;
    let mut ms_c5_pal = 0.0f64;

    let mut unwrap_files_ok = 0usize;
    let mut unwrap_bytes_in = 0u64;
    let mut zlib_fast_streams = 0usize;
    let mut preflate_streams = 0usize;
    let mut lepton_ok = 0usize;
    let mut lepton_in = 0u64;
    let mut lepton_out = 0u64;
    let mut total_unique_files = 0usize;

    let mut scratch = ZlibScratch::new();

    println!(
        "Client-Only Space-Lab v5 (ZERO server CPU, SHA-256, reusable libz+zstd + 512B early-abort + preflate chain={}, live_floor={:.0} MiB/s):",
        chain_len, live_min_mib_s
    );
    println!(
        "  Targets: {} folders, max {} files/folder, max {} MiB/file, max {} MiB unwrapped/file\n",
        groups.len(),
        max_files_per_game,
        max_mb,
        max_unwrap_plain_mb
    );

    for (slug, mut files) in groups {
        files.sort_by_key(|p| fs::metadata(p).and_then(|m| m.modified()).ok());
        if files.len() > max_files_per_game {
            let skip = files.len() - max_files_per_game;
            files = files.split_off(skip);
        }

        let mut seen_whole: HashSet<[u8; 32]> = HashSet::new();
        let mut unique_files: Vec<(String, u8, Vec<u8>)> = Vec::new();
        let mut g_raw = 0u64;
        for p in &files {
            let Ok(data) = fs::read(p) else { continue };
            g_raw += data.len() as u64;
            let h = sha256_bytes(&data);
            if seen_whole.insert(h) {
                let ext = p
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let eb = entropy_bucket(&data[..data.len().min(4096)]);
                unique_files.push((ext, eb, data));
            }
        }
        if unique_files.is_empty() {
            continue;
        }
        total_unique_files += unique_files.len();

        // ---- C0 & C1
        let mut g_c0 = 0u64;
        let mut c1_per_file: Vec<u64> = Vec::with_capacity(unique_files.len());
        let mut small_indices: Vec<usize> = Vec::new();

        for (idx, (ext, _eb, data)) in unique_files.iter().enumerate() {
            let len = data.len() as u64;
            let base_sz = if len >= SMALL_FILE_FLOOR && !is_known_compressed_ext(ext) {
                let (z3, dt3) = zstd_compress_len("zstd", data, 3)?;
                ms_c0 += dt3;
                if (z3 as u64) + (z3 as u64) / 20 < len {
                    z3 as u64
                } else {
                    len
                }
            } else {
                len
            };
            g_c0 += base_sz;

            if data.len() < 128 * 1024 {
                small_indices.push(idx);
            }

            if let Some((lep_len, dtl)) = try_lepton_jpeg_exact(data) {
                ms_c1 += dtl;
                lepton_ok += 1;
                lepton_in += len;
                lepton_out += lep_len as u64;
                c1_per_file.push(lep_len as u64);
                continue;
            }

            let probe = probe_bytes(data, ext);
            let ent_min = probe
                .entropy_head
                .min(probe.entropy_mid)
                .min(probe.entropy_tail);
            if ent_min >= 7.72 && probe.fast_probe_ratio >= 0.96 {
                c1_per_file.push(len);
            } else {
                let (z4, dt4) = zstd_compress_len("zstd", data, 4)?;
                ms_c1 += dt4;
                c1_per_file.push((z4 as u64).min(len));
            }
        }

        let mut g_c1: u64 = c1_per_file.iter().sum();
        if small_indices.len() >= 4 {
            small_indices.sort_by(|&a, &b| {
                unique_files[a]
                    .0
                    .cmp(&unique_files[b].0)
                    .then_with(|| unique_files[a].1.cmp(&unique_files[b].1))
            });
            let mut sm_pack = Vec::new();
            let mut sm_base = 0u64;
            for &idx in &small_indices {
                let d = &unique_files[idx].2;
                sm_pack.extend_from_slice(d);
                sm_base += c1_per_file[idx];
            }
            let (zs, dts) = zstd_compress_len("zstd", &sm_pack, 6)?;
            ms_c1 += dts;
            let sm_solid = (zs as u64).min(sm_base);
            if sm_solid < sm_base {
                g_c1 = g_c1 - sm_base + sm_solid;
            }
        }

        // ---- C2 (Raw Chain), C3 (Raw Palantir), C4_LIVE (low-CPU guard), C4_BG (full), C5 (Palantir)
        let mut g_c2 = 0u64;
        let mut g_c3 = 0u64;
        let mut g_c4_live = 0u64;
        let mut g_c4_bg = 0u64;
        let mut g_c5 = 0u64;
        let mut g_unwrapped = 0usize;
        let mut g_fast_st = 0usize;
        let mut g_pref_st = 0usize;
        let mut g_uw_ms = 0.0f64;
        let mut g_live_ms = 0.0f64;

        let mut raw_win = ClientBaseWindow::new(32, 256 * 1024 * 1024, max_depth);
        let mut raw_pal = PalantirChunkStore::new(64 * 1024 * 1024);
        let mut hyb_win = ClientBaseWindow::new(32, 512 * 1024 * 1024, max_depth);
        let mut hyb_pal = PalantirChunkStore::new(128 * 1024 * 1024);
        let mut hints = DeflateHintCache::default();

        for (idx, (_, _, data)) in unique_files.iter().enumerate() {
            let fallback = c1_per_file[idx];

            // C2: Raw Forward Incremental Chain (zstd-3 patch, ultra-fast!)
            let t2 = Instant::now();
            let raw_fp = compute_sim_fingerprint(data);
            let mut c2_sz = fallback;
            let mut c2_depth = 0u32;
            if data.len() >= min_patch_bytes {
                if let Some((nb_idx, sim)) = raw_win.find_best_neighbor(&raw_fp) {
                    if sim >= 0.12 {
                        let nb = &raw_win.entries[nb_idx];
                        let (zp, _) = zstd_patch_len(&nb.payload, data, 3)?;
                        if (zp as u64) * 100 < c2_sz * patch_keep_pct {
                            c2_sz = zp as u64;
                            c2_depth = nb.depth + 1;
                        }
                    }
                }
                if c2_depth < max_depth {
                    raw_win.push(raw_fp, data.clone(), None, c2_depth);
                }
            }
            let dt2 = t2.elapsed().as_secs_f64() * 1000.0;
            ms_c2_delta += dt2;
            g_c2 += c2_sz;

            // C3: Raw Palantir Chunk-Delta (zstd-3)
            let t3 = Instant::now();
            let p3 = raw_pal.ingest_stream(data)?;
            ms_c3_pal += t3.elapsed().as_secs_f64() * 1000.0;
            g_c3 += p3.min(fallback);

            // C4 & C5: Generic Fast Hybrid Bit-Exact Unwrap
            let tu0 = Instant::now();
            let unwrapped = unwrap_container(
                data,
                max_unwrap_plain_mb * 1024 * 1024,
                chain_len,
                use_zlib_fastpath,
                &mut hints,
                &mut scratch,
            );
            let dt_u = tu0.elapsed().as_secs_f64() * 1000.0;
            ms_unwrap_upload += dt_u;
            g_uw_ms += dt_u;

            // Generic throughput guard: if cold probe unwraps slower than `live_min_mib_s`
            // (e.g. heavy level-9 or slow non-standard stream on a big file), C4_LIVE skips unwrap!
            if unwrapped.is_some() && data.len() >= 256 * 1024 && !hints.slow_unwrap_detected {
                let mib = data.len() as f64 / 1_048_576.0;
                let mibs = mib / (dt_u / 1000.0).max(1e-6);
                if mibs < live_min_mib_s {
                    hints.slow_unwrap_detected = true;
                }
            }

            let (payload, meta_blob_opt, meta_bytes, was_unwrapped) = if let Some(uw) = unwrapped {
                let tr0 = Instant::now();
                let rebuilt = rebuild_container(&uw, &mut scratch)?;
                ms_unwrap_restore += tr0.elapsed().as_secs_f64() * 1000.0;
                if sha256_bytes(&rebuilt) != sha256_bytes(data) || rebuilt.len() != data.len() {
                    return Err(format!("BIT-EXACT VERIFICATION FAILED on folder {slug}"));
                }
                unwrap_files_ok += 1;
                unwrap_bytes_in += data.len() as u64;
                zlib_fast_streams += uw.zlib_fast_streams;
                preflate_streams += uw.preflate_streams;
                g_fast_st += uw.zlib_fast_streams;
                g_pref_st += uw.preflate_streams;
                g_unwrapped += 1;

                let mb = uw.pack_meta_blob();
                let (mz, _) = zstd_compress_len("zstd", &mb, 3)?;
                let mbytes = (mz as u64).min(mb.len() as u64);
                (uw.plaintext, Some(mb), mbytes, true)
            } else {
                (data.clone(), None, 0u64, false)
            };

            // C4_BG: Hybrid Unwrap + Client Forward Incremental Chain (zstd-3 patch!).
            // Compute delta patch FIRST when a neighbor matches, skipping redundant standalone zstd!
            let t4 = Instant::now();
            let fp = compute_sim_fingerprint(&payload);
            let mut c4_sz = fallback;
            let mut c4_depth = 0u32;
            let mut patched_win = false;
            if payload.len() >= min_patch_bytes {
                if let Some((nb_idx, sim)) = hyb_win.find_best_neighbor(&fp) {
                    if sim >= 0.12 {
                        let nb = &hyb_win.entries[nb_idx];
                        let (zp, _) = zstd_patch_len(&nb.payload, &payload, 3)?;
                        let m_sz = match (&meta_blob_opt, &nb.meta_blob) {
                            (Some(cm), Some(pm)) if cm.len() >= 1024 => {
                                let (mp, _) = zstd_patch_len(pm, cm, 3)?;
                                (mp as u64).min(meta_bytes)
                            }
                            _ => meta_bytes,
                        };
                        let cand = m_sz + zp as u64;
                        if cand * 100 < c4_sz * patch_keep_pct {
                            c4_sz = cand;
                            c4_depth = nb.depth + 1;
                            if cand * 100 < fallback * 85 {
                                patched_win = true;
                            }
                        }
                    }
                }
                if was_unwrapped && !patched_win {
                    let (pz, _) = zstd_compress_len("zstd", &payload, 3)?;
                    let atot = meta_bytes + pz as u64;
                    if atot < c4_sz {
                        c4_sz = atot;
                        c4_depth = 0;
                    }
                }
                if c4_depth < max_depth {
                    hyb_win.push(fp, payload.clone(), meta_blob_opt, c4_depth);
                }
            }
            let dt4 = t4.elapsed().as_secs_f64() * 1000.0;
            ms_c4_delta += dt4;
            g_c4_bg += c4_sz;

            // C4_LIVE: uses unwrapped C4 only when unwrap meets `live_min_mib_s`, else fast raw C2!
            if hints.slow_unwrap_detected && g_unwrapped > 1 {
                g_c4_live += c2_sz;
                g_live_ms += dt2;
            } else {
                g_c4_live += c4_sz;
                g_live_ms += dt_u + dt4;
            }

            // C5: Hybrid Unwrap + Palantir Chunk-Delta (zstd-3)
            let t5 = Instant::now();
            let p5 = hyb_pal.ingest_stream(&payload)?;
            ms_c5_pal += t5.elapsed().as_secs_f64() * 1000.0;
            g_c5 += (meta_bytes + p5).min(fallback);
        }

        ms_live_total += g_live_ms;
        let g_best_live = g_c0.min(g_c1).min(g_c2).min(g_c3).min(g_c4_live);
        let g_best_bg = g_best_live.min(g_c4_bg).min(g_c5);

        if g_c0 >= 64 * 1024 {
            println!(
                "  {:<25} ({:3}u,{:2}uw {:4}z/{:2}p) | Base {:7.1}K | Live {:7.1}K ({:4.0}ms) | BG {:7.1}K (uw {:5.0}ms) | Live {:+5.1}% / BG {:+5.1}%",
                slug,
                unique_files.len(),
                g_unwrapped,
                g_fast_st,
                g_pref_st,
                g_c0 as f64 / 1024.0,
                g_best_live as f64 / 1024.0,
                g_live_ms,
                g_best_bg as f64 / 1024.0,
                g_uw_ms,
                pct_reduction(g_c0 as f64, g_best_live as f64),
                pct_reduction(g_c0 as f64, g_best_bg as f64),
            );
        }

        tot_raw += g_raw;
        tot_c0_base += g_c0;
        tot_c1_fast += g_c1;
        tot_c2_raw_chain += g_c2;
        tot_c3_raw_pal += g_c3;
        tot_c4_live += g_c4_live;
        tot_c4_bg += g_c4_bg;
        tot_c5_pal += g_c5;
        tot_best_live += g_best_live;
        tot_best_bg += g_best_bg;
    }

    let uw_mb = unwrap_bytes_in as f64 / 1_048_576.0;
    println!("\n---- Bit-Exact Verification (100% SHA-256) ----");
    println!(
        "  Unwrapped files: {0}/{0} identical (0 failures) | streams: {1} classic libz fastpath, {2} preflate fallback",
        unwrap_files_ok, zlib_fast_streams, preflate_streams
    );
    if unwrap_files_ok > 0 {
        println!(
            "  Unwrap speed:    Upload {:.1} ms ({:.1} ms/file, {:.1} MiB/s) | Restore {:.1} ms ({:.1} ms/file, {:.1} MiB/s)",
            ms_unwrap_upload,
            ms_unwrap_upload / unwrap_files_ok as f64,
            uw_mb / (ms_unwrap_upload / 1000.0).max(1e-6),
            ms_unwrap_restore,
            ms_unwrap_restore / unwrap_files_ok as f64,
            uw_mb / (ms_unwrap_restore / 1000.0).max(1e-6),
        );
    }
    if lepton_ok > 0 {
        println!(
            "  Lepton JPEG:     {0}/{0} identical ({1:.1}K -> {2:.1}K, {3:+.1}%)",
            lepton_ok,
            lepton_in as f64 / 1024.0,
            lepton_out as f64 / 1024.0,
            pct_reduction(lepton_in as f64, lepton_out as f64)
        );
    }

    let nf = total_unique_files.max(1) as f64;
    let raw_mb = tot_raw as f64 / 1_048_576.0;
    println!(
        "\n---- Client-Only Summary ({} unique files, {:.1} MiB raw, ZERO server CPU) ----",
        total_unique_files, raw_mb
    );
    println!(
        "  C0 Today (SHA-256 CAS + zstd-3):        {:8.2} MiB ({:6.0} ms, {:5.1} ms/file) [baseline]",
        tot_c0_base as f64 / 1_048_576.0,
        ms_c0,
        ms_c0 / nf
    );
    println!(
        "  C1 Fast Single + Solid-z6 + Lepton:     {:8.2} MiB ({:+6.1}% | {:6.0} ms, {:5.1} ms/file)",
        tot_c1_fast as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c1_fast as f64),
        ms_c1,
        ms_c1 / nf
    );
    println!(
        "  C2 Raw Client Chain (no unwrap):        {:8.2} MiB ({:+6.1}% | {:6.0} ms, {:5.1} ms/file)",
        tot_c2_raw_chain as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c2_raw_chain as f64),
        ms_c2_delta,
        ms_c2_delta / nf
    );
    println!(
        "  C3 Raw Palantir Chunk-Delta (no uw):    {:8.2} MiB ({:+6.1}% | {:6.0} ms, {:5.1} ms/file)",
        tot_c3_raw_pal as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c3_raw_pal as f64),
        ms_c3_pal,
        ms_c3_pal / nf
    );
    println!(
        "  C4_LIVE (fast unwrap >={:.0} MiB/s only): {:8.2} MiB ({:+6.1}% | {:6.0} ms, {:5.1} ms/file)",
        live_min_mib_s,
        tot_c4_live as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c4_live as f64),
        ms_live_total,
        ms_live_total / nf
    );
    println!(
        "  C4_BG   (full unwrap + client chain):   {:8.2} MiB ({:+6.1}% | uw {:5.0}ms + del {:5.0}ms = {:5.1} ms/file)",
        tot_c4_bg as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c4_bg as f64),
        ms_unwrap_upload,
        ms_c4_delta,
        (ms_unwrap_upload + ms_c4_delta) / nf
    );
    println!(
        "  C5_BG   (full unwrap + Palantir):       {:8.2} MiB ({:+6.1}% | uw {:5.0}ms + pal {:5.0}ms = {:5.1} ms/file)",
        tot_c5_pal as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_c5_pal as f64),
        ms_unwrap_upload,
        ms_c5_pal,
        (ms_unwrap_upload + ms_c5_pal) / nf
    );
    println!(
        "  = Best LIVE (low-CPU gameplay mode):    {:8.2} MiB ({:+6.1}% EXTRA vs today | {:5.1} ms/file)",
        tot_best_live as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_best_live as f64),
        ms_live_total / nf
    );
    println!(
        "  = Best BG   (1 idle background thread): {:8.2} MiB ({:+6.1}% EXTRA vs today; {:.1}% vs raw)",
        tot_best_bg as f64 / 1_048_576.0,
        pct_reduction(tot_c0_base as f64, tot_best_bg as f64),
        pct_reduction(tot_raw as f64, tot_best_bg as f64)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use std::io::Write;

    #[test]
    fn hybrid_libz_fastpath_and_palantir_are_bit_exact() {
        let mut payload = Vec::new();
        for i in 0..4000u32 {
            payload.extend_from_slice(
                format!(
                    "{{\"sector\":{i},\"state\":\"ok\",\"h\":\"{:08x}\",\"v\":{}}}\n",
                    i.wrapping_mul(2_654_435_761),
                    i * 7
                )
                .as_bytes(),
            );
        }
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&payload).unwrap();
        let z = enc.finish().unwrap();

        let mut blob = Vec::new();
        blob.extend_from_slice(b"CONT0001\x00\x00\x00\x10\xaa\xbb\xcc\xdd");
        blob.extend_from_slice(&z);
        blob.extend_from_slice(b"TRAIL999");
        assert!(blob.len() >= SMALL_FILE_FLOOR as usize);

        let mut hints = DeflateHintCache::default();
        let mut scratch = ZlibScratch::new();
        let uw = unwrap_container(&blob, 16 * 1024 * 1024, 32, true, &mut hints, &mut scratch)
            .expect("unwrap embedded zlib");
        assert_eq!(uw.spans.len(), 1);
        assert_eq!(uw.zlib_fast_streams, 1);
        assert_eq!(uw.plaintext, payload);
        let rebuilt = rebuild_container(&uw, &mut scratch).expect("rebuild");
        assert_eq!(rebuilt, blob);
        assert_eq!(sha256_bytes(&rebuilt), sha256_bytes(&blob));

        let mut mutated = payload.clone();
        mutated[100] ^= 0x01;
        mutated[5000] ^= 0x02;
        let mut store = PalantirChunkStore::new(16 * 1024 * 1024);
        let s1 = store.ingest_stream(&payload).unwrap();
        let s2 = store.ingest_stream(&mutated).unwrap();
        assert!(s2 < s1 / 2);
    }
}
