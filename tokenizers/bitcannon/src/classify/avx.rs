//! ⚠️ THIS WAS AI-GENERATED AND NOT NECESSARILY REVIEWED — but based on the hand-crafted NEON
//! implementation (`simd_classify.rs`), which is the source of truth. Treat as unverified until
//! reviewed; the byte-exactness tests are the only guarantee it currently carries.
//!
//! x86_64 SIMD classify. Tiered, runtime-detected: AVX-512 VBMI (`vpermb`, native 64-entry) →
//! AVX2 (32-byte vectors) → SSE4.1/SSSE3 (16-byte vectors) → scalar.
//!
//! Faithful port of the NEON path (`simd_classify.rs`): same tables (`ATOM_TABLES`), same algorithm
//! (ASCII fast path → 2-byte group → CJK range → 3-byte peel → tail → MB fixup). The vector width,
//! lookahead and table lookup vary by ISA; the Unicode rules and scalar fixup are shared.
//!
//! UNTESTED at runtime on aarch64 hosts (cross-compiles only). Validate `== classify_scalar` on
//! x86_64 (SSE4.1 and, if available, AVX-512 VBMI) hardware before trusting it.
#![allow(unsafe_op_in_unsafe_fn)]

use super::atom_tables::ATOM_TABLES;
use super::{Atom, CONT, MB, char_len, classify_scalar};
use core::arch::x86_64::*;

const CJK_TAG: u8 = Atom::Letter as u8;
const HAN_TAG: u8 = Atom::HanLetter as u8;

type Kernel = unsafe fn(&[u8], &mut [u8]);

pub(super) fn kernel() -> Kernel {
    static KERNEL: std::sync::LazyLock<Kernel> = std::sync::LazyLock::new(|| {
        if std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            classify_avx512
        } else if std::is_x86_feature_detected!("avx2") {
            classify_avx2
        } else if std::is_x86_feature_detected!("sse4.1") && std::is_x86_feature_detected!("ssse3")
        {
            classify_x86_128
        } else {
            classify_scalar
        }
    });
    *KERNEL
}

#[inline]
fn decode(t: &[u8], i: usize) -> u32 {
    let b = t[i] as u32;
    match char_len(t[i]) {
        1 => b,
        2 => ((b & 0x1F) << 6) | (t[i + 1] as u32 & 0x3F),
        3 => ((b & 0x0F) << 12) | ((t[i + 1] as u32 & 0x3F) << 6) | (t[i + 2] as u32 & 0x3F),
        _ => {
            ((b & 0x07) << 18)
                | ((t[i + 1] as u32 & 0x3F) << 12)
                | ((t[i + 2] as u32 & 0x3F) << 6)
                | (t[i + 3] as u32 & 0x3F)
        }
    }
}

// ── shared 128-bit primitives (SSE has only signed cmpgt, no byte shift, no 64-entry shuffle) ──
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn uge(a: __m128i, b: u8) -> __m128i {
    _mm_cmpeq_epi8(_mm_max_epu8(a, _mm_set1_epi8(b as i8)), a) // a >= b (unsigned)
}
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn ule(a: __m128i, b: u8) -> __m128i {
    _mm_cmpeq_epi8(_mm_min_epu8(a, _mm_set1_epi8(b as i8)), a) // a <= b (unsigned)
}
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn eqb(a: __m128i, b: u8) -> __m128i {
    _mm_cmpeq_epi8(a, _mm_set1_epi8(b as i8))
}
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn any(m: __m128i) -> bool {
    _mm_movemask_epi8(m) != 0
}
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn hmax(x: __m128i) -> u8 {
    let x = _mm_max_epu8(x, _mm_srli_si128::<8>(x));
    let x = _mm_max_epu8(x, _mm_srli_si128::<4>(x));
    let x = _mm_max_epu8(x, _mm_srli_si128::<2>(x));
    let x = _mm_max_epu8(x, _mm_srli_si128::<1>(x));
    _mm_cvtsi128_si32(x) as u8
}
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn hmin(x: __m128i) -> u8 {
    let x = _mm_min_epu8(x, _mm_srli_si128::<8>(x));
    let x = _mm_min_epu8(x, _mm_srli_si128::<4>(x));
    let x = _mm_min_epu8(x, _mm_srli_si128::<2>(x));
    let x = _mm_min_epu8(x, _mm_srli_si128::<1>(x));
    _mm_cvtsi128_si32(x) as u8
}

// ── SSE4.1 lookups: pshufb is 16-entry, so hi-nibble range mask + OR chains it up ──
/// 128-entry from two 64-byte halves (`idx 0..127 → [lo;hi][idx]`), 8 `pshufb`.
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn lut128(lo: &[u8; 64], hi: &[u8; 64], idx: __m128i) -> __m128i {
    let idxlo = _mm_and_si128(idx, _mm_set1_epi8(0x0F));
    let sel = _mm_and_si128(idx, _mm_set1_epi8(0x70));
    let mut acc = _mm_setzero_si128();
    for j in 0..8usize {
        let p = if j < 4 {
            lo.as_ptr().add(j * 16)
        } else {
            hi.as_ptr().add((j - 4) * 16)
        };
        let sub = _mm_loadu_si128(p as *const __m128i);
        let part = _mm_shuffle_epi8(sub, idxlo);
        let m = _mm_cmpeq_epi8(sel, _mm_set1_epi8((j * 16) as i8));
        acc = _mm_or_si128(acc, _mm_and_si128(part, m));
    }
    acc
}
/// 256-entry from a contiguous 256-byte table (`idx 0..255 → t[idx]`), 16 `pshufb`.
#[target_feature(enable = "ssse3,sse4.1")]
#[inline]
unsafe fn lut256(t: *const u8, idx: __m128i) -> __m128i {
    let idxlo = _mm_and_si128(idx, _mm_set1_epi8(0x0F));
    let sel = _mm_and_si128(idx, _mm_set1_epi8(0xF0u8 as i8));
    let mut acc = _mm_setzero_si128();
    for j in 0..16usize {
        let sub = _mm_loadu_si128(t.add(j * 16) as *const __m128i);
        let part = _mm_shuffle_epi8(sub, idxlo);
        let m = _mm_cmpeq_epi8(sel, _mm_set1_epi8((j * 16) as u8 as i8));
        acc = _mm_or_si128(acc, _mm_and_si128(part, m));
    }
    acc
}

// ── AVX-512 VBMI lookups: vpermb is native 64-entry, so far fewer ops ──
/// 128-entry: 2 `vpermb` (idx&63 into each 64-half) + select by idx bit 6.
#[target_feature(enable = "avx512vbmi,avx512bw,avx512vl")]
#[inline]
unsafe fn lut128_512(lo: &[u8; 64], hi: &[u8; 64], idx: __m128i) -> __m128i {
    let idx512 = _mm512_castsi128_si512(idx);
    let rlo = _mm512_castsi512_si128(_mm512_permutexvar_epi8(
        idx512,
        _mm512_loadu_si512(lo.as_ptr() as *const __m512i),
    ));
    let rhi = _mm512_castsi512_si128(_mm512_permutexvar_epi8(
        idx512,
        _mm512_loadu_si512(hi.as_ptr() as *const __m512i),
    ));
    let mask = _mm_cmpeq_epi8(_mm_and_si128(idx, _mm_set1_epi8(0x40)), _mm_set1_epi8(0x40)); // idx≥64 → hi
    _mm_blendv_epi8(rlo, rhi, mask)
}
/// 256-entry: 4 `vpermb` (one per 64-slice, idx&63) + select by idx bits 6-7.
#[target_feature(enable = "avx512vbmi,avx512bw,avx512vl")]
#[inline]
unsafe fn lut256_512(t: *const u8, idx: __m128i) -> __m128i {
    let idx512 = _mm512_castsi128_si512(idx);
    let mut acc = _mm_setzero_si128();
    for j in 0..4usize {
        let tj = _mm512_loadu_si512(t.add(j * 64) as *const __m512i);
        let rj = _mm512_castsi512_si128(_mm512_permutexvar_epi8(idx512, tj)); // t[j*64 + (idx&63)]
        let mask = _mm_cmpeq_epi8(
            _mm_and_si128(idx, _mm_set1_epi8(0xC0u8 as i8)),
            _mm_set1_epi8((j * 64) as u8 as i8),
        );
        acc = _mm_blendv_epi8(acc, rj, mask);
    }
    acc
}

mod narrow {
    use super::*;
    pub(super) use core::arch::x86_64::{
        _mm_and_si128 as and, _mm_andnot_si128 as andnot, _mm_blendv_epi8 as blend,
        _mm_cmpeq_epi8 as eq, _mm_loadu_si128 as load, _mm_movemask_epi8 as sign_bits,
        _mm_or_si128 as or, _mm_set1_epi8 as splat, _mm_setzero_si128 as zero,
        _mm_slli_epi16 as shl16, _mm_srli_epi16 as shr16, _mm_storeu_si128 as store,
    };
    pub(super) const LANES: usize = 16;
    pub(super) const READ_BYTES: usize = 32;

    pub(super) use super::{any, eqb, hmax, hmin, uge, ule};

    #[target_feature(enable = "ssse3,sse4.1")]
    #[inline]
    pub(super) unsafe fn lookahead(p: *const u8, v: __m128i) -> (__m128i, __m128i) {
        let next = load(p.add(16).cast());
        (_mm_alignr_epi8::<1>(next, v), _mm_alignr_epi8::<2>(next, v))
    }
}

mod wide {
    use super::*;
    pub(super) use core::arch::x86_64::{
        _mm256_and_si256 as and, _mm256_andnot_si256 as andnot, _mm256_blendv_epi8 as blend,
        _mm256_cmpeq_epi8 as eq, _mm256_loadu_si256 as load, _mm256_movemask_epi8 as sign_bits,
        _mm256_or_si256 as or, _mm256_set1_epi8 as splat, _mm256_setzero_si256 as zero,
        _mm256_slli_epi16 as shl16, _mm256_srli_epi16 as shr16, _mm256_storeu_si256 as store,
    };
    pub(super) const LANES: usize = 32;
    pub(super) const READ_BYTES: usize = 34;

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn lookahead(p: *const u8, _: __m256i) -> (__m256i, __m256i) {
        // AVX2 alignr cannot carry across the middle 128-bit lane. The loop guard
        // reserves two extra bytes so both overlapping loads stay inside the slice.
        (load(p.add(1).cast()), load(p.add(2).cast()))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn uge(v: __m256i, limit: u8) -> __m256i {
        eq(_mm256_max_epu8(v, splat(limit as i8)), v)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn ule(v: __m256i, limit: u8) -> __m256i {
        eq(_mm256_min_epu8(v, splat(limit as i8)), v)
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn eqb(v: __m256i, b: u8) -> __m256i {
        eq(v, splat(b as i8))
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn any(v: __m256i) -> bool {
        sign_bits(v) != 0
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn hmin(v: __m256i) -> u8 {
        super::hmin(_mm_min_epu8(
            _mm256_castsi256_si128(v),
            _mm256_extracti128_si256::<1>(v),
        ))
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn hmax(v: __m256i) -> u8 {
        super::hmax(_mm_max_epu8(
            _mm256_castsi256_si128(v),
            _mm256_extracti128_si256::<1>(v),
        ))
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn lookup<const BLOCKS: usize>(
        idx: __m256i,
        block: impl Fn(usize) -> *const u8,
    ) -> __m256i {
        let low = and(idx, splat(15));
        let high = and(idx, splat(((BLOCKS - 1) << 4) as i8));
        let mut result = zero();
        for j in 0..BLOCKS {
            // The shuffle operates independently on each 128-bit half.
            let table = _mm256_broadcastsi128_si256(_mm_loadu_si128(block(j).cast()));
            let candidate = _mm256_shuffle_epi8(table, low);
            result = or(result, and(candidate, eq(high, splat((j << 4) as i8))));
        }
        result
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn lut128(lo: &[u8; 64], hi: &[u8; 64], idx: __m256i) -> __m256i {
        lookup::<8>(idx, |j| {
            if j < 4 {
                lo.as_ptr().add(j * 16)
            } else {
                hi.as_ptr().add((j - 4) * 16)
            }
        })
    }
    #[target_feature(enable = "avx2")]
    #[inline]
    pub(super) unsafe fn lut256(table: *const u8, idx: __m256i) -> __m256i {
        lookup::<16>(idx, |j| table.add(j * 16))
    }
}

/// One Unicode classification algorithm for each x86 vector width and lookup implementation.
macro_rules! x86_body {
    ($text:ident, $tags:ident, $lanes:ident, $lut128:path, $lut256:path) => {{
        use self::$lanes as lane;
        let text: &[u8] = $text;
        let tags: &mut [u8] = $tags;
        let tb = &ATOM_TABLES;
        let n = text.len();
        let mut mb_seen = false;
        let mut i = 0usize;
        let z = lane::zero();
        let ff = lane::splat(0xFFu8 as i8);
        while n - i >= lane::READ_BYTES {
            let v = lane::load(text.as_ptr().add(i).cast());
            if lane::sign_bits(v) == 0 {
                let out = $lut128(&tb.ascii_lo, &tb.ascii_hi, v);
                lane::store(tags.as_mut_ptr().add(i).cast(), out);
                i += lane::LANES;
                continue;
            }
            let (b2, b3) = lane::lookahead(text.as_ptr().add(i), v);
            let mut out = $lut128(&tb.ascii_lo, &tb.ascii_hi, v);
            let mut res = z;

            let is2 = lane::eq(
                lane::and(v, lane::splat(0xE0u8 as i8)),
                lane::splat(0xC0u8 as i8),
            );
            if lane::any(is2) {
                let idxg = lane::or(
                    lane::shl16::<6>(lane::and(v, lane::splat(3))),
                    lane::and(b2, lane::splat(0x3F)),
                );
                let minl = lane::hmin(lane::blend(ff, v, is2));
                let maxl = lane::hmax(lane::blend(z, v, is2));
                let vsh2 = lane::and(lane::shr16::<2>(v), lane::splat(0x3F));
                let mut c2 = lane::splat(MB as i8);
                let mut g = minl >> 2;
                while g <= (maxl >> 2) {
                    let gg = lane::and(is2, lane::eq(vsh2, lane::splat(g as i8)));
                    if lane::any(gg) {
                        let gt = tb.group_tables[(g & 7) as usize].as_ptr() as *const u8;
                        c2 = lane::blend(c2, $lut256(gt, idxg), gg);
                    }
                    g += 1;
                }
                out = lane::blend(out, c2, is2);
                res = is2;
            }

            let iscjk = lane::and(lane::uge(v, 0xE3), lane::ule(v, 0xED));
            if lane::any(iscjk) {
                let han = lane::andnot(
                    lane::and(lane::eqb(v, 0xE4), lane::eqb(b2, 0xB7)),
                    lane::and(lane::uge(v, 0xE4), lane::ule(v, 0xE9)),
                );
                let hg = lane::or(
                    lane::or(
                        lane::and(lane::uge(v, 0xEB), lane::ule(v, 0xEC)),
                        lane::and(lane::eqb(v, 0xEA), lane::uge(b2, 0xB0)),
                    ),
                    lane::and(lane::eqb(v, 0xED), lane::ule(b2, 0x9D)),
                );
                let e1 = lane::and(lane::eqb(b2, 0x81), lane::eqb(b3, 0x80));
                let e2 = lane::and(
                    lane::eqb(b2, 0x82),
                    lane::or(
                        lane::and(lane::uge(b3, 0x97), lane::ule(b3, 0x9C)),
                        lane::eqb(b3, 0xA0),
                    ),
                );
                let e3 = lane::and(lane::eqb(b2, 0x83), lane::eqb(b3, 0xBB));
                let kana = lane::andnot(
                    lane::or(lane::or(e1, e2), e3),
                    lane::and(
                        lane::eqb(v, 0xE3),
                        lane::and(lane::uge(b2, 0x81), lane::ule(b2, 0x83)),
                    ),
                );
                let cjkl = lane::or(lane::or(han, hg), kana);
                out = lane::blend(out, lane::splat(CJK_TAG as i8), cjkl);
                // Han carries the Script=Han refinement; Hangul and Kana stay plain caseless
                // letters. `han` is a subset of `cjkl` and disjoint from the other two.
                out = lane::blend(out, lane::splat(HAN_TAG as i8), han);
                res = lane::or(res, cjkl);
            }

            let is3 = lane::andnot(res, lane::and(lane::uge(v, 0xE0), lane::ule(v, 0xEF)));
            if lane::any(is3) {
                let sel = lane::or(
                    lane::shl16::<6>(lane::and(b2, lane::splat(1))),
                    lane::and(b3, lane::splat(0x3F)),
                );
                let vp = lane::and(lane::shr16::<1>(b2), lane::splat(0x7F));
                let mut c3 = lane::splat(MB as i8);
                let mut rem = is3;
                while lane::any(rem) {
                    let lead = lane::hmin(lane::blend(ff, v, rem));
                    let ll = lane::and(rem, lane::eqb(v, lead));
                    let pr = lane::hmin(lane::blend(ff, vp, ll));
                    let gp = lane::and(ll, lane::eq(vp, lane::splat(pr as i8)));
                    let idx = (lead - 0xE0) as usize * 32 + (pr & 0x1F) as usize;
                    let k = tb.fast3_uni[idx];
                    let cl = if k != 0xFF {
                        lane::splat(k as i8)
                    } else {
                        let (lo, hi) = &tb.fast3_mixed[tb.fast3_slot[idx] as usize];
                        $lut128(lo, hi, sel)
                    };
                    c3 = lane::blend(c3, cl, gp);
                    rem = lane::andnot(gp, rem);
                }
                out = lane::blend(out, c3, is3);
                res = lane::or(res, lane::andnot(lane::eqb(c3, MB), is3));
            }

            let leadmb = lane::andnot(res, lane::uge(v, 0xC0));
            out = lane::blend(out, lane::splat(MB as i8), leadmb);
            let cont = lane::eq(
                lane::and(v, lane::splat(0xC0u8 as i8)),
                lane::splat(0x80u8 as i8),
            );
            out = lane::blend(out, lane::splat(CONT as i8), cont);
            if lane::any(lane::eqb(out, MB)) {
                mb_seen = true;
            }
            lane::store(tags.as_mut_ptr().add(i).cast(), out);
            i += lane::LANES;
        }
        // The wide loop can leave 32 or 33 bytes. An all-ASCII vector needs no
        // lookahead, so its input load and tag store both fit in those 32 bytes.
        if lane::LANES == 32 && n - i >= lane::LANES {
            let v = lane::load(text.as_ptr().add(i).cast());
            if lane::sign_bits(v) == 0 {
                let out = $lut128(&tb.ascii_lo, &tb.ascii_hi, v);
                lane::store(tags.as_mut_ptr().add(i).cast(), out);
                i += lane::LANES;
            }
        }
        while i < n {
            let b = text[i];
            if b & 0xC0 == 0x80 {
                tags[i] = CONT;
                i += 1;
                continue;
            }
            tags[i] = ATOM_TABLES.classify_char(text, i);
            let w = char_len(b);
            let mut j = 1;
            while j < w && i + j < n {
                tags[i + j] = CONT;
                j += 1;
            }
            i += w;
        }
        if mb_seen {
            let mut k = 0;
            while k < n {
                if tags[k] == MB {
                    let cp = decode(text, k);
                    tags[k] = if cp < 0x10000 {
                        tb.bmp_tag(cp as u16)
                    } else {
                        ATOM_TABLES.classify_char(text, k)
                    };
                }
                k += 1;
            }
        }
    }};
}

/// 128-bit path — SSE4.1/SSSE3 `pshufb`. Runs on ~every x86_64 CPU (≈2008+), incl. all AVX2 machines.
#[target_feature(enable = "ssse3,sse4.1")]
#[allow(non_snake_case)]
unsafe fn classify_x86_128(text: &[u8], tags: &mut [u8]) {
    x86_body!(text, tags, narrow, lut128, lut256)
}

/// AVX-512 VBMI path — `vpermb` native 64-entry lookups (128 = 2 vpermb, 256 = 4), far fewer ops than
/// the `pshufb` chains. Same algorithm/tables. 16 B/iter; full-zmm (64 B/iter) is a further follow-up.
#[target_feature(enable = "avx512vbmi,avx512bw,avx512vl")]
#[allow(non_snake_case)]
unsafe fn classify_avx512(text: &[u8], tags: &mut [u8]) {
    x86_body!(text, tags, narrow, lut128_512, lut256_512)
}

#[target_feature(enable = "avx2")]
unsafe fn classify_avx2(text: &[u8], tags: &mut [u8]) {
    x86_body!(text, tags, wide, wide::lut128, wide::lut256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_ascii_tails_match_scalar() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        for len in [31, 32, 33, 34, 63, 64, 65, 66, 128] {
            let text: Vec<u8> = (0..len).map(|i| ((i * 13) % 128) as u8).collect();
            let mut expected = vec![0; len];
            let mut output = vec![0xa5; len + 2];
            classify_scalar(&text, &mut expected);
            // SAFETY: AVX2 is available and the output slice holds one tag per byte.
            unsafe { classify_avx2(&text, &mut output[1..=len]) };
            assert_eq!(&output[1..=len], expected);
            assert_eq!((output[0], output[len + 1]), (0xa5, 0xa5));
        }
    }

    #[test]
    fn avx2_matches_scalar_at_vector_edges() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        // At offset zero, each 16-byte half contains a different two-byte and three-byte group.
        let mixed = "é€01234567890شअ";
        // Walk multibyte inputs across the 128-bit lane boundary, the 32-byte
        // vector boundary and the final two bytes reserved for lookahead.
        for sample in ["é", "ٌ", "。", "ぎ", "\u{3097}", "中", "한", "𠮷", mixed] {
            for offset in 0..32 {
                for tail in [0, 1, 2, 15, 16, 31, 32, 34] {
                    let text = format!("{}{sample}{}", "A".repeat(32 + offset), "z".repeat(tail));
                    let mut expected = vec![0; text.len()];
                    let mut output = vec![0xa5; text.len() + 2];
                    classify_scalar(text.as_bytes(), &mut expected);
                    // SAFETY: AVX2 is available and the output slice has one tag per input byte.
                    unsafe { classify_avx2(text.as_bytes(), &mut output[1..1 + text.len()]) };
                    assert_eq!(&output[1..1 + text.len()], expected);
                    assert_eq!((output[0], output[text.len() + 1]), (0xa5, 0xa5));
                }
            }
        }
    }
}
