#pragma once
#include "matrices.hpp"
#include "tar_fasta.hpp"
#include <algorithm>
#include <cstdint>
#include <vector>

#ifdef __x86_64__
#include <immintrin.h>
#endif

namespace chronoclade {

struct AlignResult {
    int raw_score = 0;
    uint32_t q_beg = 0;
    uint32_t q_end = 0;
    uint32_t t_beg = 0;
    uint32_t t_end = 0;
};

inline int ungapped_extend(
    const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    uint32_t q_seed, uint32_t t_seed,
    uint32_t& out_qb, uint32_t& out_qe,
    uint32_t& out_tb, uint32_t& out_te,
    int xdrop = 22)
{
    int score = 0, best_fwd = 0;
    uint32_t best_qe = q_seed, best_te = t_seed;
    uint32_t qi = q_seed, ti = t_seed;
    while (qi < qlen && ti < tlen) {
        score += BLOSUM62[q[qi]][t[ti]];
        if (score > best_fwd) {
            best_fwd = score;
            best_qe = qi + 1;
            best_te = ti + 1;
        } else if (best_fwd - score > xdrop) {
            break;
        }
        ++qi; ++ti;
    }

    score = 0;
    int best_bwd = 0;
    uint32_t best_qb = q_seed, best_tb = t_seed;
    qi = q_seed; ti = t_seed;
    while (qi > 0 && ti > 0) {
        --qi; --ti;
        score += BLOSUM62[q[qi]][t[ti]];
        if (score > best_bwd) {
            best_bwd = score;
            best_qb = qi;
            best_tb = ti;
        } else if (best_bwd - score > xdrop) {
            break;
        }
    }

    out_qb = best_qb; out_qe = best_qe;
    out_tb = best_tb; out_te = best_te;
    return best_fwd + best_bwd;
}

struct SWWorkspace {
    std::vector<int32_t> H;
    std::vector<int32_t> E;

    // Reusable query profiles (built lazily once per query!)
    uint32_t prof8_q = UINT32_MAX;
    uint32_t prof8_seg = 0;
    std::vector<uint8_t> prof8_buf;

    uint32_t prof16_q = UINT32_MAX;
    uint32_t prof16_seg = 0;
    std::vector<int16_t> prof16_buf;
};

inline AlignResult banded_sw(
    const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    int center_diag, int half_band,
    SWWorkspace& ws)
{
    AlignResult res{};
    if (qlen == 0 || tlen == 0) return res;

    if (ws.H.size() < tlen + 2) {
        ws.H.resize(tlen + 2);
        ws.E.resize(tlen + 2);
    }
    int32_t* H = ws.H.data();
    int32_t* E = ws.E.data();
    int init_lo = std::max(0, center_diag - half_band - 2);
    int init_hi = std::min(static_cast<int>(tlen) + 1, static_cast<int>(qlen) + center_diag + half_band + 2);
    if (init_lo <= init_hi) {
        std::fill(H + init_lo, H + init_hi + 1, 0);
        std::fill(E + init_lo, E + init_hi + 1, -1000000);
    }

    int best_score = 0;
    uint32_t best_q = 0, best_t = 0;
    int prev_j_min = 0, prev_j_max = -1;

    for (uint32_t i = 0; i < qlen; ++i) {
        int j_min = std::max(0, static_cast<int>(i) + center_diag - half_band);
        int j_max = std::min(static_cast<int>(tlen) - 1, static_cast<int>(i) + center_diag + half_band);
        if (j_min > j_max) continue;

        for (int j = j_max + 1; j <= prev_j_max + 1 && j <= static_cast<int>(tlen); ++j) {
            H[j] = 0;
            E[j] = -1000000;
        }
        int h_diag = (j_min == 0 || j_min - 1 < prev_j_min || j_min - 1 > prev_j_max) ? 0 : H[j_min];
        const int8_t* qp = BLOSUM62[q[i]];
        int f = -1000000;

        for (int j = j_min; j <= j_max; ++j) {
            int h_up = (j >= prev_j_min && j <= prev_j_max) ? H[j + 1] : 0;
            int e_up = (j >= prev_j_min && j <= prev_j_max) ? E[j + 1] : -1000000;

            int e_cur = std::max(h_up - GAP_OPEN_EXT, e_up - GAP_EXT);
            f = std::max((j > j_min ? H[j] : 0) - GAP_OPEN_EXT, f - GAP_EXT);

            int h_cur = h_diag + qp[t[j]];
            if (e_cur > h_cur) h_cur = e_cur;
            if (f > h_cur) h_cur = f;
            if (h_cur < 0) h_cur = 0;

            h_diag = h_up;
            H[j + 1] = h_cur;
            E[j + 1] = e_cur;

            if (h_cur > best_score) {
                best_score = h_cur;
                best_q = i + 1;
                best_t = static_cast<uint32_t>(j + 1);
            }
        }
        prev_j_min = j_min;
        prev_j_max = j_max;
    }

    res.raw_score = best_score;
    res.q_end = best_q;
    res.t_end = best_t;
    if (best_score <= 0) return res;

    int rev_lo = std::max(0, center_diag - half_band - 2);
    int rev_hi = static_cast<int>(best_t) + 1;
    if (rev_lo <= rev_hi) {
        std::fill(H + rev_lo, H + rev_hi, -1000000);
        std::fill(E + rev_lo, E + rev_hi, -1000000);
    }
    H[best_t] = 0;
    E[best_t] = -1000000;
    prev_j_min = static_cast<int>(best_t);
    prev_j_max = static_cast<int>(best_t);

    uint32_t start_q = best_q - 1;
    uint32_t start_t = best_t - 1;
    int rev_best = 0;

    for (int i = static_cast<int>(best_q) - 1; i >= 0; --i) {
        int j_min = std::max(0, i + center_diag - half_band);
        int j_max = std::min(static_cast<int>(best_t) - 1, i + center_diag + half_band);
        if (j_min > j_max) continue;

        int h_diag = (j_max + 1 >= prev_j_min && j_max + 1 <= prev_j_max) ? H[j_max + 1] : -1000000;
        const int8_t* qp = BLOSUM62[q[i]];
        int f = -1000000;
        int row_best = -1000000;

        for (int j = j_max; j >= j_min; --j) {
            int h_down = (j >= prev_j_min && j <= prev_j_max) ? H[j] : -1000000;
            int e_down = (j >= prev_j_min && j <= prev_j_max) ? E[j] : -1000000;

            int e_cur = std::max(h_down - GAP_OPEN_EXT, e_down - GAP_EXT);
            f = std::max((j < j_max ? H[j + 1] : -1000000) - GAP_OPEN_EXT, f - GAP_EXT);

            int h_cur = h_diag + qp[t[j]];
            if (e_cur > h_cur) h_cur = e_cur;
            if (f > h_cur) h_cur = f;

            h_diag = h_down;
            H[j] = h_cur;
            E[j] = e_cur;

            if (h_cur > row_best) row_best = h_cur;
            if (h_cur >= rev_best) {
                rev_best = h_cur;
                start_q = static_cast<uint32_t>(i);
                start_t = static_cast<uint32_t>(j);
            }
        }
        prev_j_min = j_min;
        prev_j_max = j_max;
        if (rev_best >= best_score && row_best < best_score - 45) break;
    }

    res.q_beg = start_q;
    res.t_beg = start_t;
    return res;
}

inline AlignResult exact_coords_sw(
    const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    SWWorkspace& ws)
{
    AlignResult res{};
    if (qlen == 0 || tlen == 0) return res;
    if (ws.H.size() < tlen + 2) {
        ws.H.resize(tlen + 2);
        ws.E.resize(tlen + 2);
    }
    int32_t* H = ws.H.data();
    int32_t* E = ws.E.data();
    std::fill(H, H + tlen + 1, 0);
    std::fill(E, E + tlen + 1, -1000000);

    int best = 0;
    uint32_t bq = 0, bt = 0;
    for (uint32_t i = 0; i < qlen; ++i) {
        const int8_t* qp = BLOSUM62[q[i]];
        int h_diag = 0, f = -1000000;
        for (uint32_t j = 0; j < tlen; ++j) {
            int h_up = H[j + 1];
            int e_cur = std::max(h_up - GAP_OPEN_EXT, E[j + 1] - GAP_EXT);
            f = std::max(H[j] - GAP_OPEN_EXT, f - GAP_EXT);
            int h_cur = h_diag + qp[t[j]];
            if (e_cur > h_cur) h_cur = e_cur;
            if (f > h_cur) h_cur = f;
            if (h_cur < 0) h_cur = 0;
            h_diag = h_up;
            H[j + 1] = h_cur;
            E[j + 1] = e_cur;
            if (h_cur > best) {
                best = h_cur;
                bq = i + 1;
                bt = j + 1;
            }
        }
    }
    res.raw_score = best;
    res.q_end = bq;
    res.t_end = bt;
    if (best <= 0) return res;

    std::fill(H, H + bt + 1, -1000000);
    std::fill(E, E + bt + 1, -1000000);
    H[bt] = 0;
    uint32_t sq = bq - 1, st = bt - 1;
    int rbest = 0;
    for (int i = static_cast<int>(bq) - 1; i >= 0; --i) {
        const int8_t* qp = BLOSUM62[q[i]];
        int h_diag = (i == static_cast<int>(bq) - 1) ? 0 : -1000000;
        int f = -1000000;
        int row_best = -1000000;
        for (int j = static_cast<int>(bt) - 1; j >= 0; --j) {
            int h_down = H[j];
            int e_cur = std::max(h_down - GAP_OPEN_EXT, E[j] - GAP_EXT);
            f = std::max(H[j + 1] - GAP_OPEN_EXT, f - GAP_EXT);
            int h_cur = h_diag + qp[t[j]];
            if (e_cur > h_cur) h_cur = e_cur;
            if (f > h_cur) h_cur = f;
            h_diag = h_down;
            H[j] = h_cur;
            E[j] = e_cur;
            if (h_cur > row_best) row_best = h_cur;
            if (h_cur >= rbest) {
                rbest = h_cur;
                sq = static_cast<uint32_t>(i);
                st = static_cast<uint32_t>(j);
            }
        }
        if (rbest >= best && row_best < best - 50) break;
    }
    res.q_beg = sq;
    res.t_beg = st;
    return res;
}

#ifdef __x86_64__
__attribute__((target("avx2"), always_inline))
inline __m256i avx2_shift_left_1byte(const __m256i v) {
    __m256i perm = _mm256_permute2x128_si256(v, v, 0x08);
    return _mm256_alignr_epi8(v, perm, 15);
}

__attribute__((target("avx2"), always_inline))
inline __m256i avx2_shift_left_2bytes(const __m256i v) {
    __m256i perm = _mm256_permute2x128_si256(v, v, 0x08);
    return _mm256_alignr_epi8(v, perm, 14);
}

inline void ensure_prof8(uint32_t qid, const uint8_t* q, uint32_t qlen, SWWorkspace& ws) {
    if (ws.prof8_q == qid) return;
    ws.prof8_q = qid;
    const uint32_t seg_len = (qlen + 31) / 32;
    ws.prof8_seg = seg_len;
    const size_t needed = static_cast<size_t>(seg_len) * 32 * (ALPHA_SIZE + 3);
    if (ws.prof8_buf.size() < needed) ws.prof8_buf.resize(needed);

    static constexpr int BIAS = 16;
    uint8_t* prof = ws.prof8_buf.data();
    for (int a = 0; a < ALPHA_SIZE; ++a) {
        uint8_t* pa = prof + static_cast<size_t>(a) * seg_len * 32;
        const int8_t* row = BLOSUM62[a];
        for (uint32_t s = 0; s < seg_len; ++s) {
            for (uint32_t k = 0; k < 32; ++k) {
                uint32_t qi = k * seg_len + s;
                int v = (qi < qlen) ? (static_cast<int>(row[q[qi]]) + BIAS) : 0;
                pa[s * 32 + k] = static_cast<uint8_t>(std::max(0, v));
            }
        }
    }
}

__attribute__((target("avx2")))
inline int sw_score8_avx2(
    uint32_t qid, const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    SWWorkspace& ws)
{
    if (qlen == 0 || tlen == 0) return 0;
    ensure_prof8(qid, q, qlen, ws);
    const uint32_t seg_len = ws.prof8_seg;
    uint8_t* prof = ws.prof8_buf.data();

    __m256i* pvHStore = reinterpret_cast<__m256i*>(prof + static_cast<size_t>(ALPHA_SIZE) * seg_len * 32);
    __m256i* pvHLoad  = pvHStore + seg_len;
    __m256i* pvE      = pvHLoad + seg_len;

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vBias = _mm256_set1_epi8(16);
    const __m256i vGapO = _mm256_set1_epi8(GAP_OPEN_EXT);
    const __m256i vGapE = _mm256_set1_epi8(GAP_EXT);

    for (uint32_t s = 0; s < seg_len; ++s) {
        _mm256_storeu_si256(pvHStore + s, vZero);
        _mm256_storeu_si256(pvE + s, vZero);
    }

    __m256i vMaxScore = vZero;

    for (uint32_t j = 0; j < tlen; ++j) {
        std::swap(pvHLoad, pvHStore);
        const __m256i* vP = reinterpret_cast<const __m256i*>(prof + static_cast<size_t>(t[j]) * seg_len * 32);

        __m256i vF = vZero;
        __m256i vH = _mm256_loadu_si256(pvHLoad + seg_len - 1);
        vH = avx2_shift_left_1byte(vH);

        for (uint32_t s = 0; s < seg_len; ++s) {
            vH = _mm256_adds_epu8(vH, _mm256_loadu_si256(vP + s));
            vH = _mm256_subs_epu8(vH, vBias);

            __m256i e = _mm256_loadu_si256(pvE + s);
            vH = _mm256_max_epu8(vH, e);
            vH = _mm256_max_epu8(vH, vF);

            vMaxScore = _mm256_max_epu8(vMaxScore, vH);
            _mm256_storeu_si256(pvHStore + s, vH);

            __m256i vH_sub = _mm256_subs_epu8(vH, vGapO);
            e = _mm256_subs_epu8(e, vGapE);
            e = _mm256_max_epu8(e, vH_sub);
            _mm256_storeu_si256(pvE + s, e);

            vF = _mm256_subs_epu8(vF, vGapE);
            vF = _mm256_max_epu8(vF, vH_sub);

            vH = _mm256_loadu_si256(pvHLoad + s);
        }

        vF = avx2_shift_left_1byte(vF);
        uint32_t s = 0;
        while (true) {
            __m256i h = _mm256_loadu_si256(pvHStore + s);
            // Unsigned compare vF > h: equivalent to subs_epu8(vF, h) != 0
            __m256i diff = _mm256_subs_epu8(vF, h);
            if (_mm256_testz_si256(diff, diff)) break;
            h = _mm256_max_epu8(h, vF);
            vMaxScore = _mm256_max_epu8(vMaxScore, h);
            _mm256_storeu_si256(pvHStore + s, h);

            vF = _mm256_subs_epu8(vF, vGapE);
            if (++s >= seg_len) {
                s = 0;
                vF = avx2_shift_left_1byte(vF);
            }
        }
    }

    alignas(32) uint8_t lanes[32];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vMaxScore);
    int best = 0;
    for (int k = 0; k < 32; ++k) {
        if (lanes[k] > best) best = lanes[k];
    }
    return best; // >= 239 indicates potential uint8 saturation
}

inline void ensure_prof16(uint32_t qid, const uint8_t* q, uint32_t qlen, SWWorkspace& ws) {
    if (ws.prof16_q == qid) return;
    ws.prof16_q = qid;
    const uint32_t seg_len = (qlen + 15) / 16;
    ws.prof16_seg = seg_len;
    const size_t needed = static_cast<size_t>(seg_len) * 16 * (ALPHA_SIZE + 3);
    if (ws.prof16_buf.size() < needed) ws.prof16_buf.resize(needed);

    int16_t* prof = ws.prof16_buf.data();
    for (int a = 0; a < ALPHA_SIZE; ++a) {
        int16_t* pa = prof + static_cast<size_t>(a) * seg_len * 16;
        const int8_t* row = BLOSUM62[a];
        for (uint32_t s = 0; s < seg_len; ++s) {
            for (uint32_t k = 0; k < 16; ++k) {
                uint32_t qi = k * seg_len + s;
                pa[s * 16 + k] = (qi < qlen) ? static_cast<int16_t>(row[q[qi]]) : static_cast<int16_t>(-16);
            }
        }
    }
}

__attribute__((target("avx2")))
inline int sw_score16_avx2(
    uint32_t qid, const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    SWWorkspace& ws)
{
    if (qlen == 0 || tlen == 0) return 0;
    ensure_prof16(qid, q, qlen, ws);
    const uint32_t seg_len = ws.prof16_seg;
    int16_t* prof = ws.prof16_buf.data();

    __m256i* pvHStore = reinterpret_cast<__m256i*>(prof + static_cast<size_t>(ALPHA_SIZE) * seg_len * 16);
    __m256i* pvHLoad  = pvHStore + seg_len;
    __m256i* pvE      = pvHLoad + seg_len;

    const __m256i vZero = _mm256_setzero_si256();
    const __m256i vGapO = _mm256_set1_epi16(GAP_OPEN_EXT);
    const __m256i vGapE = _mm256_set1_epi16(GAP_EXT);

    for (uint32_t s = 0; s < seg_len; ++s) {
        _mm256_storeu_si256(pvHStore + s, vZero);
        _mm256_storeu_si256(pvE + s, vZero);
    }

    __m256i vMaxScore = vZero;

    for (uint32_t j = 0; j < tlen; ++j) {
        std::swap(pvHLoad, pvHStore);
        const __m256i* vP = reinterpret_cast<const __m256i*>(prof + static_cast<size_t>(t[j]) * seg_len * 16);

        __m256i vF = vZero;
        __m256i vH = _mm256_loadu_si256(pvHLoad + seg_len - 1);
        vH = avx2_shift_left_2bytes(vH);

        for (uint32_t s = 0; s < seg_len; ++s) {
            vH = _mm256_adds_epi16(vH, _mm256_loadu_si256(vP + s));
            vH = _mm256_max_epi16(vH, vZero);

            __m256i e = _mm256_loadu_si256(pvE + s);
            vH = _mm256_max_epi16(vH, e);
            vH = _mm256_max_epi16(vH, vF);

            vMaxScore = _mm256_max_epi16(vMaxScore, vH);
            _mm256_storeu_si256(pvHStore + s, vH);

            __m256i vH_sub = _mm256_max_epi16(_mm256_subs_epi16(vH, vGapO), vZero);
            e = _mm256_max_epi16(_mm256_subs_epi16(e, vGapE), vH_sub);
            _mm256_storeu_si256(pvE + s, e);

            vF = _mm256_max_epi16(_mm256_subs_epi16(vF, vGapE), vH_sub);
            vH = _mm256_loadu_si256(pvHLoad + s);
        }

        vF = avx2_shift_left_2bytes(vF);
        uint32_t s = 0;
        while (true) {
            __m256i h = _mm256_loadu_si256(pvHStore + s);
            __m256i cmp = _mm256_cmpgt_epi16(vF, h);
            if (_mm256_testz_si256(cmp, cmp)) break;
            h = _mm256_max_epi16(h, vF);
            vMaxScore = _mm256_max_epi16(vMaxScore, h);
            _mm256_storeu_si256(pvHStore + s, h);

            vF = _mm256_max_epi16(_mm256_subs_epi16(vF, vGapE), vZero);
            if (++s >= seg_len) {
                s = 0;
                vF = avx2_shift_left_2bytes(vF);
            }
        }
    }

    alignas(32) int16_t lanes[16];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), vMaxScore);
    int best = 0;
    for (int k = 0; k < 16; ++k) {
        if (lanes[k] > best) best = lanes[k];
    }
    return best;
}
#endif

inline int fast_sw_score(
    uint32_t qid, const uint8_t* q, uint32_t qlen,
    const uint8_t* t, uint32_t tlen,
    SWWorkspace& ws)
{
#ifdef __x86_64__
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2 && qlen <= 8000 && tlen <= 8000) {
        int s8 = sw_score8_avx2(qid, q, qlen, t, tlen, ws);
        if (s8 < 238) return s8;
        int s16 = sw_score16_avx2(qid, q, qlen, t, tlen, ws);
        if (s16 < 32000) return s16;
    }
#endif
    return exact_coords_sw(q, qlen, t, tlen, ws).raw_score;
}

} // namespace chronoclade
