#pragma once
#include "align.hpp"
#include "tar_fasta.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <omp.h>
#include <vector>

namespace chronoclade {

struct HitRecord {
    uint32_t u;
    uint32_t v;
    float bits;
    uint16_t u_span_permil; // round(1000 * u_span / L_u)
    uint16_t v_span_permil; // round(1000 * v_span / L_v)
    float r_local;          // 2 * bits / (self_u_loc + self_v_loc) in (0, 1]
    float r_global;         // 2 * bits / (self_u_full + self_v_full) in (0, 1]
};

// Fast proteome sketching (FracMinHash / bottom-k over reduced-11 7-mers) for O(G) Core selection
inline std::vector<double> compute_proteome_sketch_distances(const ProteomeDB& db) {
    const uint32_t G = db.num_genomes;
    static constexpr size_t SKETCH_SIZE = 2048;
    std::vector<std::vector<uint64_t>> sketches(G);

    auto splitmix64 = [](uint64_t x) -> uint64_t {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<uint64_t> hashes;
        uint32_t p_beg = db.genome_prot_begin[g];
        uint32_t p_end = db.genome_prot_begin[g + 1];
        hashes.reserve(std::min<size_t>(65536, static_cast<size_t>(p_end - p_beg) * 64));

        for (uint32_t pid = p_beg; pid < p_end; ++pid) {
            const uint8_t* s = db.seq_ptr(pid);
            uint32_t len = db.seq_len(pid);
            if (len < 7) continue;
            for (uint32_t i = 0; i + 7 <= len; ++i) {
                uint32_t kmer = 0;
                bool ok = true;
                for (uint32_t k = 0; k < 7; ++k) {
                    uint8_t c = REDUCED_11[s[i + k]];
                    if (c > 10) { ok = false; break; }
                    kmer = kmer * 11u + c;
                }
                if (!ok) continue;
                uint64_t h = splitmix64(kmer);
                if (h < (UINT64_MAX / 8ULL)) {
                    hashes.push_back(h);
                }
            }
        }
        std::sort(hashes.begin(), hashes.end());
        hashes.erase(std::unique(hashes.begin(), hashes.end()), hashes.end());
        if (hashes.size() > SKETCH_SIZE) hashes.resize(SKETCH_SIZE);
        sketches[g] = std::move(hashes);
    }

    std::vector<double> dist(static_cast<size_t>(G) * G, 0.0);
    #pragma omp parallel for schedule(dynamic, 4)
    for (uint32_t g1 = 0; g1 < G; ++g1) {
        const auto& s1 = sketches[g1];
        for (uint32_t g2 = g1 + 1; g2 < G; ++g2) {
            const auto& s2 = sketches[g2];
            if (s1.empty() || s2.empty()) {
                dist[static_cast<size_t>(g1) * G + g2] = 2.0;
                dist[static_cast<size_t>(g2) * G + g1] = 2.0;
                continue;
            }
            size_t i = 0, j = 0, inter = 0, uni = 0;
            const size_t cap = std::min(s1.size(), s2.size());
            while (uni < cap && i < s1.size() && j < s2.size()) {
                if (s1[i] == s2[j]) { ++inter; ++i; ++j; ++uni; }
                else if (s1[i] < s2[j]) { ++i; ++uni; }
                else { ++j; ++uni; }
            }
            double jacc = static_cast<double>(inter) / static_cast<double>(std::max<size_t>(1, uni));
            double d = -std::log(std::max(1e-4, jacc));
            dist[static_cast<size_t>(g1) * G + g2] = d;
            dist[static_cast<size_t>(g2) * G + g1] = d;
        }
    }
    return dist;
}

inline std::vector<uint32_t> select_core_genomes(uint32_t G, const std::vector<double>& sketch_dist, uint32_t K_core) {
    if (G <= K_core) {
        std::vector<uint32_t> all(G);
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    uint32_t best_a = 0, best_b = 1;
    double best_d = -1.0;
    for (uint32_t i = 0; i < G; ++i) {
        for (uint32_t j = i + 1; j < G; ++j) {
            double d = sketch_dist[static_cast<size_t>(i) * G + j];
            if (d > best_d) { best_d = d; best_a = i; best_b = j; }
        }
    }

    std::vector<uint8_t> chosen(G, 0);
    std::vector<uint32_t> core;
    core.reserve(K_core);
    chosen[best_a] = 1; core.push_back(best_a);
    chosen[best_b] = 1; core.push_back(best_b);

    std::vector<double> min_d_to_core(G);
    for (uint32_t g = 0; g < G; ++g) {
        min_d_to_core[g] = std::min(sketch_dist[static_cast<size_t>(g) * G + best_a],
                                    sketch_dist[static_cast<size_t>(g) * G + best_b]);
    }

    while (core.size() < K_core) {
        uint32_t nxt = 0;
        double furthest = -1.0;
        for (uint32_t g = 0; g < G; ++g) {
            if (chosen[g]) continue;
            if (min_d_to_core[g] > furthest) {
                furthest = min_d_to_core[g];
                nxt = g;
            }
        }
        chosen[nxt] = 1;
        core.push_back(nxt);
        for (uint32_t g = 0; g < G; ++g) {
            if (!chosen[g]) {
                min_d_to_core[g] = std::min(min_d_to_core[g], sketch_dist[static_cast<size_t>(g) * G + nxt]);
            }
        }
    }
    std::sort(core.begin(), core.end());
    return core;
}

// Seed hashing functions
namespace seeds {
    // Stage-1 fast primary seeds: BALANCED_12 weight-7 (12^7 = 35,831,808 ~ 2^25.1)
    inline int32_t bal12_w7_0(const uint8_t* s) { // 1110101011 (span 10)
        uint32_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[1]], c2=BALANCED_12[s[2]], c3=BALANCED_12[s[4]];
        uint32_t c4=BALANCED_12[s[6]], c5=BALANCED_12[s[8]], c6=BALANCED_12[s[9]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)) return -1;
        return static_cast<int32_t>(((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12)+c6);
    }
    inline int32_t bal12_w7_1(const uint8_t* s) { // 11010110011 (span 11)
        uint32_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[1]], c2=BALANCED_12[s[3]], c3=BALANCED_12[s[5]];
        uint32_t c4=BALANCED_12[s[6]], c5=BALANCED_12[s[9]], c6=BALANCED_12[s[10]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)) return -1;
        return static_cast<int32_t>(((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12)+c6);
    }
    inline int32_t bal12_w7_2(const uint8_t* s) { // 10110010111 (span 11)
        uint32_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[2]], c2=BALANCED_12[s[3]], c3=BALANCED_12[s[6]];
        uint32_t c4=BALANCED_12[s[8]], c5=BALANCED_12[s[9]], c6=BALANCED_12[s[10]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)) return -1;
        return static_cast<int32_t>(((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12)+c6);
    }

    // Large-scale Stage-1 seeds (>12M AA): BALANCED_12 weight-8 (12^8 = 429,981,696 < 2^29)
    inline int64_t bal12_w8_0(const uint8_t* s) { // 11101010111 (span 11)
        uint64_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[1]], c2=BALANCED_12[s[2]], c3=BALANCED_12[s[4]];
        uint64_t c4=BALANCED_12[s[6]], c5=BALANCED_12[s[8]], c6=BALANCED_12[s[9]], c7=BALANCED_12[s[10]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)|(c7>11)) return -1;
        return static_cast<int64_t>((((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12+c6)*12)+c7);
    }
    inline int64_t bal12_w8_1(const uint8_t* s) { // 110101100111 (span 12)
        uint64_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[1]], c2=BALANCED_12[s[3]], c3=BALANCED_12[s[5]];
        uint64_t c4=BALANCED_12[s[6]], c5=BALANCED_12[s[9]], c6=BALANCED_12[s[10]], c7=BALANCED_12[s[11]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)|(c7>11)) return -1;
        return static_cast<int64_t>((((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12+c6)*12)+c7);
    }
    inline int64_t bal12_w8_2(const uint8_t* s) { // 1011010010111 (span 13)
        uint64_t c0=BALANCED_12[s[0]], c1=BALANCED_12[s[2]], c2=BALANCED_12[s[3]], c3=BALANCED_12[s[5]];
        uint64_t c4=BALANCED_12[s[8]], c5=BALANCED_12[s[10]], c6=BALANCED_12[s[11]], c7=BALANCED_12[s[12]];
        if ((c0>11)|(c1>11)|(c2>11)|(c3>11)|(c4>11)|(c5>11)|(c6>11)|(c7>11)) return -1;
        return static_cast<int64_t>((((((((c0*12+c1)*12+c2)*12+c3)*12+c4)*12+c5)*12+c6)*12)+c7);
    }

    // Stage-2 high-sensitivity rescue seeds: REDUCED_10 / REDUCED_11 weight-6 (small/med) or weight-7 (large)
    inline int32_t r11_w6_0(const uint8_t* s) { // 11101011 (span 8, 11^6 = 1,771,561)
        uint32_t c0=REDUCED_11[s[0]], c1=REDUCED_11[s[1]], c2=REDUCED_11[s[2]];
        uint32_t c3=REDUCED_11[s[4]], c4=REDUCED_11[s[6]], c5=REDUCED_11[s[7]];
        if ((c0>10)|(c1>10)|(c2>10)|(c3>10)|(c4>10)|(c5>10)) return -1;
        return static_cast<int32_t>((((((c0*11+c1)*11+c2)*11+c3)*11+c4)*11)+c5);
    }
    inline int32_t r10_w6_1(const uint8_t* s) { // 1011001011 (span 10, 10^6 = 1,000,000)
        uint32_t c0=REDUCED_10[s[0]], c1=REDUCED_10[s[2]], c2=REDUCED_10[s[3]];
        uint32_t c3=REDUCED_10[s[6]], c4=REDUCED_10[s[8]], c5=REDUCED_10[s[9]];
        if ((c0>9)|(c1>9)|(c2>9)|(c3>9)|(c4>9)|(c5>9)) return -1;
        return static_cast<int32_t>((((((c0*10+c1)*10+c2)*10+c3)*10+c4)*10)+c5);
    }
    inline int32_t r10_w7_0(const uint8_t* s) { // 11010110101 (span 11, 10^7 = 10,000,000)
        uint32_t c0=REDUCED_10[s[0]], c1=REDUCED_10[s[1]], c2=REDUCED_10[s[3]], c3=REDUCED_10[s[5]];
        uint32_t c4=REDUCED_10[s[6]], c5=REDUCED_10[s[8]], c6=REDUCED_10[s[10]];
        if ((c0>9)|(c1>9)|(c2>9)|(c3>9)|(c4>9)|(c5>9)|(c6>9)) return -1;
        return static_cast<int32_t>(((((((c0*10+c1)*10+c2)*10+c3)*10+c4)*10+c5)*10)+c6);
    }
    inline int32_t r11_w7_1(const uint8_t* s) { // 1110101011 (span 10, 11^7 = 19,487,171)
        uint32_t c0=REDUCED_11[s[0]], c1=REDUCED_11[s[1]], c2=REDUCED_11[s[2]], c3=REDUCED_11[s[4]];
        uint32_t c4=REDUCED_11[s[6]], c5=REDUCED_11[s[8]], c6=REDUCED_11[s[9]];
        if ((c0>10)|(c1>10)|(c2>10)|(c3>10)|(c4>10)|(c5>10)|(c6>10)) return -1;
        return static_cast<int32_t>(((((((c0*11+c1)*11+c2)*11+c3)*11+c4)*11+c5)*11)+c6);
    }
} // namespace seeds

// Compact power-of-2 bucketed table with exact upper-bit tag stored in bits [48..63] of each entry:
// Entry layout: [63..48]: 16-bit exact tag | [47..20]: 28-bit target_local_idx (up to 268M proteins!) | [19..0]: 20-bit pos
struct TaggedSeedTable {
    uint32_t bucket_bits = 20;
    uint32_t bucket_mask = (1u << 20) - 1u;
    uint32_t filter_mask = 0;
    std::vector<uint64_t> filter_bits; // L3-resident presence filter to skip 95%+ empty DRAM probes
    std::vector<uint32_t> offsets;
    std::vector<uint64_t> entries;

    template <typename HashFn>
    void build(const ProteomeDB& db, const std::vector<uint32_t>& target_pids, uint32_t span, uint32_t step, uint32_t b_bits, HashFn fn) {
        bucket_bits = b_bits;
        const uint32_t NB = 1u << bucket_bits;
        bucket_mask = NB - 1u;
        offsets.assign(NB + 1, 0);

        // 2^28 bits = 32 MiB exact/near-exact presence filter when b_bits >= 21
        const bool use_filter = (b_bits >= 21);
        if (use_filter) {
            filter_mask = (1u << 28) - 1u; // 268M bits = 32 MiB (fits in L3 cache!)
            filter_bits.assign(1ULL << (28 - 6), 0ULL);
        } else {
            filter_mask = 0;
            filter_bits.clear();
        }

        const uint32_t M = static_cast<uint32_t>(target_pids.size());
        for (uint32_t ti = 0; ti < M; ++ti) {
            uint32_t pid = target_pids[ti];
            const uint8_t* s = db.seq_ptr(pid);
            const uint8_t* msk = db.mask_ptr(pid);
            uint32_t len = std::min<uint32_t>(db.seq_len(pid), 0xFFFFFu);
            for (uint32_t i = 0; i + span <= len; i += step) {
                if (msk[i]) continue;
                int64_t h = fn(s + i);
                if (h >= 0) {
                    uint32_t uh32 = static_cast<uint32_t>(h);
                    ++offsets[(uh32 & bucket_mask) + 1u];
                    if (use_filter) {
                        uint32_t fb = (static_cast<uint32_t>( static_cast<uint64_t>(h) ^ (static_cast<uint64_t>(h) >> 17) )) & filter_mask;
                        filter_bits[fb >> 6] |= (1ULL << (fb & 63));
                    }
                }
            }
        }
        for (uint32_t b = 0; b < NB; ++b) offsets[b + 1] += offsets[b];
        entries.resize(offsets[NB]);
        std::vector<uint32_t> cur(offsets.begin(), offsets.begin() + NB);

        for (uint32_t ti = 0; ti < M; ++ti) {
            uint32_t pid = target_pids[ti];
            const uint8_t* s = db.seq_ptr(pid);
            const uint8_t* msk = db.mask_ptr(pid);
            uint32_t len = std::min<uint32_t>(db.seq_len(pid), 0xFFFFFu);
            uint64_t ti_shifted = static_cast<uint64_t>(ti) << 20;
            for (uint32_t i = 0; i + span <= len; i += step) {
                if (msk[i]) continue;
                int64_t h = fn(s + i);
                if (h >= 0) {
                    uint64_t uh = static_cast<uint64_t>(h);
                    uint64_t tag = ((uh >> bucket_bits) & 0xFFFFULL) << 48;
                    entries[cur[static_cast<uint32_t>(uh) & bucket_mask]++] = tag | ti_shifted | i;
                }
            }
        }
    }
};

struct AdaptiveSeedIndex {
    bool rescue_mode = false;
    bool large_primary = false;
    bool large_rescue = false;
    uint32_t num_targets = 0;
    std::vector<uint32_t> target_pids;
    TaggedSeedTable t0, t1, t2;

    void build_primary(const ProteomeDB& db, const std::vector<uint32_t>& targets) {
        rescue_mode = false;
        target_pids = targets;
        num_targets = static_cast<uint32_t>(targets.size());
        uint64_t sum_aa = 0;
        for (uint32_t pid : targets) sum_aa += db.seq_len(pid);

        large_primary = (sum_aa > 12000000ULL);
        uint32_t b_bits = (sum_aa <= 2000000ULL) ? 19u : ((sum_aa <= 20000000ULL) ? 21u : 22u);
        uint32_t step2 = (sum_aa > 40000000ULL) ? 2u : 1u;

        if (!large_primary) {
            #pragma omp parallel sections
            {
                #pragma omp section
                { t0.build(db, target_pids, 10, 1, b_bits, seeds::bal12_w7_0); }
                #pragma omp section
                { t1.build(db, target_pids, 11, 1, b_bits, seeds::bal12_w7_1); }
                #pragma omp section
                { t2.build(db, target_pids, 11, step2, b_bits, seeds::bal12_w7_2); }
            }
        } else {
            // Step-2 target indexing + step-1 query scanning preserves parity-invariant diagonal sensitivity at 2x speed & 0.5x RAM!
            #pragma omp parallel sections
            {
                #pragma omp section
                { t0.build(db, target_pids, 11, 2, b_bits, seeds::bal12_w8_0); }
                #pragma omp section
                { t1.build(db, target_pids, 12, 2, b_bits, seeds::bal12_w8_1); }
                #pragma omp section
                { t2.build(db, target_pids, 13, 2, b_bits, seeds::bal12_w8_2); }
            }
        }
    }

    void build_rescue(const ProteomeDB& db, const std::vector<uint32_t>& targets) {
        rescue_mode = true;
        target_pids = targets;
        num_targets = static_cast<uint32_t>(targets.size());
        uint64_t sum_aa = 0;
        for (uint32_t pid : targets) sum_aa += db.seq_len(pid);

        large_rescue = (sum_aa > 8000000ULL);
        uint32_t b_bits = (sum_aa <= 2000000ULL) ? 19u : ((sum_aa <= 20000000ULL) ? 20u : 22u);

        if (!large_rescue) {
            #pragma omp parallel sections
            {
                #pragma omp section
                { t0.build(db, target_pids, 8, 1, b_bits, seeds::r11_w6_0); }
                #pragma omp section
                { t1.build(db, target_pids, 10, 1, b_bits, seeds::r10_w6_1); }
            }
        } else {
            #pragma omp parallel sections
            {
                #pragma omp section
                { t0.build(db, target_pids, 11, 1, b_bits, seeds::r10_w7_0); }
                #pragma omp section
                { t1.build(db, target_pids, 10, 1, b_bits, seeds::r11_w7_1); }
            }
        }
    }

    // Legacy compatibility alias used by medoid assignment
    void build(const ProteomeDB& db, const std::vector<uint32_t>& targets) {
        build_primary(db, targets);
    }
};

inline void deduplicate_hits(std::vector<HitRecord>& hits) {
    std::sort(hits.begin(), hits.end(), [](const HitRecord& a, const HitRecord& b) {
        if (a.u != b.u) return a.u < b.u;
        if (a.v != b.v) return a.v < b.v;
        return a.bits > b.bits;
    });
    size_t w = 0;
    for (size_t i = 0; i < hits.size(); ++i) {
        if (i == 0 || hits[i].u != hits[w - 1].u || hits[i].v != hits[w - 1].v) {
            hits[w++] = hits[i];
        }
    }
    hits.resize(w);
}

inline std::vector<HitRecord> run_seeded_search(
    const ProteomeDB& db,
    const std::vector<uint32_t>& query_pids,
    const AdaptiveSeedIndex& index,
    bool symmetric_only,
    double min_bits = 30.0)
{
    const size_t Q = query_pids.size();
    const uint32_t M = index.num_targets;
    if (Q == 0 || M == 0) return {};

    std::vector<std::vector<HitRecord>> per_q_hits(Q);
    const uint32_t max_bucket = std::max<uint32_t>(384u, std::min<uint32_t>(4096u, M / 32u + 256u));
    const double z_genome = std::max(50000.0, static_cast<double>(db.total_aa) / std::max<uint32_t>(1u, db.num_genomes));
    const double z_total  = std::max(50000.0, static_cast<double>(db.total_aa));

    #pragma omp parallel
    {
        std::vector<uint16_t> hit_cnt(M, 0);
        std::vector<uint8_t> diag_ok(M, 0);
        std::vector<int32_t> last_diag(M, 0);
        std::vector<uint32_t> last_qpos(M, 0);
        std::vector<int16_t> best_ug_arr(M, 0);
        std::vector<uint32_t> best_qpos(M, 0);
        std::vector<uint32_t> best_tpos(M, 0);
        std::vector<uint32_t> touched;
        touched.reserve(2048);
        SWWorkspace ws;

        auto probe_table = [&](uint32_t q, const uint8_t* qseq, uint32_t qlen,
                               uint32_t qp, int64_t h, const TaggedSeedTable& tbl) {
            uint64_t uh = static_cast<uint64_t>(h);
            if (tbl.filter_mask != 0) {
                uint32_t fb = static_cast<uint32_t>(uh ^ (uh >> 17)) & tbl.filter_mask;
                if (((tbl.filter_bits[fb >> 6] >> (fb & 63)) & 1ULL) == 0ULL) return;
            }
            uint32_t bk = static_cast<uint32_t>(uh) & tbl.bucket_mask;
            uint32_t b = tbl.offsets[bk], e = tbl.offsets[bk + 1u];
            if (b == e || e - b > max_bucket) return;
            uint16_t qtag = static_cast<uint16_t>((uh >> tbl.bucket_bits) & 0xFFFFULL);
            const uint64_t* ents = tbl.entries.data();

            for (uint32_t k = b; k < e; ++k) {
                uint64_t val = ents[k];
                if (static_cast<uint16_t>(val >> 48) != qtag) continue;
                uint32_t ti = static_cast<uint32_t>((val >> 20) & 0xFFFFFFFu);
                uint32_t t = index.target_pids[ti];
                if (symmetric_only ? (t <= q) : (t == q)) continue;

                uint32_t tp = static_cast<uint32_t>(val & 0xFFFFFu);
                int32_t d = static_cast<int32_t>(tp) - static_cast<int32_t>(qp);
                uint16_t c = hit_cnt[ti];

                if (c == 0) {
                    touched.push_back(ti);
                    last_diag[ti] = d;
                    last_qpos[ti] = qp;
                    uint32_t uqb, uqe, utb, ute;
                    int ug = ungapped_extend(qseq, qlen, db.seq_ptr(t), db.seq_len(t), qp, tp, uqb, uqe, utb, ute, 20);
                    best_ug_arr[ti] = static_cast<int16_t>(std::min(32000, ug));
                    best_qpos[ti] = uqb;
                    best_tpos[ti] = utb;
                    hit_cnt[ti] = 1;
                } else {
                    if (c < 65000) hit_cnt[ti] = c + 1;
                    int32_t dd = d - last_diag[ti];
                    if (dd < 0) dd = -dd;
                    if (qp != last_qpos[ti] && dd <= 32) {
                        diag_ok[ti] = 1;
                    }
                    int32_t d_best = static_cast<int32_t>(best_tpos[ti]) - static_cast<int32_t>(best_qpos[ti]);
                    if (std::abs(d - d_best) > 4 || best_ug_arr[ti] < 55) {
                        uint32_t uqb, uqe, utb, ute;
                        int ug = ungapped_extend(qseq, qlen, db.seq_ptr(t), db.seq_len(t), qp, tp, uqb, uqe, utb, ute, 20);
                        if (ug > best_ug_arr[ti]) {
                            best_ug_arr[ti] = static_cast<int16_t>(std::min(32000, ug));
                            best_qpos[ti] = uqb;
                            best_tpos[ti] = utb;
                        }
                    }
                    if (qp > last_qpos[ti] + 12 || dd > 32) {
                        last_diag[ti] = d;
                        last_qpos[ti] = qp;
                    }
                }
            }
        };

        #pragma omp for schedule(dynamic, 16)
        for (size_t qi_idx = 0; qi_idx < Q; ++qi_idx) {
            uint32_t q = query_pids[qi_idx];
            const uint8_t* qseq = db.seq_ptr(q);
            uint32_t qlen = std::min<uint32_t>(db.seq_len(q), 0xFFFFFu);
            touched.clear();

            if (!index.rescue_mode) {
                if (!index.large_primary) {
                    for (uint32_t i = 0; i + 10 <= qlen; ++i) {
                        int64_t h0 = seeds::bal12_w7_0(qseq + i);
                        if (h0 >= 0) probe_table(q, qseq, qlen, i, h0, index.t0);
                        if (i + 11 <= qlen) {
                            int64_t h1 = seeds::bal12_w7_1(qseq + i);
                            if (h1 >= 0) probe_table(q, qseq, qlen, i, h1, index.t1);
                            int64_t h2 = seeds::bal12_w7_2(qseq + i);
                            if (h2 >= 0) probe_table(q, qseq, qlen, i, h2, index.t2);
                        }
                    }
                } else {
                    for (uint32_t i = 0; i + 11 <= qlen; ++i) {
                        int64_t h0 = seeds::bal12_w8_0(qseq + i);
                        if (h0 >= 0) probe_table(q, qseq, qlen, i, h0, index.t0);
                        if (i + 12 <= qlen) {
                            int64_t h1 = seeds::bal12_w8_1(qseq + i);
                            if (h1 >= 0) probe_table(q, qseq, qlen, i, h1, index.t1);
                        }
                        if (i + 13 <= qlen) {
                            int64_t h2 = seeds::bal12_w8_2(qseq + i);
                            if (h2 >= 0) probe_table(q, qseq, qlen, i, h2, index.t2);
                        }
                    }
                }
            } else if (!index.large_rescue) {
                for (uint32_t i = 0; i + 8 <= qlen; ++i) {
                    int64_t h0 = seeds::r11_w6_0(qseq + i);
                    if (h0 >= 0) probe_table(q, qseq, qlen, i, h0, index.t0);
                    if (i + 10 <= qlen) {
                        int64_t h1 = seeds::r10_w6_1(qseq + i);
                        if (h1 >= 0) probe_table(q, qseq, qlen, i, h1, index.t1);
                    }
                }
            } else {
                for (uint32_t i = 0; i + 10 <= qlen; ++i) {
                    int64_t h1 = seeds::r11_w7_1(qseq + i);
                    if (h1 >= 0) probe_table(q, qseq, qlen, i, h1, index.t1);
                    if (i + 11 <= qlen) {
                        int64_t h0 = seeds::r10_w7_0(qseq + i);
                        if (h0 >= 0) probe_table(q, qseq, qlen, i, h0, index.t0);
                    }
                }
            }

            std::sort(touched.begin(), touched.end());
            auto& out_vec = per_q_hits[qi_idx];

            for (uint32_t ti : touched) {
                uint16_t cnt = hit_cnt[ti];
                uint8_t d_ok = diag_ok[ti];
                int ug = best_ug_arr[ti];
                uint32_t uqb = best_qpos[ti];
                uint32_t utb = best_tpos[ti];
                hit_cnt[ti] = 0;
                diag_ok[ti] = 0;
                best_ug_arr[ti] = 0;

                uint32_t t = index.target_pids[ti];
                const uint8_t* tseq = db.seq_ptr(t);
                uint32_t tlen = db.seq_len(t);
                uint32_t min_len = std::min(qlen, tlen);

                // Database-size-calibrated Karlin-Altschul minimum bitscore (E_genome <= 1.5e-3 and E_db <= 2.5e-2)
                double eff_min_bits = min_bits;
                if (min_len > 0) {
                    double b_gen = std::log2(static_cast<double>(min_len) * z_genome / 4.0e-3);
                    double b_tot = std::log2(static_cast<double>(min_len) * z_total / 6.0e-2);
                    eff_min_bits = std::max({min_bits, b_gen, b_tot});
                }

                bool pass_prefilter = false;
                if (!index.rescue_mode) {
                    if (!index.large_primary) {
                        pass_prefilter = (ug >= 47)
                                      || (d_ok && ug >= 29)
                                      || (cnt >= 2 && ug >= 35)
                                      || (min_len < 90 && ug >= 37);
                    } else {
                        pass_prefilter = (ug >= 52)
                                      || (d_ok && ug >= 33)
                                      || (cnt >= 2 && ug >= 39)
                                      || (min_len < 90 && ug >= 40);
                    }
                } else {
                    pass_prefilter = (ug >= 43)
                                  || (d_ok && ug >= 26)
                                  || (cnt >= 2 && ug >= 31)
                                  || (min_len < 220 && ug >= 32);
                }
                if (!pass_prefilter) continue;

                int center_diag = static_cast<int>(utb) - static_cast<int>(uqb);
                AlignResult ar{};
                bool have_coords = false;

                if (ug >= 72) {
                    int hb = 36;
                    ar = banded_sw(qseq, qlen, tseq, tlen, center_diag, hb, ws);
                    int end_diag = static_cast<int>(ar.t_end) - static_cast<int>(ar.q_end);
                    int beg_diag = static_cast<int>(ar.t_beg) - static_cast<int>(ar.q_beg);
                    bool inside_band = (std::abs(end_diag - center_diag) <= hb - 4) &&
                                       (std::abs(beg_diag - center_diag) <= hb - 4);
                    if (inside_band && ar.raw_score >= 95 && (d_ok || ug >= 95)) {
                        have_coords = true;
                    }
                }

                int raw = ar.raw_score;
                if (!have_coords) {
                    int full_raw = fast_sw_score(q, qseq, qlen, tseq, tlen, ws);
                    raw = std::max(raw, full_raw);
                }

                if (raw_to_bits(raw) < eff_min_bits) continue;

                if (!have_coords) {
                    AlignResult bar = banded_sw(qseq, qlen, tseq, tlen, center_diag, 48, ws);
                    if (bar.raw_score >= raw - 2) {
                        ar = bar;
                        ar.raw_score = raw;
                    } else {
                        ar = exact_coords_sw(qseq, qlen, tseq, tlen, ws);
                    }
                }

                const int8_t* qbias = db.bias_ptr(q);
                const int8_t* tbias = db.bias_ptr(t);
                uint32_t qspan = std::max<uint32_t>(1u, ar.q_end - ar.q_beg);
                uint32_t tspan = std::max<uint32_t>(1u, ar.t_end - ar.t_beg);

                double sum_qb = 0.0, sum_tb = 0.0;
                int self_q_loc = 0, self_t_loc = 0;
                for (uint32_t i = ar.q_beg; i < ar.q_end; ++i) {
                    self_q_loc += BLOSUM62[qseq[i]][qseq[i]];
                    sum_qb += qbias[i];
                }
                for (uint32_t j = ar.t_beg; j < ar.t_end; ++j) {
                    self_t_loc += BLOSUM62[tseq[j]][tseq[j]];
                    sum_tb += tbias[j];
                }
                double avg_excess = 0.125 * (sum_qb / qspan + sum_tb / tspan);
                double adj_raw = static_cast<double>(ar.raw_score);
                if (avg_excess > 0.9) {
                    double pen = (avg_excess - 0.9) * 0.6 * static_cast<double>(std::min(qspan, tspan));
                    adj_raw = std::max(0.0, adj_raw - pen);
                }

                double bits = raw_to_bits(adj_raw);
                if (bits < eff_min_bits) continue;

                double sq_loc_bits = std::max(10.0, raw_to_bits(self_q_loc));
                double st_loc_bits = std::max(10.0, raw_to_bits(self_t_loc));
                float r_loc = static_cast<float>(std::min(1.0, (2.0 * bits) / (sq_loc_bits + st_loc_bits)));
                float r_glob = static_cast<float>(std::min(1.0, (2.0 * bits) / (db.self_bits_full[q] + db.self_bits_full[t])));

                uint32_t u = q, v = t;
                uint16_t u_pm = static_cast<uint16_t>(std::min<uint32_t>(1000u, (1000u * qspan + qlen / 2u) / std::max(1u, qlen)));
                uint16_t v_pm = static_cast<uint16_t>(std::min<uint32_t>(1000u, (1000u * tspan + tlen / 2u) / std::max(1u, tlen)));
                if (u > v) {
                    std::swap(u, v);
                    std::swap(u_pm, v_pm);
                }
                out_vec.push_back(HitRecord{u, v, static_cast<float>(bits), u_pm, v_pm, r_loc, r_glob});
            }
        }
    }

    size_t total_hits = 0;
    for (const auto& vec : per_q_hits) total_hits += vec.size();
    std::vector<HitRecord> all_hits;
    all_hits.reserve(total_hits);
    for (auto& vec : per_q_hits) {
        all_hits.insert(all_hits.end(), vec.begin(), vec.end());
        std::vector<HitRecord>().swap(vec);
    }
    deduplicate_hits(all_hits);
    return all_hits;
}

// Two-Stage Homology Search:
//  Stage 1: Fast BALANCED_12 weight-7 search across all pids
//  Stage 2: Targeted high-sensitivity REDUCED_10/11 search ONLY for narrow/orphan components
inline std::vector<HitRecord> run_two_stage_search(
    const ProteomeDB& db,
    const std::vector<uint32_t>& pids,
    uint32_t num_subset_genomes,
    double min_bits = 30.0)
{
    const uint32_t M = static_cast<uint32_t>(pids.size());
    if (M <= 1) return {};

    AdaptiveSeedIndex idx1;
    idx1.build_primary(db, pids);
    std::vector<HitRecord> hits = run_seeded_search(db, pids, idx1, true, min_bits);
    idx1 = AdaptiveSeedIndex{};

    if (num_subset_genomes <= 1) return hits;

    // Identify Stage-1 connected components (at >=35 bits) and their genome breadth
    std::vector<int32_t> pid_to_loc(db.num_proteins, -1);
    for (uint32_t i = 0; i < M; ++i) pid_to_loc[pids[i]] = static_cast<int32_t>(i);

    std::vector<uint32_t> parent(M);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](uint32_t x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    };
    for (const auto& h : hits) {
        if (h.bits < 35.0f) continue;
        int32_t lu = pid_to_loc[h.u], lv = pid_to_loc[h.v];
        if (lu >= 0 && lv >= 0) {
            uint32_t a = find_p(static_cast<uint32_t>(lu));
            uint32_t b = find_p(static_cast<uint32_t>(lv));
            if (a != b) parent[b] = a;
        }
    }

    std::vector<std::vector<uint32_t>> comps(M);
    for (uint32_t i = 0; i < M; ++i) comps[find_p(i)].push_back(pids[i]);

    // Components spanning fewer than min_breadth genomes send up to 2 reps to Stage-2 rescue queries;
    // Every component sends up to 3 diverse reps to Stage-2 rescue targets!
    const uint32_t min_breadth = std::min<uint32_t>(5u, std::max<uint32_t>(2u, (num_subset_genomes + 1u) / 2u));
    std::vector<uint32_t> rescue_queries;
    std::vector<uint32_t> rescue_targets;
    rescue_targets.reserve(M);

    for (auto& comp : comps) {
        if (comp.empty()) continue;
        // Count distinct genomes
        std::vector<uint32_t> gs;
        gs.reserve(comp.size());
        for (uint32_t p : comp) gs.push_back(db.prot_genome[p]);
        std::sort(gs.begin(), gs.end());
        uint32_t g_cnt = static_cast<uint32_t>(std::unique(gs.begin(), gs.end()) - gs.begin());

        // Sort comp by sequence length descending (around median-to-top) for clean representatives
        std::sort(comp.begin(), comp.end(), [&](uint32_t a, uint32_t b) {
            if (db.seq_len(a) != db.seq_len(b)) return db.seq_len(a) > db.seq_len(b);
            return a < b;
        });

        // Add up to 3 representatives from distinct genomes to rescue_targets
        uint32_t added_t = 0;
        uint32_t last_g = UINT32_MAX;
        for (uint32_t p : comp) {
            if (db.prot_genome[p] != last_g || comp.size() <= 3) {
                rescue_targets.push_back(p);
                last_g = db.prot_genome[p];
                if (++added_t >= 3) break;
            }
        }

        if (g_cnt < min_breadth) {
            uint32_t added_q = 0;
            for (uint32_t p : comp) {
                rescue_queries.push_back(p);
                if (++added_q >= 2) break;
            }
        }
    }

    if (!rescue_queries.empty() && !rescue_targets.empty()) {
        std::sort(rescue_queries.begin(), rescue_queries.end());
        std::sort(rescue_targets.begin(), rescue_targets.end());

        AdaptiveSeedIndex idx2;
        idx2.build_rescue(db, rescue_targets);
        std::vector<HitRecord> rescue_hits = run_seeded_search(db, rescue_queries, idx2, false, min_bits);
        idx2 = AdaptiveSeedIndex{};

        if (!rescue_hits.empty()) {
            hits.insert(hits.end(), rescue_hits.begin(), rescue_hits.end());
            deduplicate_hits(hits);
        }
    }

    return hits;
}

} // namespace chronoclade
