#pragma once
#include "search.hpp"
#include "tar_fasta.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <omp.h>
#include <queue>
#include <unordered_map>
#include <vector>

namespace chronoclade {

// Compact bitset supporting up to 256 genomes inline on stack, with vector fallback for >256 genomes
struct SpeciesMask {
    static constexpr size_t INLINE_WORDS = 4; // 256 bits inline
    uint64_t inl[INLINE_WORDS]{0, 0, 0, 0};
    std::vector<uint64_t> ext;

    void init_single(uint32_t g, uint32_t num_words) {
        if (num_words <= INLINE_WORDS) {
            for (size_t i = 0; i < INLINE_WORDS; ++i) inl[i] = 0;
            inl[g >> 6] |= (1ULL << (g & 63));
        } else {
            ext.assign(num_words, 0);
            ext[g >> 6] |= (1ULL << (g & 63));
        }
    }

    static SpeciesMask empty(uint32_t num_words) {
        SpeciesMask m;
        if (num_words > INLINE_WORDS) m.ext.assign(num_words, 0);
        return m;
    }

    const uint64_t* words() const { return ext.empty() ? inl : ext.data(); }
    uint64_t* words() { return ext.empty() ? inl : ext.data(); }

    void set_bit(uint32_t g) {
        words()[g >> 6] |= (1ULL << (g & 63));
    }

    bool test_bit(uint32_t g) const {
        return ((words()[g >> 6] >> (g & 63)) & 1ULL) != 0;
    }

    static SpeciesMask bit_or(const SpeciesMask& a, const SpeciesMask& b, uint32_t nw) {
        SpeciesMask r = empty(nw);
        uint64_t* rw = r.words();
        const uint64_t* aw = a.words();
        const uint64_t* bw = b.words();
        for (uint32_t i = 0; i < nw; ++i) rw[i] = aw[i] | bw[i];
        return r;
    }

    static SpeciesMask bit_and(const SpeciesMask& a, const SpeciesMask& b, uint32_t nw) {
        SpeciesMask r = empty(nw);
        uint64_t* rw = r.words();
        const uint64_t* aw = a.words();
        const uint64_t* bw = b.words();
        for (uint32_t i = 0; i < nw; ++i) rw[i] = aw[i] & bw[i];
        return r;
    }

    uint32_t count(uint32_t nw) const {
        const uint64_t* w = words();
        uint32_t c = 0;
        for (uint32_t i = 0; i < nw; ++i) c += static_cast<uint32_t>(std::popcount(w[i]));
        return c;
    }

    bool contains_all(const SpeciesMask& sub, uint32_t nw) const {
        const uint64_t* w = words();
        const uint64_t* sw = sub.words();
        for (uint32_t i = 0; i < nw; ++i) {
            if ((w[i] & sw[i]) != sw[i]) return false;
        }
        return true;
    }
};

// Gamma + Scoredist blended evolutionary distance from conservation ratio r in (0, 1]
inline double evol_distance(double r) {
    double rc = std::clamp(r, 0.02, 1.0);
    constexpr double alpha = 1.8;
    return 0.5 * (-std::log(rc)) + 0.5 * alpha * (std::pow(rc, -1.0 / alpha) - 1.0);
}

inline double median_of(std::vector<double>& vals, double fallback) {
    if (vals.empty()) return fallback;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    double m = vals[mid];
    if ((vals.size() & 1) == 0) {
        auto it = std::max_element(vals.begin(), vals.begin() + mid);
        m = 0.5 * (m + *it);
    }
    return m;
}

struct UnrootedTree {
    uint32_t num_leaves = 0;
    std::vector<std::vector<std::pair<uint32_t, double>>> adj;
};

// Fast O(m^2) Neighbor-Joining
inline UnrootedTree build_nj_tree(const std::vector<double>& D_in, uint32_t m) {
    UnrootedTree ut;
    ut.num_leaves = m;
    if (m == 0) return ut;
    if (m == 1) {
        ut.adj.resize(1);
        return ut;
    }
    if (m == 2) {
        ut.adj.resize(2);
        double d = std::max(0.0, D_in[1]);
        ut.adj[0].push_back({1, d});
        ut.adj[1].push_back({0, d});
        return ut;
    }

    const uint32_t max_nodes = 2 * m - 2;
    ut.adj.resize(max_nodes);

    // Maintain dense active k x k matrix in flat array of capacity max_nodes x max_nodes
    std::vector<double> dist(static_cast<size_t>(max_nodes) * max_nodes, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        for (uint32_t j = 0; j < m; ++j) {
            dist[static_cast<size_t>(i) * max_nodes + j] = D_in[static_cast<size_t>(i) * m + j];
        }
    }

    std::vector<uint32_t> active(m);
    std::iota(active.begin(), active.end(), 0);
    std::vector<double> row_sum(max_nodes, 0.0);
    for (uint32_t i = 0; i < m; ++i) {
        double s = 0.0;
        for (uint32_t j = 0; j < m; ++j) s += dist[static_cast<size_t>(i) * max_nodes + j];
        row_sum[i] = s;
    }

    uint32_t next_id = m;
    while (active.size() > 3) {
        const size_t k = active.size();
        const double inv_km2 = 1.0 / static_cast<double>(k - 2);

        size_t best_ai = 0, best_aj = 1;
        double best_q = 1e30;

        for (size_t ai = 0; ai < k; ++ai) {
            uint32_t ni = active[ai];
            double ri = row_sum[ni] * inv_km2;
            const double* drow = dist.data() + static_cast<size_t>(ni) * max_nodes;
            for (size_t aj = ai + 1; aj < k; ++aj) {
                uint32_t nj = active[aj];
                double q = drow[nj] - ri - row_sum[nj] * inv_km2;
                if (q < best_q) {
                    best_q = q;
                    best_ai = ai;
                    best_aj = aj;
                }
            }
        }

        uint32_t ni = active[best_ai];
        uint32_t nj = active[best_aj];
        double dij = dist[static_cast<size_t>(ni) * max_nodes + nj];
        double ri = row_sum[ni] * inv_km2;
        double rj = row_sum[nj] * inv_km2;
        double li = std::max(0.0, 0.5 * dij + 0.5 * (ri - rj));
        double lj = std::max(0.0, dij - li);

        uint32_t u = next_id++;
        ut.adj[u].push_back({ni, li});
        ut.adj[u].push_back({nj, lj});
        ut.adj[ni].push_back({u, li});
        ut.adj[nj].push_back({u, lj});

        // Remove best_aj then best_ai from active, update row_sum in O(k)
        active.erase(active.begin() + static_cast<ptrdiff_t>(best_aj));
        active.erase(active.begin() + static_cast<ptrdiff_t>(best_ai));

        double sum_u = 0.0;
        for (uint32_t nx : active) {
            double dix = dist[static_cast<size_t>(ni) * max_nodes + nx];
            double djx = dist[static_cast<size_t>(nj) * max_nodes + nx];
            double dux = std::max(0.0, 0.5 * (dix + djx - dij));
            dist[static_cast<size_t>(u) * max_nodes + nx] = dux;
            dist[static_cast<size_t>(nx) * max_nodes + u] = dux;
            row_sum[nx] += dux - dix - djx;
            sum_u += dux;
        }
        row_sum[u] = sum_u;
        active.push_back(u);
    }

    uint32_t n0 = active[0], n1 = active[1], n2 = active[2];
    double d01 = dist[static_cast<size_t>(n0) * max_nodes + n1];
    double d02 = dist[static_cast<size_t>(n0) * max_nodes + n2];
    double d12 = dist[static_cast<size_t>(n1) * max_nodes + n2];
    double l0 = std::max(0.0, 0.5 * (d01 + d02 - d12));
    double l1 = std::max(0.0, 0.5 * (d01 + d12 - d02));
    double l2 = std::max(0.0, 0.5 * (d02 + d12 - d01));
    uint32_t u = next_id++;
    ut.adj[u].push_back({n0, l0}); ut.adj[n0].push_back({u, l0});
    ut.adj[u].push_back({n1, l1}); ut.adj[n1].push_back({u, l1});
    ut.adj[u].push_back({n2, l2}); ut.adj[n2].push_back({u, l2});
    return ut;
}

struct RootedNode {
    int32_t leaf = -1;
    int32_t L = -1;
    int32_t R = -1;
    double wL = 0.0;
    double wR = 0.0;
    double max_d = 0.0;
    uint32_t depth = 0;
    int32_t sp_id = -1;
    bool is_dup = false;
    SpeciesMask mask;
};

struct RootedTree {
    int32_t root = -1;
    std::vector<RootedNode> nodes;
};

inline int32_t build_rooted_sub(const UnrootedTree& ut, uint32_t u, uint32_t blocked, RootedTree& rt) {
    if (u < ut.num_leaves) {
        int32_t id = static_cast<int32_t>(rt.nodes.size());
        RootedNode nd;
        nd.leaf = static_cast<int32_t>(u);
        rt.nodes.push_back(std::move(nd));
        return id;
    }
    std::pair<int32_t, double> ch[3];
    int c = 0;
    for (const auto& [v, w] : ut.adj[u]) {
        if (v == blocked) continue;
        int32_t cid = build_rooted_sub(ut, v, u, rt);
        ch[c++] = {cid, w};
    }
    if (c == 1) return ch[0].first;
    int32_t cur_id = ch[0].first;
    double cur_w = ch[0].second;
    for (int k = 1; k < c; ++k) {
        int32_t nid = static_cast<int32_t>(rt.nodes.size());
        RootedNode nd;
        nd.leaf = -1;
        nd.L = cur_id;
        nd.R = ch[k].first;
        nd.wL = cur_w;
        nd.wR = ch[k].second;
        nd.max_d = std::max(rt.nodes[cur_id].max_d + cur_w, rt.nodes[ch[k].first].max_d + ch[k].second);
        rt.nodes.push_back(std::move(nd));
        cur_id = nid;
        cur_w = 0.0;
    }
    return cur_id;
}

inline RootedTree root_on_branch(const UnrootedTree& ut, uint32_t ua, uint32_t ub, double wab, double pos_from_a) {
    RootedTree rt;
    rt.nodes.reserve(2 * ut.num_leaves + 1);
    int32_t idA = build_rooted_sub(ut, ua, ub, rt);
    int32_t idB = build_rooted_sub(ut, ub, ua, rt);
    int32_t rid = static_cast<int32_t>(rt.nodes.size());
    RootedNode rn;
    rn.leaf = -1;
    rn.L = idA;
    rn.R = idB;
    rn.wL = std::max(0.0, pos_from_a);
    rn.wR = std::max(0.0, wab - pos_from_a);
    rn.max_d = std::max(rt.nodes[idA].max_d + rn.wL, rt.nodes[idB].max_d + rn.wR);
    rt.nodes.push_back(std::move(rn));
    rt.root = rid;
    return rt;
}

inline RootedTree midpoint_root(const UnrootedTree& ut) {
    if (ut.num_leaves == 1) {
        RootedTree rt;
        RootedNode nd; nd.leaf = 0;
        rt.nodes.push_back(std::move(nd));
        rt.root = 0;
        return rt;
    }
    const size_t V = ut.adj.size();
    auto bfs = [&](uint32_t src, std::vector<double>& d, std::vector<std::pair<int32_t, double>>& par) {
        d.assign(V, -1.0);
        par.assign(V, {-1, 0.0});
        std::vector<uint32_t> stk = {src};
        d[src] = 0.0;
        while (!stk.empty()) {
            uint32_t u = stk.back(); stk.pop_back();
            for (const auto& [v, w] : ut.adj[u]) {
                if (d[v] < 0.0) {
                    d[v] = d[u] + w;
                    par[v] = {static_cast<int32_t>(u), w};
                    stk.push_back(v);
                }
            }
        }
    };

    std::vector<double> d0, da;
    std::vector<std::pair<int32_t, double>> p0, pa;
    bfs(0, d0, p0);
    uint32_t leaf_a = 0;
    for (uint32_t i = 1; i < ut.num_leaves; ++i) {
        if (d0[i] > d0[leaf_a]) leaf_a = i;
    }
    bfs(leaf_a, da, pa);
    uint32_t leaf_b = 0;
    for (uint32_t i = 1; i < ut.num_leaves; ++i) {
        if (da[i] > da[leaf_b]) leaf_b = i;
    }

    double half = 0.5 * da[leaf_b];
    int32_t cur = static_cast<int32_t>(leaf_b);
    double acc = 0.0;
    while (pa[cur].first != -1) {
        int32_t p = pa[cur].first;
        double w = pa[cur].second;
        if (acc + w >= half || pa[p].first == -1) {
            double pos_from_p = std::max(0.0, w - (half - acc));
            return root_on_branch(ut, static_cast<uint32_t>(p), static_cast<uint32_t>(cur), w, pos_from_p);
        }
        acc += w;
        cur = p;
    }
    return root_on_branch(ut, 0, ut.adj[0][0].first, ut.adj[0][0].second, 0.5 * ut.adj[0][0].second);
}

// Rate-outlier-resilient Midpoint Rooting for Species Trees:
// Caps hyper-accelerated terminal branches at min(w_i, 0.35 * D1 + 1.05 * D2) where D1 >= D2 are the two subtree depths at leaf i's parent.
// Preserves distant basal outgroups (where D1 ~ D2 -> cap = 1.40 * D1 > D1) while preventing nested fast-clock parasites (D1 >> D2) from hijacking the root.
inline RootedTree robust_species_root(const UnrootedTree& ut, const std::vector<double>& sp_dists) {
    const uint32_t G = ut.num_leaves;
    if (G <= 3) return midpoint_root(ut);

    // Compute per-genome mean evolutionary distance to detect whole-proteome rate outliers (e.g. fast parasites)
    std::vector<double> mean_d(G, 0.0);
    for (uint32_t i = 0; i < G; ++i) {
        double s = 0.0;
        for (uint32_t j = 0; j < G; ++j) {
            if (i != j) s += sp_dists[static_cast<size_t>(i) * G + j];
        }
        mean_d[i] = s / static_cast<double>(G - 1);
    }
    std::vector<double> md_copy = mean_d;
    double med_mean_d = std::max(0.05, median_of(md_copy, 0.5));

    UnrootedTree det = ut;
    const size_t V = ut.adj.size();

    auto max_leaf_depth = [&](uint32_t start, uint32_t blocked) -> double {
        std::vector<double> d(V, -1.0);
        d[blocked] = 0.0;
        d[start] = 0.0;
        std::vector<uint32_t> stk = {start};
        double mx = 0.0;
        while (!stk.empty()) {
            uint32_t u = stk.back(); stk.pop_back();
            if (u < G && d[u] > mx) mx = d[u];
            for (const auto& [v, w] : ut.adj[u]) {
                if (d[v] < 0.0) {
                    d[v] = d[u] + w;
                    stk.push_back(v);
                }
            }
        }
        return mx;
    };

    for (uint32_t i = 0; i < G; ++i) {
        if (mean_d[i] <= 1.25 * med_mean_d || ut.adj[i].empty()) continue;
        uint32_t p = ut.adj[i][0].first;
        double wi = ut.adj[i][0].second;
        if (p < G || ut.adj[p].size() < 3) continue;

        std::vector<double> ds;
        for (const auto& [nb, w_nb] : ut.adj[p]) {
            if (nb == i) continue;
            ds.push_back(w_nb + max_leaf_depth(nb, p));
        }
        std::sort(ds.begin(), ds.end(), std::greater<double>());
        // Only detrend nested rate-accelerated tips (ds[0] > 1.8 * ds[1]), never balanced basal outgroups (ds[0] ~ ds[1])
        if (ds.size() >= 2 && ds[0] > 1.8 * ds[1] && wi > 1.8 * ds[1]) {
            double cap = 0.30 * ds[0] + 1.05 * ds[1];
            if (wi > cap) {
                det.adj[i][0].second = cap;
                for (auto& [nb, w_nb] : det.adj[p]) {
                    if (nb == i) w_nb = cap;
                }
            }
        }
    }
    return midpoint_root(det);
}

struct SpeciesTreeContext {
    uint32_t G = 0;
    uint32_t nw = 1;
    RootedTree tree;
    std::vector<int32_t> leaf_sp_node; // genome g -> node index in tree.nodes
    std::vector<int32_t> lca_table;    // sp_node_a * S + sp_node_b -> lca sp_node
    double root_sp_d = 1.0;

    void init(uint32_t num_genomes, const std::vector<double>& sp_dists) {
        G = num_genomes;
        nw = (G + 63u) / 64u;
        UnrootedTree ut = build_nj_tree(sp_dists, G);
        tree = robust_species_root(ut, sp_dists);

        const size_t S = tree.nodes.size();
        leaf_sp_node.assign(G, 0);

        auto dfs = [&](auto& self, int32_t u, uint32_t depth) -> void {
            auto& nd = tree.nodes[u];
            nd.depth = depth;
            if (nd.leaf >= 0) {
                nd.mask.init_single(static_cast<uint32_t>(nd.leaf), nw);
                leaf_sp_node[nd.leaf] = u;
            } else {
                self(self, nd.L, depth + 1);
                self(self, nd.R, depth + 1);
                nd.mask = SpeciesMask::bit_or(tree.nodes[nd.L].mask, tree.nodes[nd.R].mask, nw);
            }
        };
        if (tree.root >= 0) dfs(dfs, tree.root, 0);

        std::vector<int32_t> parent(S, -1);
        for (size_t i = 0; i < S; ++i) {
            if (tree.nodes[i].leaf < 0) {
                parent[tree.nodes[i].L] = static_cast<int32_t>(i);
                parent[tree.nodes[i].R] = static_cast<int32_t>(i);
            }
        }
        lca_table.assign(S * S, tree.root);
        for (size_t a = 0; a < S; ++a) {
            for (size_t b = a; b < S; ++b) {
                int32_t x = static_cast<int32_t>(a);
                int32_t y = static_cast<int32_t>(b);
                while (x != y) {
                    if (tree.nodes[x].depth >= tree.nodes[y].depth) x = parent[x];
                    else y = parent[y];
                }
                lca_table[a * S + b] = x;
                lca_table[b * S + a] = x;
            }
        }

        // Compute rate-outlier-robust cross-root species divergence (35th percentile / median excluding hyper-long tips)
        if (G >= 2 && tree.nodes[tree.root].leaf < 0) {
            const auto& mL = tree.nodes[tree.nodes[tree.root].L].mask;
            const auto& mR = tree.nodes[tree.nodes[tree.root].R].mask;
            std::vector<double> cross_ds;
            for (uint32_t g1 = 0; g1 < G; ++g1) {
                if (!mL.test_bit(g1)) continue;
                for (uint32_t g2 = 0; g2 < G; ++g2) {
                    if (!mR.test_bit(g2)) continue;
                    cross_ds.push_back(sp_dists[static_cast<size_t>(g1) * G + g2]);
                }
            }
            if (!cross_ds.empty()) {
                std::sort(cross_ds.begin(), cross_ds.end());
                // 40th percentile resists upper-tail rate-accelerated parasite branches
                size_t idx = (cross_ds.size() * 2) / 5;
                root_sp_d = cross_ds[idx];
            } else {
                root_sp_d = 1.0;
            }
        } else {
            root_sp_d = 1.0;
        }
    }

    int32_t lca_nodes(int32_t sa, int32_t sb) const {
        if (sa < 0) return sb;
        if (sb < 0) return sa;
        return lca_table[static_cast<size_t>(sa) * tree.nodes.size() + static_cast<size_t>(sb)];
    }

    int32_t mask_lca(const SpeciesMask& m) const {
        int32_t cur = -1;
        const uint64_t* w = m.words();
        for (uint32_t wi = 0; wi < nw; ++wi) {
            uint64_t bits = w[wi];
            while (bits != 0) {
                uint32_t b = static_cast<uint32_t>(std::countr_zero(bits));
                uint32_t g = (wi << 6) + b;
                if (g < G) cur = lca_nodes(cur, leaf_sp_node[g]);
                bits &= (bits - 1ULL);
            }
        }
        return cur;
    }

    uint32_t sp_losses(int32_t parent_sp, int32_t child_sp, bool is_dup_parent) const {
        uint32_t steps = tree.nodes[child_sp].depth - tree.nodes[parent_sp].depth;
        return is_dup_parent ? steps : (steps > 0 ? steps - 1u : 0u);
    }
};

// Reconcile a rooted gene tree against SpeciesTreeContext in O(m * nw) time!
inline double reconcile_gene_tree(RootedTree& gt, const std::vector<uint32_t>& leaf_genomes, const SpeciesTreeContext& sp) {
    auto rec = [&](auto& self, int32_t u) -> std::pair<uint32_t, uint32_t> {
        auto& nd = gt.nodes[u];
        if (nd.leaf >= 0) {
            uint32_t g = leaf_genomes[nd.leaf];
            nd.mask.init_single(g, sp.nw);
            nd.sp_id = sp.leaf_sp_node[g];
            nd.is_dup = false;
            return {0u, 0u};
        }
        auto [dL, lL] = self(self, nd.L);
        auto [dR, lR] = self(self, nd.R);
        const auto& cL = gt.nodes[nd.L];
        const auto& cR = gt.nodes[nd.R];
        nd.mask = SpeciesMask::bit_or(cL.mask, cR.mask, sp.nw);
        nd.sp_id = sp.lca_nodes(cL.sp_id, cR.sp_id);

        SpeciesMask ov = SpeciesMask::bit_and(cL.mask, cR.mask, sp.nw);
        bool has_ov = (ov.count(sp.nw) > 0);
        nd.is_dup = (nd.sp_id == cL.sp_id) || (nd.sp_id == cR.sp_id) || has_ov;

        uint32_t losses = lL + lR + sp.sp_losses(nd.sp_id, cL.sp_id, nd.is_dup) + sp.sp_losses(nd.sp_id, cR.sp_id, nd.is_dup);
        uint32_t dups = dL + dR + (nd.is_dup ? 1u : 0u);
        return {dups, losses};
    };

    auto [dups, losses] = rec(rec, gt.root);
    const auto& rn = gt.nodes[gt.root];
    double bal = 0.0;
    double root_dup_bonus = 0.0;
    if (rn.leaf < 0) {
        bal = std::abs((gt.nodes[rn.L].max_d + rn.wL) - (gt.nodes[rn.R].max_d + rn.wR));
        SpeciesMask ov = SpeciesMask::bit_and(gt.nodes[rn.L].mask, gt.nodes[rn.R].mask, sp.nw);
        if (ov.count(sp.nw) >= 2 && sp.mask_lca(ov) == sp.tree.root) {
            root_dup_bonus = 0.25;
        }
    }
    return 3.0 * static_cast<double>(dups) + 1.0 * static_cast<double>(losses) + 0.05 * bal - root_dup_bonus;
}

struct AdjEntry {
    uint32_t nbr;
    float bits;
    float cov_short;
    float cov_long;
    float r_local;
    float r_global;
    float s_norm;
};

struct CoreInferenceResult {
    std::vector<std::vector<uint32_t>> groups;
    SpeciesTreeContext sp_ctx;
    std::vector<double> sp_r_med; // G_sub x G_sub median r_glob
    double global_r_med = 0.55;
    double global_d_scale = 0.35; // global median bits/sqrt(Lu*Lv)
};

// Partition a subset of genomes (either all genomes when G <= 56, or Core/Residual subset)
inline CoreInferenceResult infer_orthogroups_on_subset(
    const ProteomeDB& db,
    const std::vector<uint32_t>& sub_genomes,
    const std::vector<uint32_t>& sub_pids,
    const std::vector<HitRecord>& hits,
    double override_root_sp_d = -1.0)
{
    CoreInferenceResult result;
    const uint32_t G_sub = static_cast<uint32_t>(sub_genomes.size());
    const uint32_t N_sub = static_cast<uint32_t>(sub_pids.size());
    if (N_sub == 0) return result;

    // Map global pid -> local index [0..N_sub-1], global gid -> local gid [0..G_sub-1]
    std::vector<int32_t> pid_to_loc(db.num_proteins, -1);
    for (uint32_t i = 0; i < N_sub; ++i) pid_to_loc[sub_pids[i]] = static_cast<int32_t>(i);

    std::vector<int32_t> gid_to_loc(db.num_genomes, -1);
    for (uint32_t i = 0; i < G_sub; ++i) gid_to_loc[sub_genomes[i]] = static_cast<int32_t>(i);

    std::vector<uint32_t> loc_genome(N_sub);
    std::vector<uint32_t> loc_len(N_sub);
    for (uint32_t i = 0; i < N_sub; ++i) {
        loc_genome[i] = static_cast<uint32_t>(gid_to_loc[db.prot_genome[sub_pids[i]]]);
        loc_len[i] = db.seq_len(sub_pids[i]);
    }

    std::vector<std::vector<AdjEntry>> adj(N_sub);
    for (const auto& h : hits) {
        int32_t lu_idx = pid_to_loc[h.u];
        int32_t lv_idx = pid_to_loc[h.v];
        if (lu_idx < 0 || lv_idx < 0) continue;
        uint32_t u = static_cast<uint32_t>(lu_idx);
        uint32_t v = static_cast<uint32_t>(lv_idx);
        float cu = static_cast<float>(h.u_span_permil) * 0.001f;
        float cv = static_cast<float>(h.v_span_permil) * 0.001f;
        float c_short = (loc_len[u] <= loc_len[v]) ? cu : cv;
        float c_long  = (loc_len[u] <= loc_len[v]) ? cv : cu;
        float raw_norm = static_cast<float>(h.bits / std::sqrt(std::max(1.0, static_cast<double>(loc_len[u]) * loc_len[v])));
        adj[u].push_back(AdjEntry{v, h.bits, c_short, c_long, h.r_local, h.r_global, raw_norm});
        adj[v].push_back(AdjEntry{u, h.bits, c_short, c_long, h.r_local, h.r_global, raw_norm});
    }
    #pragma omp parallel for schedule(dynamic, 128)
    for (uint32_t u = 0; u < N_sub; ++u) {
        std::sort(adj[u].begin(), adj[u].end(), [](const AdjEntry& a, const AdjEntry& b) {
            return a.nbr < b.nbr;
        });
    }

    if (G_sub <= 1) {
        // Single-genome fallback: group only very close recent paralogs
        std::vector<uint8_t> vis(N_sub, 0);
        for (uint32_t i = 0; i < N_sub; ++i) {
            if (vis[i]) continue;
            std::vector<uint32_t> grp = {sub_pids[i]};
            vis[i] = 1;
            for (const auto& e : adj[i]) {
                if (!vis[e.nbr] && e.r_global >= 0.65f && e.cov_long >= 0.70f) {
                    vis[e.nbr] = 1;
                    grp.push_back(sub_pids[e.nbr]);
                }
            }
            result.groups.push_back(std::move(grp));
        }
        return result;
    }

    // 1. Sparse per-(u, target_genome) best cross-genome hit (O(edges), no dense N_sub * G_sub allocation!)
    // Store sorted vector of (target_g, best_score, best_v) per u
    struct BestInG {
        uint32_t g;
        float score;
        uint32_t v;
    };
    std::vector<std::vector<BestInG>> best_in_g(N_sub);
    std::vector<float> max_cross_norm(N_sub, 0.0f);

    #pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t u = 0; u < N_sub; ++u) {
        uint32_t gu = loc_genome[u];
        auto& bg = best_in_g[u];
        float mcn = 0.0f;
        for (const auto& e : adj[u]) {
            uint32_t v = e.nbr;
            uint32_t gv = loc_genome[v];
            if (gu == gv || e.bits < 32.0f) continue;
            float lratio = static_cast<float>(std::min(loc_len[u], loc_len[v])) /
                           static_cast<float>(std::max(1u, std::max(loc_len[u], loc_len[v])));
            if (e.cov_short < 0.45f && lratio < 0.55f) continue;
            if (e.s_norm > mcn) mcn = e.s_norm;

            auto it = std::find_if(bg.begin(), bg.end(), [&](const BestInG& x) { return x.g == gv; });
            if (it == bg.end()) {
                bg.push_back(BestInG{gv, e.s_norm, v});
            } else if (e.s_norm > it->score || (e.s_norm == it->score && v < it->v)) {
                it->score = e.s_norm;
                it->v = v;
            }
        }
        std::sort(bg.begin(), bg.end(), [](const BestInG& a, const BestInG& b) { return a.g < b.g; });
        max_cross_norm[u] = mcn;
    }

    auto find_best_v = [&](uint32_t u, uint32_t target_g) -> std::pair<float, int32_t> {
        const auto& bg = best_in_g[u];
        auto it = std::lower_bound(bg.begin(), bg.end(), target_g,
                                   [](const BestInG& a, uint32_t g) { return a.g < g; });
        if (it != bg.end() && it->g == target_g) return {it->score, static_cast<int32_t>(it->v)};
        return {-1.0f, -1};
    };

    auto find_adj = [&](uint32_t u, uint32_t v) -> const AdjEntry* {
        const auto& au = adj[u];
        auto it = std::lower_bound(au.begin(), au.end(), v,
                                   [](const AdjEntry& e, uint32_t target) { return e.nbr < target; });
        if (it != au.end() && it->nbr == v) return &(*it);
        return nullptr;
    };

    auto has_shared_nbr = [&](uint32_t u, uint32_t v) -> bool {
        const auto& au = adj[u];
        const auto& av = adj[v];
        size_t i = 0, j = 0;
        while (i < au.size() && j < av.size()) {
            if (au[i].nbr == av[j].nbr) return true;
            if (au[i].nbr < av[j].nbr) ++i;
            else ++j;
        }
        return false;
    };

    // Collect validated RBNH pairs & species-pair normalization statistics
    std::vector<std::vector<uint32_t>> rbnh_partners(N_sub);
    std::vector<std::vector<double>> pair_ds(static_cast<size_t>(G_sub) * G_sub);
    std::vector<std::vector<double>> pair_rs(static_cast<size_t>(G_sub) * G_sub);
    std::vector<std::vector<double>> pair_snorms(static_cast<size_t>(G_sub) * G_sub);

    for (uint32_t u = 0; u < N_sub; ++u) {
        uint32_t gu = loc_genome[u];
        for (const auto& b : best_in_g[u]) {
            uint32_t gv = b.g;
            uint32_t v = b.v;
            auto [rev_sc, rev_u] = find_best_v(v, gu);
            if (rev_u != static_cast<int32_t>(u)) continue;

            const AdjEntry* e = find_adj(u, v);
            if (!e) continue;
            float lratio = static_cast<float>(std::min(loc_len[u], loc_len[v])) /
                           static_cast<float>(std::max(1u, std::max(loc_len[u], loc_len[v])));
            if (lratio < 0.50f && e->cov_short < 0.50f) continue;
            if (b.score < 0.25f * std::max(max_cross_norm[u], max_cross_norm[v]) &&
                lratio < 0.60f && e->cov_short < 0.65f) {
                continue;
            }
            rbnh_partners[u].push_back(v);

            if (u < v && e->cov_long >= 0.50f) {
                size_t gidx = static_cast<size_t>(std::min(gu, gv)) * G_sub + std::max(gu, gv);
                pair_ds[gidx].push_back(evol_distance(e->r_global));
                pair_rs[gidx].push_back(e->r_global);
                pair_snorms[gidx].push_back(e->s_norm);
            }
        }
    }

    std::vector<double> sp_dists(static_cast<size_t>(G_sub) * G_sub, 0.0);
    std::vector<double> sp_r_med(static_cast<size_t>(G_sub) * G_sub, 0.50);
    std::vector<double> sp_snorm_med(static_cast<size_t>(G_sub) * G_sub, 0.35);
    std::vector<double> all_rs, all_snorms;

    for (uint32_t g1 = 0; g1 < G_sub; ++g1) {
        sp_r_med[static_cast<size_t>(g1) * G_sub + g1] = 0.85;
        for (uint32_t g2 = g1 + 1; g2 < G_sub; ++g2) {
            size_t idx = static_cast<size_t>(g1) * G_sub + g2;
            size_t ridx = static_cast<size_t>(g2) * G_sub + g1;
            double md = median_of(pair_ds[idx], 1.25);
            double mr = median_of(pair_rs[idx], 0.50);
            double ms = median_of(pair_snorms[idx], 0.35);
            sp_dists[idx] = sp_dists[ridx] = md;
            sp_r_med[idx] = sp_r_med[ridx] = mr;
            sp_snorm_med[idx] = sp_snorm_med[ridx] = std::max(0.08, ms);
            if (!pair_rs[idx].empty()) {
                all_rs.push_back(mr);
                all_snorms.push_back(ms);
            }
        }
    }
    result.global_r_med = median_of(all_rs, 0.50);
    result.global_d_scale = median_of(all_snorms, 0.35);

    // Rescale s_norm in adj by species-pair divergence scale sp_snorm_med so cross-species scores are divergence-normalized!
    for (uint32_t u = 0; u < N_sub; ++u) {
        uint32_t gu = loc_genome[u];
        float mcn = 0.0f;
        for (auto& e : adj[u]) {
            uint32_t gv = loc_genome[e.nbr];
            double scale = (gu == gv) ? result.global_d_scale : sp_snorm_med[static_cast<size_t>(gu) * G_sub + gv];
            e.s_norm = static_cast<float>(e.s_norm / std::max(0.08, scale));
            if (gu != gv && e.s_norm > mcn) mcn = e.s_norm;
        }
        max_cross_norm[u] = mcn;
    }

    // Prune reciprocal-loss weak outlier RBNHs using species-divergence-normalized scores
    for (uint32_t u = 0; u < N_sub; ++u) {
        auto& rp = rbnh_partners[u];
        size_t w = 0;
        for (size_t i = 0; i < rp.size(); ++i) {
            uint32_t v = rp[i];
            const AdjEntry* e = find_adj(u, v);
            if (!e) continue;
            float ref_sn = std::max(max_cross_norm[u], max_cross_norm[v]);
            if (ref_sn > 0.0f && e->s_norm < 0.25f * ref_sn) continue;
            if (adj[u].size() >= 3 && adj[v].size() >= 3 && e->bits < 75.0f && !has_shared_nbr(u, v)) {
                const uint32_t nw_tmp = (G_sub + 63u) / 64u;
                SpeciesMask mu = SpeciesMask::empty(nw_tmp);
                SpeciesMask mv = SpeciesMask::empty(nw_tmp);
                mu.set_bit(loc_genome[u]);
                mv.set_bit(loc_genome[v]);
                for (const auto& eu : adj[u]) if (eu.nbr != v && eu.bits >= 45.0f) mu.set_bit(loc_genome[eu.nbr]);
                for (const auto& ev : adj[v]) if (ev.nbr != u && ev.bits >= 45.0f) mv.set_bit(loc_genome[ev.nbr]);
                if (SpeciesMask::bit_and(mu, mv, nw_tmp).count(nw_tmp) >= 2) continue;
            }
            rp[w++] = v;
        }
        rp.resize(w);
    }

    result.sp_ctx.init(G_sub, sp_dists);
    if (override_root_sp_d > 0.0) {
        result.sp_ctx.root_sp_d = override_root_sp_d;
    }
    result.sp_r_med = sp_r_med;
    const double root_sp_d = result.sp_ctx.root_sp_d;

    // 2. Comparable-length RBNH count (identifies established domain architectures vs fragments/ohnologs)
    std::vector<uint32_t> comp_rbnh_cnt(N_sub, 0);
    for (uint32_t u = 0; u < N_sub; ++u) {
        uint32_t cnt = 0;
        for (uint32_t v : rbnh_partners[u]) {
            uint32_t min_l = std::min(loc_len[u], loc_len[v]);
            uint32_t max_l = std::max(loc_len[u], loc_len[v]);
            if (max_l <= static_cast<uint32_t>(1.6 * min_l)) ++cnt;
        }
        comp_rbnh_cnt[u] = cnt;
    }

    // Strict truncated-fragment identification
    std::vector<uint8_t> is_fragment(N_sub, 0);
    std::vector<int32_t> frag_host(N_sub, -1);

    for (uint32_t u = 0; u < N_sub; ++u) {
        if (comp_rbnh_cnt[u] > 0 || adj[u].empty()) continue;

        const AdjEntry* top_e = &adj[u][0];
        for (const auto& e : adj[u]) {
            if (e.bits > top_e->bits || (e.bits == top_e->bits && e.nbr < top_e->nbr)) top_e = &e;
        }
        uint32_t vt = top_e->nbr;
        if (loc_len[u] < static_cast<uint32_t>(0.68 * loc_len[vt]) &&
            top_e->cov_short >= 0.70f && top_e->bits >= 32.0f) {
            double exp_r = sp_r_med[static_cast<size_t>(loc_genome[u]) * G_sub + loc_genome[vt]];
            if (top_e->r_local >= 0.48 * exp_r) {
                int32_t best_h = static_cast<int32_t>(vt);
                double best_sc = -1.0;
                for (const auto& e : adj[u]) {
                    uint32_t v = e.nbr;
                    if (e.bits >= 32.0f && loc_len[u] < static_cast<uint32_t>(0.72 * loc_len[v]) && e.cov_short >= 0.70f) {
                        double er = std::max(0.20, sp_r_med[static_cast<size_t>(loc_genome[u]) * G_sub + loc_genome[v]]);
                        double sc = (e.r_local / er) * std::sqrt(std::min(1.0f, e.cov_short));
                        if (sc > best_sc || (sc == best_sc && static_cast<int32_t>(v) < best_h)) {
                            best_sc = sc;
                            best_h = static_cast<int32_t>(v);
                        }
                    }
                }
                is_fragment[u] = 1;
                frag_host[u] = best_h;
            }
        }
    }

    auto is_rbnh_pair = [&](uint32_t u, uint32_t v) -> bool {
        const auto& rp = rbnh_partners[u];
        return std::find(rp.begin(), rp.end(), v) != rp.end();
    };

    // 3. Extract domain-architecture-safe homologous backbone components
    std::vector<uint8_t> visited(N_sub, 0);
    std::vector<std::vector<uint32_t>> raw_components;

    for (uint32_t start = 0; start < N_sub; ++start) {
        if (is_fragment[start] || visited[start]) continue;
        std::vector<uint32_t> comp;
        std::vector<uint32_t> q = {start};
        visited[start] = 1;
        size_t head = 0;
        while (head < q.size()) {
            uint32_t u = q[head++];
            comp.push_back(u);
            for (const auto& e : adj[u]) {
                uint32_t v = e.nbr;
                if (is_fragment[v] || visited[v]) continue;

                float lratio = static_cast<float>(std::min(loc_len[u], loc_len[v])) /
                               static_cast<float>(std::max(1u, std::max(loc_len[u], loc_len[v])));
                bool both_multi_rbnh = (comp_rbnh_cnt[u] >= 2 && comp_rbnh_cnt[v] >= 2);

                bool link = is_rbnh_pair(u, v);
                if (!link && e.bits >= 40.0f && e.cov_long >= 0.42f && e.cov_short >= 0.55f) {
                    // Prevent distinct multi-species domain architectures (e.g. single-domain A vs A+B fusion) from chaining
                    if (!(both_multi_rbnh && lratio < 0.62f)) {
                        float ref_sn = std::max(max_cross_norm[u], max_cross_norm[v]);
                        if (ref_sn <= 0.0f || e.s_norm >= 0.18f * ref_sn) {
                            link = true;
                        }
                    }
                }
                if (!link && !both_multi_rbnh && e.bits >= 85.0f && e.cov_long >= 0.30f && e.cov_short >= 0.75f) {
                    double er = sp_r_med[static_cast<size_t>(loc_genome[u]) * G_sub + loc_genome[v]];
                    if (e.r_local >= 0.60 * er) link = true;
                }
                if (link && !is_rbnh_pair(u, v) && adj[u].size() >= 3 && adj[v].size() >= 3 && e.bits < 75.0f && !has_shared_nbr(u, v)) {
                    uint32_t nw_tmp = result.sp_ctx.nw;
                    SpeciesMask mu = SpeciesMask::empty(nw_tmp);
                    SpeciesMask mv = SpeciesMask::empty(nw_tmp);
                    mu.set_bit(loc_genome[u]);
                    mv.set_bit(loc_genome[v]);
                    for (const auto& eu : adj[u]) if (eu.nbr != v && eu.bits >= 45.0f) mu.set_bit(loc_genome[eu.nbr]);
                    for (const auto& ev : adj[v]) if (ev.nbr != u && ev.bits >= 45.0f) mv.set_bit(loc_genome[ev.nbr]);
                    if (SpeciesMask::bit_and(mu, mv, nw_tmp).count(nw_tmp) >= 2) {
                        link = false;
                    }
                }
                if (link) {
                    visited[v] = 1;
                    q.push_back(v);
                }
            }
        }
        std::sort(comp.begin(), comp.end());
        raw_components.push_back(std::move(comp));
    }

    // Subdivide any huge superfamily component (m > 180) into RBNH-preserving sub-superfamilies <= 180
    static constexpr size_t MAX_NJ_COMP = 180;
    std::vector<std::vector<uint32_t>> components;
    components.reserve(raw_components.size());

    for (auto& comp : raw_components) {
        if (comp.size() <= MAX_NJ_COMP) {
            components.push_back(std::move(comp));
            continue;
        }
        // Iteratively tighten non-RBNH similarity threshold to break giant ancient superfamilies cleanly
        std::vector<std::vector<uint32_t>> work_stack = {std::move(comp)};
        float r_floor = 0.28f;
        while (!work_stack.empty()) {
            auto cur = std::move(work_stack.back());
            work_stack.pop_back();
            if (cur.size() <= MAX_NJ_COMP || r_floor > 0.75f) {
                components.push_back(std::move(cur));
                continue;
            }
            std::unordered_map<uint32_t, uint32_t> in_cur;
            in_cur.reserve(cur.size() * 2);
            for (uint32_t i = 0; i < cur.size(); ++i) in_cur[cur[i]] = i;

            std::vector<uint8_t> sub_vis(cur.size(), 0);
            std::vector<std::vector<uint32_t>> parts;
            for (size_t i = 0; i < cur.size(); ++i) {
                if (sub_vis[i]) continue;
                std::vector<uint32_t> part;
                std::vector<uint32_t> sq = {static_cast<uint32_t>(i)};
                sub_vis[i] = 1;
                size_t h = 0;
                while (h < sq.size()) {
                    uint32_t li = sq[h++];
                    uint32_t u = cur[li];
                    part.push_back(u);
                    for (const auto& e : adj[u]) {
                        auto it = in_cur.find(e.nbr);
                        if (it == in_cur.end() || sub_vis[it->second]) continue;
                        if (is_rbnh_pair(u, e.nbr) || (e.r_global >= r_floor && e.cov_long >= 0.55f)) {
                            sub_vis[it->second] = 1;
                            sq.push_back(it->second);
                        }
                    }
                }
                std::sort(part.begin(), part.end());
                parts.push_back(std::move(part));
            }
            if (parts.size() == 1) {
                r_floor += 0.08f;
                work_stack.push_back(std::move(parts[0]));
            } else {
                for (auto& p : parts) work_stack.push_back(std::move(p));
            }
        }
    }

    // 4. Parallel phylogenetic NJ + Species-Reconciliation splitting per component!
    std::vector<std::vector<std::vector<uint32_t>>> comp_results(components.size());

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t ci = 0; ci < components.size(); ++ci) {
        const auto& comp = components[ci];
        const uint32_t m = static_cast<uint32_t>(comp.size());
        auto& out_ogs = comp_results[ci];

        if (m == 1) {
            out_ogs.push_back({comp[0]});
            continue;
        }
        if (m == 2) {
            uint32_t u = comp[0], v = comp[1];
            if (loc_genome[u] == loc_genome[v]) {
                const AdjEntry* e = find_adj(u, v);
                double d_uv = e ? evol_distance(e->r_global) : 3.0;
                if (d_uv > root_sp_d * 1.25) {
                    out_ogs.push_back({u});
                    out_ogs.push_back({v});
                    continue;
                }
            }
            out_ogs.push_back({u, v});
            continue;
        }

        // Collapse ultra-close within-genome tandem paralogs when m > MAX_NJ_COMP
        std::vector<uint32_t> rep_nodes;
        std::vector<std::vector<uint32_t>> rep_members;
        if (m <= 220) {
            rep_nodes = comp;
            rep_members.resize(m);
            for (uint32_t i = 0; i < m; ++i) rep_members[i] = {comp[i]};
        } else {
            std::unordered_map<uint32_t, uint32_t> c_idx;
            c_idx.reserve(m * 2);
            for (uint32_t i = 0; i < m; ++i) c_idx[comp[i]] = i;
            std::vector<int32_t> rep_of(m, -1);
            for (uint32_t i = 0; i < m; ++i) {
                if (rep_of[i] >= 0) continue;
                uint32_t rid = static_cast<uint32_t>(rep_nodes.size());
                rep_nodes.push_back(comp[i]);
                rep_members.push_back({comp[i]});
                rep_of[i] = static_cast<int32_t>(rid);
                for (const auto& e : adj[comp[i]]) {
                    auto it = c_idx.find(e.nbr);
                    if (it != c_idx.end() && rep_of[it->second] < 0 &&
                        loc_genome[e.nbr] == loc_genome[comp[i]] &&
                        e.r_global >= 0.75f && e.cov_long >= 0.75f) {
                        rep_of[it->second] = static_cast<int32_t>(rid);
                        rep_members[rid].push_back(e.nbr);
                    }
                }
            }
            // If still > 240, cap via RBNH + connected clusters directly
            if (rep_nodes.size() > 240) {
                out_ogs.push_back(comp);
                continue;
            }
        }

        const uint32_t mr = static_cast<uint32_t>(rep_nodes.size());
        if (mr == 1) {
            out_ogs.push_back(rep_members[0]);
            continue;
        }

        std::unordered_map<uint32_t, uint32_t> r_map;
        r_map.reserve(mr * 2);
        for (uint32_t i = 0; i < mr; ++i) r_map[rep_nodes[i]] = i;

        std::vector<double> D(static_cast<size_t>(mr) * mr, 6.0);
        for (uint32_t i = 0; i < mr; ++i) {
            D[static_cast<size_t>(i) * mr + i] = 0.0;
            uint32_t u = rep_nodes[i];
            for (const auto& e : adj[u]) {
                auto it = r_map.find(e.nbr);
                if (it == r_map.end() || it->second <= i) continue;
                uint32_t j = it->second;
                uint32_t v = rep_nodes[j];
                float lratio = static_cast<float>(std::min(loc_len[u], loc_len[v])) /
                               static_cast<float>(std::max(1u, std::max(loc_len[u], loc_len[v])));
                bool both_multi_rbnh = (comp_rbnh_cnt[u] >= 2 && comp_rbnh_cnt[v] >= 2);
                double r_eff = 0.0;
                if (lratio >= 0.65f && e.cov_short >= 0.75f) {
                    r_eff = 0.65 * e.r_local + 0.35 * e.r_global;
                } else if (!both_multi_rbnh && e.cov_short >= 0.75f) {
                    // Clade-restricted domain-loss paralog (e.g. post-WGD ohnolog truncation)
                    r_eff = 0.65 * e.r_local + 0.35 * e.r_global;
                } else if (lratio >= 0.65f) {
                    r_eff = 0.50 * e.r_local + 0.50 * e.r_global;
                } else {
                    // Distinct multi-species domain architectures: penalize unaligned domain architecture
                    r_eff = e.r_global * std::min(1.0, static_cast<double>(e.cov_short) / 0.65);
                }
                double d = evol_distance(r_eff);
                D[static_cast<size_t>(i) * mr + j] = d;
                D[static_cast<size_t>(j) * mr + i] = d;
            }
        }

        // Shortest-path metric completion (mr <= 240 -> at most 240^3 = 13.8M ops, cache-friendly row loop)
        for (uint32_t k = 0; k < mr; ++k) {
            const double* dk = D.data() + static_cast<size_t>(k) * mr;
            for (uint32_t i = 0; i < mr; ++i) {
                double dik = D[static_cast<size_t>(i) * mr + k];
                if (dik >= 5.99) continue;
                double* di = D.data() + static_cast<size_t>(i) * mr;
                for (uint32_t j = 0; j < mr; ++j) {
                    double cand = dik + dk[j];
                    if (cand < di[j]) di[j] = cand;
                }
            }
        }

        UnrootedTree ut = build_nj_tree(D, mr);
        std::vector<uint32_t> leaf_g(mr);
        for (uint32_t i = 0; i < mr; ++i) leaf_g[i] = loc_genome[rep_nodes[i]];

        // Collect unique undirected branches; if mr > 120, prioritize longest branches + midpoint neighborhood
        struct BranchCand {
            uint32_t ua, ub;
            double w;
        };
        std::vector<BranchCand> branches;
        branches.reserve(2 * mr);
        for (uint32_t ua = 0; ua < ut.adj.size(); ++ua) {
            for (const auto& [ub, wab] : ut.adj[ua]) {
                if (ua < ub) branches.push_back({ua, ub, wab});
            }
        }
        if (branches.size() > 160) {
            std::sort(branches.begin(), branches.end(), [](const BranchCand& a, const BranchCand& b) {
                return a.w > b.w;
            });
            branches.resize(96);
        }

        RootedTree best_rt = midpoint_root(ut);
        double best_cost = reconcile_gene_tree(best_rt, leaf_g, result.sp_ctx);

        for (const auto& br : branches) {
            RootedTree cand = root_on_branch(ut, br.ua, br.ub, br.w, 0.5 * br.w);
            double c = reconcile_gene_tree(cand, leaf_g, result.sp_ctx);
            if (c < best_cost - 1e-9) {
                best_cost = c;
                best_rt = std::move(cand);
            }
        }
        reconcile_gene_tree(best_rt, leaf_g, result.sp_ctx);

        std::vector<std::vector<uint32_t>> rep_groups;
        const int32_t sp_root_id = result.sp_ctx.tree.root;

        // Bottom-up post-order pruning: immune to single rogue/parasite/fragment leaves sitting above pre-root splits!
        auto prune_bottom_up = [&](auto& self, int32_t u) -> std::vector<uint32_t> {
            const auto& nd = best_rt.nodes[u];
            if (nd.leaf >= 0) {
                return {static_cast<uint32_t>(nd.leaf)};
            }
            std::vector<uint32_t> actL = self(self, nd.L);
            std::vector<uint32_t> actR = self(self, nd.R);
            if (actL.empty()) return actR;
            if (actR.empty()) return actL;

            SpeciesMask mL = SpeciesMask::empty(result.sp_ctx.nw);
            SpeciesMask mR = SpeciesMask::empty(result.sp_ctx.nw);
            for (uint32_t x : actL) mL.set_bit(leaf_g[x]);
            for (uint32_t y : actR) mR.set_bit(leaf_g[y]);

            SpeciesMask ov = SpeciesMask::bit_and(mL, mR, result.sp_ctx.nw);
            uint32_t ov_cnt = ov.count(result.sp_ctx.nw);
            int32_t ov_lca = result.sp_ctx.mask_lca(ov);
            int32_t lcaL = result.sp_ctx.mask_lca(mL);
            int32_t lcaR = result.sp_ctx.mask_lca(mR);
            int32_t lcaU = result.sp_ctx.lca_nodes(lcaL, lcaR);
            bool is_dup = (lcaU == lcaL) || (lcaU == lcaR) || (ov_cnt > 0);

            bool is_preroot = false;
            if (is_dup && ov_cnt >= 1) {
                if (ov_lca == sp_root_id && ov_cnt >= 2) {
                    is_preroot = true;
                } else if (ov_lca == sp_root_id && ov_cnt == 1 && G_sub == 2) {
                    double sum_d = 0.0;
                    size_t cnt_d = 0;
                    for (uint32_t x : actL) {
                        for (uint32_t y : actR) {
                            sum_d += D[static_cast<size_t>(x) * mr + y];
                            ++cnt_d;
                        }
                    }
                    if (cnt_d > 0 && (sum_d / cnt_d) > 1.6 * root_sp_d) {
                        is_preroot = true;
                    }
                } else if (ov_lca >= 0 && result.sp_ctx.tree.nodes[ov_lca].depth == 1 &&
                           ov_cnt >= std::max<uint32_t>(3u, (G_sub + 1u) / 3u)) {
                    // Basal sister clade lost one or both copies while >=50% of species overlap across deep crown clades
                    std::vector<double> same_sp_ds;
                    for (uint32_t x : actL) {
                        for (uint32_t y : actR) {
                            if (leaf_g[x] == leaf_g[y]) {
                                same_sp_ds.push_back(D[static_cast<size_t>(x) * mr + y]);
                            }
                        }
                    }
                    double med_pd = median_of(same_sp_ds, 0.0);
                    if (med_pd > 1.12 * root_sp_d) {
                        is_preroot = true;
                    }
                }
            }

            if (is_preroot) {
                rep_groups.push_back(std::move(actL));
                rep_groups.push_back(std::move(actR));
                return {};
            }
            actL.insert(actL.end(), actR.begin(), actR.end());
            return actL;
        };

        std::vector<uint32_t> rem_root = prune_bottom_up(prune_bottom_up, best_rt.root);
        if (!rem_root.empty()) {
            rep_groups.push_back(std::move(rem_root));
        }

        // Post-split LBA rescue inside multi-paralog superfamilies
        if (rep_groups.size() >= 2) {
            std::vector<std::vector<uint32_t>> root_ogs, sub_ogs;
            uint32_t breadth_thresh = std::max<uint32_t>(2u, static_cast<uint32_t>(0.6 * G_sub));
            for (auto& rg : rep_groups) {
                SpeciesMask gm = SpeciesMask::empty(result.sp_ctx.nw);
                for (uint32_t ri : rg) gm.set_bit(leaf_g[ri]);
                if (result.sp_ctx.mask_lca(gm) == sp_root_id || gm.count(result.sp_ctx.nw) >= breadth_thresh) {
                    root_ogs.push_back(std::move(rg));
                } else {
                    sub_ogs.push_back(std::move(rg));
                }
            }
            if (!root_ogs.empty()) {
                for (auto& sg : sub_ogs) {
                    SpeciesMask sm = SpeciesMask::empty(result.sp_ctx.nw);
                    for (uint32_t ri : sg) sm.set_bit(leaf_g[ri]);
                    size_t best_k = SIZE_MAX;
                    double best_d = 1e18;
                    for (size_t k = 0; k < root_ogs.size(); ++k) {
                        double min_out_d = 1e18;
                        double min_any_d = 1e18;
                        for (uint32_t x : sg) {
                            for (uint32_t y : root_ogs[k]) {
                                double dxy = D[static_cast<size_t>(x) * mr + y];
                                if (dxy < min_any_d) min_any_d = dxy;
                                if (!sm.test_bit(leaf_g[y]) && dxy < min_out_d) min_out_d = dxy;
                            }
                        }
                        double d_val = (min_out_d < 1e17) ? min_out_d : min_any_d;
                        if (d_val < best_d) {
                            best_d = d_val;
                            best_k = k;
                        }
                    }
                    if (best_k != SIZE_MAX && best_d < 3.2) {
                        root_ogs[best_k].insert(root_ogs[best_k].end(), sg.begin(), sg.end());
                    } else {
                        root_ogs.push_back(std::move(sg));
                    }
                }
                rep_groups = std::move(root_ogs);
            } else {
                rep_groups = std::move(sub_ogs);
            }
        }

        // Expand rep_nodes back to local indices
        for (const auto& rg : rep_groups) {
            std::vector<uint32_t> loc_grp;
            for (uint32_t ri : rg) {
                for (uint32_t loc_u : rep_members[ri]) {
                    loc_grp.push_back(loc_u);
                }
            }
            out_ogs.push_back(std::move(loc_grp));
        }
    }

    // Flatten local groups and attach fragments
    std::vector<std::vector<uint32_t>> loc_groups;
    for (auto& vec : comp_results) {
        for (auto& g : vec) loc_groups.push_back(std::move(g));
    }

    std::vector<int32_t> loc_to_gid(N_sub, -1);
    for (size_t gi = 0; gi < loc_groups.size(); ++gi) {
        for (uint32_t u : loc_groups[gi]) loc_to_gid[u] = static_cast<int32_t>(gi);
    }

    for (uint32_t u = 0; u < N_sub; ++u) {
        if (!is_fragment[u]) continue;
        int32_t h = frag_host[u];
        int hops = 0;
        while (h >= 0 && is_fragment[h] && frag_host[h] >= 0 && hops < 16) {
            h = frag_host[h];
            ++hops;
        }
        if (h >= 0 && loc_to_gid[h] >= 0) {
            loc_groups[loc_to_gid[h]].push_back(u);
        } else {
            loc_groups.push_back({u});
        }
    }

    // Convert local indices back to global pids
    result.groups.reserve(loc_groups.size());
    for (const auto& lg : loc_groups) {
        std::vector<uint32_t> g_pids;
        g_pids.reserve(lg.size());
        for (uint32_t lu : lg) g_pids.push_back(sub_pids[lu]);
        result.groups.push_back(std::move(g_pids));
    }

    return result;
}

// Top-level orchestrator with Core-and-Assign scaling for large G (> 56 genomes or > 300k proteins)
inline std::vector<std::vector<uint32_t>> run_orthogroup_pipeline(const ProteomeDB& db) {
    const uint32_t G = db.num_genomes;
    const uint32_t N = db.num_proteins;
    if (N == 0) return {};

    static constexpr uint32_t CORE_GENOME_THRESHOLD = 56;
    static constexpr uint32_t CORE_SIZE = 48;

    if (G <= CORE_GENOME_THRESHOLD && N <= 300000u) {
        std::vector<uint32_t> all_genomes(G);
        std::iota(all_genomes.begin(), all_genomes.end(), 0);
        std::vector<uint32_t> all_pids(N);
        std::iota(all_pids.begin(), all_pids.end(), 0);

        std::vector<HitRecord> hits = run_two_stage_search(db, all_pids, G, 30.0);
        CoreInferenceResult res = infer_orthogroups_on_subset(db, all_genomes, all_pids, hits);
        return res.groups;
    }

    // Scalable Core-and-Assign Mode for hundreds of genomes!
    std::vector<double> sketch_dist = compute_proteome_sketch_distances(db);
    uint32_t k_core = std::min<uint32_t>(G, CORE_SIZE);
    std::vector<uint32_t> core_genomes = select_core_genomes(G, sketch_dist, k_core);

    std::vector<uint8_t> is_core_g(G, 0);
    for (uint32_t g : core_genomes) is_core_g[g] = 1;

    std::vector<uint32_t> core_pids, assign_pids, assign_genomes;
    for (uint32_t g = 0; g < G; ++g) {
        uint32_t b = db.genome_prot_begin[g], e = db.genome_prot_begin[g + 1];
        if (is_core_g[g]) {
            for (uint32_t p = b; p < e; ++p) core_pids.push_back(p);
        } else {
            assign_genomes.push_back(g);
            for (uint32_t p = b; p < e; ++p) assign_pids.push_back(p);
        }
    }

    // 1. Run full inference on the maximally diverse Core Genomes
    std::vector<HitRecord> core_hits = run_two_stage_search(db, core_pids, k_core, 30.0);
    CoreInferenceResult core_res = infer_orthogroups_on_subset(db, core_genomes, core_pids, core_hits);
    std::vector<HitRecord>().swap(core_hits);

    if (assign_pids.empty()) {
        return core_res.groups;
    }

    // 2. Select up to 5 diverse full-length medoid representatives per Core Orthogroup
    std::vector<uint32_t> medoid_pids;
    std::vector<uint32_t> pid_to_core_og(N, UINT32_MAX);

    for (uint32_t og_i = 0; og_i < core_res.groups.size(); ++og_i) {
        const auto& grp = core_res.groups[og_i];
        for (uint32_t p : grp) pid_to_core_og[p] = og_i;

        if (grp.size() <= 5) {
            for (uint32_t p : grp) medoid_pids.push_back(p);
        } else {
            // Sort by length descending around median-to-upper quartile to prefer full-length proteins across distinct genomes
            std::vector<uint32_t> cand = grp;
            std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
                if (db.seq_len(a) != db.seq_len(b)) return db.seq_len(a) > db.seq_len(b);
                return a < b;
            });
            // Skip potential chimeric outliers (>1.5x median) by starting near 25th percentile from top
            size_t start_idx = cand.size() / 5;
            std::vector<uint32_t> picked;
            std::vector<uint32_t> seen_g;
            for (size_t pass = 0; pass < 2 && picked.size() < 5; ++pass) {
                for (size_t idx = (pass == 0 ? start_idx : 0); idx < cand.size() && picked.size() < 5; ++idx) {
                    uint32_t p = cand[idx];
                    uint32_t gp = db.prot_genome[p];
                    if (pass == 0 && std::find(seen_g.begin(), seen_g.end(), gp) != seen_g.end()) continue;
                    if (std::find(picked.begin(), picked.end(), p) != picked.end()) continue;
                    picked.push_back(p);
                    seen_g.push_back(gp);
                }
            }
            for (uint32_t p : picked) medoid_pids.push_back(p);
        }
    }
    std::sort(medoid_pids.begin(), medoid_pids.end());

    // 3. Query all non-core proteins against Core Medoid Index (Stage 1 fast + Stage 2 rescue for unmatched)
    AdaptiveSeedIndex medoid_idx;
    medoid_idx.build_primary(db, medoid_pids);
    std::vector<HitRecord> assign_hits = run_seeded_search(db, assign_pids, medoid_idx, false, 32.0);
    medoid_idx = AdaptiveSeedIndex{};

    struct BestAssign {
        float score = -1.0f;
        uint32_t og_id = UINT32_MAX;
    };
    std::vector<BestAssign> best_assign(N);

    auto process_assign_hits = [&](const std::vector<HitRecord>& ahits) {
        for (const auto& h : ahits) {
            uint32_t q = (pid_to_core_og[h.u] == UINT32_MAX) ? h.u : h.v;
            uint32_t m = (q == h.u) ? h.v : h.u;
            uint32_t og_id = pid_to_core_og[m];
            if (og_id == UINT32_MAX) continue;

            uint32_t lq = db.seq_len(q), lm = db.seq_len(m);
            float cq = (q == h.u ? h.u_span_permil : h.v_span_permil) * 0.001f;
            float cm = (q == h.u ? h.v_span_permil : h.u_span_permil) * 0.001f;
            float c_short = (lq <= lm) ? cq : cm;
            float c_long  = (lq <= lm) ? cm : cq;

            double raw_snorm = (h.bits / std::sqrt(std::max(1.0, static_cast<double>(lq) * lm))) /
                               std::max(0.10, core_res.global_d_scale);

            bool accept = false;
            double rank_sc = raw_snorm;
            if (c_long >= 0.45f && c_short >= 0.50f && raw_snorm >= 0.35) {
                accept = true;
            } else if (lq < static_cast<uint32_t>(0.70 * lm) && c_short >= 0.70f && h.r_local >= 0.50 * core_res.global_r_med) {
                accept = true;
                rank_sc = (h.r_local / std::max(0.20, core_res.global_r_med)) * 0.85;
            } else if (std::min(lq, lm) >= static_cast<uint32_t>(0.65 * std::max(lq, lm)) && raw_snorm >= 0.42) {
                accept = true;
            }

            if (accept && rank_sc > best_assign[q].score) {
                best_assign[q].score = static_cast<float>(rank_sc);
                best_assign[q].og_id = og_id;
            }
        }
    };

    process_assign_hits(assign_hits);
    std::vector<HitRecord>().swap(assign_hits);

    std::vector<uint32_t> unmatched_assign;
    for (uint32_t p : assign_pids) {
        if (best_assign[p].og_id == UINT32_MAX) unmatched_assign.push_back(p);
    }

    if (!unmatched_assign.empty() && !medoid_pids.empty()) {
        AdaptiveSeedIndex medoid_rescue_idx;
        medoid_rescue_idx.build_rescue(db, medoid_pids);
        std::vector<HitRecord> rescue_ahits = run_seeded_search(db, unmatched_assign, medoid_rescue_idx, false, 32.0);
        medoid_rescue_idx = AdaptiveSeedIndex{};
        process_assign_hits(rescue_ahits);
    }

    std::vector<uint32_t> residual_pids;
    for (uint32_t p : assign_pids) {
        if (best_assign[p].og_id != UINT32_MAX) {
            core_res.groups[best_assign[p].og_id].push_back(p);
        } else {
            residual_pids.push_back(p);
        }
    }

    // 4. Cluster any residual clade-specific proteins absent from Core
    if (!residual_pids.empty()) {
        if (assign_genomes.size() <= 1 || residual_pids.size() == 1) {
            for (uint32_t p : residual_pids) core_res.groups.push_back({p});
        } else {
            std::vector<HitRecord> res_hits = run_two_stage_search(
                db, residual_pids, static_cast<uint32_t>(assign_genomes.size()), 32.0);
            CoreInferenceResult res_ogs = infer_orthogroups_on_subset(
                db, assign_genomes, residual_pids, res_hits, core_res.sp_ctx.root_sp_d);
            for (auto& g : res_ogs.groups) {
                core_res.groups.push_back(std::move(g));
            }
        }
    }

    return core_res.groups;
}

} // namespace chronoclade
