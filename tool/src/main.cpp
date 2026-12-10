#include "orthogroup.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    using namespace chronoclade;
    if (argc != 4) {
        std::fprintf(stderr, "Usage: %s <proteomes.tar> <out.tsv> <threads>\n", argv[0]);
        return 1;
    }

    const std::string tar_path = argv[1];
    const std::string out_path = argv[2];
    const int threads = std::max(1, std::atoi(argv[3]));
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);
    omp_set_num_threads(threads);

    ProteomeDB db = load_proteomes_tar(tar_path);
    const uint32_t N = db.num_proteins;

    std::vector<std::vector<uint32_t>> raw_groups = run_orthogroup_pipeline(db);

    // Defensive partition integrity check: ensure every input protein [0..N-1] appears EXACTLY once!
    std::vector<uint8_t> seen(N, 0);
    std::vector<std::vector<uint32_t>> groups;
    groups.reserve(raw_groups.size() + 16);

    for (auto& g : raw_groups) {
        std::vector<uint32_t> clean;
        clean.reserve(g.size());
        for (uint32_t pid : g) {
            if (pid < N && !seen[pid]) {
                seen[pid] = 1;
                clean.push_back(pid);
            }
        }
        if (!clean.empty()) {
            std::sort(clean.begin(), clean.end(), [&](uint32_t a, uint32_t b) {
                return db.protein_id(a) < db.protein_id(b);
            });
            groups.push_back(std::move(clean));
        }
    }
    for (uint32_t pid = 0; pid < N; ++pid) {
        if (!seen[pid]) {
            groups.push_back({pid});
        }
    }

    // Deterministic canonical group ordering: largest groups first, ties broken lexicographically by first protein_id
    std::sort(groups.begin(), groups.end(), [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        if (a.size() != b.size()) return a.size() > b.size();
        return db.protein_id(a[0]) < db.protein_id(b[0]);
    });

    FILE* out = std::fopen(out_path.c_str(), "wb");
    if (!out) {
        std::fprintf(stderr, "Cannot open output file: %s\n", out_path.c_str());
        return 1;
    }
    std::vector<char> out_buf(2 * 1024 * 1024);
    std::setvbuf(out, out_buf.data(), _IOFBF, out_buf.size());

    char gid_buf[32];
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        int gl = std::snprintf(gid_buf, sizeof(gid_buf), "OG%07zu\t", gi + 1);
        for (uint32_t pid : groups[gi]) {
            std::fwrite(gid_buf, 1, static_cast<size_t>(gl), out);
            std::string_view pstr = db.protein_id(pid);
            std::fwrite(pstr.data(), 1, pstr.size(), out);
            std::fputc('\n', out);
        }
    }
    std::fclose(out);
    return 0;
}
