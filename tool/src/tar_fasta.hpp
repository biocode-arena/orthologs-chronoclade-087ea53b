#pragma once
#include "matrices.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace chronoclade {

struct ProteomeDB {
    uint32_t num_genomes = 0;
    uint32_t num_proteins = 0;
    uint64_t total_aa = 0;

    std::vector<std::string> genome_names;
    std::vector<uint32_t> genome_prot_begin; // size num_genomes + 1

    std::vector<char> id_arena;
    std::vector<uint64_t> id_offsets; // size num_proteins + 1

    std::vector<uint8_t> seq_arena;
    std::vector<uint8_t> seed_mask_arena; // 1 = masked low-complexity homopolymer seed position, 0 = normal
    std::vector<int8_t> comp_bias_x4;     // Hauser local composition bias * 4 (clamped [0..24])
    std::vector<uint64_t> seq_offsets;
    std::vector<uint32_t> seq_lengths;
    std::vector<uint32_t> prot_genome;
    std::vector<float> self_bits_full;    // Precomputed full-length self-alignment bitscore

    std::string_view protein_id(uint32_t pid) const {
        uint64_t b = id_offsets[pid];
        uint64_t e = id_offsets[pid + 1];
        return std::string_view(id_arena.data() + b, e - b);
    }

    const uint8_t* seq_ptr(uint32_t pid) const {
        return seq_arena.data() + seq_offsets[pid];
    }

    const uint8_t* mask_ptr(uint32_t pid) const {
        return seed_mask_arena.data() + seq_offsets[pid];
    }

    const int8_t* bias_ptr(uint32_t pid) const {
        return comp_bias_x4.data() + seq_offsets[pid];
    }

    uint32_t seq_len(uint32_t pid) const {
        return seq_lengths[pid];
    }
};

namespace detail {

inline uint64_t parse_tar_size(const unsigned char* field) {
    if ((field[0] & 0x80) != 0) {
        uint64_t val = field[0] & 0x7F;
        for (int i = 1; i < 12; ++i) {
            val = (val << 8) | field[i];
        }
        return val;
    }
    uint64_t val = 0;
    for (int i = 0; i < 12; ++i) {
        unsigned char c = field[i];
        if (c == 0) break;
        if (c == ' ') continue;
        if (c >= '0' && c <= '7') {
            val = (val << 3) | static_cast<uint64_t>(c - '0');
        }
    }
    return val;
}

inline bool is_zero_block(const unsigned char* blk) {
    for (int i = 0; i < 512; ++i) {
        if (blk[i] != 0) return false;
    }
    return true;
}

inline void parse_pax_overrides(const std::string& pax_data, std::string& out_path, int64_t& out_size) {
    size_t pos = 0;
    const size_t n = pax_data.size();
    while (pos < n) {
        size_t sp = pax_data.find(' ', pos);
        if (sp == std::string::npos) break;
        size_t rec_len = 0;
        for (size_t i = pos; i < sp; ++i) {
            if (pax_data[i] >= '0' && pax_data[i] <= '9') {
                rec_len = rec_len * 10 + static_cast<size_t>(pax_data[i] - '0');
            }
        }
        if (rec_len == 0 || pos + rec_len > n) break;
        std::string_view rec(pax_data.data() + sp + 1, (pos + rec_len) - (sp + 1));
        if (!rec.empty() && rec.back() == '\n') rec.remove_suffix(1);
        size_t eq = rec.find('=');
        if (eq != std::string_view::npos) {
            std::string_view key = rec.substr(0, eq);
            std::string_view val = rec.substr(eq + 1);
            if (key == "path") {
                out_path.assign(val.data(), val.size());
            } else if (key == "size") {
                uint64_t sz = 0;
                for (char c : val) {
                    if (c >= '0' && c <= '9') sz = sz * 10 + static_cast<uint64_t>(c - '0');
                }
                out_size = static_cast<int64_t>(sz);
            }
        }
        pos += rec_len;
    }
}

struct RawGenomeData {
    std::string name;
    std::string content;
};

} // namespace detail

inline void compute_sequence_stats(ProteomeDB& db) {
    const uint32_t N = db.num_proteins;
    db.self_bits_full.resize(N);
    db.seed_mask_arena.assign(db.seq_arena.size(), 0);
    db.comp_bias_x4.assign(db.seq_arena.size(), 0);

    // Expected BLOSUM62 score of residue against Robinson-Robinson background (~ -0.95)
    static constexpr float BG_EXP[ALPHA_SIZE] = {
        -0.55f,-1.15f,-1.10f,-1.25f,-1.40f,-0.95f,-1.05f,-1.20f,-1.30f,-0.95f,
        -0.85f,-1.05f,-0.90f,-1.25f,-1.65f,-0.55f,-0.65f,-1.85f,-1.20f,-0.80f,
        -1.15f,-1.00f,-0.90f, 0.0f
    };

    #pragma omp parallel for schedule(static, 64)
    for (uint32_t pid = 0; pid < N; ++pid) {
        const uint64_t off = db.seq_offsets[pid];
        const uint8_t* s = db.seq_arena.data() + off;
        uint8_t* msk = db.seed_mask_arena.data() + off;
        int8_t* bias = db.comp_bias_x4.data() + off;
        const uint32_t len = db.seq_lengths[pid];

        int self_raw = 0;
        for (uint32_t i = 0; i < len; ++i) {
            self_raw += BLOSUM62[s[i]][s[i]];
        }
        db.self_bits_full[pid] = static_cast<float>(std::max(15.0, raw_to_bits(self_raw)));

        // Hauser-style windowed local amino-acid composition bias (half-window = 20)
        if (len >= 12) {
            for (uint32_t i = 0; i < len; ++i) {
                uint8_t a = s[i];
                if (a >= 22) { msk[i] = 1; continue; }
                uint32_t wb = (i > 20) ? (i - 20) : 0;
                uint32_t we = std::min(len, i + 21);
                int sum = 0;
                int cnt = 0;
                const int8_t* row = BLOSUM62[a];
                for (uint32_t j = wb; j < we; ++j) {
                    if (j == i) continue;
                    sum += row[s[j]];
                    ++cnt;
                }
                if (cnt > 0) {
                    float excess = (static_cast<float>(sum) / static_cast<float>(cnt)) - BG_EXP[a];
                    if (excess > 0.25f) {
                        int b4 = static_cast<int>( std::lround(std::min(6.0f, excess) * 4.0f) );
                        bias[i] = static_cast<int8_t>(b4);
                        // Mask k-mer seed start only in extreme homopolymer / low-entropy stretches
                        if (excess > 2.2f) msk[i] = 1;
                    }
                }
            }
        }
    }
}

inline ProteomeDB load_proteomes_tar(const std::string& tar_path) {
    FILE* fp = std::fopen(tar_path.c_str(), "rb");
    if (!fp) {
        throw std::runtime_error("Cannot open tar archive: " + tar_path);
    }
    std::vector<char> io_buf(4 * 1024 * 1024);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    std::vector<detail::RawGenomeData> raw_genomes;
    std::string pending_longname;
    std::string pending_pax_path;
    int64_t pending_pax_size = -1;

    unsigned char header[512];
    int zero_blocks = 0;

    while (std::fread(header, 1, 512, fp) == 512) {
        if (detail::is_zero_block(header)) {
            ++zero_blocks;
            if (zero_blocks >= 2) break;
            continue;
        }
        zero_blocks = 0;

        char typeflag = static_cast<char>(header[156]);
        uint64_t size = detail::parse_tar_size(header + 124);
        if (pending_pax_size >= 0 && typeflag != 'x' && typeflag != 'g' && typeflag != 'L') {
            size = static_cast<uint64_t>(pending_pax_size);
        }

        uint64_t padded_size = ((size + 511ULL) / 512ULL) * 512ULL;

        if (typeflag == 'L') {
            std::string buf(padded_size, '\0');
            if (padded_size > 0 && std::fread(buf.data(), 1, padded_size, fp) != padded_size) {
                std::fclose(fp);
                throw std::runtime_error("Truncated GNU longname in tar");
            }
            size_t actual_len = strnlen(buf.data(), size);
            pending_longname.assign(buf.data(), actual_len);
            continue;
        }

        if (typeflag == 'x' || typeflag == 'g') {
            std::string buf(padded_size, '\0');
            if (padded_size > 0 && std::fread(buf.data(), 1, padded_size, fp) != padded_size) {
                std::fclose(fp);
                throw std::runtime_error("Truncated PAX header in tar");
            }
            buf.resize(size);
            if (typeflag == 'x') {
                detail::parse_pax_overrides(buf, pending_pax_path, pending_pax_size);
            }
            continue;
        }

        std::string name;
        if (!pending_pax_path.empty()) {
            name = std::move(pending_pax_path);
            pending_pax_path.clear();
        } else if (!pending_longname.empty()) {
            name = std::move(pending_longname);
            pending_longname.clear();
        } else {
            size_t nlen = strnlen(reinterpret_cast<const char*>(header), 100);
            name.assign(reinterpret_cast<const char*>(header), nlen);
            if (std::memcmp(header + 257, "ustar", 5) == 0 && header[345] != 0) {
                size_t plen = strnlen(reinterpret_cast<const char*>(header + 345), 155);
                std::string prefix(reinterpret_cast<const char*>(header + 345), plen);
                name = prefix + "/" + name;
            }
        }
        pending_pax_size = -1;

        bool is_regular = (typeflag == '0' || typeflag == '\0');
        bool is_faa = (name.size() > 4 && name.compare(name.size() - 4, 4, ".faa") == 0);

        if (is_regular && is_faa) {
            detail::RawGenomeData gd;
            gd.name = std::move(name);
            gd.content.resize(size);
            if (size > 0 && std::fread(gd.content.data(), 1, size, fp) != size) {
                std::fclose(fp);
                throw std::runtime_error("Truncated FASTA member in tar");
            }
            uint64_t rem = padded_size - size;
            if (rem > 0) {
                char pad[512];
                if (std::fread(pad, 1, rem, fp) != rem) {
                    std::fclose(fp);
                    throw std::runtime_error("Truncated tar padding");
                }
            }
            raw_genomes.push_back(std::move(gd));
        } else {
            if (padded_size > 0) {
                if (std::fseek(fp, static_cast<long>(padded_size), SEEK_CUR) != 0) {
                    std::fclose(fp);
                    throw std::runtime_error("Failed seeking past non-faa tar member");
                }
            }
        }
    }
    std::fclose(fp);

    std::sort(raw_genomes.begin(), raw_genomes.end(),
              [](const detail::RawGenomeData& a, const detail::RawGenomeData& b) {
                  return a.name < b.name;
              });

    ProteomeDB db;
    db.num_genomes = static_cast<uint32_t>(raw_genomes.size());
    db.genome_names.reserve(db.num_genomes);
    db.genome_prot_begin.reserve(db.num_genomes + 1);
    db.id_offsets.push_back(0);

    size_t total_raw_bytes = 0;
    for (const auto& g : raw_genomes) total_raw_bytes += g.content.size();
    db.seq_arena.reserve(total_raw_bytes + 1024);
    db.id_arena.reserve(total_raw_bytes / 16 + 1024);

    for (uint32_t gid = 0; gid < db.num_genomes; ++gid) {
        db.genome_names.push_back(raw_genomes[gid].name);
        db.genome_prot_begin.push_back(db.num_proteins);

        const std::string& txt = raw_genomes[gid].content;
        const size_t n = txt.size();
        size_t pos = 0;

        while (pos < n) {
            while (pos < n && txt[pos] != '>') {
                size_t nl = txt.find('\n', pos);
                if (nl == std::string::npos) { pos = n; break; }
                pos = nl + 1;
            }
            if (pos >= n) break;
            ++pos;

            size_t header_end = txt.find('\n', pos);
            if (header_end == std::string::npos) header_end = n;

            size_t id_start = pos;
            while (id_start < header_end &&
                   (txt[id_start] == ' ' || txt[id_start] == '\t' || txt[id_start] == '\r')) {
                ++id_start;
            }
            size_t id_end = id_start;
            while (id_end < header_end &&
                   txt[id_end] != ' ' && txt[id_end] != '\t' && txt[id_end] != '\r' && txt[id_end] != '\n') {
                ++id_end;
            }
            if (id_end == id_start) {
                throw std::runtime_error("Empty FASTA protein ID in " + raw_genomes[gid].name);
            }

            db.id_arena.insert(db.id_arena.end(), txt.data() + id_start, txt.data() + id_end);
            db.id_offsets.push_back(db.id_arena.size());

            pos = (header_end < n) ? (header_end + 1) : n;

            uint64_t seq_start = db.seq_arena.size();
            while (pos < n && txt[pos] != '>') {
                size_t line_end = txt.find('\n', pos);
                if (line_end == std::string::npos) line_end = n;
                for (size_t i = pos; i < line_end; ++i) {
                    unsigned char c = static_cast<unsigned char>(txt[i]);
                    if (c <= ' ') continue;
                    if (c == '*') {
                        db.seq_arena.push_back(24); // temporary stop codon marker
                    } else {
                        db.seq_arena.push_back(AA_ENCODE[c]);
                    }
                }
                pos = (line_end < n) ? (line_end + 1) : n;
            }
            // Strip trailing stop codons '*', convert any internal '*' to X (22)
            while (db.seq_arena.size() > seq_start && db.seq_arena.back() == 24) {
                db.seq_arena.pop_back();
            }
            for (size_t i = seq_start; i < db.seq_arena.size(); ++i) {
                if (db.seq_arena[i] == 24) db.seq_arena[i] = 22;
            }

            uint32_t slen = static_cast<uint32_t>(db.seq_arena.size() - seq_start);
            db.total_aa += slen;
            db.seq_arena.push_back(23); // SENTINEL

            db.seq_offsets.push_back(seq_start);
            db.seq_lengths.push_back(slen);
            db.prot_genome.push_back(gid);
            ++db.num_proteins;
        }
        detail::RawGenomeData{}.content.swap(raw_genomes[gid].content);
    }
    db.genome_prot_begin.push_back(db.num_proteins);
    db.seq_arena.insert(db.seq_arena.end(), 64, 23);

    compute_sequence_stats(db);
    return db;
}

} // namespace chronoclade
