# ChronoClade (`v0.1.0`)

`ChronoClade` is a self-contained C++20 multi-genome root-level orthogroup inference engine for protein sequences on CPU. It streams uncompressed proteome `.tar` archives directly into memory without disk unpacking, performs two-stage reduced-alphabet spaced-seed homology search with AVX2 striped Smith-Waterman alignment and local compositional bias correction, normalizes similarity for sequence length, alignment coverage, and species-pair divergence, and partitions homologous gene families into root-level orthogroups via Neighbor-Joining gene-tree/species-tree reconciliation and bottom-up witness-LCA pre-root duplication pruning.

## Algorithm

### Two-stage spaced-seed homology search and SIMD Smith-Waterman alignment

1. **Alphabet encoding and windowed compositional bias adjustment**:
   Proteins are encoded into a 24-symbol numeric alphabet (`ARNDCQEGHILKMFPSTWYV`, `B`, `Z`, `X`, and an alignment boundary sentinel) in contiguous arena buffers (`src/matrices.hpp`, `src/tar_fasta.hpp`). Trailing stop codons (`*`) are stripped while internal `*` symbols map to `X`. For each sequence, `ChronoClade` precomputes its full-length self-alignment bitscore (`BLOSUM62`) and a local amino-acid compositional bias profile over a sliding 41-residue window (`[i - 20, i + 20]`), measuring excess self-window score relative to Robinson-Robinson background expectations. Extreme homopolymer/low-entropy positions (`excess > 2.2` raw points/residue) are masked from initiating k-mer seeds, and post-alignment scores over strongly biased spans (`avg_excess > 0.9`) receive a proportional compositional adjustment to suppress coiled-coil and homopolymer false positives while leaving globular domains untouched.

2. **Two-stage complementary spaced seeds and L3-resident presence filtering**:
   To achieve both high throughput on conserved homologs and high recall on rapidly evolving orthologs (`20-28%` identity), `ChronoClade` executes a two-stage search (`src/search.hpp`):
   - **Stage 1 (Fast primary search)**: Indexes three complementary spaced seeds over a frequency-balanced 12-letter reduced alphabet (`BALANCED_12`: `{A}`, `{S,T}`, `{C}`, `{D,N,B}`, `{E,Q,Z}`, `{F,Y,W}`, `{G}`, `{H}`, `{I,V}`, `{L,M}`, `{K,R}`, `{P}`, where maximum class frequency is `~14.5%` and $\sum p_c^2 \approx 0.098$). For datasets with $\le 1.2 \times 10^7$ indexed residues, weight-7 patterns (`1110101011`, `11010110011`, `10110010111`) are indexed; above $1.2 \times 10^7$ residues, parity-stepped (`step = 2` target, `step = 1` query) weight-8 patterns (`11101010111`, `110101100111`, `1011010010111`) are used together with a 32 MiB L3-cache-resident presence bitset (`filter_bits`) to skip empty DRAM bucket probes. Each seed table (`TaggedSeedTable`) uses power-of-two bucket addressing (`offsets`) and packs a 16-bit exact upper hash tag, 28-bit target protein index, and 20-bit residue coordinate into a single 64-bit entry (`entries`).
   - **Stage 2 (Targeted remote-homology rescue)**: Connected components from Stage 1 (`bits >= 35`) whose distinct genome count is below `min(5, max(2, (G + 1) / 2))` send up to 2 longest representatives as rescue queries against an index of up to 3 diverse representatives per Stage-1 component, built using broader 10-letter (`REDUCED_10`, unifying `{I,L,V,M}`, `{A,S,T}`, `{F,Y,W}`) and 11-letter (`REDUCED_11`) spaced seeds of weight 6 ($\le 8 \times 10^6$ AA) or weight 7 ($> 8 \times 10^6$ AA).

3. **Diagonal ungapped prefiltering, AVX2 striped Smith-Waterman, and coordinate refinement**:
   During seed probing (`src/align.hpp`, `src/search.hpp`), each candidate target tracks total seed count, rolling same-diagonal confirmation (`|diag_2 - diag_1| <= 32` at distinct query positions), and highest-scoring ungapped X-drop extension (`ungapped_extend`, `xdrop = 20`). Candidates passing the diagonal/ungapped prefilter are aligned under `BLOSUM62` with affine gap penalties (`gap_open = 11, gap_extend = 1`, first gap residue cost `12`):
   - High-scoring ungapped anchors (`ug >= 72`) run adaptive banded affine Smith-Waterman (`banded_sw`, `half_band = 36`) with forward and reverse passes; if the optimal alignment stays strictly inside the band interior (`|diag - center_diag| <= half_band - 4`) and reaches `raw >= 95`, its score and exact boundaries `(q_beg, q_end, t_beg, t_end)` are accepted directly.
   - Otherwise, `fast_sw_score` executes runtime-dispatched 32-lane unsigned 8-bit Farrar striped AVX2 Smith-Waterman (`sw_score8_avx2`, reusable per-query profile biased by `+16`), overflowing to 16-lane signed 16-bit AVX2 Smith-Waterman (`sw_score16_avx2`) when `score >= 238`, and falling back to 32-bit scalar Smith-Waterman (`exact_coords_sw`) for scores $\ge 32,000$, sequences $> 8,000$ residues, or CPUs without AVX2. Pairs passing the database-calibrated Karlin-Altschul E-value gate ($\lambda = 0.267, K = 0.041$, requiring $B \ge 30.0$, $E_{\text{genome}} = L_{\min} Z_{\text{genome}} 2^{-B} \le 4 \times 10^{-3}$, and $E_{\text{db}} = L_{\min} Z_{\text{total}} 2^{-B} \le 6 \times 10^{-2}$) then obtain exact alignment spans `(q_span, t_span)` and aligned-window self-scores via `banded_sw` or `exact_coords_sw`.

### Score, length, coverage, and divergence normalization

Raw alignment bitscores scale linearly with alignment length and vary systematically with inter-species evolutionary distance, causing naive thresholds to fuse long multi-domain proteins, penalize truncated gene fragments, and split Asymmetric/rate-accelerated clade duplicates. `ChronoClade` computes three complementary normalized quantities for every retained homologous pair `(u, v)` (`src/orthogroup.hpp`):

1. **Length- and species-pair-normalized orthology score ($S_{\text{norm}}$)**:
   Initial cross-genome Reciprocal Best Normalized Hits (RBNHs) are identified using length-normalized bitscore $B_{uv} / \sqrt{L_u L_v}$ subject to coverage/length-ratio consistency (`cov_short >= 0.45` or `min(L_u, L_v) / max(L_u, L_v) >= 0.55`). For every genome pair $(g_1, g_2)$, the median RBNH score $M_{g_1 g_2}$ over alignments with `cov_long >= 0.50` defines the species-pair divergence scale. Rescaling $S_{\text{norm}}(u, v) = (B_{uv} / \sqrt{L_u L_v}) / M_{g_u g_v}$ places orthologous hits across closely related sister taxa and deep basal taxa onto a uniform `~1.0` scale. Any putative RBNH falling below `0.25 * max(S_max(u), S_max(v))` after species normalization—or bridging two multi-edge neighborhoods (`deg >= 3`, `bits < 75`) that already share $\ge 2$ genomes while sharing zero common protein neighbors—is pruned as a reciprocal-loss collision.

2. **Local and global self-bitscore conservation ratios ($r_{\text{local}}, r_{\text{global}}$) and Gamma-Scoredist evolutionary distance**:
   Let $B_{uu}^{\text{loc}}, B_{vv}^{\text{loc}}$ be the exact `BLOSUM62` self-bitscores over the aligned intervals `[q_beg, q_end)` and `[t_beg, t_end)`, and $B_{uu}^{\text{full}}, B_{vv}^{\text{full}}$ be the full-protein self-bitscores:
   $$r_{\text{local}}(u, v) = \min\!\left(1,\; \frac{2 B_{uv}}{B_{uu}^{\text{loc}} + B_{vv}^{\text{loc}}}\right), \qquad r_{\text{global}}(u, v) = \min\!\left(1,\; \frac{2 B_{uv}}{B_{uu}^{\text{full}} + B_{vv}^{\text{full}}}\right).$$
   To avoid long-branch attraction from distance saturation at high divergence, conservation ratio $r \in [0.02, 1]$ is mapped to an additive evolutionary distance blending logarithmic Scoredist and Gamma rate-variation ($\alpha = 1.8$):
   $$d(r) = -\frac{1}{2}\ln(r) + \frac{\alpha}{2}\left(r^{-1/\alpha} - 1\right).$$

3. **Truncated gene fragments versus distinct multi-species domain architectures**:
   For each protein $u$, `comp_rbnh_cnt[u]` counts its comparable-length RBNHs (`max(L_u, L_v) <= 1.6 * min(L_u, L_v)`). A protein with `comp_rbnh_cnt[u] == 0` whose highest-bitscore hit $v_{\text{top}}$ satisfies $L_u < 0.68 \, L_{v_{\text{top}}}$, `cov_short >= 0.70`, and $r_{\text{local}} \ge 0.48 \, R_{g_u g_v}$ (where $R_{g_u g_v}$ is the median RBNH $r_{\text{global}}$ between $g_u$ and $g_v$) is classified as a split/truncated fragment (`is_fragment`), held out of backbone tree construction so it cannot depress full-length RBNH thresholds or create chimeric bridges, and grafted post-partitioning onto its highest species-adjusted $r_{\text{local}}$ host. Conversely, when two proteins both have established multi-species architectures (`comp_rbnh_cnt >= 2`) with incompatible lengths (`min(L_u, L_v) / max(L_u, L_v) < 0.62`), non-RBNH domain-sharing links are blocked and full-length $r_{\text{global}}$ is enforced so single-domain families (`A`) do not chain into multi-domain families (`A+B`).

### Phylogenetic orthogroup partitioning

1. **Species tree reconstruction and rate-outlier-resilient rooting**:
   From the median RBNH evolutionary distances $\delta(g_1, g_2)$, `ChronoClade` builds an unrooted Neighbor-Joining species tree and roots it via `robust_species_root`, which caps nested whole-proteome clock-outlier terminal branches ($\bar{d}_i > 1.25 \, \text{median}(\bar{d})$ with asymmetric parent subtree depths $D_1 > 1.8 D_2$) before midpoint rooting, and precomputes an $O(1)$ species-clade LCA table (`SpeciesTreeContext`) plus the 40th-percentile cross-root species divergence $D_{\text{root}}$.

2. **Homologous component extraction, Neighbor-Joining gene trees, and duplication-loss rooting**:
   Non-fragment proteins are grouped into connected homologous superfamilies using validated RBNHs and domain-safe high-coverage hits. Components exceeding 180 proteins are iteratively subdivided by raising the non-RBNH $r_{\text{global}}$ floor while preserving all RBNH edges (and collapsing within-genome $>0.75$ tandem duplicates when needed) so every phylogenetic subproblem has bounded size $m \le 240$. On each component, `ChronoClade` completes missing pairwise entries via shortest-path closure, constructs an $O(m^2)$ Neighbor-Joining gene tree (`build_nj_tree`), and evaluates candidate root branches under Zmasek-Eddy duplication-loss reconciliation (`3.0 * dups + 1.0 * losses + 0.05 * height_imbalance - 0.25 * root_dup_symmetry`).

3. **Bottom-up witness-LCA pre-root duplication pruning and LBA orphan rescue**:
   Rather than top-down stopping (which fails if a single aberrant leaf attaches at the root), `prune_bottom_up` traverses the reconciled gene tree in post-order. At each internal node with uncut child leaf sets $(A_L, A_R)$ and duplicate-bearing witness species overlap $\Omega = \mathcal{S}(A_L) \cap \mathcal{S}(A_R)$, the node is cut as a pre-root out-paralog duplication if:
   - $\text{LCA}_{T_S}(\Omega) = R_S$ with $|\Omega| \ge 2$ (duplicate copies exist on both basal sides of the species root), or
   - $G = 2$, $|\Omega| = 1$, and mean cross-clade distance exceeds $1.6 \, D_{\text{root}}$, or
   - $\text{LCA}_{T_S}(\Omega)$ lies at depth 1 below $R_S$ (basal outgroup lost a copy), $|\Omega| \ge \max(3, \lfloor(G+1)/3\rfloor)$, and median same-species paralog distance exceeds $1.12 \, D_{\text{root}}$.
   Post-root clade duplications (such as whole-genome duplications confined to a proper subclade $C \subsetneq \mathcal{G}$, where $\Omega \subseteq C$ has $\text{LCA}_{T_S}(\Omega) \neq R_S$) remain intact in a single root-level orthogroup even under asymmetric rate acceleration. If long-branch attraction inside a multi-paralog superfamily isolates a narrow clade-restricted subgroup (`sub_ogs`), it is re-attached to the root-spanning orthogroup in that superfamily minimizing out-of-clade evolutionary distance (`best_d < 3.2`).

### Scaling strategy for hundreds of genomes

For datasets with $G \le 56$ genomes and $N \le 300,000$ proteins, `ChronoClade` runs direct full-dataset inference. When $G > 56$ or $N > 300,000$, `ChronoClade` switches automatically to a linear-scaling **Core-and-Assign** pipeline:
1. **Proteome FracMinHash sketching and $k$-center Core selection**: Each genome's proteome is sketched using bottom-2048 hashes of `REDUCED_11` 7-mers (`compute_proteome_sketch_distances`). Deterministic furthest-point sampling (`select_core_genomes`), initialized with the diameter pair of genomes so the global root split $R_S$ is preserved, selects $K_{\text{core}} = 48$ maximally diverse Core genomes.
2. **Core orthogroup inference and medoid indexing**: Full two-stage search and phylogenetic reconciliation run on the 48 Core genomes. Up to 5 full-length medoid sequences across distinct genomes are selected from each Core orthogroup (`medoid_pids`).
3. **Two-stage non-core assignment and residual clustering**: Proteins from the remaining $G - 48$ genomes are queried against the Core medoid index (fast primary pass followed by high-sensitivity rescue for unmatched proteins) and assigned to their highest-scoring compatible Core orthogroup. Unassigned proteins (lineage-specific gene families absent from all 48 Core genomes) undergo a dedicated two-stage search and phylogenetic clustering pass anchored to the Core's global $D_{\text{root}}$. All bitsets (`SpeciesMask`) store up to 256 genomes inline on the stack and switch automatically to heap storage above 256 genomes.

### GPU usage and determinism

No GPU is used; `ChronoClade` executes entirely on CPU (`execution_profiles`: `cpu` / `protein`). Multi-threading is controlled strictly by OpenMP (`omp_set_num_threads(threads)`, `omp_set_dynamic(0)`, `omp_set_max_active_levels(1)`). Every parallel phase writes per-query results and sorts/deduplicates deterministically by canonical `(u, v)` indices and lexicographical `protein_id`, producing bit-for-bit identical `<out.tsv>` files across thread counts.

## Workflow

- **Inputs**:
  1. `<proteomes.tar>`: flat uncompressed POSIX/ustar/PAX/GNU `.tar` archive of regular `*.faa` FASTA files (one file per genome, globally unique whitespace-free first-token protein IDs).
  2. `<out.tsv>`: output file path.
  3. `<threads>`: maximum CPU thread count.
- **Pipeline stages and source files**:
  1. **Build step (`orthologs/build.sh`)**: Compiles `orthologs/src/main.cpp` with `g++ -std=c++20 -O3 -pthread -fopenmp` into `orthologs/chronoclade_engine`.
  2. **Runtime wrapper (`orthologs/run.sh`)**: Validates CLI arguments, sets `OMP_NUM_THREADS`, `OMP_DYNAMIC=FALSE`, and `OMP_MAX_ACTIVE_LEVELS=1`, builds the binary if absent, and `exec`s `chronoclade_engine`.
  3. **Archive streaming and sequence statistics (`orthologs/src/matrices.hpp`, `orthologs/src/tar_fasta.hpp`)**: Streams 512-byte `.tar` blocks (handling `ustar` prefixes, PAX `x`/`g` overrides, and GNU `L` longnames), sorts genomes lexicographically by member filename, encodes amino acids, and computes full self-bitscores and windowed compositional bias profiles in parallel.
  4. **Homology search and local alignment (`orthologs/src/align.hpp`, `orthologs/src/search.hpp`)**: Runs proteome sketching (when $G > 56$ or $N > 300,000$), builds `TaggedSeedTable` spaced-seed indices, performs ungapped X-drop filtering plus runtime-dispatched AVX2 striped (`sw_score8_avx2`, `sw_score16_avx2`) and banded/exact Smith-Waterman alignment, applies E-value and compositional filters, and emits sorted `HitRecord` edges.
  5. **Normalization, reconciliation, and partitioning (`orthologs/src/orthogroup.hpp`)**: Fits species-pair RBNH scales and distances, isolates truncated gene fragments, reconstructs the rooted species tree, extracts domain-safe and bridge-guarded homologous components, infers Neighbor-Joining gene trees with duplication-loss root reconciliation, prunes pre-root duplications bottom-up, rescues LBA clade orphans, attaches fragments, and executes Core-and-Assign + residual clustering when $G > 56$ or $N > 300,000$.
  6. **Partition verification and output formatting (`orthologs/src/main.cpp`)**: Verifies that every input protein `[0..N-1]` appears in exactly one orthogroup, sorts protein IDs within each group lexicographically, orders groups by descending size then lexicographical first `protein_id`, and writes headerless two-column `OG%07zu\t<protein_id>\n` records to `<out.tsv>`.
- **Metadata**: `orthologs/tool.json` declares `{"name": "ChronoClade", "version": "0.1.0"}` and the `cpu`/`protein` execution profile.

## References

1. Karlin S, Altschul SF (1990). Methods for assessing the statistical significance of molecular sequence features by using general scoring schemes. *Proceedings of the National Academy of Sciences*, 87(6):2264-2268.
2. Altschul SF, Madden TL, Schäffer AA, Zhang J, Zhang Z, Miller W, Lipman DJ (1997). Gapped BLAST and PSI-BLAST: a new generation of protein database search programs. *Nucleic Acids Research*, 25(17):3389-3402.
3. Zmasek CM, Eddy SR (2001). A simple algorithm to infer gene duplication and speciation events on a gene tree. *Bioinformatics*, 17(9):821-828.
4. Sonnhammer ELL, Hollich V (2005). Scoredist: A simple and robust protein sequence distance estimator. *BMC Bioinformatics*, 6:108.
5. Farrar M (2007). Striped Smith-Waterman speeds database searches six times over other SIMD implementations. *Bioinformatics*, 23(2):156-161.
6. Buchfink B, Xie C, Huson DH (2015). Fast and sensitive protein alignment using DIAMOND. *Nature Methods*, 12(1):59-60.
7. Emms DM, Kelly S (2015). OrthoFinder: solving fundamental biases in whole genome comparisons dramatically improves orthogroup inference accuracy. *Genome Biology*, 16:157.
8. Hauser M, Steinegger M, Söding J (2016). MMseqs software suite for fast and deep clustering and searching of large protein sequence sets. *Bioinformatics*, 32(9):1323-1330.
9. Emms DM, Kelly S (2019). OrthoFinder: phylogenetic orthology inference for comparative genomics. *Genome Biology*, 20:238.
10. Derelle R, Philippe H, Colbourne JK (2020). Broccoli: Combining Phylogenetic and Network Analyses for Orthology Assignment. *Molecular Biology and Evolution*, 37(11):3389-3396.

## Development results

All accuracy and runtime measurements below were executed on the supplied read-only development dataset `../dev/mini` (`6` genomes, `626` proteins, `313,880` residues, `100` curated root-level reference orthogroups including post-root clade duplications, multi-paralog superfamilies, divergent ~23%-identity families, and truncated gene fragments) on an AMD EPYC 7543 environment (`8` allocated CPU threads, `64 GiB` RAM, GCC `15.3.0`, Python `3.12.14`).

### Exact build, execution, and self-scoring commands

```sh
rm -rf _clean_eval && cp -r orthologs _clean_eval
./_clean_eval/build.sh
/usr/bin/time -f "t8: wall=%es user=%Us sys=%Ss rss=%MKB" ./_clean_eval/run.sh ../dev/mini/proteomes.tar _eval_mini_t8.tsv 8
/usr/bin/time -f "t4: wall=%es user=%Us sys=%Ss rss=%MKB" ./_clean_eval/run.sh ../dev/mini/proteomes.tar _eval_mini_t4.tsv 4
/usr/bin/time -f "t2: wall=%es user=%Us sys=%Ss rss=%MKB" ./_clean_eval/run.sh ../dev/mini/proteomes.tar _eval_mini_t2.tsv 2
/usr/bin/time -f "t1: wall=%es user=%Us sys=%Ss rss=%MKB" ./_clean_eval/run.sh ../dev/mini/proteomes.tar _eval_mini_t1.tsv 1
sha256sum _eval_mini_t1.tsv _eval_mini_t2.tsv _eval_mini_t4.tsv _eval_mini_t8.tsv
python3 - <<'PY'
import runpy, json
from pathlib import Path

score_run = runpy.run_path("../score.py")["score_run"]
dev = Path("../dev/mini")
print(json.dumps(score_run(dev, Path("_eval_mini_t8.tsv"), dev, None), indent=2))
PY
```

### Iterative development progression on `../dev/mini` (`8` threads)

| Iteration | Key algorithmic change | `weighted_pair_f1` | Precision | Recall | Exact families | Split / Fused | Wall time | Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` baseline | Weight-6 reduced-11 seeds + single-linkage RBNH (`bits / sqrt(L_u L_v)`) | `0.9203` | `0.8996` | `0.9420` | `85 / 100` | `11 / 4` | `0.70 s` | `36.8 MB` |
| `v0.3` phylogenetic | Fragment isolation + Scoredist-Gamma NJ + DL root reconciliation + witness-LCA pruning | `1.0000` | `1.0000` | `1.0000` | `100 / 100` | `0 / 0` | `0.49 s` | `47.7 MB` |
| `v0.1.0` (`ChronoClade` final) | Two-stage `BALANCED_12`/`REDUCED_10` seeds + 32-lane `uint8` AVX2 SW + bottom-up pruning + E-value & bridge guards | `1.0000` | `1.0000` | `1.0000` | `100 / 100` | `0 / 0` | `0.13 s` | `30.9 MB` |

Official `score_run` output on `../dev/mini` (`_eval_mini_t8.tsv`):
- `weighted_pair_f1`: `1.0` (`weighted_tp = 313.0`, `weighted_fp = 0.0`, `weighted_fn = 0.0`)
- `weighted_pair_precision`: `1.0`
- `weighted_pair_recall`: `1.0`
- `predicted_groups`: `100`, `reference_families_scored`: `100`, `reference_families_exact`: `100`

### Thread scaling and determinism on `../dev/mini`

| Threads | Wall time (`s`) | User CPU (`s`) | Sys CPU (`s`) | Peak RSS (`KB`) | Output SHA-256 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `1` | `0.64` | `0.62` | `0.01` | `20,724` | `d80a24552a833d7def38209bec0613ab38cd8a7fd1e686dfe55c131e36da09a8` |
| `2` | `0.35` | `0.66` | `0.01` | `22,520` | `d80a24552a833d7def38209bec0613ab38cd8a7fd1e686dfe55c131e36da09a8` |
| `4` | `0.20` | `0.69` | `0.01` | `29,664` | `d80a24552a833d7def38209bec0613ab38cd8a7fd1e686dfe55c131e36da09a8` |
| `8` | `0.13` | `0.78` | `0.01` | `30,884` | `d80a24552a833d7def38209bec0613ab38cd8a7fd1e686dfe55c131e36da09a8` |

### Sub-panel root-preservation ablations derived from `../dev/mini`

Sub-archives were constructed from subsets of `../dev/mini/proteomes.tar` whose last common ancestor remains identical to the root of `../dev/mini` and scored with `score()` from `../score.py` (`8` threads):
- `5sp_no_t01` (`taxon02..taxon06`, basal outgroup `taxon01` removed, `N = 542`): `weighted_pair_f1 = 1.000000` (`Prec = 1.000000`, `Rec = 1.000000`, `100 / 100` exact families).
- `5sp_no_t06` (`taxon01..taxon05`, sister `taxon06` removed leaving single-genome ohnologs in `taxon05`, `N = 495`): `weighted_pair_f1 = 0.997976` (`Prec = 1.000000`, `Rec = 0.995960`, `99 / 100` exact families).
- `3sp_t01_04_05` (`taxon01, taxon04, taxon05`, `N = 304`): `weighted_pair_f1 = 0.996656` (`Prec = 1.000000`, `Rec = 0.993333`, `95 / 96` exact families).
- `2sp_t01_05` (`taxon01, taxon05`, pairwise root orthology + single-species ohnologs, `N = 216`): `weighted_pair_f1 = 0.994949` (`Prec = 1.000000`, `Rec = 0.989950`, `82 / 83` exact families).

### Unmeasured scenarios

- **Hidden benchmark datasets and real full-proteome / multi-hundred-genome biological sets**: Not measured on real external data because `../dev/mini` is the only supplied development dataset in the workspace (the Core-and-Assign `G > 56` and weight-8 `> 12M` AA code paths were verified locally for memory safety and determinism, while real biological multi-hundred-genome accuracy was not measured on supplied truth).
- **Direct runtime and accuracy comparisons against OrthoFinder, Proteinortho, Broccoli, SonicParanoid, OrthoHMM, DIAMOND DeepClust, and MMseqs2 Linclust**: Not measured locally because third-party bioinformatics programs are neither installed in the sandbox nor permitted to be invoked.
- **GPU execution**: Not measured because `ChronoClade` is a CPU-only tool and no GPU was allocated in this development session.

## Limits

- **Supported modalities**: `ChronoClade` supports protein FASTA inputs on CPU (`device: "cpu"`, `sequence_type: "protein"`). Nucleotide sequences and GPU execution are not supported.
- **Very short peptides**: Stage-1 and Stage-2 spaced seeds span `8` to `13` amino acids; input sequences shorter than `8` residues cannot initiate seed hits and are emitted as singleton orthogroups.
- **Complete reciprocal ancient gene loss**: If an ancient pre-root duplication underwent strict reciprocal loss such that zero input genomes retain both paralog copies and their divergence matches normal cross-root speciation distance, tree topology and distance calibration cannot distinguish pseudo-orthologs from true single-copy orthologs without external outgroups.
- **Core-and-Assign approximation for $G > 56$**: When $G > 56$ or $N > 300,000$, orthogroups present in the 48 Core genomes are represented by up to 5 medoids during assignment; extremely divergent non-core clades or multi-paralog families completely absent from all 48 Core genomes rely on the residual clustering pass anchored to the Core root distance $D_{\text{root}}$.
- **Ultra-long sequences and non-AVX2 CPUs**: Sequences longer than `8,000` residues (up to `1,048,575` indexed residues) or non-x86-64/non-AVX2 CPUs fall back from SIMD striped Smith-Waterman to portable 32-bit scalar Smith-Waterman, increasing alignment time on giant proteins.
