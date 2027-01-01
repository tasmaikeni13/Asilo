# Asilo Gen-1 NNUE — Architecture, Datasets, Training & Roadmap

> Complete reproducible technical report for **Asilo's** domain-native Rithmomachia NNUE ([`nnue/weights/gen1_nnue.rnnue`](../nnue/weights/gen1_nnue.rnnue), promoted from `gen1_v2_l020.rnnue`). Raw ablation logs live in [`nnue/ABLATION_LOG.md`](../nnue/ABLATION_LOG.md).

---

## 1. Why Chess HalfKP Fails on Rithmomachia

Standard chess NNUEs (HalfKP / HalfKAv2) rely on assumptions that break completely in Rithmomachia:

1. **Double chessboard (`8 × 16 = 128` squares) & no king:** HalfKP anchors every feature on a king square (`64 × 64` symmetry). Rithmomachia has no king and no horizontal rank-mirror symmetry between sides because White and Black hold *different* Boethian number sets.
2. **48 asymmetric pieces with twin duplicates:** Each side fields 24 pieces defined by `(color, shape, value)` (`PIECE_SPECS[0..47]` in `engine/src/tables.cpp` and `nnue/features.py`). Even within the same color there are **2 exact `(shape, value)` twin pairs** — two White Circles `C4` (`pid 1, 6`) and two Black Circles `C9` (`pid 24, 33`) — plus value-only cross-shape pairs (White `6, 25, 81`; Black `49`).
3. **Morphing Pyramids:** White `P91` (`pid 13`) is a 6-layer composite (`1² + 2² + 3² + 4² + 5² + 6² = 91`, 6-bit mask) and Black `P190` (`pid 43`) is a 5-layer composite (`4² + 5² + 6² + 7² + 8² = 190`, 5-bit mask). Peeling a layer mutates both the piece's face value and its legal movement shapes.
4. **Non-linear Common Victory thresholds:** `cap_bodies → 8` (`Victoria de Corpore`) and `cap_value → 500` (`Victoria de Bonis`) are absorbing race counters independent of remaining board pieces.
5. **Collinear Proper Victory geometry:** Instant victory triggers when 3 or 4 distinct-value pieces align along any rank, file, or diagonal inside the opponent's half forming an `AP`, `GP`, or `HP` progression.

---

## 2. Binary Formats

### 2.1 `.rbin` v1 Dataset Format (`engine/src/datagen.h`, `nnue/rbin_loader.py`)
Little-endian, naturally aligned, zero hidden padding. Total size = `64 + 72 × num_records`.

**64-byte Header (`<4sIIIQQQIHHI12s`):**
| Offset | Type | Field | Notes |
| --- | --- | --- | --- |
| `0..3` | `char[4]` | `magic` | `"RTHN"` |
| `4..7` | `u32` | `version` | `1` |
| `8..11` | `u32` | `record_size` | `72` |
| `12..15` | `u32` | `flags` | bit0: `score_stm_pov`; bits1..2: `eval_mode` (`0=orig, 1=tuned, 2=nnue, 3=other`); bit3: `scores_clamped` |
| `16..23` | `u64` | `num_records` | Total 72-byte records |
| `24..31` | `u64` | `num_games` | Distinct games |
| `32..39` | `u64` | `seed` | PRNG seed |
| `40..43` | `u32` | `nodes_per_move` | Search budget per ply |
| `44..45` | `u16` | `rand_plies_min` | Random opening lower bound |
| `46..47` | `u16` | `rand_plies_max` | Random opening upper bound |
| `48..51` | `u32` | `eval_tag` | FNV-1a tag of eval config/file |
| `52..63` | `u8[12]` | `reserved` | Zeroed |

**72-byte Record:**
| Offset | Type | Field | Notes |
| --- | --- | --- | --- |
| `0..3` | `u32` | `game_id` | Unique per game (`0..num_games-1`), remapped disjointly on shard merge |
| `4..5` | `u16` | `ply` | Game ply from startpos |
| `6` | `u8` | `stm` | `0 = WHITE`, `1 = BLACK` |
| `7` | `u8` | `outcome` | `0 = BLACK_WIN`, `1 = DRAW`, `2 = WHITE_WIN` (absolute White POV) |
| `8..9` | `i16` | `score_cp` | Search score clamped `[-30000, 30000]`, STM POV |
| `10` | `u8` | `win_kind` | `0=unknown, 1=proper_magna, 2=major, 3=excell, 4=de_corpore, 5=de_bonis, 6=stalemate, 7=rep, 8=quiet_clock, 9=adj_win, 10=adj_draw, 11=max_plies_draw` |
| `11` | `u8` | `pos_flags` | bit0 `best_is_cap`, bit1 `best_is_fly`, bit2 `imm_proper_win`, bit3 `in_random_opening`, bit4 `stm_stat_threat`, bit5 `opp_stat_threat`, bit6 `score_is_mate`, bit7 `pyr_damaged` |
| `12..59` | `u8[48]` | `sq[48]` | `0..127` on board, `255` captured (`PIECE_SPECS` order) |
| `60..61` | `u8, u8` | `w_pyr_mask`, `b_pyr_mask` | 6-bit White `P91` mask, 5-bit Black `P190` mask (`0` if captured) |
| `62..63` | `u8[2]` | `cap_bodies[2]` | `[WHITE, BLACK]` |
| `64..67` | `u16[2]` | `cap_value[2]` | `[WHITE, BLACK]` |
| `68` | `u8` | `quiet_clock` | `0..100` |
| `69..70` | `u8[2]` | `cap_digits[2]` | `[WHITE, BLACK]` (enables zero-loss RFN reconstruction) |
| `71` | `u8` | `pad` | `0` |

### 2.2 `.rnnue` v1 Weight Format & Quantization (`engine/src/nnue.h`, `nnue/export_rnnue.py`)
**64-byte Header (`<4sIIIHBBBBBBBBBBiiiI5I`):**
- `magic="RNNU"`, `version=1`, `feature_schema_ver=1`, `num_features` (`16,568` for Gen-1), `hidden_size` (`256`), `num_persp` (`2`), `persp_mode` (`2=dual_asym_shared`), `activation` (`0=CReLU, 1=SCReLU, 2=PairwiseMul`), `bucket_mode` (`0=none`), `num_buckets` (`1`), `pyr_mode` (`2=bits+sq`), `cnt_mode` (`2=therm+enemy_half`), `quiet_mode` (`0`), `flags` (bit0 `stm_out_split`, bit1 `has_ft_bias`), `hl_mode` (`1=half-line collinear occupancy`, 152 features), `qa` (`255`), `qb` (`64`), `scale_cp` (`450` for champion `gen1_nnue.rnnue`), `weight_sha256_head` (first 4 LE bytes of payload SHA-256), `reserved[5]`.

**Payload (C-order contiguous arrays):**
1. `ft_w_q`: `int16[num_features × H]` (`round(ft_w × QA)`, clamped `[-32000, 32000]`)
2. `ft_b_q`: `int16[H]` (`round(ft_b × QA)`, clamped `[-32000, 32000]`)
3. `out_w_q`: `int16[num_buckets × num_persp × out_dim_per_persp]` (`round(out_w × QB)`, clamped `[-127, 127]`, where `out_dim_per_persp = H/2` for `PairwiseMul` else `H`)
4. `out_b_q`: `int32[num_buckets]` (`round(out_b × QA × QB)`)

**Exact integer inference (`PairwiseMul`, matching `nnue/model.py` and `engine/src/nnue.cpp`):**
For each perspective (`stm`, `nstm`), clamp accumulator to `[0, QA]`, split into halves `a1 = [0..H/2)` and `a2 = [H/2..H)`, compute `tot = Σ (a1 · out_w_q) · a2`, then truncate toward zero:
`cp = trunc_div((tot + out_b_q · QA) · scale_cp, QA² · QB)`, clamped to `±(30000 - 256 - 10)`.
QAT clips `|out_w| ≤ 127/QB` so `|out_w_q| · QA ≤ 32767` (fits signed `int16` safely for AVX2 `_mm256_mullo_epi16`).

---

## 3. Verified Datasets & Empirical White-Advantage Observation

| Property | Stage A: `nnue/data/texel_v1.rbin` | Stage B: `nnue/data/gen1_v1.rbin` |
| --- | --- | --- |
| Purpose | Texel tuning of classical weights | Gen-1 NNUE ablations & training |
| Engine / eval | `classical_orig` | `classical_tuned` (`TEXEL_EVAL_PARAMS_V1`, `UseSE=false`) |
| Search / openings | `3,000` nodes/mv, `10T`, `6–10` rand plies, `ε=0.00` | `4,000` nodes/mv, `10T`, `6–10` rand plies, `ε=0.03` |
| Termination | Natural (0 adjudication, max 300 plies) | Natural (0 adjudication, max 300 plies) |
| Shards / time | Single file, `360.8 s` (`1,111.7 pos/s`, `4.45M` NPS) | 10 shards (`s00..s09`), `1,662.6 s` (`1,208.8 pos/s`, `4.80M` NPS) |
| File size / SHA-256 | `27.54 MiB` (`21b90c14c4a7...cb159`) | `138.00 MiB` (`66cb33f72e9a...e0e38`) |
| Games / records | `3,711` games / `401,125` pos (**0.00% dup**) | `28,297` games / `2,009,794` pos (**0.00% dup**) |
| Game WDL (W/D/B) | `2,093` (**56.4%**) / `37` (1.0%) / `1,581` (42.6%) | `18,891` (**66.8%**) / `1,083` (3.8%) / `8,323` (29.4%) |
| Win kinds (games) | `magna=3,535`, `major=14`, `excell=1`, `corp=122`, `bon=2`, `rep=23`, `qc=14` | `magna=26,516` (93.7%), `major=29`, `excell=8`, `corp=569` (2.0%), `bon=92`, `rep=225`, `qc=707`, `max_plies=151` |
| Strict game-ID split | `3,340 train / 371 val` (**0 overlap**) | `25,467 train / 2,830 val` (**0 game & 0 pos overlap**) |
| Integrity audit | 13/13 error counters `0`, `500/500` core spot-check PASS | 13/13 error counters `0`, `500/500` core spot-check PASS |

*(`gen1_v1.rbin` after filtering mates/`|score|>12000`: `1,729,208` train / `195,252` val positions.)*

> **Empirical White-win-rate note (NOT a mathematical proof):**
> White's win rate climbs consistently as engine strength grows under the canonical Boissière ruleset: **`56.4%`** in Stage A (`classical_orig`, 3k nodes) → **`66.8%`** in Stage B (`TEXEL_EVAL_PARAMS_V1`, 4k nodes) → **`~73–84%`** in shallow/mid-depth head-to-head matches (`73.9%` in `Texel` vs `Texel_AllOff`, `82–84%` in `gen1` vs `Texel`, `#70`; champion `l020` vs `Texel` at `mt=50`, `s7777` scored `90%` as White vs `25%` as Black). This is an **empirical observation at shallow/mid search depths** (not a proof that White wins with best play—deeper search, balanced opening books, and stronger Black defensive evals may shift it materially).

---

## 4. Texel Tuning (`nnue/texel_params.txt`)

Extracted `texel_v1.tbin` from Stage A (`349,177` train / `39,906` val non-mate positions, `3,340 / 371` games, `0` overlap) via `nnue/texel_extract.cpp` (exact C++ reconstruction verified at `mean_err=1.17 cp, max_err=4.85 cp`, `#59`).

- **Blended loss (`λ_wdl=0.5`, `K=1200.0`, `l2=1e-4`, `503.7 s`):**
  - Val blended BCE: `0.679264 → 0.658064`; Val WDL BCE: `0.716288 → 0.657884` (`texel_params.json`).
  - Val WDL AUC reported in `#59`: **`0.5725 → 0.6487` (`+0.0762`)**.
- **Playing strength (`verify=ON`, pure eval A/B on `P4_all_off`, `n=15k`):**
  - `seed=1563` (200g): **`182-0-18` (`+401.9 ± 84.6 Elo`, LOS `100.0%`)**
  - `seed=4242` (120g): **`114-0-6` (`+511.5 ± 179.6 Elo`, LOS `100.0%`)**
  - Combined 320g: **`296-0-24` (92.5%, `~+436 Elo`)**
  - Pure-WDL variant `texel_params_wdl.txt` vs `texel_params.txt` (120g): `25-0-95` (**`-231.9 ± 67.4 Elo`**), confirming blended targets outperform pure-WDL for classical tuning too.

---

## 5. Controlled 25-Config Architecture Ablations (`nnue/ABLATION_LOG.md`)

All 25 runs trained for `3` epochs (`batch=16384`, `K=900.0`, total runtime `1,470.4 s`) on `gen1_v1.rbin` with the same strict game-ID split (`0` overlap). Teacher `4,000`-node search val AUC = **`0.7410`**.

| Experiment | Schema | F | B | H | Act | λ | K | Cap | Val Loss | WDL BCE | Srch BCE | MAE (cp) | WDL AUC | AVX2 Ops | Time (s) |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anchor_das_p2_c2_hl1_H256_pw` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.62977 | 0.60311 | 0.65643 | 310.9 | 0.7663 | 253 | 65.3 |
| `persp_single_nostm` | `s_p2_c2_q0_hl1_b1` | 7,789 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.69197 | 0.69128 | 0.69266 | 503.4 | 0.5414 | 86 | 27.8 |
| `persp_single_stmsplit` | `s_stms_p2_c2_q0_hl1_b1` | 7,789 | 2 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63237 | 0.60855 | 0.65620 | 306.4 | 0.7601 | 86 | 26.2 |
| `persp_dual_asym_noshare` | `da_p2_c2_q0_hl1_b1` | 15,352 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63193 | 0.60633 | 0.65752 | 316.0 | 0.7626 | 173 | 52.3 |
| `pyr_none` | `das_p0_c2_q0_hl1_b1` | 13,730 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63036 | 0.60459 | 0.65613 | 308.7 | 0.7649 | 234 | 61.3 |
| `pyr_bits_only` | `das_p1_c2_q0_hl1_b1` | 13,752 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63002 | 0.60407 | 0.65597 | 306.7 | 0.7657 | 234 | 63.1 |
| `cnt_none` | `das_p2_c0_q0_hl1_b1` | 16,494 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63371 | 0.60559 | 0.66182 | 345.5 | 0.7620 | 237 | 53.5 |
| `cnt_therm_no_eh` | `das_p2_c1_q0_hl1_b1` | 16,556 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63008 | 0.60417 | 0.65598 | 306.8 | 0.7655 | 253 | 63.0 |
| `quiet_therm8` | `das_p2_c2_q1_hl1_b1` | 16,576 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.62998 | 0.60371 | 0.65624 | 309.4 | 0.7657 | 256 | 66.2 |
| `hl_none` | `das_p2_c2_q0_b1` | 16,416 | 1 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63020 | 0.60400 | 0.65640 | 311.0 | 0.7654 | 227 | 40.9 |
| `bucket_urgency4` | `das_p2_c2_q0_hl1_b4` | 16,568 | 4 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63073 | 0.60492 | 0.65653 | 312.4 | 0.7640 | 253 | 63.6 |
| `bucket_urgency8` | `das_p2_c2_q0_hl1_b8` | 16,568 | 8 | 256 | PairwiseMul | 0.50 | 900 | keep | 0.63113 | 0.60528 | 0.65697 | 313.3 | 0.7638 | 253 | 63.2 |
| `act_crelu` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | CReLU | 0.50 | 900 | keep | 0.63020 | 0.60409 | 0.65630 | 309.7 | 0.7657 | 253 | 64.8 |
| `act_screlu_H256` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | SCReLU | 0.50 | 900 | keep | 0.63020 | 0.60458 | 0.65582 | 304.6 | 0.7655 | 253 | 65.5 |
| `act_screlu_H128` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 128 | SCReLU | 0.50 | 900 | keep | 0.63081 | 0.60579 | 0.65582 | 304.2 | 0.7642 | 126 | 46.6 |
| `hidden_128_pw` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 128 | PairwiseMul | 0.50 | 900 | keep | 0.63091 | 0.60602 | 0.65581 | 304.6 | 0.7632 | 126 | 46.4 |
| `hidden_384_pw` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 384 | PairwiseMul | 0.50 | 900 | keep | 0.62981 | 0.60331 | 0.65631 | 310.0 | 0.7665 | 379 | 83.3 |
| `lam_0.00_search_only` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.00 | 900 | keep | 0.64294 | 0.63025 | 0.64294 | 151.0 | 0.7368 | 253 | 65.1 |
| `lam_0.25` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.25 | 900 | keep | 0.63848 | 0.61346 | 0.64682 | 211.3 | 0.7587 | 253 | 65.2 |
| `lam_0.75` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.75 | 900 | keep | 0.61619 | 0.59752 | 0.67222 | 426.9 | 0.7673 | 253 | 65.3 |
| `lam_1.00_wdl_only` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 1.00 | 900 | keep | 0.59752 | 0.59752 | 0.69396 | 549.9 | 0.7644 | 253 | 65.3 |
| `scale_k_400` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.50 | 400 | keep | 0.58585 | 0.60655 | 0.56514 | 256.9 | 0.7618 | 253 | 65.2 |
| `scale_k_800` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.50 | 800 | keep | 0.62455 | 0.60249 | 0.64660 | 290.5 | 0.7659 | 253 | 65.2 |
| `scale_k_1200` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.50 | 1200 | keep | 0.64050 | 0.60527 | 0.67572 | 386.5 | 0.7674 | 253 | 65.4 |
| `data_quiet_only` | `das_p2_c2_q0_hl1_b1` | 16,568 | 1 | 256 | PairwiseMul | 0.50 | 900 | drop | 0.62982 | 0.60321 | 0.65644 | 312.1 | 0.7661 | 253 | 60.6 |

**Key design takeaways:**
- **Dual asymmetric shared perspective (`das`)** (`0.7663` AUC) clearly beats unshared `da` (`0.7626`), single-STM-split (`0.7601`), and single-no-STM (`0.5414`).
- **Domain features all helped:** Pyramid bits+square (`p2`: `0.7663 > p1 0.7657 > p0 0.7649`), Common-Victory thermometer + enemy-half counts (`c2`: `0.7663 > c1 0.7655 > c0 0.7620`), and Rithmomachia-native **`hl_mode=1`** (152 O(1)-incremental collinear half-line occupancy features for ≥2 and ≥3 pieces per line, zero AP/GP/HP arithmetic: `0.7663 > hl0 0.7654`).
- **Buckets hurt at 2M positions** (`b1 0.7663 > b4 0.7640 > b8 0.7638`), likely from fragmenting rare high-urgency samples.
- **`PairwiseMul H=256`** tied `H=384` (`0.7663` vs `0.7665`) at 33% fewer SIMD ops and beat `CReLU` (`0.7657`), `SCReLU` (`0.7655`), and `H=128` (`0.7632`).

---

## 6. The Inverted-U `lambda_wdl` Discovery & Championship Validation

Pure validation WDL AUC/BCE favored `λ=0.75`, **but playing strength told the opposite story** (`#70`, `#75`, `#76`). Loss anatomy revealed why: the 3 shortest `λ=0.75` losses were flying-piece `Victoria Magna` mate-in-2 sequences where `Texel_Classical` recognized the AP/GP/HP triad race in leaf eval while `λ=0.75` NNUE lacked fine progression gradients. Distilling more Texel search signal (`λ=0.20, K=800, scale_cp=450, 6 epochs, WSD+EMA`) produced a textbook inverted-U curve:

| Checkpoint | `λ` | `K / scale_cp / ep` | Val WDL BCE | Val Srch BCE | Val AUC | `mt=50` vs Texel (`s1563`) | `mt=50` A=W / A=B | `n=15k` vs Texel (`s1563`) |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| `gen1_v2_l000` | `0.00` | `800 / 450 / 6` | `0.62981` | `0.63235` | `0.7365` | `-27.9 ± 38.5` (92-0-108) | `75% / 17%` | `-57.9 ± 37.5` (83-1-116) |
| `gen1_v2_l010` | `0.10` | `800 / 450 / 6` | `0.62185` | `0.63328` | `0.7467` | `-12.2 ± 36.3` (96-1-103) | `81% / 15%` | `-3.5 ± 36.8` (99-0-101) |
| **`gen1_v2_l020` (→ `gen1_nnue`)** | **`0.20`** | **`800 / 450 / 6`** | **`0.61597`** | **`0.63544`** | **`0.7545`** | **`+77.7 ± 40.1` (122-0-78, LOS 100%)** | **`90% / 32%`** | **`+52.5 ± 36.2` (115-0-85, LOS 99.8%)** |
| `gen1_v2_l035` | `0.35` | `800 / 450 / 4` | `0.60945` | `0.64038` | `0.7601` | `+56.1 ± 35.4` (116-0-84, LOS 99.9%) | `92% / 24%` | `+34.9 ± 34.5` (110-0-90, LOS 97.7%) |
| `gen1_v3_l035_e8` | `0.35` | `800 / 450 / 8` | `0.60925` | `0.64037` | `0.7605` | `+24.4 ± 32.6` (107-0-93, LOS 93.0%) | `85% / 22%` | — |
| `gen1_v2_l050` | `0.50` | `800 / 450 / 4` | `0.60550` | `0.64580` | `0.7631` | `+17.4 ± 29.6` (105-0-95, LOS 87.6%) | `90% / 15%` | — |
| `gen1_v1_l075` | `0.75` | `900 / 600 / 3` | `0.59981` | `0.67035` | `0.7647` | `-46.6 ± 30.5` (130-0-170, 300g) | `75% / 11%` | `-69.9 ± 28.4` (109-0-163, 272g) |

### Independent `seed=7777` Championship Replication (`verify=ON`, 0 errors across 1,340 games, `#76`)
| Opponent | Control | Games | W-D-L | Score | Elo ± 95% CI | LOS | A=W / A=B | Wall NPS A/B | Depth A/B | Prop / Corp / Bon / Rep |
| --- | --- | ---: | --- | ---: | --- | ---: | --- | --- | --- | --- |
| `Texel_Classical` | `mt=50` | 400 | **`229-0-171`** | 57.3% | **`+50.7 ± 26.3`** | **`99.99%`** | `90% / 25%` | `680k / 478k (+42%)` | `3.87 / 3.63` | `400 / 0 / 0 / 0` |
| `Texel_Classical` | `n=15k` | 300 | `153-0-147` | 51.0% | `+7.0 ± 32.5` | `66.3%` | `81% / 21%` | `648k / 475k (+36%)` | `3.36 / 3.35` | `298 / 2 / 0 / 0` |
| `Texel_Classical` | `d=4` | 200 | `102-1-97` | 51.3% | `+8.7 ± 44.0` | `65.2%` | `70% / 33%` | `657k / 469k (+40%)` | `3.89 / 3.89` | `197 / 2 / 0 / 1` |
| `P3_baseline` | `mt=50` | 120 | **`104-1-15`** | 87.1% | **`+331.5 ± 89.6`** | **`100.00%`** | `97% / 78%` | `746k / 497k (+50%)` | `3.91 / 3.81` | `107 / 12 / 0 / 0` |
| `P3_baseline` | `n=15k` | 120 | **`92-1-27`** | 77.1% | **`+210.7 ± 71.2`** | **`100.00%`** | `93% / 61%` | `713k / 479k (+49%)` | `3.35 / 3.45` | `102 / 17 / 0 / 0` |

- **Combined `s1563 + s7777` vs `Texel_Classical`:** `mt=50` **600g `351-0-249` (`+59.6 Elo`)**; `n=15k` **500g `268-0-232` (`+25.0 Elo`)**.
- **Tactical & Lazy SMP:** `33/33` (100.0%) on `tactical_suite.py`; `quiet_benchmark` **`1.77×` NPS vs P3** (`+54%` vs Texel, `+0.40` depth); Lazy SMP `1T → 8T` reaches **`d=8.80 (+0.80 ply)`** at **`7.45M NPS` (`5.48×`)**.

*(Training metadata for promoted `nnue/weights/gen1_nnue.rnnue`: best checkpoint epoch `4/6`, `used_ema=True`, `fused AdamW` with FT `wd=0` and head `wd=1e-2`, `lr=3e-4`, `batch=16384`, `seed=2029`, `elapsed=136.44 s`, `quant_stats`: `ft_w=[-84,85]`, `ft_b=[-3,9]`, `out_w=[-12,11]`, `out_b=[37,37]`.)*

---

## 7. Exact Parity Proofs

### Champion `gen1_nnue.rnnue` (`nnue/parity_sample.rpar`, `1,500` stratified val pos, 0 game overlap)
Strata: `982` `pyr_damaged`, `450` `near_de_bonis`, `607` `near_de_corpore`, `491` `high_quiet_clock` (`#77`, `nnue/weights/gen1_nnue.json`):
- **`exact_quant_match`:** **`1500/1500`** (`max_quant_diff = 0`)
- **`mean_abs_err_vs_float`:** **`11.101926 cp`** (`max_abs_err_vs_float = 44.810791 cp`)
- **`pearson_r`:** **`0.999904`**
- **`peak_acc`:** **`1157 / 32767`** (`acc_near_overflow = 0`)

### Independent Structural & SIMD Audits (`#65`, run on `gen1_v1_l075`, same engine kernel)
- **AVX2 vs SCALAR (`-mno-avx2 -DNO_AVX2`) bit-identity** across `2,000` positions (`8,000` bytes): **`bit_identical=True`** (`sha=1f32a321a03bce50`).
- **Incremental `AccStack` audit (`engine/tests/phase4_cpp_audit.cpp` on AVX2, SCALAR, Debug):** `14` edge cases (double-trigger Pyramid, peel-to-0, Siege on `S361`, multi-target fork, null move, `set_rfn`), **`6,373` incremental checks**, `878` null checks, `736` captures, `3,281` flies, `201` Pyramid captures — **100% `incremental == full`**.

---

## 8. Reproducible Linux Multi-Core Scaling & Future Work (Gen-2 → Gen-5)

On a multi-core Linux server (e.g., **36 cores, 128 GB RAM, 2× RTX 6000**), you can scale self-play data by `10–25×` and iterate generations directly:

### 8.1 Build, Checkpointed Datagen, Verify, Merge, Train, Export, Gate
```bash
# 1. Build Asilo on Linux (C++20, AVX2, LTO, NNUE + datagen enabled)
g++ -std=c++20 -O3 -march=native -flto=auto -DNDEBUG -pthread \
    -DRITH_HAS_NNUE -DRITH_HAS_DATAGEN engine/src/*.cpp -o engine/bin/asilo

# 2. Generate checkpointed .rbin shards using Gen-1 NNUE (e.g. 20 x 1M = 20M positions)
mkdir -p nnue/data/gen2_shards
for s in $(seq -w 0 19); do
    ./engine/bin/asilo --datagen \
        --out "nnue/data/gen2_shards/gen2_s${s}.rbin" \
        --positions 1000000 --nodes 8000 --threads 32 --hash 16 \
        --random-plies 6-10 --random-eps 0.03 --max-plies 300 \
        --seed "$((2027000000 + 10#${s}))" \
        --eval-mode nnue --eval-file nnue/weights/gen1_nnue.rnnue \
        --adjudicate-score 0 --adj-mate-plies 0 --draw-adj-score 0
    python3 engine/tools/verify_dataset.py "nnue/data/gen2_shards/gen2_s${s}.rbin" --core-sample 200
done

# 3. Merge shards with disjoint game_ids (preserves 64B header + 72B record invariants)
python3 - <<'PY'
import hashlib, json, struct
from pathlib import Path
import numpy as np
import sys; sys.path.insert(0, "nnue")
from rbin_loader import HEADER_FMT, HEADER_SIZE, RECORD_DTYPE, read_rbin_header

shards = sorted(Path("nnue/data/gen2_shards").glob("gen2_s*.rbin"))
out = Path("nnue/data/gen2_v1.rbin")
gid_off, total_rec, hdr0 = 0, 0, None
with out.open("wb") as f:
    f.write(b"\x00" * HEADER_SIZE)
    for sp in shards:
        h = read_rbin_header(sp)
        hdr0 = hdr0 or h
        recs = np.fromfile(sp, dtype=RECORD_DTYPE, offset=HEADER_SIZE)
        recs["game_id"] += np.uint32(gid_off)
        gid_off += int(recs["game_id"].max() - gid_off + 1) if len(recs) else 0
        recs.tofile(f)
        total_rec += len(recs)
    f.seek(0)
    f.write(struct.pack(
        HEADER_FMT, b"RTHN", 1, 72, hdr0["flags"], total_rec, gid_off,
        hdr0["seed"], hdr0["nodes_per_move"], hdr0["rand_plies_min"],
        hdr0["rand_plies_max"], hdr0["eval_tag"], b"\x00" * 12
    ))
sha = hashlib.sha256(out.read_bytes()).hexdigest()
out.with_suffix(".rbin.json").write_text(json.dumps({
    "format": "rbin_v1", "num_records": total_rec, "num_games": gid_off, "sha256": sha
}, indent=2))
print(f"Merged {len(shards)} shards -> {out}: {gid_off} games, {total_rec} records, sha256={sha}")
PY

# 4. Strict game-ID split + integrity report
python3 engine/tools/verify_dataset.py nnue/data/gen2_v1.rbin \
    --write-split nnue/data/gen2_v1.split.json --json-out nnue/data/gen2_v1.verify.json --core-sample 500

# 5. Train Gen-2 NNUE on GPU, export .rnnue + .rpar, verify parity, and gate via SPRT
python3 nnue/train.py --data nnue/data/gen2_v1.rbin --split-json nnue/data/gen2_v1.split.json \
    --persp-mode 2 --pyr-mode 2 --cnt-mode 2 --hl-mode 1 --bucket-mode 0 \
    --hidden 256 --act pairwise --epochs 6 --batch-size 16384 --lr 3e-4 \
    --lambda-wdl 0.25 --eval-scale-k 800 --scale-cp 450 --save-ckpt nnue/weights/gen2_cand.pt

python3 nnue/export_rnnue.py --ckpt nnue/weights/gen2_cand.pt --out nnue/weights/gen2_cand.rnnue \
    --data nnue/data/gen2_v1.rbin --split-json nnue/data/gen2_v1.split.json \
    --parity-out nnue/parity_gen2.rpar

./engine/bin/asilo --eval-file nnue/weights/gen2_cand.rnnue --nnue-parity nnue/parity_gen2.rpar

python3 engine/tools/arena.py --engine-a engine/bin/asilo --engine-b engine/bin/asilo \
    --opts-a EvalMode=nnue,EvalFile=nnue/weights/gen2_cand.rnnue \
    --opts-b EvalMode=nnue,EvalFile=nnue/weights/gen1_nnue.rnnue \
    --games 600 --movetime 50 --workers 16 --sprt 0 10 --sprt-mode penta
```

*(Note: verify `merge` script's `gid_off` accounting on your actual shard headers before running long jobs; for zero-bug scaling you can read `int(h["num_games"])` from each shard manifest or set `recs["game_id"] = np.searchsorted(np.unique(recs["game_id"]), recs["game_id"]).astype(np.uint32) + gid_off`.)*

### 8.2 Roadmap (Gen-2 → Gen-5, Books, EGTB & Verified Theory)
- **Gen-2 (Closing the Progression-Blindness Gap):**
  - Replace/augment coarse `HALF_LINES` occupancy (`hl_mode=1`) with **exact collinear AP/GP/HP 2-of-3 / 3-of-4 triad threat features** (and/or lightweight stationary-threat / hanging-piece flags), or test a **Gen-2 hybrid evaluator** blending `NNUE` positional/material judgment with exact `eval_progression_race()` tactical terms.
  - Generate `10–20M` positions at `8k–16k` nodes/move from Gen-1 NNUE and sweep `λ_wdl ∈ [0.20, 0.50]` (deeper teacher targets should steadily raise the optimal `λ_wdl`!).
- **Gen-3 (Scale & Deeper Heads):**
  - Upgrade to `H=384/512`, optional `L1` dense layer (matching Stockfish/Bullet multi-layer architectures), and re-test `bucket_urgency4/8` once rare endgame buckets hold millions of positions.
  - Train multi-generation loops across `2× RTX 6000` (e.g., `40–100M` positions total), gating every net with `--sprt 0 10 --sprt-mode penta` across equal time, equal nodes, and equal depth.
- **Gen-4 (Search, Time Control & Opening Diversity):**
  - Re-tune `UseSE`, `UseDangerOrder`, `UseThreatExt`, and LMR/RFP constants at deeper `movetime` (`250–1000ms`), and construct a **Zobrist-keyed opening book** (Polyglot-equivalent) to explore non-trivial Black defenses and test whether White's shallow-depth edge narrows.
- **Gen-5 (Endgame Tablebases — EGTB):**
  - Retrograde analysis over sparse **3–5 piece Proper/Common endings**, exploiting `8×16` file-mirror symmetry and monotonic `cap_bodies`/`cap_value` layers, to solve exact distance-to-win and eliminate late-game horizon blind spots.
- **Verified Rithmomachia Theory (MCP + `MultiPV` + Lazy SMP):**
  - Expose `asilo` via a lightweight **MCP server** wrapping `position rfn`, `Threads 8..32`, `MultiPV 3..8`, and `go depth` / `go infinite` + `stop`, letting human scholars and AI agents co-author **opening repertoires, Pyramid-sacrificing middlegame motifs, and exact Proper/Common endgame manuals** where every variation is machine-verified against `game/rithmomachia_core.py`.

---

## 9. Gen-2 NNUE (`nnue/weights/gen2_nnue.rnnue`, Asilo 2.0)

### 9.1 Dataset (`nnue/data/gen2_v1.rbin`)
- **Generated on 30-core college server** (`10 × 1M` checkpointed shards, `gen1_nnue.rnnue` teacher, `12,000` nodes/move, `random-plies 6-12`, `random-eps 0.04`, natural terminations `adj=0`, `9,005s = 2.50 hrs`, **`1,112.4 pos/s`**, **`12.83M` avg NPS**, **`115.54B` total search nodes**).
- **File:** `721,251,496` B, SHA-256 `3d642fc09513afc774d7a416dcebe9aa76bda00743530144f1cbd1f232ae76ac`.
- **Counts:** **`10,017,381`** records (`10,017,276` unique, `0.001%` dup) across **`203,051` games** (avg `49.3` plies/game).
- **Game WDL:** White **`162,551` (80.05%)** / Draw **`165` (0.08%)** / Black **`40,335` (19.86%)**.
- **Win kinds:** `proper_magna=201,416` (`99.19%`), `proper_major=373`, `proper_excell=37`, `de_corpore=683` (`0.34%`), `de_bonis=377` (`0.19%`), `repetition=141`, `quiet_clock=24`, `0` adjudicated, `0` errors.
- **Integrity & split:** All 13 error counters `0`, `500/500` `rithmomachia_core.py` spot-checks PASS, strict game-ID 90/10 split (`182,746` train / `20,305` val, `0` overlap; `8,422,788` train / `937,231` val after filtering mates/`|score|>12000`).

### 9.2 Controlled 4-Way Optimizer Benchmark (strict `2M` Gen-2 subset, `4` epochs, `seed=2030`)
Identical setup: `das_p2_c2_q0_hl1_b1`, `H=256`, `PairwiseMul`, `FT wd=0`, `head_wd=1e-2`, `WSD`, `EMA`, `lr=3e-4`, `B=16384`, `λ=0.20`, `K=800`.

| Optimizer | Best `val_loss` | `wdl_bce` | `srch_bce` | `mae_cp` | `auc` | s / epoch | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ademamix`** | **`0.61728`** | `0.53490` | **`0.63787`** | **`155.2`** | **`0.8317`** (`0.8323` ep3) | `21.7` | `87s` |
| `adamw` *(fused)* | `0.61742` | **`0.53452`** | `0.63815` | `158.5` | `0.8316` | **`21.2`** | `85s` |
| `sam_head` *(`ρ=0.05`)* | `0.61773` | `0.53558` | `0.63826` | `159.6` | `0.8303` | `40.0` | `160s` |
| `sam` *(`ρ=0.05`)* | `0.61993` | `0.54093` | `0.63968` | `172.3` | `0.8237` | `40.1` | `160s` |

### 9.3 Full `10M` Inverted-U `λ_wdl` Sweep (`AdEMAMix`, `K=800`, `scale_cp=450`)
| Model (`λ_wdl`) | Epochs | `val_auc` | `wdl_bce` | `srch_bce` | vs `gen2_ep1_l020` (`n=15k`, `200g`) | vs `gen2_ep1_l020` (`mt=50`, `200g`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `gen2_ep1_l020` (`0.20`) | 1 (of 6) | `0.8331` | `0.53479` | **`0.63781`** | *(baseline)* | *(baseline)* |
| **`gen2_l030` (`0.30`, champ)** | **2** | `0.8409` | `0.51981` | `0.64299` | **`115-0-85` (`+52.5 ± 37.5`, LOS `99.7%`)** | **`102-0-98` (`+7.0 ± 39.9`)** |
| `gen2_l050` (`0.50`) | 3 (best ep1) | `0.8495` | `0.49980` | `0.65798` | `98-0-102` (`-7.0 ± 44.4`) | `87-0-113` (`-45.4 ± 44.8`) |
| `gen2_l075` (`0.75`) | 3 (best ep1) | `0.8547` | `0.48007` | `0.69521` | `62-0-138` (`-139.0 ± 54.4`) | — |
| `gen2_l100` (`1.00`) | 3 (best ep1) | **`0.8552`** | **`0.47461`** | `0.76781` | `37-0-163` (`-257.6 ± 60.3`) | — |

### 9.4 Promoted Champion & Independent `seed=8888` Validation (`verify=ON`, `0` errors)
- **File:** `nnue/weights/gen2_nnue.rnnue` (`8,483,908` B, SHA-256 `e2720bf80fe0532aa5b8d817965285aa6a58c4b6dc9538bf451acecdf4a20e7c`, identical to `gen2_l030.rnnue`).
- **Parity (`nnue/parity_sample_gen2.rpar`, 1,500 stratified val pos):** **`1500/1500` exact**, `max_quant_diff=0`, `MAE=12.74 cp`, `max=39.05 cp`, **`pearson_r=0.999951`**, `peak_acc=5026/32767`, `acc_near_overflow=0`.
- **Matchups (`seed=8888`):**
  - vs `gen1_nnue` (`mt=50`, `228g`, **`H1 accepted`**): **`190-0-38` (`83.3%`, `+279.6 ± 57.4 Elo`, `LLR=+3.15`, `A=W 98.2%`, `A=B 68.4%`)**
  - vs `gen1_nnue` (`n=15k`, `228g`, **`H1 accepted`**): **`189-0-39` (`82.9%`, `+274.2 ± 56.5 Elo`, `LLR=+3.15`, `A=W 96.5%`, `A=B 69.3%`)**
  - vs `gen1_nnue` (`d=4`, `200g`): **`168-0-32` (`84.0%`, `+288.1 ± 60.5 Elo`, `LLR=+2.90`, `68 WW / 32 WL / 0 LL`)**
  - vs `Texel_Classical` (`mt=50`, `200g`): **`173-0-27` (`86.5%`, `+322.7 ± 70.3 Elo`, `+75%` wall NPS)**
  - vs `P3_baseline` (`mt=50`, `120g`): **`117-0-3` (`97.5%`, `+636.4 ± 348.8 Elo`, `A=W 100%`, `A=B 95%`, `+93%` wall NPS)**
- **Tactics (`250ms`, 38 pos):** **`33/33` (100.0%)**, `AvgD=6.63` (`+1.08 ply` vs Gen-1's `5.55`).
- **Empirical White-win-rate update:** In `gen2_v1.rbin` (Gen-1 `12k`), White won **`80.05%`** (`0.08%` draws); between nearly equal Gen-2 engines (`gen2_l030` vs `gen2_ep1_l020` at `mt=50`, `d≈4.6`), White dropped to **`73.0%` / Black `27.0%`** (`+7%` Black recovery!). Next: **Gen-3 (`15M` @ `25k` nodes on 30 cores, ~7–8 hrs)** with `~25%` replay from `gen2_v1.rbin`.

---

## 10. Gen-3 NNUE (`nnue/weights/gen3_nnue.rnnue`, Asilo 3.0)

### 10.1 Dataset (`nnue/data/gen3_v1.rbin`)
- **Generated on 30-core college server** (`15 × 1M` checkpointed shards, `gen2_nnue.rnnue` teacher, `25,000` nodes/move, `random-plies 6-14`, `random-eps 0.04`, natural terminations `adj=0`, `elapsed_seconds_sum=35,793.5s = 9.94 hrs` incl. shared-server dips on `s01–s03, s13–s14`, **`419.5 pos/s`**, **`9.77M` avg NPS**, **`349.80B` total search nodes**).
- **File:** `1,081,089,640` B, SHA-256 `98b8662d0a27eca6b345efd9b3af8d2c47c136d2df89710a9d9fea1121919a3f`.
- **Counts:** **`15,015,133`** records (`15,014,810` unique, `0.002%` dup) across **`509,479` games** (avg `29.47` records/game; saved ply mean `27.11`, max `205`).
- **Game WDL:** White **`351,230` (68.94%)** / Draw **`300` (0.06%)** / Black **`157,949` (31.00%)** (**`+11.14%` Black recovery** over Gen-2's `19.86%`!).
- **Win kinds:** `proper_magna=508,581` (`99.82%`), `proper_major=436`, `proper_excell=1`, `de_corpore=70`, `de_bonis=91`, `repetition=285`, `quiet_clock=15`, `0` adjudicated, `0` errors.
- **Flags:** `best_is_cap=779,505`, `best_is_fly=11,521,972`, `imm_proper_win=508,588`, `stm_stat_threat=1,037,026`, `opp_stat_threat=1,108,697`, `score_is_mate=2,284,933` (`15.2%`), `pyr_damaged=1,406,708` (`9.4%`).
- **Integrity & split:** All 13 error counters `0`, `500/500` `rithmomachia_core.py` spot-checks PASS, strict game-ID 90/10 split (`458,531` train / `50,948` val, `0` overlap; `11,461,025` train / `1,269,175` val after filtering mates/`|score|>12000`).

### 10.2 Controlled `λ_wdl`, Replay & Width Ablations (`AdEMAMix`, `K=800`, `scale_cp=450`, `2` ep, best=ep1)
All runs share `das_p2_c2_q0_hl1_b1` (`F=16,568`, `PairwiseMul`, `B=1`), `FT wd=0`, `head_wd=1e-2`, `WSD`, `EMA`, `lr=3e-4`, `B=16384`, evaluated on the pure `gen3_v1` held-out val split (`1,269,175` pos). Replay adds `+25%` (`2,865,256` pos) exclusively from `gen2_v1`'s **train** split (zero val leakage, preserving `3.5×` more `pyr_damaged`, `10×` more `de_corpore`, and `4×` more `de_bonis` signals).

| Run | `H` | `λ` | Replay | Params | `val_loss` | `wdl_bce` | `srch_bce` | `mae_cp` | `auc` | Time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gen3_l020` | 256 | 0.20 | — | 4.24M | `0.61766` | `0.55642` | **`0.63297`** | **`141.3`** | `0.8032` | `292s` |
| `gen3_l030` | 256 | 0.30 | — | 4.24M | `0.60966` | `0.54387` | `0.63785` | `201.6` | `0.8134` | `294s` |
| `gen3_l040` | 256 | 0.40 | — | 4.24M | `0.60012` | **`0.53306`** | `0.64483` | `266.0` | **`0.8207`** | `301s` |
| `gen3_r25_l030` | 256 | 0.30 | `+25%` | 4.24M | `0.60951` | `0.54605` | `0.63670` | `186.2` | `0.8133` | `418s` |
| `gen3_h384_l030` | 384 | 0.30 | — | 6.36M | `0.60940` | `0.54237` | `0.63812` | `205.2` | `0.8147` | `386s` |
| **`gen3_h384_r25_l030` (champ)** | **384** | **0.30** | **`+25%`** | **6.36M** | **`0.60928`** | `0.54349` | `0.63748` | `196.3` | `0.8147` | `472s` |

### 10.3 `λ` Sweep vs `gen2_nnue` & Equal-Gen-3 H2H (`verify=ON`, `0` errors)
- **vs `gen2_nnue` (`200g` each unless H1 stopped):**
  - `gen3_l020`: `mt=50` `172-1-27` (`+319.0 ± 65.7 Elo`, `LLR=+2.91`); `n=15k` `161-0-39` (`+246.3 ± 60.5`)
  - `gen3_l030`: `mt=50` `169-0-31` (`+294.6 ± 61.6 Elo`, `LLR=+2.90`); `n=15k` `163-1-36` (`+260.5 ± 60.5`)
  - `gen3_l040`: `mt=50` `165-1-34` (`+272.4 ± 60.2 Elo`, `LLR=+2.75`); `n=15k` `118-2-22` (`142g`, `+285.5 ± 73.3`, **`H1 accepted`**, `LLR=+3.85`)
- **Finalists H2H vs `gen3_l030` (`200g` each):**
  - `gen3_l020`: `mt=50` `94-0-106` (`-20.9 ± 37.4`); `n=15k` `95-0-105` (`-17.4 ± 38.0`)
  - `gen3_l040`: `mt=50` `96-2-102` (`-10.4 ± 41.6`); `n=15k` `105-1-94` (`+19.1 ± 36.2`)
  - `gen3_r25_l030`: `mt=50` `101-0-99` (`+3.5 ± 43.8`); `n=15k` `104-0-96` (`+13.9 ± 42.2`)
  - `gen3_h384_l030`: `mt=50` **`108-0-92` (`+27.9 ± 44.3`, LOS `89.3%`)**; `n=15k` **`112-0-88` (`+41.9 ± 39.6`, LOS `98.2%`)**
- **`gen3_h384_r25_l030` vs `gen3_h384_l030` (`200g` each):**
  - `mt=50` `99-1-100` (`-1.7 ± 40.0`, LOS `46.6%`); `n=15k` `101-1-98` (`+5.2 ± 39.4`, LOS `60.3%`)

### 10.4 Promoted Champion & Independent `seed=9999` Validation (`verify=ON`, `0` errors)
- **File:** `nnue/weights/gen3_nnue.rnnue` (`12,725,828` B, SHA-256 `f13dd33c92fbeda9fc34725631f4255f8eac2cdb5cee85095284c506948bb0c2`, identical to `gen3_h384_r25_l030.rnnue`).
- **Parity (`nnue/parity_sample_gen3.rpar`, 1,500 stratified val pos):** **`1500/1500` exact**, `max_quant_diff=0`, **`MAE=7.74 cp`**, `max=35.06 cp`, **`pearson_r=0.999956`**, `peak_acc=8233/32767`, `acc_near_overflow=0` (best float↔int16/int8 parity of all three generations).
- **Matchups (`seed=9999`, `978` games, `0` errors):**
  - vs `gen2_nnue` (`mt=50`, `238g`, **`H1 accepted`**): **`183-0-55` (`76.9%`, `+208.8 ± 47.2 Elo`, `LLR=+3.17`, `penta=[2,0,51,0,66]`, `A=W 94.1%`, `A=B 59.7%`, `W=67.2%`, `d=5.04/4.86`)**
  - vs `gen2_nnue` (`n=15k`, `200g`): **`159-1-40` (`79.8%`, `+238.1 ± 54.5 Elo`, `LLR=+2.74`, `penta=[1,0,38,1,60]`, `A=W 93.0%`, `A=B 66.5%`, `W=63.0%`, `d=4.12/3.99`)**
  - vs `gen2_nnue` (`d=4`, `200g`): **`155-1-44` (`77.8%`, `+217.3 ± 53.3 Elo`, `LLR=+2.64`, `penta=[2,0,40,1,57]`, `A=W 91.5%`, `A=B 64.0%`, `W=63.5%`, `d=3.70/3.79`)**
  - vs `gen1_nnue` (`mt=50`, `120g`): **`115-0-5` (`95.8%`, `+544.7 ± 218.0 Elo`, `A=W 100.0%`, `A=B 91.7%`, `W=54.2%`, `d=4.99/4.49`)**
  - vs `Texel_Classical` (`mt=50`, `120g`): **`114-0-6` (`95.0%`, `+511.5 ± 179.6 Elo`, `A=W 98.3%`, `A=B 91.7%`, `W=53.3%`, `d=4.78/3.96`, `+32%` NPS)**
  - vs `P3_baseline` (`mt=50`, `120g`): **`117-0-3` (`97.5%`, `+636.4 ± 348.8 Elo`, `A=W 96.7%`, `A=B 98.3%`, `W=49.2%`, `d=4.81/4.37`, `+36%` NPS, `Prop=117, Corp=3`)**
- **Tactics (`250ms`, 38 pos) — honest miss note:** `Gen3_1T` solved **`32/33` (`97.0%`)** vs `33/33` for Gen-1/Gen-2, missing **`pyr_w_peel_64_vs_16`** (`pyramid_tactics 3/4`). At `d=13` (`MultiPV 3`), Gen-3 ranks the expected safe peel `xf11@e12:M:16` #1 (`+2410 cp` vs `+2249`), while at `mt=250` and `d=14` (`MultiPV 3`) it flips by **`31 cp`** to `xd11@e12:M:64` (`+2319` vs `+2288`) in that sparse 6-piece OOD endgame (Common-Victory endings represent only `0.07%` of `gen3_v1` positions). On `quiet_benchmark`, Gen-3 hit **`+1.40 ply` deeper than Gen-2** and **`+1.20 ply` deeper than Gen-1**; Lazy SMP `1T → 8T` (`250ms`): `1.33M → 6.21M` wall NPS (**`4.67×`**).
- **Asilo 3.0 PGO build benchmarks (`asilo.exe`, 0 code warnings, 12 `.gcda` files):** `Perft(4) = 5,011,214` (`34 ms`, **`147.4M NPS`**); `bench 6 nnue` **`103,860` nodes / `75 ms` (`1.38M NPS`, `-44.1%` nodes vs Gen-2)**; `bench 8 nnue` **`477,991` nodes / `310 ms` (`1.54M NPS`, `-50.1%` nodes vs Gen-2, `4.3×` faster wall time vs P3)**; `bench 6 classical` `242,830` nodes / `279 ms` (`870k NPS`). Both AVX2 and scalar (`-NoAvx2`) + Debug builds verified **`1500/1500` exact** parity with `acc_near_overflow=0`.
- **Startpos `MultiPV 5` (`d=9`, `Threads=8`, `0` random plies):** Static `+790 cp`; consensus opening **`1. a1~b4 b15~c12`** (`+830 cp`, `468,646` nodes, `140 ms` — `3.2×` fewer nodes than Gen-2's `1,513,949`), matching Gen-2's #1 move. PV2 `g1~h4` (`+719`), PV3 `a2~b5` (`+715`), PV4 `b2~c5` (`+655`), PV5 `b2~a5` (`+609`).
- **White / Draw / Black evolution (nuanced picture!):**
  - Across all **`2,000` equal-Gen-3 H2H games** (`6–10` random opening plies, `mt=50` + `n=15k`), **White won `1,023` (`51.15%`) / Draw `5` (`0.25%`) / Black `972` (`48.60%`)** — nearly even!
  - **Caveat:** Those `2,000` games start from randomized openings (`6–10` plies), NOT the initial position. On the exact unrandomized startpos at `d=9`, `Asilo 3.0` still outputs **`+790 cp` static / `+830 cp` at `d=9`**. Whether `0`-rand perfect play truly balances or favors White remains open for **Gen-4/Gen-5** (recommended next: `~20M` @ `45k` nodes or exact 2-of-3 AP/GP/HP triad + hanging/Siege features, sparse-endgame replay, and a deep `0`-rand `MultiPV 5` opening gauntlet).

---

## 11. Asilo 3.5 — Exact Triad + Siege Features, `H=512`, `qb=256`, & Rare-CV Replay

### 11.1 Dataset Audit & Backward-Compatible Feature Expansion
- **Audit (`gen3_v1`/`gen2_v1`/`gen1_v1`, `21.6M` filtered train rows):** `0` positions have `<= 32` pieces anywhere across all three `.rbin` datasets; `gen2_v1` contains `11.4×` more `de_corpore` (`53,460` vs `4,703`) and `4.9×` more `de_bonis` (`23,771` vs `4,806`) than `gen3_v1`.
- **Header (`sizeof(Header)==64`, `RNNUE_VERSION==1` preserved):** Promoted `triad_mode` and `siege_mode` from `reserved[0]` bytes (`gen1/gen2/gen3` still load bit-identically with `0, 0`):
  - **`triad_mode=1` (`176` feats):** exact 2-of-3 AP/GP/HP half-line threats (`live` & `in_eh` × `38` lines × `2` sides), global prog-type thermometer (`9` × `2`), and 3-of-3 off-line enemy-half triads (`3` × `2`). Uses exact `piece_value()` (including damaged Pyramid sums) and duplicate-safe `scatter_add_` in PyTorch.
  - **`siege_mode=1` (`12` feats):** exact Siege (`>=1`, `>=2`, `val>=64`) and 1-away near-Siege flags per side.
  - **Training speedups:** CSR pad-stripping in `nnue/model.py` (`0.00e+00` diff, **`2.05×` faster / `2.2×` less VRAM** at `bs=16384`); `--qb 256` export override (`4×` finer output quantization at `0%` NPS cost); train-only `--rare-cv-mult`.

### 11.2 Controlled Ablations on Existing `gen3_v1` + `gen2_v1` (Pure `gen3_v1` Val: `1,269,175` pos)
All H2H matches run vs `gen3_nnue.rnnue` (`asilo_g35_chk.exe`, `--verify` ON, `0` errors; all nets passed `1500/1500` exact parity).

| Run | `H` | Feats | `ep` / `λ` / `cv` / `r` | `val_loss` | `auc` | `mt=50` | `n=15k` | Combined / Note |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `g35_h384_r74_qb256` | 384 | `16,568` | `2ep / 0.30 / 1 / 0.74` | `0.60986` | `0.8133` | `-10.4` (`200g`) | `-41.9` (`200g`) | Full `gen2_v1` replay hurts |
| `g35_h384_b4_r25_qb256` | 384 | `16,568` (`B=4`) | `2ep / 0.30 / 1 / 0.25` | `0.60939` | `0.8144` | `+24.4` (`200g`) | `-8.7` (`200g`) | Flat/mixed |
| `g35_h512_r25_qb256` | 512 | `16,568` | `2ep / 0.30 / 1 / 0.25` | `0.60938` | `0.8164` | `-17.4` (`400g`) | `+12.2` (`400g`) | `800g`: `-2.6 ± 18.3` |
| `g35_h384_1ep_r25` | 384 | `16,568` | `1ep / 0.30 / 1 / 0.25` | `0.60910` | `0.8141` | `-7.0` (`200g`) | `+7.0` (`200g`) | `1ep WSD` control |
| `g35_h384_tr1_r25` | 384 | `16,744` | `1ep / 0.30 / 1 / 0.25` | `0.60900` | `0.8143` | `-8.7` (`200g`) | `+10.4` (`200g`) | `+triad1` (`-3.6%` NPS) |
| `g35_h384_tr1_sg1_r25` | 384 | `16,756` | `1ep / 0.30 / 1 / 0.25` | `0.60901` | `0.8147` | `-3.5` (`200g`) | `+15.7` (`200g`) | `+siege1` |
| `g35_h384_tr1_sg1_cv4_r25` | 384 | `16,756` | `1ep / 0.30 / 4 / 0.25` | `0.60907` | `0.8146` | `-25.2` (`400g`) | `+6.1` (`400g`) | `800g`: `-9.6 ± 20.4` |
| `g35_h512_tr1_cv4_r25` | 512 | `16,744` | `1ep / 0.30 / 4 / 0.25` | `0.60899` | `0.8156` | `-18.3` (`400g`) | `-0.9` (`400g`) | `800g`: `-9.6 ± 18.9` (no `siege1`) |
| `g35_h512_tr1_sg1_cv4_r25` | 512 | `16,756` | `1ep / 0.30 / 4 / 0.25` | `0.60894` | `0.8156` | `+11.3` (`400g`) | `+20.0` (`400g`) | `800g`: **`+15.6 ± 18.5`** (`LOS 95.2%`) |
| **`g35_h512_tr1_sg1_cv4_l040` (champ)** | **512** | **`16,756`** | **`1ep / 0.40 / 4 / 0.25`** | **`0.59909`** (`λ=0.4`) | **`0.8232`** | **`+24.4` (`400g`)** | **`+44.5` (`400g`)** | **`800g`: `+34.4 ± 19.8` (`LOS 100.0%`)** |

### 11.3 Promoted Champion & Independent `seed=9998` Validation (`verify=ON`, `0` errors)
- **File:** `nnue/weights/gen3_5_nnue.rnnue` (`17,160,260` B, SHA-256 `d6c64aa63e78aa74c442bfb8fcb1421c116d83cec01a23522d59c41ab48cfb1d`, identical to `g35_h512_tr1_sg1_cv4_l040.rnnue`).
- **Parity (`nnue/parity_sample_gen3_5.rpar`, 1,500 stratified val pos):** AVX2 / SCALAR / Debug all **`1500/1500` exact**, `max_quant_diff=0`, **`MAE=6.80 cp`**, `max=28.26 cp`, **`pearson_r=0.999972`**, `peak_acc=5707/32767`, `acc_near_overflow=0`. Backward-compat check on `gen3_nnue.rnnue`: **`1500/1500` exact**. Incremental `AccStack` stress test: **`5,916/5,916` exact** (`112` captures, `480` null moves, `772` `depth_back=2`).
- **Independent `seed=9998` matchups (`asilo.exe` PGO, `0` errors):**
  - vs `gen3_nnue` (`n=15k`, `400g`): **`222-1-177` (`+39.2 ± 28.9 Elo`, `LOS 99.7%`, `A=W 55.8%`, `A=B 55.5%`)**; pooled `800g` (`s8303+s9998`): **`447-2-351` (`+41.9 ± 20.8`, `LOS 100.0%`)**
  - vs `gen3_nnue` (`d=4`, `200g`): **`108-1-91` (`+29.6 ± 39.9 Elo`, `LOS 92.9%`)**
  - vs `gen3_nnue` (`mt=50`, `400g`): `199-2-199` (`0.0 ± 27.0 Elo`); pooled `800g` (`s8303+s9998`): **`412-4-384` (`+12.2 ± 18.7`, `LOS 89.9%`)**; all **`1,800g`** vs Gen-3 pooled: **`967-7-826` (`+27.3 ± 13.2`, `LOS 100.0%`)**
  - vs `gen2_nnue` (`mt=50`, `200g`): **`170-0-30` (`+301.3 ± 65.9 Elo`, `LLR=+2.76`, `A=W 93.0%`, `A=B 77.0%`)**
  - vs `gen1_nnue` (`mt=50`, `120g`): **`116-0-4` (`+585.0 ± 318.3 Elo`)**
  - vs `Texel_Classical` (`mt=50`, `120g`): **`115-0-5` (`+544.7 ± 218.0 Elo`)**
- **Tactics & speed (`asilo.exe` PGO, 0 code warnings, 12 `.gcda` files):** **`33/33` (`100.0%`)** at `mt=250` for both `1T` and `8T` (**fixed `pyr_w_peel_64_vs_16`**; `quiet_bench` SMP `5.21×` NPS, `+0.20` depth). `bench 6 nnue`: **`73,195` nodes / `66 ms`** (`-29.5%` nodes vs Gen-3); `bench 8 nnue`: **`334,275` nodes / `271 ms`** (`-30.1%` nodes vs Gen-3); `bench 6 classical`: `242,830` nodes.
- **White / Draw / Black & opening balance findings:**
  - Equal Gen-3.5 vs Gen-3.5 (`2,000g`, `6–10` rand plies): **`41.00% W / 0.05% D / 58.95% B`** (`n=15k`: `39.20% / 0.00% / 60.80%`; `mt=50`: `42.80% / 0.10% / 57.10%`). Breakdown by opening-ply parity reveals a large first-searcher tempo effect: **even plies (`6,8,10`, W to move, `1,222g`) = `49.43% W / 0.08% D / 50.49% B`**, vs **odd plies (`7,9`, B to move, `778g`) = `27.76% W / 72.24% B`**.
  - Clean `0`-rand `startpos` self-play (`d=4..6`, `n=25k..200k`, `1T`): **`4 W / 3 B`** (every White win = `GP`, every Black win = `AP`). Across `20` top engine opening lines (`5 W × 4 B`): `n=50k` **`10 W / 10 B`**, `n=150k` **`11 W / 9 B`** (**`21 W / 0 D / 19 B`** combined).
  - `0`-rand `startpos` eval (`8T`, `MultiPV 5`): `+843 cp` static, `+807 cp` at `d=9` (`a2~b5`), **`+622 cp` at `d=14` (`g3~h5`, down `-61 cp` from Gen-3's `+683 cp`)** — reflecting inherited White-skew from `gen2_v1`/`gen3_v1` labels. Gen-4 datagen from `gen3_5_nnue` is the key step to break that feedback loop.
