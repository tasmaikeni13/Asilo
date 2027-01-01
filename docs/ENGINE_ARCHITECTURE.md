# Asilo (3.5) — C++20 & NNUE Engine Architecture

> Stockfish-inspired hybrid **classical + domain-native NNUE** C++20 engine implementing the canonical ruleset in [`docs/RULESET.md`](RULESET.md) and lossless notation contract in [`docs/NOTATION.md`](NOTATION.md). See [`docs/NNUE.md`](NNUE.md) for binary dataset/weight specs, ablations, Texel tuning, and parity proofs.

---

## 1. Core Engineering Philosophy

Rithmomachia differs structurally from chess in four ways that drive every representation, search, and evaluation decision:

1. **Double-chessboard geometry (`8 × 16 = 128` squares):** Fits exactly in two `uint64_t` words (`lo` = White camp ranks `1..8`, `hi` = Black camp ranks `9..16`). Checking "is this piece inside the opponent's half?" is a single word read.
2. **Non-displacement & multi-target captures:** Meeting, Assault, Eruption, Ambuscade, and Siege all leave attackers on their origin squares; a single normal move can trigger multiple simultaneous captures and discovered orthogonal captures; Pyramids expose both a total value and individual layer values.
3. **High-stakes asymmetric Common Victories:** Capturing a single `S361` provides `72%` of `Victoria de Bonis` (`500`). Losing a piece doesn't just lose material linearly—it accelerates the opponent convexly toward an instant win.
4. **Spatial-arithmetic Proper Victory races:** Aligning 3 or 4 collinear distinct-value pieces inside the enemy half (`AP`, `GP`, or `HP`) wins immediately regardless of material balance.

---

## 2. Data Structures & Low-Level Representation

### 128-bit Bitboard (`struct Bitboard { uint64_t lo, hi; }`)
- Bitwise `AND`, `OR`, `XOR`, `NOT` compile to two register instructions.
- `popcount()` uses two hardware `POPCNT` instructions; `lsb()` / `msb()` / `pop_lsb()` use `TZCNT` / `BSR` (`_BitScanForward64` / `_BitScanReverse64` on MSVC).
- **Branchless orthogonal ray queries:** Precomputed `NORTH_MASK[128]`, `SOUTH_MASK[128]`, `EAST_MASK[128]`, `WEST_MASK[128]`. The first blocker on any ray is `lsb(occ & mask)` (N/E) or `msb(occ & mask)` (S/W), yielding the exact intervening empty count `d` in O(1) with zero loops.

### Position, Single-Pass Cached `MoveEffect`s & Incremental `StateInfo` Stack
- `int8_t board[128]` storing `piece_id` (`0..47`) or `-1`.
- `Bitboard occ_color[2]`, `Bitboard occ_all`, `Bitboard by_shape[2][3]` (effective shape occupancy: a Pyramid sets bits for every distinct shape remaining in its layers).
- `uint8_t piece_mask[48]` (6-bit White `P91` mask, 5-bit Black `P190` mask; `0` for non-Pyramids).
- `int8_t enemy_half_count[2]` (O(1) early-out for Proper Victory checks).
- **Single-pass cached `MoveEffect`s:** Capture effects discovered during move generation/preview are reused directly instead of recomputed across move ordering and `make_move`.
- `StateInfo` stack (zero heap allocation inside search) holding Zobrist hash, quiet clock, `plies_from_null`, `ply`, capture tallies (`bodies`, `value`, `digits`), outcome, `prev` pointer, and up to `MAX_CAPTURES_PER_MOVE = 24` `CaptureUndo` entries per move (`MAX_MOVES = 640`).
- **Atomic, strict `set_rfn()`** parses into a temporary `Position`/`StateInfo` and commits only on full validation (rejects malformed fields, extra tokens, duplicate Pyramid layers such as `P8[4.4]`, and non-`std` RFN mode codes).
- **Null-move & repetition safety:** `make_null_move()` increments `no_capture_plies`, resets `plies_from_null = 0`, and flags the 100-ply quiet-clock draw when reached; `repetition_count()` bounds backward scanning to `min(no_capture_plies, plies_from_null)`.
- **Bit-identical Zobrist hashing** shared with `game/rithmomachia_core.py` (`splitmix64` seeded with `0x524954484D4F4D41`).

### Compact 32-bit `Move`
| Bits | Field | Range |
| --- | --- | --- |
| `0..6` | `from_sq` | `0..127` (`127` sentinel for stationary Siege) |
| `7..13` | `to_sq` | `0..127` |
| `14..15` | `action` | `MOVE (0)`, `FLY (1)`, `CAPTURE (2)` |
| `16..18` | `cap_kind` | `NONE (0)`, `M (1)`, `A (2)`, `E (3)`, `B (4)`, `S (5)` |
| `19..25` | `attacker2_sq` | `0..127` (for stationary Ambuscade) |
| `26..31` | `layer_idx` | `0` = whole piece/Pyramid; `1..6` = layer index + 1 |

---

## 3. Search Architecture (Asilo 1.0)

### Core Search & Parallelism
- **Iterative Deepening** with **Aspiration Windows** and **PVS** (win-distance scoring `WIN_SCORE - ply`).
- **Lockless XOR-Keyed Clustered TT (`engine/src/tt.h`):**
  - `TTSlot` is two 64-bit atomics (`w0`, `w1`, `static_assert(sizeof(TTSlot) == 16)` and `is_always_lock_free`).
  - `w1` packs `best_move (32) | score (i16) | eval (i16)`; `w0` stores `(tag48 | depth (i8) | flag (2) | gen (6)) ^ w1`. Any torn read corrupts `tag48` with probability `1 - 2⁻⁴⁸`.
  - `TTCluster` holds 4 slots per exact 64-byte cache line; `prefetch()` emits `__builtin_prefetch` (`_mm_prefetch` on MSVC) to hide memory latency.
  - `apply_config()` clears the TT and heuristics whenever any `SearchConfig` field changes, keeping preset switches (`tt_pvs <-> pruning <-> full`) bit-deterministic against fresh instances.
- **Lazy SMP (`Threads 1..64`):** Shared lockless TT, `RootSnapshot` deep-copying the `StateInfo` history tail per worker for repetition safety, and per-worker lazy incremental `nnue::AccStack` (zero locking).
- **`MultiPV` (`1..32`)** and **non-blocking `stop` / `go infinite` / `ponderhit`** protocol loop for interactive analysis and MCP-assisted theory exploration.
- **Staged Move Ordering (`MovePicker`):** TT move → stationary & capturing normal moves (with optional `UseCapHist` capture history) → Killers (2/ply) & Countermove → quiet normal & flying moves (History Gravity + enemy-half advancement).
- **Quiescence Search:** Captures with stand-pat, 1-ply Proper Victory detection (`find_immediate_proper_win()`), exact-curve delta pruning (disabled near Common Victory thresholds, on Pyramid hits, or at win bounds), and a lazy `opp_threat` guard so defensive captures relieving major threats are never dropped.
- **Selective Pruning & Reductions:** Tactical safety gates (`proper_danger`, `common_danger`, `near_quiet_draw`), **RFP** (`depth <= 5`), **NMP** (with verification at `depth >= 9`), **Razoring** (`depth <= 2`), **LMP** (`depth <= 3`), logarithmic **LMR** (protecting enemy-half progression entries), **IIR** (`depth >= 4`), plus **ProbCut** (`UseProbCut = true`).

### Controlled 9/9 Phase 4 Search Bisection (Root Cause of Regression Fixed)
Tested against `rith_engine_p3.exe` (`nodes=15,000`, `120` games each; `mt50` `160` games; `--workers 8 --seed 1563`, `#31`):

| Config Toggle | W-D-L | Score | Elo ± 95% CI | LOS | Penta `[LL,LD,0.5,WD,WW]` | Default in Asilo 1.0 |
| --- | --- | ---: | --- | ---: | --- | --- |
| `01_all_off_vs_p3_n15k` | `59-2-59` | 50.0% | `0.0 ± 0.0` | 50.0% | `[0,0,60,0,0]` | Baseline parity proof |
| `02_all_off_vs_p3_mt50` | `74-2-84` | 46.9% | `-21.7 ± 51.1` | 20.0% | `[20,1,43,1,15]` | — |
| `03_only_DangerOrder` | `52-4-64` | 45.0% | **`-34.9 ± 53.5`** | 9.7% | `[13,3,35,1,8]` | **OFF** |
| `04_only_ThreatExt` | `57-2-61` | 48.3% | `-11.6 ± 22.6` | 15.7% | `[3,0,56,0,1]` | **OFF** |
| `05_only_ContHist` | `57-2-61` | 48.3% | `-11.6 ± 53.0` | 33.3% | `[11,2,37,0,10]` | **OFF** |
| `06_only_CutLMR` | `51-1-68` | 42.9% | **`-49.5 ± 58.5`** | 4.5% | `[17,1,33,0,9]` | **OFF** |
| `07_only_CapHist` | `62-2-56` | 52.5% | **`+17.4 ± 49.7`** | 75.5% | `[8,0,41,0,11]` | **ON** |
| `08_only_ProbCut` | `60-2-58` | 50.8% | **`+5.8 ± 25.4`** | 67.3% | `[2,0,55,0,3]` | **ON** |
| `09_only_SE` | `61-3-56` | 52.1% | `+14.5 ± 38.1` | 77.3% | `[4,1,48,0,7]` | **OFF** (see note) |

> **Why `UseSE` is OFF by default:** When stacked with `TEXEL_EVAL_PARAMS_V1` in `#35`, `SE+ProbCut+CapHist` vs `AllOff` measured `99-1-100` (**`-1.7 ± 26.6 Elo`** at `nodes=15k`), and on `tactical_suite.py` (`movetime=250ms`) both hit `33/33`, while `UseSE=false` reached **`+0.56` ply deeper** (`6.11` vs `5.55`). All 7 flags remain toggleable via UCI `setoption` and CLI `--no-*` for future long-TC tuning.

---

## 4. Dual Evaluation: Auto-Loaded Gen-1 NNUE + Texel-Tuned Classical

### Default: Domain-Native NNUE (`nnue/weights/gen3_5_nnue.rnnue`, fallback `gen3` → `gen2` → `gen1`)
- On startup, `asilo` resolves **`gen3_5_nnue.rnnue` → `gen3_nnue.rnnue` → `gen2_nnue.rnnue` → `gen1_nnue.rnnue`** (under `nnue/weights/`, relative to CWD or the executable's parent directory) and defaults to `EvalMode=nnue` when present. *(Initial Asilo 1.0 baseline numbers below were measured on `gen1_nnue.rnnue`; see [`docs/NNUE.md`](NNUE.md) Sections 9–11 for Gen-2, Gen-3, and Gen-3.5 updates.)*
- If the `.rnnue` file is missing, `asilo` **gracefully falls back** to `EvalMode=classical` (`TEXEL_EVAL_PARAMS_V1`) without error.
- Architecture: `das_p2_c2_q0_hl1_b1`, `F=16,568`, `H=256`, **`PairwiseMul`**, `B=1`, `4,241,921` params, **AVX2 int16/int32 SIMD** with bit-identical `-DNO_AVX2` scalar fallback and lazy incremental `AccStack` updates (including O(1) incremental `HALF_LINES` collinear occupancy counters `hl_cnt[2][38]`). See [`docs/NNUE.md`](NNUE.md).

### Classical Fallback & Teacher: `TEXEL_EVAL_PARAMS_V1` (`engine/src/eval_params.h`)
The exact Phase 3 heuristic snapshot is preserved untouched as `ORIG_EVAL_PARAMS` (`EvalMode=classical_orig`). Active classical weights (`TEXEL_EVAL_PARAMS_V1`, trained on Stage A `texel_v1.rbin` with `λ=0.5, K=1200`) produced **`+401.9 ± 84.6 Elo` (`seed=1563`) / `+511.5 ± 179.6 Elo` (`seed=4242`)** over `classical_orig`. Key parameter shifts:

| Parameter | `ORIG_EVAL_PARAMS` | `TEXEL_EVAL_PARAMS_V1` | Interpretation |
| --- | ---: | ---: | --- |
| `body_score[1..7]` | `140, 300, 490, 720, 1000, 1380, 1950` | `29, 60, 120, 200, 300, 495, 661` | Compressed Common-Victory curve prevents over-chasing early bodies vs Proper threats |
| `goods_lin_x100` / `goods_quad_num` | `300 / 100` | `20 / 63` | Strongly reduces linear goods bias while keeping convex endgame urgency |
| `circle / triangle / square / ws153` | `60 / 90 / 105 / 150` | `10 / 44 / 104 / 360` | Elevates `W S153` and Squares relative to low-utility Circles |
| `eh_base` | `46` | `145` | **3.2×** stronger reward for establishing pieces in the enemy half |
| `triad_ap / gp / hp (ext, mid)` | `(240,260) / (220,230) / (200,210)` | `(277,330) / (222,465) / (270,279)` | Doubles GP-middle value; `triad_pair_cap` raised `360 → 735` |
| `siege_penalty` | `220` | `377` | Stricter Siege safety |
| `hang_def_max_pct / sec_pct` | `25 / 50` | `0 / 6` | Avoids over-penalizing passive defending positions |
| `tempo` | `18` | `23` | Slightly higher initiative bonus |

*(Startpos static eval in final `asilo.exe`: `classical_orig` = `+27 cp`, `TEXEL_EVAL_PARAMS_V1` = `+227 cp`, `gen1_nnue` = `+345 cp`; these reflect the empirical White initiative observed at shallow/mid depth in [`docs/NNUE.md`](NNUE.md).)*

---

## 5. CLI Flags & UCI Options

### Key CLI Flags (`engine/src/main.cpp`)
- `--perft [d]` — perft node count & NPS from startpos
- `--bench [d] [preset]` — 6-position benchmark (`baseline`, `tt_pvs`, `pruning`, `full`, `classical`, `classical_orig`, `nnue`)
- `--eval-mode <classical|classical_orig|nnue|material>`, `--eval-file <path.rnnue>`, `--eval-params <path.txt>`
- `--threads <1..64>`, `--hash <1..4096>`, `--multipv <1..32>`
- `--nnue-parity <path.rpar>` — quantized parity & overflow audit against PyTorch reference
- `--eval-dump [startpos|<rfn>]`, `--dump-params`, `--no-se` / `--no-probcut` / `--no-threat-ext` / `--no-cap-hist` / `--no-cont-hist` / `--no-cut-lmr` / `--no-danger-order`
- `--datagen ...` — multi-threaded checkpointed `.rbin v1` self-play generator (`engine/src/datagen.cpp`)

### UCI Options (`engine/src/protocol.cpp`)
- `Preset` (`baseline | tt_pvs | pruning | full`, default `full`)
- `Hash` (`1..4096` MB, default `32`), `Threads` (`1..64`, default `1`), `MultiPV` (`1..32`, default `1`)
- `EvalMode` (`classical | classical_orig | nnue | material`, default `nnue`), `UseNNUE` (bool, default `true`), `EvalFile` (default `nnue/weights/gen3_nnue.rnnue`), `EvalParamsFile` (default `<empty>`)
- Search toggles: `UseSE` (`false`), `UseProbCut` (`true`), `UseThreatExt` (`false`), `UseCapHist` (`true`), `UseContHist` (`false`), `UseCutLMR` (`false`), `UseDangerOrder` (`false`)
- `Clear Hash` (button), plus `go infinite`, non-blocking `stop`, `ponderhit`, `state`, and `perft`.

---

## 6. Verification, Throughput & Playing-Strength Benchmarks

> All numbers below are measured directly from Release/PGO builds (`#22`, `#31`, `#33`, `#35`, `#65`, `#75`, `#76`, `#77`, and final `asilo.exe` `#83`). Build script `engine/build.ps1 -Config PGO` uses WinLibs GCC `-O3 -march=native -flto=auto -DNDEBUG -fprofile-generate/-use` (static linking against only `KERNEL32.dll` + 12 `api-ms-win-crt-*.dll`).

### 6.1 Correctness & Differential Audits
- `game/tests/test_rules.py`: **31/31 OK** (`0.437s`).
- `engine/tests/cross_validate.py`: **100% PASS** — custom edge cases (double-trigger Pyramid tie-break, Discovered Assault, Pyramid peel-to-0 / shape loss / opponent Proper Win, Corner Siege, Assault `d=14`, `Excellentissima (2,9,16,72)`, `Major (4,6,8,9)`, stalemate, 3-fold repetition, 100-ply clock), 5/5 `server.py` presets, strict RFN rejection (`P8[4.4]` + non-`std` modes), `Perft(1)=47`, `Perft(2)=2,162`, 31 RFN round-trips, and **`4,521` positions across `60` randomized games**.
- Independent Phase 4 audit (`engine/tests/phase4_verify.py` + `phase4_cpp_audit.cpp`, `#65`):
  - **0 code warnings** across Debug, Release, and Scalar (`-mno-avx2 -DNO_AVX2`).
  - `13` malformed protocol commands, `5` corrupt `.rnnue` rejections, preset-switch determinism (`Threads=1`), `MultiPV=3/5`, `go infinite` + rapid `stop` (5×) + `quit`, and Lazy SMP stress (`25` positions × `8`/`10` threads): **0 crashes, 0 hangs, 0 illegals**.
  - Incremental NNUE parity (`AVX2`, `SCALAR`, `Debug`): `14` edge checks, **`6,373` incremental checks**, `878` null checks, `736` captures, `3,281` flies, `201` Pyramid captures — **100% PASS**; `2,000`-pos AVX2-vs-SCALAR dump **`bit_identical=True`** (`sha=1f32a321a03bce50`, run on `gen1_v1_l075`).
  - Champion `gen1_nnue.rnnue` (`gen1_v2_l020.rnnue`) parity (`1,500` stratified val pos): **`1500/1500` exact quant match**, `max_quant_diff=0`, `MAE=11.10 cp`, `r=0.999904`, `peak_acc=1157/32767`, `acc_near_overflow=0`.

### 6.2 Raw Speed (`Perft` & `bench`)
- **`Perft(4) = 5,011,214`:** Phase 3 (`rith_engine_p3.exe`) `46 ms` (`108.9M NPS`, `#83`; `44 ms` / `113.9M NPS` in `#22`) → **`Asilo 1.0` PGO `35 ms` (`143.2M NPS`, `+31.4%` vs P3, `#83`)**.
- **Phase 3 historical `--bench` (`d=4`, 6 pos, `#22`):**
  - `baseline`: `108,310` nodes / `73 ms` (`1.48M NPS`)
  - `tt_pvs`: `229,992` nodes / `109 ms` (`2.11M NPS`)
  - `pruning`: `34,357` nodes / `38 ms` (`904K NPS` — `6.7×` fewer nodes than `tt_pvs`)
  - `full`: `41,656` nodes / `63 ms` (`661K NPS`); `d=6`: `144,292` nodes / `190 ms` (`759K NPS`)
- **`Asilo 1.0` final PGO `--bench` (`#83`, auto-loaded champion `nnue/weights/gen1_nnue.rnnue`):**
  - `bench 6 classical`: `242,830` nodes / `275 ms` (**`883K NPS`**)
  - **`bench 6 full` (NNUE):** `216,759` nodes / **`145 ms` (`1.49M NPS` — `+69%` NPS vs classical)**
  - `bench 8 classical`: `1,496,801` nodes / `1,657 ms` (**`903K NPS`**)
  - **`bench 8 full` (NNUE):** `1,236,882` nodes / **`796 ms` (`1.55M NPS` — `-40.9%` wall time, `+107.6%` NPS vs P3 `1,347 ms` / `749K NPS`)**

### 6.3 Tactical Suite & Lazy SMP Scaling (`#76`)
`engine/tools/tactical_suite.py` (`movetime=250ms`, 38 positions):
- `P3_1T`: **`33/33` (100.0%)**, `d=5.87`, `2.46M NPS`
- `Texel_1T`: **`33/33` (100.0%)**, `d=6.11`, `2.73M NPS` (`quiet_bench`: `1.15×` vs P3)
- **`Asilo Gen-1 NNUE` (`gen1_v2_l020`) 1T:** **`33/33` (100.0%)**, `d=5.55` overall / **`quiet_bench` `1.77×` NPS vs P3 (`+54%` vs Texel), `+0.40` depth**
- **Lazy SMP `1T → 8T` (`gen1_v2_l020`, `quiet_benchmark`, `mt=250ms`):**
  - `1T`: `d=8.00`, `1.36M NPS`
  - `8T`: **`d=8.80 (+0.80 ply)`**, `1.87M` nodes, **`7.45M NPS` (`5.48×` scaling)**

### 6.4 Arena Progression (`verify=ON`, 0 errors)
| Match | Control | Seed | Games | W-D-L | Score | Elo ± 95% CI | LOS |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| `texel_params` vs `classical_orig` (`all_off`) | `n=15k` | 1563 | 200 | `182-0-18` | 91.0% | **`+401.9 ± 84.6`** | 100.00% |
| `texel_params` vs `classical_orig` (`all_off`) | `n=15k` | 4242 | 120 | `114-0-6` | 95.0% | **`+511.5 ± 179.6`** | 100.00% |
| `texel_params_wdl` vs `texel_params` | `n=15k` | 1563 | 120 | `25-0-95` | 20.8% | `-231.9 ± 67.4` | 0.00% |
| `P4_Texel_NewSearch` vs `P3_baseline` | `n=15k` | 1563 | 200 | `186-0-14` | 93.0% | **`+449.4 ± 108.1`** | 100.00% |
| `P4_Texel_NewSearch` vs `P4_Texel_AllOff` | `n=15k` | 1563 | 200 | `99-1-100` | 49.8% | `-1.7 ± 26.6` | 44.9% |
| `gen1_v2_l020` vs `Texel_Classical` | `mt=50` | 1563+7777 | 600 | `351-0-249` | 58.5% | **`+59.6`** | >99.99% |
| `gen1_v2_l020` vs `Texel_Classical` | `n=15k` | 1563+7777 | 500 | `268-0-232` | 53.6% | **`+25.0`** | — |
| `gen1_v2_l020` vs `Texel_Classical` | `d=4` | 7777 | 200 | `102-1-97` | 51.3% | **`+8.7 ± 44.0`** | 65.2% |
| `gen1_v2_l020` vs `P3_baseline` | `mt=50` | 7777 | 120 | `104-1-15` | 87.1% | **`+331.5 ± 89.6`** | 100.00% |
| `gen1_v2_l020` vs `P3_baseline` | `n=15k` | 7777 | 120 | `92-1-27` | 77.1% | **`+210.7 ± 71.2`** | 100.00% |

*(Note: `engine/bin/rith_engine_p3.exe` is retained locally as the historical Phase 3 reference binary; git ignores `engine/bin/`.)*
