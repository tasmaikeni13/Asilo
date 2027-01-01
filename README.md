<p align="center">
  <img src="docs/assets/asilo_logo.svg" width="148" alt="Asilo">
</p>

<h1 align="center">Asilo</h1>

<p align="center">
  <strong>The first classical + domain-native NNUE engine for Rithmomachia</strong> (<em>The Philosophers' Game</em> / <em>Battle of Numbers</em>).<br>
  Named after Asilo of Würzburg, author of the earliest known 11th-century Rithmomachia treatise.
</p>

---

**Asilo 3.5** combines a canonical, engine-free Python ruleset & study board, a lossless RFN/RAN/RGN v1.0 notation spec, a PGO-compiled C++20 128-bit bitboard search engine (Lazy SMP, lockless XOR TT, `MultiPV`), **Texel-tuned classical evaluation**, and a **Gen-3.5 Rithmomachia-native AVX2 NNUE** (`H=512`, `PairwiseMul`, exact AP/GP/HP triad threats + Siege flags, `qb=256`) auto-loaded by default (with graceful fallback Gen-3.5 → Gen-3 → Gen-2 → Gen-1 → tuned classical when `.rnnue` weights are absent).

## Headline Verified Benchmarks

All matches played via [`engine/tools/arena.py`](engine/tools/arena.py) with alternating colors, 8 parallel workers, and **100% move/outcome verification** against [`game/rithmomachia_core.py`](game/rithmomachia_core.py) (**0 errors / 0 illegal moves** across every match).

| Milestone / Matchup | Time / Node Control | Games | W-D-L | Elo ± 95% CI | Notes |
| --- | --- | ---: | --- | --- | --- |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs **Gen-3 NNUE** (`s9998`) | `nodes=15k` | 400 | `222-1-177` | **`+39.2 ± 28.9`** | LOS `99.7%` (pooled 800g `s8303+s9998`: **`+41.9 ± 20.8`**, LOS `100.0%`) |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs **Gen-3 NNUE** (`s9998`) | `depth=4` | 200 | `108-1-91` | **`+29.6 ± 39.9`** | LOS `92.9%`, `A=W 52.0%` / `A=B 56.5%` |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs **Gen-3 NNUE** (`s9998`) | `movetime=50ms` | 400 | `199-2-199` | `0.0 ± 27.0` | Pooled 800g `s8303+s9998`: **`+12.2 ± 18.7`** (LOS `89.9%`) |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs **Gen-2 NNUE** (`s9998`) | `movetime=50ms` | 200 | `170-0-30` | **`+301.3 ± 65.9`** | `LLR=+2.76`, **`A=W 93.0%` / `A=B 77.0%`** |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs **Gen-1 NNUE** (`s9998`) | `movetime=50ms` | 120 | `116-0-4` | **`+585.0 ± 318.3`** | LOS `100.0%`, `A=W 98.3%` / `A=B 95.0%` |
| **Gen-3.5 NNUE** (`gen3_5_nnue.rnnue`) vs `Texel_Classical` (`s9998`) | `movetime=50ms` | 120 | `115-0-5` | **`+544.7 ± 218.0`** | LOS `100.0%`, `A=W 98.3%` / `A=B 93.3%` |
| Gen-3 NNUE (`gen3_nnue.rnnue`) vs Gen-2 NNUE (`s9999`) | `movetime=50ms` | 238 | `183-0-55` | **`+208.8 ± 47.2`** | **`H1 accepted`** (`LLR=+3.17`), `A=W 94.1%` / `A=B 59.7%` |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs **Gen-2 NNUE** (`s9999`) | `nodes=15k` | 200 | `159-1-40` | **`+238.1 ± 54.5`** | LOS `100.0%`, `60 WW / 38 WL / 1 LL` |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs **Gen-2 NNUE** (`s9999`) | `depth=4` | 200 | `155-1-44` | **`+217.3 ± 53.3`** | LOS `100.0%`, `57 WW / 40 WL / 2 LL` |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs **Gen-1 NNUE** (`s9999`) | `movetime=50ms` | 120 | `115-0-5` | **`+544.7 ± 218.0`** | LOS `100.0%`, **`A=W 100.0%` / `A=B 91.7%`** |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs `Texel_Classical` (`s9999`) | `movetime=50ms` | 120 | `114-0-6` | **`+511.5 ± 179.6`** | LOS `100.0%`, **`+32%` NPS** |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs Phase 3 baseline (`s9999`) | `movetime=50ms` | 120 | `117-0-3` | **`+636.4 ± 348.8`** | LOS `100.0%`, `A=W 96.7%` / `A=B 98.3%`, `+36%` NPS |
| Gen-2 NNUE (`gen2_nnue.rnnue`) vs Gen-1 NNUE (`s8888`) | `movetime=50ms` | 228 | `190-0-38` | **`+279.6 ± 57.4`** | **`H1 accepted`** (`LLR=+3.15`), `A=W 98.2%` / `A=B 68.4%` |
| Gen-2 NNUE (`gen2_nnue.rnnue`) vs Gen-1 NNUE (`s8888`) | `nodes=15k` | 228 | `189-0-39` | **`+274.2 ± 56.5`** | **`H1 accepted`** (`LLR=+3.15`), `+14%` wall NPS |
| Gen-2 NNUE (`gen2_nnue.rnnue`) vs `Texel_Classical` (`s8888`) | `movetime=50ms` | 200 | `173-0-27` | **`+322.7 ± 70.3`** | LOS `100.0%`, `+75%` wall NPS |
| Gen-1 NNUE (`gen1_nnue.rnnue`) vs `Texel_Classical` (combined) | `movetime=50ms` | 600 | `351-0-249` | **`+59.6`** (58.5%) | `s7777` 400g: `+50.7 ± 26.3`, LOS `99.99%`, `+42%` NPS |
| `Texel_Classical` vs `classical_orig` (pure eval, 2 seeds) | `nodes=15k` | 320 | `296-0-24` | **`+436`** (92.5%) | `s1563`: `+401.9 ± 84.6`; `s4242`: `+511.5 ± 179.6` |

- **Raw speed & scaling:** `Perft(4) = 5,011,214` (`52 ms`, `96.4M NPS` warm; `34 ms` / `147.4M NPS` cold peak); **`bench 6 nnue` (Gen-3.5, PGO)** at **`73,195` nodes / `66 ms`** (`1.11M NPS`, **`-29.5%` fewer nodes** than Gen-3's `103,860`); **`bench 8 nnue` (Gen-3.5, PGO)** at **`334,275` nodes / `271 ms`** (`1.23M NPS`, **`-30.1%` fewer nodes** than Gen-3's `477,991`!); **Lazy SMP 1T → 8T** on `quiet_benchmark` (`250ms`): Gen-3.5 **`5.21×` wall NPS, `+0.20` depth**.
- **Tactics & parity:** **`33/33` (100.0%)** on [`tactical_suite.py`](engine/tools/tactical_suite.py) (`movetime=250ms`, both `1T` and `8T` — fixed Gen-3's `pyr_w_peel_64_vs_16` miss via train-only `rare_cv_mult=4` + `triad`/`siege` features); **`1500/1500`** exact quantized PyTorch↔C++ match on [`nnue/parity_sample_gen3_5.rpar`](nnue/parity_sample_gen3_5.rpar) (AVX2, scalar, & Debug: `max_quant_diff=0`, **`MAE=6.80 cp`**, `max=28.26 cp`, **`r=0.999972`**, `peak_acc=5707/32767`, `acc_near_overflow=0`).
- **White / Draw / Black balance note:** Equal Gen-3.5 self-play (`2,000g`, `6–10` rand plies) measured `41.00% W / 0.05% D / 58.95% B` overall — driven strongly by odd-ply tempo (`7,9` plies where Black searches first: `27.8% W / 72.2% B`, vs even `6,8,10` plies: **`49.4% W / 0.1% D / 50.5% B`**). On **clean `0`-rand openings**, Gen-3.5 flipped **`4 W / 3 B`** across `d=4..6` & `n=25k..200k` (`GP` wins for White, `AP` wins for Black) and scored **`10-10`** (`n=50k`) / **`11-9`** (`n=150k`) across 20 top opening lines (`21 W / 0 D / 19 B`), while `startpos` `d=14` still reads **`+622 cp`** (`g3~h5`, down `-61 cp` from Gen-3's `+683 cp`) due to inherited White-skewed `gen2_v1`/`gen3_v1` labels.

> Champion Gen-3.5 weights [`nnue/weights/gen3_5_nnue.rnnue`](nnue/weights/gen3_5_nnue.rnnue) (`17,160,260` B, SHA-256 `d6c64aa63e78aa74c442bfb8fcb1421c116d83cec01a23522d59c41ab48cfb1d`) use `das_p2_c2_q0_hl1_tr1_sg1_b1` (`F=16,756`, `H=512`, `PairwiseMul`, `B=1`, `qb=256`, `scale_cp=450`), trained on `gen3_v1` + `+25%` train-only `gen2_v1` + train-only `rare_cv_mult=4` (`14,703,954` train / `1,269,175` pure `gen3_v1` val) with **`AdEMAMix`** (`1` ep, `WSD`, `EMA`, `λ=0.40`, `K=800`, `205.0s` on RTX 3050). UI eval bar is calibrated directly to `tanh(whiteCp / 1600)` matching `K=800`.

---

## Quick Start

### 1. Build (Windows — WinLibs GCC or MSVC)
```powershell
powershell -ExecutionPolicy Bypass -File engine\build.ps1 -Config PGO
```
(`-Config Release` for a fast single-pass build, `-Config Debug` for assertions/symbols, `-NoAvx2` for the scalar fallback.)

On **Linux** (requires `g++` with C++20 support):
```bash
g++ -std=c++20 -O3 -march=native -flto=auto -DNDEBUG -pthread \
    -DRITH_HAS_NNUE -DRITH_HAS_DATAGEN engine/src/*.cpp -o engine/bin/asilo
```

### 2. CLI Checks & Parity
```powershell
engine\bin\asilo.exe --perft 4
engine\bin\asilo.exe --bench 6 nnue
engine\bin\asilo.exe --bench 6 classical
engine\bin\asilo.exe --eval-file nnue\weights\gen3_5_nnue.rnnue --nnue-parity nnue\parity_sample_gen3_5.rpar
```

### 3. Verify Rules & Cross-Validation
```powershell
python game\tests\test_rules.py
python engine\tests\cross_validate.py
```

### 4. Playable Web Table
Launch via double-click [`start.bat`](start.bat) (Windows) or:
```powershell
python game\server.py
```
Open `http://127.0.0.1:8765` to toggle between **Horizontal (`16×8`)** and **Vertical (`8×16`)** orientations, inspect dashed arithmetic capture formulas, peel Pyramid layers, import/export RFN & RGN, view the live **Asilo** eval bar and PV arrow, or play directly against the engine.

### 5. Arena Matches & Tactical Suite
```powershell
python engine\tools\arena.py --eval-a nnue --eval-b classical --games 100 --movetime 50 --workers 8
python engine\tools\tactical_suite.py --movetime 250 --threads 1
```

---

## Project Layout

```text
Rithmomachia/
├── docs/
│   ├── RULESET.md              # Historical comparison & canonical ruleset specification
│   ├── NOTATION.md             # Lossless RFN / RAN / RGN v1.0 specification & EBNF grammar
│   ├── ENGINE_ARCHITECTURE.md  # Asilo 1.0 C++20 engine design, search bisect, SMP & benchmarks
│   ├── NNUE.md                 # .rbin/.rnnue formats, ablations, Texel, parity & Gen-2..5 roadmap
│   └── assets/                 # Asilo SVG & PNG brand emblem
├── game/                       # Canonical ruleset & local web table (core stays 100% engine-free)
│   ├── rithmomachia_core.py    # Rules, RFN/RAN/RGN serialization & shared Zobrist hashing
│   ├── engine_bridge.py        # Optional UCI bridge to engine/bin/asilo.exe
│   ├── server.py               # Local HTTP server serving warm-wood UI & JSON API
│   ├── static/                 # Board UI, carved SVG pieces & eval sparkline
│   └── tests/test_rules.py     # 31 canonical rule, Pyramid, victory & notation tests
├── engine/                     # Asilo 3.5 C++20 engine (bitboards, Lazy SMP, AVX2 NNUE, datagen)
│   ├── src/                    # Core engine, lockless XOR TT, PVS, eval_params.h, nnue, datagen
│   ├── tests/                  # cross_validate.py, phase4_verify.py, phase4_cpp_audit.cpp
│   ├── tools/                  # arena.py, tactical_suite.py, verify_dataset.py
│   └── build.ps1               # PGO / Release / Profile / Debug build script
├── nnue/                       # Texel tuner, PyTorch NNUE pipeline, ablations & champion net
│   ├── ABLATION_LOG.md         # 25-config ablation + inverted-U lambda_wdl sweep log
│   ├── texel_params.txt        # Verified Texel-tuned classical weights (baked into eval_params.h)
│   ├── weights/gen3_5_nnue.rnnue # Champion Gen-3.5 NNUE (17.16 MB, H=512, triad+siege, auto-loaded)
│   ├── weights/gen3_nnue.rnnue # Archived Gen-3 NNUE baseline (12.73 MB, fallback)
│   ├── weights/gen2_nnue.rnnue # Archived Gen-2 NNUE baseline (8.48 MB, fallback)
│   ├── weights/gen1_nnue.rnnue # Archived Gen-1 NNUE baseline (8.48 MB, fallback)
│   ├── parity_sample_gen3_5.rpar # 1,500 stratified Gen-3 val positions for --nnue-parity
│   └── data/*.json             # Dataset manifests, strict game-ID splits & verify reports
└── start.bat                   # One-click Windows launcher (builds Asilo if missing)
```

---

## Documentation

- [`docs/RULESET.md`](docs/RULESET.md) — Historical treatise comparison (Asilo/Fortolf/Wernher, Boissière/Lever/Fulke, Barozzi), coordinates, captures, Pyramid peeling, and Common/Proper victories.
- [`docs/NOTATION.md`](docs/NOTATION.md) — Lossless RFN / RAN / RGN v1.0 specification and EBNF grammar.
- [`docs/ENGINE_ARCHITECTURE.md`](docs/ENGINE_ARCHITECTURE.md) — **Asilo 1.0** architecture, single-pass `MoveEffect`s, lockless XOR TT, Lazy SMP, search bisection, `TEXEL_EVAL_PARAMS_V1`, UCI options, and benchmarks.
- [`docs/NNUE.md`](docs/NNUE.md) — Domain-native NNUE design, `.rbin`/`.rnnue` binary specs, Stage A/B datasets, Texel tuning, 25-config ablations, `λ_wdl` sweep, parity proofs, and multi-core Linux scaling guide.
- [`nnue/ABLATION_LOG.md`](nnue/ABLATION_LOG.md) — Raw controlled ablation and `λ_wdl` sweep tables.

---

## Roadmap

- **Gen-4 NNUE (Next):** Exact collinear AP/GP/HP 2-of-3 triad & hanging/Siege features, sparse-endgame replay (fixing rare Common-Victory OOD cases like `pyr_w_peel_64_vs_16`), deeper `~20M @ 45k` node selfplay on multi-core servers, and a clean `0`-rand `MultiPV 5` opening gauntlet to measure whether White's `+8.3` startpos edge narrows.
- **Gen-5 Search, Books, EGTB & Verified Theory:** Deeper `UseSE`/LMR tuning at long time controls, Zobrist-keyed opening books, retrograde-analysis endgame tablebases for sparse Proper/Common endings, and an **MCP + `MultiPV` + Lazy SMP** workflow for authoring machine-verified Rithmomachia theory.
