<p align="center">
  <img src="docs/assets/asilo_logo.svg" width="148" alt="Asilo">
</p>

<h1 align="center">Asilo</h1>

<p align="center">
  <strong>The first classical + domain-native NNUE engine for Rithmomachia</strong> (<em>The Philosophers' Game</em> / <em>Battle of Numbers</em>).<br>
  Named after Asilo of Würzburg, author of the earliest known 11th-century Rithmomachia treatise.
</p>

---

**Asilo 3.0** combines a canonical, engine-free Python ruleset & study board, a lossless RFN/RAN/RGN v1.0 notation spec, a PGO-compiled C++20 128-bit bitboard search engine (Lazy SMP, lockless XOR TT, `MultiPV`), **Texel-tuned classical evaluation**, and a **Gen-3 Rithmomachia-native AVX2 NNUE** (`H=384`, `PairwiseMul`, `+25%` replay) auto-loaded by default (with graceful fallback Gen-3 → Gen-2 → Gen-1 → tuned classical when `.rnnue` weights are absent).

## Headline Verified Benchmarks

All matches played via [`engine/tools/arena.py`](engine/tools/arena.py) with alternating colors, 8 parallel workers, and **100% move/outcome verification** against [`game/rithmomachia_core.py`](game/rithmomachia_core.py) (**0 errors / 0 illegal moves** across every match).

| Milestone / Matchup | Time / Node Control | Games | W-D-L | Elo ± 95% CI | Notes |
| --- | --- | ---: | --- | --- | --- |
| **Gen-3 NNUE** (`gen3_nnue.rnnue`) vs **Gen-2 NNUE** (`s9999`) | `movetime=50ms` | 238 | `183-0-55` | **`+208.8 ± 47.2`** | **`H1 accepted`** (`LLR=+3.17`), **`A=W 94.1%` / `A=B 59.7%`** |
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

- **Raw speed & scaling:** `Perft(4) = 5,011,214` (**`34 ms` / `147.4M NPS`**); **`bench 6 nnue` (Gen-3, PGO)** at **`103,860` nodes / `75 ms`** (`1.38M NPS`, **`-44.1%` fewer nodes** than Gen-2's `185,877`); **`bench 8 nnue` (Gen-3, PGO)** at **`477,991` nodes / `310 ms`** (`1.54M NPS`, **`-50.1%` fewer nodes** than Gen-2's `957,607`, **`4.3×` faster** than P3's `1,347 ms`!); **Lazy SMP 1T → 8T** on `quiet_benchmark` (`250ms`): Gen-3 `1.33M → 6.21M` wall NPS (**`4.67×`**).
- **Tactics & parity:** **`32/33` (97.0%)** on [`tactical_suite.py`](engine/tools/tactical_suite.py) (`movetime=250ms`; missed `pyr_w_peel_64_vs_16` by `31 cp` at `d=14` in a sparse 6-piece OOD endgame, ranked `:M:16` #1 at `d=13` `MultiPV 3`; **`+1.40 ply` deeper** than Gen-2 on `quiet_benchmark`); **`1500/1500`** exact quantized PyTorch↔C++ match on [`nnue/parity_sample_gen3.rpar`](nnue/parity_sample_gen3.rpar) (AVX2, scalar, & Debug: `max_quant_diff=0`, **`MAE=7.74 cp`**, `max=35.06 cp`, **`r=0.999956`**, `peak_acc=8233/32767`, `acc_near_overflow=0`).
- **White / Draw / Black note:** Across `2,000` equal-Gen-3 games from randomized `6–10`-ply openings, **White won `51.15%` / Draw `0.25%` / Black `48.60%`**. Caveat: on the unrandomized startpos at `d=9` (`MultiPV 5`), `Asilo 3.0` still evaluates **`1. a1~b4 b15~c12`** at **`+830 cp`** (`+790 cp` static), matching Gen-2's #1 move.

> Champion Gen-3 weights [`nnue/weights/gen3_nnue.rnnue`](nnue/weights/gen3_nnue.rnnue) (`12,725,828` B, SHA-256 `f13dd33c92fbeda9fc34725631f4255f8eac2cdb5cee85095284c506948bb0c2`) were trained on `15,015,133` Gen-3 selfplay positions (`509,479` games @ `25k` nodes from Gen-2 NNUE on 30 server cores) plus **`+25%` replay** (`2,865,256` train-only positions) from `gen2_v1.rbin` using **`AdEMAMix`** (`H=384`, `PairwiseMul`, `FT wd=0`, `head_wd=1e-2`, `WSD`, `EMA`, `λ=0.30`, `K=800`, `scale_cp=450`, `2` epochs). UI eval bar is calibrated directly to `tanh(whiteCp / 1600)` matching `K=800`.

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
engine\bin\asilo.exe --eval-file nnue\weights\gen3_nnue.rnnue --nnue-parity nnue\parity_sample_gen3.rpar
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
├── engine/                     # Asilo 3.0 C++20 engine (bitboards, Lazy SMP, AVX2 NNUE, datagen)
│   ├── src/                    # Core engine, lockless XOR TT, PVS, eval_params.h, nnue, datagen
│   ├── tests/                  # cross_validate.py, phase4_verify.py, phase4_cpp_audit.cpp
│   ├── tools/                  # arena.py, tactical_suite.py, verify_dataset.py
│   └── build.ps1               # PGO / Release / Profile / Debug build script
├── nnue/                       # Texel tuner, PyTorch NNUE pipeline, ablations & champion net
│   ├── ABLATION_LOG.md         # 25-config ablation + inverted-U lambda_wdl sweep log
│   ├── texel_params.txt        # Verified Texel-tuned classical weights (baked into eval_params.h)
│   ├── weights/gen3_nnue.rnnue # Champion Gen-3 NNUE (12.73 MB, H=384, auto-loaded by default)
│   ├── weights/gen2_nnue.rnnue # Archived Gen-2 NNUE baseline (8.48 MB, fallback)
│   ├── weights/gen1_nnue.rnnue # Archived Gen-1 NNUE baseline (8.48 MB, fallback)
│   ├── parity_sample_gen3.rpar # 1,500 stratified Gen-3 val positions for --nnue-parity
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
