<p align="center">
  <img src="docs/assets/asilo_logo.svg" width="148" alt="Asilo">
</p>

<h1 align="center">Asilo</h1>

<p align="center">
  <strong>The first classical + domain-native NNUE engine for Rithmomachia</strong> (<em>The Philosophers' Game</em> / <em>Battle of Numbers</em>).<br>
  Named after Asilo of Würzburg, author of the earliest known 11th-century Rithmomachia treatise.
</p>

---

**Asilo 2.0** combines a canonical, engine-free Python ruleset & study board, a lossless RFN/RAN/RGN v1.0 notation spec, a PGO-compiled C++20 128-bit bitboard search engine (Lazy SMP, lockless XOR TT, `MultiPV`), **Texel-tuned classical evaluation**, and a **Gen-2 Rithmomachia-native AVX2 NNUE** auto-loaded by default (with graceful fallback to Gen-1 NNUE → tuned classical when `.rnnue` weights are absent).

## Headline Verified Benchmarks

All matches played via [`engine/tools/arena.py`](engine/tools/arena.py) with alternating colors, 8 parallel workers, and **100% move/outcome verification** against [`game/rithmomachia_core.py`](game/rithmomachia_core.py) (**0 errors / 0 illegal moves** across every match).

| Milestone / Matchup | Time / Node Control | Games | W-D-L | Elo ± 95% CI | Notes |
| --- | --- | ---: | --- | --- | --- |
| **Gen-2 NNUE** (`gen2_nnue.rnnue`) vs **Gen-1 NNUE** (`s8888`) | `movetime=50ms` | 228 | `190-0-38` | **`+279.6 ± 57.4`** | **`H1 accepted`** (`LLR=+3.15`), **`A=W 98.2%` / `A=B 68.4%`** |
| **Gen-2 NNUE** (`gen2_nnue.rnnue`) vs **Gen-1 NNUE** (`s8888`) | `nodes=15k` | 228 | `189-0-39` | **`+274.2 ± 56.5`** | **`H1 accepted`** (`LLR=+3.15`), `+14%` wall NPS |
| **Gen-2 NNUE** (`gen2_nnue.rnnue`) vs **Gen-1 NNUE** (`s8888`) | `depth=4` | 200 | `168-0-32` | **`+288.1 ± 60.5`** | LOS `100.0%`, `68 WW / 32 WL / 0 LL` |
| **Gen-2 NNUE** (`gen2_nnue.rnnue`) vs `Texel_Classical` (`s8888`) | `movetime=50ms` | 200 | `173-0-27` | **`+322.7 ± 70.3`** | LOS `100.0%`, **`+75%` wall NPS** (`750k` vs `428k`) |
| **Gen-2 NNUE** (`gen2_nnue.rnnue`) vs Phase 3 baseline (`s8888`) | `movetime=50ms` | 120 | `117-0-3` | **`+636.4 ± 348.8`** | LOS `100.0%`, **`A=W 100%` / `A=B 95%`**, **`+93%` wall NPS** |
| Gen-1 NNUE (`gen1_nnue.rnnue`) vs `Texel_Classical` (combined) | `movetime=50ms` | 600 | `351-0-249` | **`+59.6`** (58.5%) | `s7777` 400g: `+50.7 ± 26.3`, LOS `99.99%`, `+42%` NPS |
| Gen-1 NNUE (`gen1_nnue.rnnue`) vs `Texel_Classical` (combined) | `nodes=15k` | 500 | `268-0-232` | **`+25.0`** (53.6%) | Positive even at equal nodes (`+36%` wall NPS) |
| Gen-1 NNUE (`gen1_nnue.rnnue`) vs Phase 3 baseline (`s7777`) | `movetime=50ms` | 120 | `104-1-15` | **`+331.5 ± 89.6`** | LOS `100.0%`, `+50%` wall NPS |
| `P4_Texel_NewSearch` vs Phase 3 baseline (`rith_engine_p3.exe`) | `nodes=15k` | 200 | `186-0-14` | **`+449.4 ± 108.1`** | LOS `100.0%`, `+11.5%` wall NPS |
| `Texel_Classical` vs `classical_orig` (pure eval, 2 seeds) | `nodes=15k` | 320 | `296-0-24` | **`+436`** (92.5%) | `s1563`: `+401.9 ± 84.6`; `s4242`: `+511.5 ± 179.6` |

- **Raw speed & scaling:** `Perft(4) = 5,011,214` (exact); **`bench 6 nnue` (Gen-2, PGO)** at **`185,877` nodes / `173 ms`** (`1.07M NPS`, `-14.2%` fewer nodes than Gen-1's `216,759`); **`bench 8 nnue` (Gen-2, PGO)** at **`957,607` nodes / `845 ms`** (`1.13M NPS`, **`-22.6%` fewer nodes** than Gen-1's `1,236,882` and `-37.3%` faster than P3's `1,347 ms`); **Lazy SMP 1T → 8T** on `quiet_benchmark` (`250ms`): Gen-2 `1.31M → 5.60M NPS` (`4.27×`); Gen-1 `1.36M → 7.45M NPS` (`5.48×`).
- **Tactics & parity:** **`33/33` (100.0%)** on [`tactical_suite.py`](engine/tools/tactical_suite.py) (`movetime=250ms`, Gen-2 `AvgD=6.63`, **`+1.08 ply`** deeper than Gen-1's `5.55`!); **`1500/1500`** exact quantized PyTorch↔C++ match on [`nnue/parity_sample_gen2.rpar`](nnue/parity_sample_gen2.rpar) (`max_quant_diff=0`, `MAE=12.74 cp`, `max=39.05 cp`, `r=0.999951`, `peak_acc=5026/32767`, `acc_near_overflow=0`).

> Champion Gen-2 weights [`nnue/weights/gen2_nnue.rnnue`](nnue/weights/gen2_nnue.rnnue) (`8,483,908` B, SHA-256 `e2720bf80fe0532aa5b8d817965285aa6a58c4b6dc9538bf451acecdf4a20e7c`) were trained on `10,017,381` selfplay positions (`203,051` games @ `12k` nodes from Gen-1 NNUE on 30 server cores) using **`AdEMAMix`** (`FT wd=0`, `head_wd=1e-2`, `WSD`, `EMA`, `λ=0.30`, `K=800`, `scale_cp=450`, `2` epochs). UI eval bar is calibrated directly to `tanh(whiteCp / 1600)` matching `K=800`.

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
engine\bin\asilo.exe --nnue-parity nnue\parity_sample_gen2.rpar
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
├── engine/                     # Asilo 1.0 C++20 engine (bitboards, Lazy SMP, AVX2 NNUE, datagen)
│   ├── src/                    # Core engine, lockless XOR TT, PVS, eval_params.h, nnue, datagen
│   ├── tests/                  # cross_validate.py, phase4_verify.py, phase4_cpp_audit.cpp
│   ├── tools/                  # arena.py, tactical_suite.py, verify_dataset.py
│   └── build.ps1               # PGO / Release / Profile / Debug build script
├── nnue/                       # Texel tuner, PyTorch NNUE pipeline, ablations & champion net
│   ├── ABLATION_LOG.md         # 25-config ablation + inverted-U lambda_wdl sweep log
│   ├── texel_params.txt        # Verified Texel-tuned classical weights (baked into eval_params.h)
│   ├── weights/gen2_nnue.rnnue # Champion Gen-2 NNUE (8.48 MB, auto-loaded by default)
│   ├── weights/gen1_nnue.rnnue # Archived Gen-1 NNUE baseline (8.48 MB, fallback)
│   ├── parity_sample_gen2.rpar # 1,500 stratified Gen-2 val positions for --nnue-parity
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

- **Gen-2 NNUE:** Exact collinear AP/GP/HP triad & hanging-piece features (or NNUE + classical tactical hybrid) trained on deeper self-play generated from Gen-1 NNUE.
- **Gen-3 NNUE:** Larger networks (`H=384`/`512`, optional `L1` dense layer, output buckets) on 20–50M positions across multi-core Linux servers and dual-GPU trainers.
- **Gen-4 Search & Books:** Deeper `UseSE`/LMR tuning at long time controls plus Zobrist-keyed opening books for balanced opening diversity.
- **Gen-5 EGTB & Verified Theory:** Retrograde-analysis endgame tablebases for sparse Proper/Common endings, paired with an **MCP + `MultiPV` + Lazy SMP** workflow for authoring machine-verified Rithmomachia theory.
