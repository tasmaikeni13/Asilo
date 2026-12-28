<p align="center">
  <img src="docs/assets/asilo_logo.svg" width="148" alt="Asilo">
</p>

<h1 align="center">Asilo</h1>

<p align="center">
  <strong>The first classical + domain-native NNUE engine for Rithmomachia</strong> (<em>The Philosophers' Game</em> / <em>Battle of Numbers</em>).<br>
  Named after Asilo of Würzburg, author of the earliest known 11th-century Rithmomachia treatise.
</p>

---

**Asilo 1.0** combines a canonical, engine-free Python ruleset & study board, a lossless RFN/RAN/RGN v1.0 notation spec, a PGO-compiled C++20 128-bit bitboard search engine (Lazy SMP, lockless XOR TT, `MultiPV`), **Texel-tuned classical evaluation**, and a **Rithmomachia-native AVX2 NNUE** auto-loaded by default (with graceful fallback to tuned classical when `.rnnue` weights are absent).

## Headline Verified Benchmarks

All matches played via [`engine/tools/arena.py`](engine/tools/arena.py) with alternating colors, 8 parallel workers, and **100% move/outcome verification** against [`game/rithmomachia_core.py`](game/rithmomachia_core.py) (**0 errors / 0 illegal moves** across every match).

| Milestone / Matchup | Time / Node Control | Games | W-D-L | Elo ± 95% CI | Notes |
| --- | --- | ---: | --- | --- | --- |
| `Texel_Classical` vs `classical_orig` (pure eval, 2 seeds) | `nodes=15k` | 320 | `296-0-24` | **`+436`** (92.5%) | `s1563`: `+401.9 ± 84.6`; `s4242`: `+511.5 ± 179.6` |
| `P4_Texel_NewSearch` vs Phase 3 baseline (`rith_engine_p3.exe`) | `nodes=15k` | 200 | `186-0-14` | **`+449.4 ± 108.1`** | LOS `100.0%`, `+11.5%` wall NPS |
| **Gen-1 NNUE** (`gen1_nnue.rnnue`) vs `Texel_Classical` (combined) | `movetime=50ms` | 600 | `351-0-249` | **`+59.6`** (58.5%) | `s7777` 400g: `+50.7 ± 26.3`, LOS `99.99%`, **`+42%` NPS** |
| **Gen-1 NNUE** (`gen1_nnue.rnnue`) vs `Texel_Classical` (combined) | `nodes=15k` | 500 | `268-0-232` | **`+25.0`** (53.6%) | Positive even at equal nodes (`+36%` wall NPS) |
| **Gen-1 NNUE** (`gen1_nnue.rnnue`) vs `Texel_Classical` (`s7777`) | `depth=4` | 200 | `102-1-97` | **`+8.7 ± 44.0`** | Positive at equal depth (`+40%` wall NPS) |
| **Gen-1 NNUE** (`gen1_nnue.rnnue`) vs Phase 3 baseline (`s7777`) | `movetime=50ms` | 120 | `104-1-15` | **`+331.5 ± 89.6`** | LOS `100.0%`, **`+50%` wall NPS** |
| **Gen-1 NNUE** (`gen1_nnue.rnnue`) vs Phase 3 baseline (`s7777`) | `nodes=15k` | 120 | `92-1-27` | **`+210.7 ± 71.2`** | LOS `100.0%`, `+49%` wall NPS |

- **Raw speed & scaling:** `Perft(4) = 5,011,214` in `35 ms` (`143.2M NPS`, `+31.4%` vs P3); **`bench 6 nnue`** at **`1.49M NPS`** (`216,759` nodes / `145 ms`) and **`bench 8 nnue`** at **`1.55M NPS`** (`1,236,882` nodes / `796 ms`, **`+107.6%` NPS** vs P3); **Lazy SMP 1T → 8T** on `quiet_benchmark`: `d=8.00 → d=8.80 (+0.80 ply)`, **`7.45M NPS` (`5.48×`)**.
- **Tactics & parity:** **`33/33` (100.0%)** on [`tactical_suite.py`](engine/tools/tactical_suite.py) (`movetime=250ms`); **`1500/1500`** exact quantized PyTorch↔C++ match on [`nnue/parity_sample.rpar`](nnue/parity_sample.rpar) (`max_quant_diff=0`, `MAE=11.10 cp`, `r=0.999904`, `acc_near_overflow=0`).

> Champion weights [`nnue/weights/gen1_nnue.rnnue`](nnue/weights/gen1_nnue.rnnue) (`8,483,908` B, SHA-256 `2a3d03d77b4194c67230be92b9ae88193be4d8349a828f1dd778e8bf425ec90a`) were promoted from `gen1_v2_l020.rnnue` (`das_p2_c2_q0_hl1_b1`, `F=16,568`, `H=256`, `PairwiseMul`, `λ=0.20`, `K=800`, `scale_cp=450`).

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
engine\bin\asilo.exe --nnue-parity nnue\parity_sample.rpar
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
│   ├── weights/gen1_nnue.rnnue # Champion Gen-1 NNUE (8.48 MB, auto-loaded by default)
│   ├── parity_sample.rpar      # 1,500 stratified val positions for --nnue-parity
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
