# Rithmomachia Notation Specification (RFN / RAN / RGN — v1.0)

> Shared, lossless, deterministic notation contract implemented natively by both the Phase 2 game (`game/`) and the Phase 3 classical C++ engine (`engine/`).

---

## 1. Overview

| Format | Chess Equivalent | Purpose |
| --- | --- | --- |
| **RFN** (*Rithmomachia Forsyth Notation*) | FEN | Compact, single-line, lossless encoding of any legal board state and scoring/rule metadata |
| **RAN** (*Rithmomachia Algebraic Notation*) | SAN / UCI | Unambiguous canonical notation for every legal move, flying leap, and capture type |
| **RGN** (*Rithmomachia Game Notation*) | PGN | Portable UTF-8 file format for complete games, headers, comments, engine evals, and outcomes |

---

## 2. RFN — Position Format (FEN-Equivalent)

An RFN string consists of **7 single-space-separated fields**:

```text
<board> <side> <w_tallies> <b_tallies> <quiet> <ply> <mode>
```

### Field 1: `<board>`
- **16 ranks ordered from Rank `16` down to Rank `1`**, separated by `/` (exactly 15 slashes).
- Within each rank, elements are separated by commas `,` and their occupied/empty square counts must sum to exactly `8` (files `a` through `h`).
- **Empty run:** An integer `1`–`8` representing consecutive empty squares.
- **Piece color & shape:** Uppercase = **White (Evens)**, lowercase = **Black (Odds)**.
  - `C` / `c` = Circle
  - `T` / `t` = Triangle
  - `S` / `s` = Square
  - `P` / `p` = Pyramid
- **Regular pieces:** `<Shape><Value>[b]`
  - Example: `C2`, `T72`, `S153`, `s361`.
  - **Twin ID disambiguator (`b`):** Within a single army and shape, only two values appear twice in the canonical 24-piece set:
    - White Circle `4`: Series I (`n`, id `1`) = `C4`; Series II (`n²`, id `6`) = `C4b`.
    - Black Circle `9`: Series I (`n`, id `24`) = `c9`; Series II (`n²`, id `33`) = `c9b`.
  - Canonical serialization always emits `C4`/`C4b` and `c9`/`c9b` so piece identity and Zobrist hash round-trip bit-for-bit. Parsers may also accept bare `C4`/`c9` in hand-crafted RFNs, assigning the first unused matching piece ID.
- **Pyramids:** `<P|p><CurrentTotal>[<layer1>.<layer2>...]`
  - Layers are listed in strictly ascending order of their canonical values, separated by `.` inside brackets `[...]`.
  - Full White Pyramid (`P91`): `P91[1.4.9.16.25.36]`
  - Full Black Pyramid (`p190`): `p190[16.25.36.49.64]`
  - After Black's `64` layer is peeled: `p126[16.25.36.49]`
  - Parsers validate that `<CurrentTotal>` equals the sum of the listed layers and that each layer exists in that army's canonical Pyramid definition.

### Field 2: `<side>`
- `w` = White (Evens) to move
- `b` = Black (Odds) to move

### Fields 3 & 4: `<w_tallies>` and `<b_tallies>`
- Capture totals accrued **by White** (`<w_tallies>`) and **by Black** (`<b_tallies>`):
  `<bodies>/<value>/<digits>`
  - `<bodies>`: whole enemy pieces removed (integer `0..24`).
  - `<value>`: cumulative sum of removed pieces and peeled Pyramid layers.
  - `<digits>`: cumulative decimal digit count credited (used for `De Lite` / `De Honore Liteque`).

### Field 5: `<quiet>`
- Non-negative integer count of consecutive half-moves (plies) without any capture or Pyramid layer removal (used for the `100`-ply draw clock).

### Field 6: `<ply>`
- Non-negative integer half-move count from the start of the game (`0` at startpos).

### Field 7: `<mode>`
Short canonical code for the active victory ruleset:

| Code | Victory Mode |
| --- | --- |
| `std` | Standard (Proper + Bodies 8 / Goods 500) |
| `prp` | Classic Proper Only |
| `hon` | Honor (Proper + 6 Bodies & 400 Goods) |
| `crp` | De Corpore (8 Bodies) |
| `bon` | De Bonis (500 Goods) |
| `lit` | De Lite (500 Goods, `<= 12` Digits) |
| `hlq` | De Honore Liteque (6 Bodies, 400 Goods, `<= 12` Digits) |

### EBNF Grammar (RFN)
```ebnf
rfn        = board " " side " " tally " " tally " " uint " " uint " " mode ;
board      = rank , 15 * ( "/" , rank ) ;
rank       = item , { "," , item } ;
item       = empty_run | regular | pyramid ;
empty_run  = "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" ;
regular    = ( "C" | "T" | "S" | "c" | "t" | "s" ) , uint , [ "b" ] ;
pyramid    = ( "P" | "p" ) , uint , "[" , uint , { "." , uint } , "]" ;
side       = "w" | "b" ;
tally      = uint , "/" , uint , "/" , uint ;
mode       = "std" | "prp" | "hon" | "crp" | "bon" | "lit" | "hlq" ;
uint       = digit , { digit } ;
```

### Canonical Starting Position RFN
```text
s49,s121,4,s225,s361/s28,s66,t16,t36,t64,t100,s120,p190[16.25.36.49.64]/t12,t30,c81,c49,c25,c9b,t56,t90/2,c9,c7,c5,c3,2/8/8/8/8/8/8/8/8/2,C2,C4,C6,C8,2/T72,T42,C4b,C16,C36,C64,T20,T6/S153,P91[1.4.9.16.25.36],T81,T49,T25,T9,S45,S15/S289,S169,4,S81,S25 w 0/0/0 0/0/0 0 0 std
```

---

## 3. RAN — Move Format (SAN/UCI-Equivalent)

Every legal move maps bijectively to one canonical RAN token (no whitespace):

| Action | Canonical Syntax | Example |
| --- | --- | --- |
| **Normal quiet move** | `<from>-<to>` | `c4-d5` |
| **Normal move with auto-capture(s)** | `<from>-<to>x<cap>(,<cap>)*` where `<cap> = <sq>["/"<layer>]`, sorted by ascending `sq_index` | `d4-c5xd6,c9`, `d8-b8xd10/64` |
| **Flying leap (quiet only)** | `<from>~<to>` | `b3~c5`, `a2~b5` |
| **Stationary Meeting** | `x<att>@<tgt>:M[:<layer>]` | `xe6@d5:M:9` |
| **Stationary Assault** | `x<att>@<tgt>:A[:<layer>]` | `xc6@c9:A` |
| **Stationary Eruption** | `x<att>@<tgt>:E[:<layer>]` | `xd5@h5:E` |
| **Stationary Ambuscade** | `x<att1>+<att2>@<tgt>:B[:<layer>]` (`att1 < att2`) | `xc4+e4@d5:B` |
| **Stationary Siege** | `x<tgt>:S` | `xa1:S` |

- Optional `:<layer>` / `/<layer>` indicates the exact Pyramid layer value removed. When omitted, the whole piece or entire remaining Pyramid is removed.

### EBNF Grammar (RAN)
```ebnf
ran         = normal_move | fly_move | stat_cap ;
normal_move = sq , "-" , sq , [ "x" , auto_cap , { "," , auto_cap } ] ;
auto_cap    = sq , [ "/" , uint ] ;
fly_move    = sq , "~" , sq ;
stat_cap    = "x" , ( sq , ":S"
                    | sq , "+" , sq , "@" , sq , ":B" , [ ":" , uint ]
                    | sq , "@" , sq , ":" , ( "M" | "A" | "E" ) , [ ":" , uint ] ) ;
sq          = ("a"|"b"|"c"|"d"|"e"|"f"|"g"|"h") , ("1".."16") ;
```

---

## 4. RGN — Game Record Format (PGN-Equivalent)

A portable UTF-8 `.rgn` file stores one or more games separated by blank lines.

### Tag Section
```text
[Event "Philosophers' Study Match"]
[Site "Local"]
[Date "2026.12.27"]
[Round "1"]
[White "White Player"]
[Black "Black Player"]
[Mode "std"]
[Result "1-0"]
[Termination "Victoria Magna (Arithmetic Progression)"]
[RFN "..."]
```
- `[RFN "..."]` is optional when starting from the canonical opening position (`std` startpos).
- `[Result "..."]` is one of `"1-0"`, `"0-1"`, `"1/2-1/2"`, or `"*"` (ongoing).

### Movetext Section
- Full-move numbers `<n>.` followed by White's RAN token and optional Black's RAN token (with optional `<n>...` after comments).
- Brace comments `{ ... }` may carry arbitrary prose or engine annotations (e.g., `{[%eval +0.7 d5]}`).
- Semicolon comments `; ...` run to end of line.
- Terminated by the matching result token (`1-0`, `0-1`, `1/2-1/2`, or `*`).

### Worked Example (Arithmetic Fork & Harmony Demo)
```rgn
[Event "Canonical Opening Sample"]
[Site "Local"]
[Date "2026.12.27"]
[Round "1"]
[White "RithEngine"]
[Black "RithEngine"]
[Mode "std"]
[Result "*"]

1. c4-d5 { [%eval +0.8 d5] } f13-e12 2. d5-e6 { [%eval +0.7 d5] } h16~g13 *
```

```rgn
[Event "Victoria Excellentissima Demo"]
[Site "Local"]
[Date "2026.12.27"]
[Round "1"]
[White "White"]
[Black "Black"]
[Mode "std"]
[Result "1-0"]
[Termination "Victoria Excellentissima (Arithmetic, Geometric, Harmonic)"]
[RFN "7,c3/6,s120,1/2,t12,5/8/C6,C8,T9,5/8/8/8/8/8/8/8/8/8/8/8 w 0/0/0 0/0/0 0 0 std"]

1. c14-c12 1-0
```
*(Note: In the live Harmony demo, `f14` (`T12`) moves `f14-f12` onto rank 12 alongside `a12=6`, `b12=8`, `c12=9`.)*

---

## 5. Round-Trip & Shared-Contract Guarantees

1. **RFN Round-Trip:** `parse_rfn(state.to_rfn()).to_rfn() == state.to_rfn()` and preserves identical `zobrist_hash`, `captured_bodies`, `captured_value`, `captured_digits`, `no_capture_plies`, `ply`, `victory_mode`, and every Pyramid's `layer_mask`.
2. **RGN Round-Trip:** Parsing an `.rgn` file and replaying all moves from its starting RFN (or startpos) reconstructs the exact game history, tags, comments, final RFN, and game outcome.
3. **Engine Protocol Compatibility:** `engine/bin/rith_engine.exe` accepts `position rfn <7 fields> [moves <ran>...]` and reports `rfn <7 fields>` in `state` / `rfn` commands, verified by `engine/tests/cross_validate.py`.
