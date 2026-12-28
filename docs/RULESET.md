# Rithmomachia (Rithmomachy) — Canonical Ruleset Specification

> Phase 1 source of truth for both the playable game (`game/`) and the classical C++ engine (`engine/`).

---

## 1. Historical Context & Comparison of Major Traditions

Rithmomachia ("Battle of Numbers", also *Rithmomachy*, *Rythmomachia*, or *The Philosophers' Game*) emerged in the 11th-century cathedral schools of Europe (earliest treatises attributed to Asilo of Würzburg, Hermannus Contractus, Fortolf, and Wernher of Tegernsee) to teach Boethian arithmetic (*De institutione arithmetica*) within the *quadrivium*. By the 16th century, printed treatises standardized the game into recognizable rule families.

| Aspect | Early Medieval Tradition (Asilo / Fortolf / Wernher, 11th–12th c.) | French / English Renaissance (Claude de Boissière 1556; Ralph Lever & William Fulke 1563) | Italian Humanist (Francesco Barozzi 1572) |
| --- | --- | --- | --- |
| **Board size** | Usually 8 × 16 (some early manuscripts show 8 × 14 or uncheckered grids) | 8 × 16 doubled chessboard (128 squares) | 8 × 16 doubled chessboard |
| **Pieces & values** | Boethian progression (`n, n², n(n+1), (n+1)², (n+1)(2n+1), (2n+1)²`), with minor scribal discrepancies | Standardized 24 pieces per side: Even (White) `n ∈ {2,4,6,8}`, Odd (Black) `n ∈ {3,5,7,9}`; Pyramids `91` and `190` | Same 24-piece Boethian armies (`91` and `190`) |
| **Circle movement** | 1 square orthogonally *or* diagonally (varies by MS) | 1 square diagonally | 1 square orthogonally or diagonally (depends on game mode) |
| **Triangle movement** | 2 squares orthogonally (some MS include diagonal) | 2 squares orthogonally + quiet knight-leap **"flying"** (`±2, ±1`) | 2 squares orthogonally (some modes restrict flying) |
| **Square movement** | 3 squares orthogonally | 3 squares orthogonally + quiet extended **"flying"** (`±3, ±1`) | 3 squares orthogonally |
| **Pyramid** | Composite stacked piece, rules often sparse on layer peeling | Moves as any remaining component shape; attacks/defended by total value *or* individual layer values | Adds explicit knight-jump escape when besieged |
| **Captures** | Meeting, proportion/multiplication, ambuscade, siege; exact distance conventions vary | Explicit taxonomy: Meeting (equality), Assault (multiplication), Eruption (division), Ambuscade (addition/subtraction), Siege (encirclement) | Strict emphasis on Pythagorean proportions alongside core captures |
| **Victory** | Primarily arranging progressions in enemy camp (often without common modes) | Split cleanly into **Common Victories** (*de Corpore, de Bonis, de Lite, de Honore, de Honore Liteque*) and **Proper Victories** (*Magna, Major, Excellentissima*) | Heavily emphasizes orthodox Pythagorean *Proper* progressions |

### Why This Specification Adopts Boissière (1556) / Lever & Fulke (1563)

The **Boissière (1556) / Lever & Fulke (1563)** tradition is chosen as our single canonical foundation because:
1. It is the most completely specified and historically influential printed lineage (directly underlying English *The Philosophers' Game*, David Parlett, Ursula Whitcher's AMS Feature Column, and modern digital reconstructions).
2. Its **flying moves** break board-color parity lockups for Triangles and Squares and create rich tactical maneuvering.
3. Its **five capture types** and **tiered Common + Proper victories** give the game distinct strategic depth compared to chess (tactical arithmetic forks, Pyramid peeling, encirclement, and positional harmony races).

---

## 2. Board Geometry & Coordinate System

- **Grid:** `8` files × `16` ranks = `128` squares.
- **Coordinates:**
  - Files: `a`–`h` (indices `0..7`, left to right from White's perspective).
  - Ranks: `1`–`16` (indices `0..15`, bottom to top from White's perspective).
  - Square index: `sq = rank * 8 + file` (`0..127`).
- **Shading:** Alternating checkerboard squares with `a1` dark (`(file + rank) % 2 == 0` dark, `1` light).
- **Camps (Halves):**
  - **White's half (Even camp):** Ranks `1`–`8` (square indices `0..63`).
  - **Black's half (Odd camp):** Ranks `9`–`16` (square indices `64..127`).
  - A center line separates Rank `8` and Rank `9`.
  - **Enemy half** (for Proper Victories): Ranks `9`–`16` for White; Ranks `1`–`8` for Black.

---

## 3. Armies, Piece Values & Boethian Generation

Two asymmetrical armies of **24 pieces each**: **White (Evens)** moves first, **Black (Odds)** moves second.

Let `n` index the 4 foundational columns:
- **White (Evens):** `n ∈ {2, 4, 6, 8}`
- **Black (Odds):** `n ∈ {3, 5, 7, 9}`

| Series | Formula | Shape | White (Evens) | Black (Odds) |
| --- | --- | --- | --- | --- |
| I | `n` | Circle (`C`) | `2, 4, 6, 8` | `3, 5, 7, 9` |
| II | `n²` | Circle (`C`) | `4, 16, 36, 64` | `9, 25, 49, 81` |
| III | `n(n+1)` | Triangle (`T`) | `6, 20, 42, 72` | `12, 30, 56, 90` |
| IV | `(n+1)²` | Triangle (`T`) | `9, 25, 49, 81` | `16, 36, 64, 100` |
| V | `(n+1)(2n+1)` | Square (`S` / `P`) | `15, 45, [P91], 153` | `28, 66, 120, [P190]` |
| VI | `(2n+1)²` | Square (`S`) | `25, 81, 169, 289` | `49, 121, 225, 361` |

### Piece Inventory Totals
- **White (24 pieces, total value `1312`):**
  - 8 Circles (`140`), 8 Triangles (`304`), 7 Regular Squares (`777`), 1 Pyramid (`91`).
- **Black (24 pieces, total value `1752`):**
  - 8 Circles (`188`), 8 Triangles (`404`), 7 Regular Squares (`970`), 1 Pyramid (`190`).
- **Shared "Twin" Values (between armies):** `{9, 16, 25, 36, 49, 64, 81}` (the seven perfect squares `3²..9²`).

### Composite Pyramids

Each side has **1 Pyramid** replacing one Series-V square:

| Pyramid | Total Initial Value | Layers (Top → Bottom) | Layer Shape & Value |
| --- | --- | --- | --- |
| **White (`P91`)** | `1+4+9+16+25+36 = 91` | 6 layers | `C1, C4, T9, T16, S25, S36` |
| **Black (`P190`)** | `16+25+36+49+64 = 190` | 5 layers | `C16, T25, T36, S49, S64` |

*(Wait: note that `1 + 4 + 9 + 16 + 25 + 36 = 91` and `16 + 25 + 36 + 49 + 64 = 190` are exact pyramidal sums of consecutive squares matching Boissière/Fulke.)*

---

## 4. Exact Initial Setup

180-degree rotationally symmetric wedge deployment across each side's four back ranks (`24` pieces + `8` empty squares per camp; `8` empty central ranks `5..12` separating the armies).

### Black (Odds) — Ranks 16 down to 13
```text
Rank 16:  S49   S121   .     .     .     .    S225  S361
Rank 15:  S28   S66   T16   T36   T64   T100  S120  P190
Rank 14:  T12   T30   C81   C49   C25   C9    T56   T90
Rank 13:   .     .    C9    C7    C5    C3     .     .
          a     b     c     d     e     f     g     h
```

### Middle No-Man's-Land — Ranks 12 down to 5
All `64` squares (`a5..h12`) are initially empty.

### White (Evens) — Ranks 4 down to 1
```text
Rank  4:   .     .    C2    C4    C6    C8     .     .
Rank  3:  T72   T42   C4    C16   C36   C64   T20   T6
Rank  2:  S153  P91   T81   T49   T25   T9    S45   S15
Rank  1:  S289  S169   .     .     .     .    S81   S25
          a     b     c     d     e     f     g     h
```

Verification:
- No immediate turn-0 Meeting, Assault, Eruption, Ambuscade, or Siege exists in the initial position.
- Every side begins with 24 pieces (8C, 8T, 7S, 1P) and balanced center/flank openings.

---

## 5. Movement Rules

All movement targets **must be empty squares** (Rithmomachia pieces do **not** capture by replacement onto an occupied square). Pieces cannot move off the board.

| Piece Shape | Normal Move (non-flying) | Path Blocking | Quiet **"Flying"** Move |
| --- | --- | --- | --- |
| **Circle (`C`)** | Exactly **1** square diagonally: `(±1, ±1)` | Adjacent step (no intermediate square) | None |
| **Triangle (`T`)** | Exactly **2** squares orthogonally: `(±2, 0)` or `(0, ±2)` | The 1 intermediate square must be empty | Chess-knight leap `(±2, ±1)` or `(±1, ±2)`; **may jump** occupied squares |
| **Square (`S`)** | Exactly **3** squares orthogonally: `(±3, 0)` or `(0, ±3)` | Both 2 intermediate squares must be empty | Extended leap `(±3, ±1)` or `(±1, ±3)`; **may jump** occupied squares |
| **Pyramid (`P`)** | Any normal move of **any distinct shape** still present among its remaining layers (`C`, `T`, or `S`) | Same as chosen shape | Any flying move of any distinct shape (`T` or `S`) still present among its remaining layers |

### Edge-Case Ruling: Pyramid Shape Loss
If capturing individual layers strips a Pyramid of all layers of a given shape (e.g., removing both `C1` and `C4` from White's `P91`), that Pyramid **loses** that shape's movement ability permanently.

---

## 6. Capture Rules (All 5 Canonical Methods)

### Active Values of a Piece
- A regular piece (`C`, `T`, `S`) has **one active value**: its inscribed number.
- A **Pyramid** has active values equal to:
  1. Its **current total remaining value** (sum of all remaining layers), **AND**
  2. Each **individual remaining layer's value**.
  - When a Pyramid acts as an **attacker**, it may choose any one of its active values (total or single layer).
  - When a Pyramid is targeted as a **defender**, capturing its *total value* removes the **entire remaining Pyramid**; capturing a single *layer value* removes **only that layer** (if that was the final layer, the Pyramid is completely removed).

### Definition of Legal Non-Flying Reach
Piece `A` can **legally reach** square `sq_B` by normal move iff `sq_B` is reachable from `sq_A` using a **normal (non-flying)** movement vector of `A` (for a Pyramid, any shape still remaining in `A`'s layers) with **all intermediate squares empty**. (Whether `sq_B` itself is occupied by `B` does not block reach.)

### The 5 Capture Methods

1. **Meeting (Equality / *Congressus*):**
   - Piece `A` on `sq_A` can legally reach enemy piece `B` on `sq_B` via a **normal (non-flying)** move.
   - An active value `v_A` of `A` equals an active value `v_B` of `B` (`v_A == v_B`).
   - Result: `B` (or the matched layer of `B`) is removed. `A` stays on `sq_A`.

2. **Assault (Multiplication):**
   - Piece `A` and enemy piece `B` share the **same rank or same file** with **only empty squares strictly between them**.
   - Let `d = |rank_A - rank_B| + |file_A - file_B| - 1` (the exact count of **vacant squares strictly between `A` and `B`**).
   - Condition: **`d >= 2`** and `v_A * d == v_B` (small piece captures larger piece by exact multiple).
   - Note: `d >= 2` excludes `d = 0` (adjacent, product 0) and `d = 1` (which would reduce to orthogonal equality `v_A == v_B` instead of multiplication).
   - Maximum reachable `d` on an 8×16 board is `14` on a file and `6` on a rank.
   - Result: `B` (or matched layer of `B`) is removed. `A` stays put.

3. **Eruption (Division):**
   - Same orthogonal unobstructed line-of-sight geometry as Assault, with **`d >= 2`** vacant squares strictly between `A` and `B`.
   - Condition: `v_A == v_B * d` (large piece captures smaller piece by exact integer quotient `v_A / d == v_B`).
   - Result: `B` (or matched layer of `B`) is removed. `A` stays put.

4. **Ambuscade (Addition & Subtraction / *Insidiae*):**
   - Two **distinct** friendly pieces `A1` and `A2` (on distinct squares) **both** can legally reach enemy piece `B`'s square `sq_B` via **normal (non-flying)** moves.
   - Condition: For some active value `v_A1` of `A1`, active value `v_A2` of `A2`, and active value `v_B` of `B`:
     - **Addition:** `v_A1 + v_A2 == v_B`, **OR**
     - **Subtraction:** `|v_A1 - v_A2| == v_B` (with `v_A1 != v_A2`).
   - Result: `B` (or matched layer of `B`) is removed. Both `A1` and `A2` stay put.

5. **Siege (Encirclement / *Obsidio*):**
   - An enemy piece `B` has **every orthogonally adjacent in-bounds square** occupied by opposing pieces (the mover's color):
     - Interior square: all `4` orthogonal neighbors (N, S, E, W) occupied by enemies.
     - Edge square (non-corner): all `3` in-bounds orthogonal neighbors occupied by enemies.
     - Corner square: both `2` in-bounds orthogonal neighbors occupied by enemies.
   - Result: `B` is removed **in its entirety** (for a Pyramid, all remaining layers are removed at once, regardless of value or flying ability).

### Historical Note on `S153` and `P190`
Under these rules, high-value pieces like White's `S153` (`9 × 17`, `d = 17 > 14`) and Black's full Pyramid `P190` (`19 × 10`, `d = 10` has no piece `19`) cannot be hit by Assault or Eruption on the 8×16 board—mirroring Renaissance commentaries praising them as exceptionally resilient fortresses (vulnerable mainly to Siege, layer peeling for `P190`, or very rare Ambuscades).

---

## 7. Turn Structure & Edge-Case Rulings

On each turn, the side to move MUST perform **exactly one** legal action (no passing):

1. **Normal Move (`MOVE`):** Move one friendly piece from `from` to an empty `to` using a normal (non-flying) move.
   - Immediately upon landing on `to`, **all** valid captures newly created involving the moved piece on `to` are **automatically executed**:
     - **Assault / Eruption** with attacker = piece on `to`.
     - **Ambuscade** with piece on `to` as one of the two attackers (`A1` or `A2`).
     - **Siege** against any enemy piece orthogonally adjacent to `to` that is now completely surrounded by the mover's pieces.
     - **Discovered Assault / Eruption:** Any orthogonal line through `from` that became unobstructed between another friendly piece `F` and an enemy `E` (same rank or file as `from`, opposite sides of `from`).
   - *Pyramid multi-match tie-breaker on auto-capture:* If a single Pyramid is struck by a non-Siege capture matching multiple active values (e.g., both its total value and a layer, or two different layers), the capture removes the **highest-value** match (preferring whole-Pyramid removal on ties).
   - *No self-siege / suicide:* Friendly pieces are never captured by the mover's own turn.

2. **Flying Move (`FLY`):** Move one friendly Triangle, Square, or eligible Pyramid from `from` to an empty `to` using its flying leap.
   - **Strictly quiet:** Per Lever & Fulke (1563), a flying move executes **no** captures on the turn it is played (neither Meeting, Assault, Eruption, Ambuscade, Siege, nor discovered Assault/Eruption). It *can*, however, complete a **Proper Victory** arrangement.

3. **Stationary Capture (`CAPTURE`):** If any enemy piece (or Pyramid layer) is *already* vulnerable on the current board to the side to move via **Meeting**, **Assault**, **Eruption**, **Ambuscade**, or **Siege** (for example, because the opponent moved into danger, a flying move created a threat that went unanswered, or a prior target remained open), the side to move may spend their turn executing **that single capture** without moving any piece.
   - When targeting a **Pyramid** via Stationary Capture, each distinct removable target (the whole Pyramid or an individual layer) is listed as its own selectable capture action.

### Simultaneous & Multi-Capture Edge Cases
- **Multiple enemies hit by one Normal Move:** If moving `A -> to` simultaneously hits enemy `X` via Assault and enemy `Y` via Ambuscade (an arithmetic fork!), **both** `X` and `Y` are removed on that turn in deterministic square-index order (lowest to highest).
- **Double-peeling one Pyramid on one Normal Move:** If a single Normal Move triggers two different capture rules against the *same* Pyramid (e.g., Assault matches one layer and Ambuscade matches another), only **one** (the highest-value) capture is applied to that Pyramid on that move (Siege always removes the whole Pyramid).
- **Pyramid peeling accounting for Common Victories:**
  - Removing a **single layer** of value `v` (leaving the Pyramid on the board): adds `+v` to `captured_value` and `+digits(v)` to `captured_digits`; does **not** increment `captured_bodies`.
  - Removing the **entire remaining Pyramid** (via total-value capture, Siege, or peeling its last remaining layer): adds the remaining value `v_rem` (sum of removed layers) to `captured_value`, adds `digits(v_rem)` (if whole-Pyramid/Siege capture) or `digits(last_layer)` (if peeling last layer) to `captured_digits`, and increments `captured_bodies` by **`+1`**.
- **Pyramid value in Proper Victories:** A surviving Pyramid contributes its **current remaining total value** (sum of remaining layers).
- **Repeated values on one piece:** Because a player can move regular pieces with duplicate values (e.g. White's two `4`s, `6`s, `25`s, `81`s), Proper Victory progressions require **strictly distinct values** (`a < b < c` or `a < b < c < d`).

---

## 8. Victory & Draw Conditions

### Proper Victories (Checked After Every Action for the Side That Moved)
Three or four surviving friendly pieces, **all strictly inside the opponent's half of the board** (White: ranks `9..16`; Black: ranks `1..8`), lying **strictly collinearly** (same rank, same file, or same diagonal; intervening empty or occupied squares allowed), with **strictly distinct current values** sorted ascending:

- **Arithmetic Progression (AP):** `a < b < c` with `2b == a + c`.
- **Geometric Progression (GP):** `a < b < c` with `b² == a · c` (exact integer check).
- **Harmonic Progression (HP):** `a < b < c` with `b · (a + c) == 2 · a · c` (exact integer check; equivalent to `1/a + 1/c = 2/b`).

Proper Victory tiers:
- **Victoria Magna** *(Great Victory — 3 pieces):* Any collinear 3-piece subset satisfies AP, GP, or HP.
- **Victoria Major** *(Greater Victory — 4 pieces, 2 progressions):* A collinear 4-piece set `a < b < c < d` whose 3-piece subsets collectively satisfy at least **2 distinct** progression types among `{AP, GP, HP}`.
- **Victoria Excellentissima** *(Best Victory — 4 pieces, all 3 progressions):* A collinear 4-piece set `a < b < c < d` whose 3-piece subsets collectively satisfy **all 3** progression types `{AP, GP, HP}` (or satisfies AP+HP+geometric proportion `a·d == b·c`, classically exemplified by `6, 8, 9, 12`).

*(Note: A Proper Victory is checked immediately after the mover's action completes — if a player creates both a Common and Proper victory on the same turn, the higher Proper Victory title is awarded.)*

### Common Victories (Fulke & Lever 1563)
Checked against the mover's accumulated capture tallies (`captured_bodies`, `captured_value`, `captured_digits`):

| Mode Name | Condition |
| --- | --- |
| **Victoria de Corpore** *(Bodies)* | `captured_bodies >= 8` (default; configurable in casual UI) |
| **Victoria de Bonis** *(Goods)* | `captured_value >= 500` |
| **Victoria de Lite** *(Lawsuit)* | `captured_value >= 500` **and** `captured_digits <= 12` |
| **Victoria de Honore** *(Honor)* | `captured_bodies >= 6` **and** `captured_value >= 400` |
| **Victoria de Honore Liteque** | `captured_bodies >= 6`, `captured_value >= 400`, **and** `captured_digits <= 12` |

### Canonical Competitive Ruleset (`standard`)
Used as the default in both the UI and **exclusively** in the Phase 3 C++ engine:
- **Win** if you achieve **any Proper Victory** (`Magna`, `Major`, or `Excellentissima`), **OR** `Victoria de Corpore` (`>= 8` bodies), **OR** `Victoria de Bonis` (`>= 500` captured value), **OR** your opponent has **no legal action**.
- Optional UI-only alternate presets: `classic_proper` (Proper Victory only), `honor` (Proper + Honor), `de_corpore`, `de_bonis`, `de_lite`.

### Draw Conditions
- **Threefold Repetition:** The exact same position (piece placement, Pyramid layer masks, side to move, and victory mode) occurs `3` times in the game history.
- **No-Capture Clock (100 plies):** `100` consecutive half-moves without any capture (or Pyramid layer removal) ends the game in a draw.

---

## 9. Standard Algebraic / Move Notation

- Regular squares: `<file><rank>` (e.g., `c4`, `g15`).
- Piece labels: `<color><shape><value>` (e.g., `WC2`, `BT42`, `WS153`, `WP91`, `BP190`).
- Move strings:
  - Normal move: `<from>-<to>` (e.g., `c4-d5`); appends `x<target>[...]` if captures occur (e.g., `c4-d5x d8`).
  - Flying move: `<from>~<to>` (e.g., `a3~b5`).
  - Stationary capture: `x<target>[/<layer>]` with attacker info in verbose output:
    - Engine protocol wire format (unambiguous, zero spaces, trivially parsed):
      - Normal move: `m<from><to>` (e.g. `mc4d5`)
      - Flying move: `f<from><to>` (e.g. `fa3b5`)
      - Stationary capture: `c<attacker><target><val>` (e.g. `cc4d8000` where `<val>` is 3-digit `000` for whole/Siege or exact layer value like `049`, `016`, `001`; or for Ambuscade, `a<a1><target><val>` with second attacker auto-resolved or `a<a1><a2><target><val>`).
      - Simplified unambiguous wire format for protocol:
        - Normal move: `<from>-<to>` (e.g. `c4-d5`)
        - Flying move: `<from>~<to>` (e.g. `a3~b5`)
        - Stationary capture: `x<from>@<target>:<kind>[:<layer>]` where `<kind>` ∈ `{M,A,E,B,S}` (Meeting, Assault, Eruption, amBuscade, Siege) and optional `:<layer>` specifies Pyramid layer (`0` or omitted = whole Pyramid; for Ambuscade `x<from>+<from2>@<target>:B[:<layer>]`, for Siege `x<target>:S`).
