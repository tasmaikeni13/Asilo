"""Canonical ruleset implementation for Rithmomachia (Boissière 1556 / Lever & Fulke 1563).

This module is the Phase 2 source of truth for game state, legal move generation,
all five capture mechanics, Pyramid layer peeling, Zobrist hashing, and victory
detection. Zero AI or search logic belongs in this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# Board constants
FILES = 8
RANKS = 16
NUM_SQUARES = FILES * RANKS  # 128

WHITE = 0  # Evens (bottom half, ranks 1..8, sq 0..63)
BLACK = 1  # Odds  (top half,    ranks 9..16, sq 64..127)

SHAPE_CIRCLE = 0
SHAPE_TRIANGLE = 1
SHAPE_SQUARE = 2
SHAPE_PYRAMID = 3

SHAPE_CODE = ("C", "T", "S", "P")
SHAPE_NAME = ("Circle", "Triangle", "Square", "Pyramid")
COLOR_CODE = ("W", "B")
COLOR_NAME = ("White", "Black")

# Capture kind codes (matching docs/RULESET.md wire format)
CAP_NONE = ""
CAP_MEETING = "M"
CAP_ASSAULT = "A"
CAP_ERUPTION = "E"
CAP_AMBUSCADE = "B"
CAP_SIEGE = "S"

CAP_NAME = {
    CAP_MEETING: "Meeting",
    CAP_ASSAULT: "Assault",
    CAP_ERUPTION: "Eruption",
    CAP_AMBUSCADE: "Ambuscade",
    CAP_SIEGE: "Siege",
}

# Move action kinds
ACT_MOVE = "MOVE"
ACT_FLY = "FLY"
ACT_CAPTURE = "CAPTURE"

# Pyramid layers ordered bottom-to-top or top-to-bottom (indexed 0..n-1)
# Tuple of (value, base_shape)
PYRAMID_LAYERS: Dict[int, Tuple[Tuple[int, int], ...]] = {
    WHITE: (
        (1, SHAPE_CIRCLE),
        (4, SHAPE_CIRCLE),
        (9, SHAPE_TRIANGLE),
        (16, SHAPE_TRIANGLE),
        (25, SHAPE_SQUARE),
        (36, SHAPE_SQUARE),
    ),
    BLACK: (
        (16, SHAPE_CIRCLE),
        (25, SHAPE_TRIANGLE),
        (36, SHAPE_TRIANGLE),
        (49, SHAPE_SQUARE),
        (64, SHAPE_SQUARE),
    ),
}

# Victory mode presets
VICTORY_MODES: Dict[str, Dict[str, object]] = {
    "standard": {
        "label": "Standard (Proper + Bodies 8 / Goods 500)",
        "proper": True,
        "bodies": 8,
        "goods": 500,
        "honor": None,       # (bodies, value)
        "max_digits": None,  # Lite restriction when set
    },
    "classic_proper": {
        "label": "Classic Proper Only",
        "proper": True,
        "bodies": None,
        "goods": None,
        "honor": None,
        "max_digits": None,
    },
    "honor": {
        "label": "Honor (Proper + 6 Bodies & 400 Goods)",
        "proper": True,
        "bodies": None,
        "goods": None,
        "honor": (6, 400),
        "max_digits": None,
    },
    "de_corpore": {
        "label": "De Corpore (8 Bodies)",
        "proper": False,
        "bodies": 8,
        "goods": None,
        "honor": None,
        "max_digits": None,
    },
    "de_bonis": {
        "label": "De Bonis (500 Goods)",
        "proper": False,
        "bodies": None,
        "goods": 500,
        "honor": None,
        "max_digits": None,
    },
    "de_lite": {
        "label": "De Lite (500 Goods, <= 12 Digits)",
        "proper": False,
        "bodies": None,
        "goods": 500,
        "honor": None,
        "max_digits": 12,
    },
    "de_honore_liteque": {
        "label": "De Honore Liteque (6 Bodies, 400 Goods, <= 12 Digits)",
        "proper": False,
        "bodies": None,
        "goods": None,
        "honor": (6, 400),
        "max_digits": 12,
    },
}

MAX_NO_CAPTURE_PLIES = 100

# Precomputed directional offsets
DIAG_1 = ((1, 1), (1, -1), (-1, 1), (-1, -1))
ORTH_1 = ((1, 0), (-1, 0), (0, 1), (0, -1))
ORTH_2 = ((2, 0), (-2, 0), (0, 2), (0, -2))
ORTH_3 = ((3, 0), (-3, 0), (0, 3), (0, -3))
FLY_TRI = ((2, 1), (2, -1), (-2, 1), (-2, -1), (1, 2), (1, -2), (-1, 2), (-1, -2))
FLY_SQ = ((3, 1), (3, -1), (-3, 1), (-3, -1), (1, 3), (1, -3), (-1, 3), (-1, -3))


def sq_index(file_idx: int, rank_idx: int) -> int:
    return rank_idx * FILES + file_idx


def sq_file(sq: int) -> int:
    return sq & 7


def sq_rank(sq: int) -> int:
    return sq >> 3


def sq_name(sq: int) -> str:
    return f"{chr(ord('a') + sq_file(sq))}{sq_rank(sq) + 1}"


def parse_sq(name: str) -> int:
    s = name.strip().lower()
    if len(s) < 2 or len(s) > 3:
        raise ValueError(f"Invalid square name: {name!r}")
    f = ord(s[0]) - ord("a")
    r = int(s[1:]) - 1
    if not (0 <= f < FILES and 0 <= r < RANKS):
        raise ValueError(f"Square out of bounds: {name!r}")
    return sq_index(f, r)


def count_digits(n: int) -> int:
    if n <= 0:
        return 1
    d = 0
    while n > 0:
        d += 1
        n //= 10
    return d


def is_in_enemy_half(color: int, sq: int) -> bool:
    r = sq_rank(sq)
    return r >= 8 if color == WHITE else r < 8


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return z ^ (z >> 31)


def _init_zobrist() -> Tuple[List[List[int]], int]:
    """Deterministic Zobrist tables shared in formula with C++ engine."""
    seed = 0x524954484D4F4D41  # "RITHMOMA"
    # Keyed by (color, shape, value_or_layer_mask, sq) lazily or via direct table
    # Use fixed 128 x (2 * 4 * 512) table? No, simpler: hash via exact piece_key_id
    # For cross-language determinism, generate keys per (sq, slot)
    keys: List[List[int]] = []
    for _ in range(NUM_SQUARES):
        row = []
        for _ in range(64):
            seed = _splitmix64(seed)
            row.append(seed)
        keys.append(row)
    seed = _splitmix64(seed)
    side_key = seed
    return keys, side_key


ZOBRIST_SQ_KEYS, ZOBRIST_SIDE_KEY = _init_zobrist()


@dataclass
class Piece:
    piece_id: int       # 0..47 unique identifier in initial setup
    color: int          # WHITE (0) or BLACK (1)
    shape: int          # SHAPE_CIRCLE..SHAPE_PYRAMID
    value: int          # Face value for regular pieces; initial total for Pyramid
    layer_mask: int = 0 # Bitmask of remaining layers if shape == SHAPE_PYRAMID

    def copy(self) -> "Piece":
        return Piece(self.piece_id, self.color, self.shape, self.value, self.layer_mask)

    @property
    def is_pyramid(self) -> bool:
        return self.shape == SHAPE_PYRAMID

    @property
    def full_pyramid_mask(self) -> int:
        return (1 << len(PYRAMID_LAYERS[self.color])) - 1

    def remaining_layers(self) -> List[Tuple[int, int]]:
        """List of (value, shape) for remaining Pyramid layers."""
        if not self.is_pyramid:
            return []
        spec = PYRAMID_LAYERS[self.color]
        return [spec[i] for i in range(len(spec)) if (self.layer_mask >> i) & 1]

    def current_value(self) -> int:
        if not self.is_pyramid:
            return self.value
        spec = PYRAMID_LAYERS[self.color]
        total = 0
        for i, (val, _sh) in enumerate(spec):
            if (self.layer_mask >> i) & 1:
                total += val
        return total

    def active_values(self) -> List[int]:
        """All active values usable for attacking or being attacked."""
        if not self.is_pyramid:
            return [self.value]
        total = self.current_value()
        vals = [total]
        spec = PYRAMID_LAYERS[self.color]
        for i, (val, _sh) in enumerate(spec):
            if ((self.layer_mask >> i) & 1) and val != total:
                vals.append(val)
        return vals

    def has_shape(self, shape: int) -> bool:
        if not self.is_pyramid:
            return self.shape == shape
        spec = PYRAMID_LAYERS[self.color]
        for i, (_val, sh) in enumerate(spec):
            if ((self.layer_mask >> i) & 1) and sh == shape:
                return True
        return False

    def allowed_shapes(self) -> List[int]:
        if not self.is_pyramid:
            return [self.shape]
        out: List[int] = []
        for sh in (SHAPE_CIRCLE, SHAPE_TRIANGLE, SHAPE_SQUARE):
            if self.has_shape(sh):
                out.append(sh)
        return out

    def label(self) -> str:
        return f"{COLOR_CODE[self.color]}{SHAPE_CODE[self.shape]}{self.current_value()}"

    def zobrist_slot(self) -> int:
        # Unique slot 0..47 for regular piece, or layer_mask hashed separately
        return self.piece_id

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "id": self.piece_id,
            "color": "white" if self.color == WHITE else "black",
            "shape": SHAPE_CODE[self.shape],
            "shapeName": SHAPE_NAME[self.shape],
            "value": self.current_value(),
            "baseValue": self.value,
            "label": self.label(),
        }
        if self.is_pyramid:
            spec = PYRAMID_LAYERS[self.color]
            layers = []
            for i, (val, sh) in enumerate(spec):
                layers.append({
                    "index": i,
                    "value": val,
                    "shape": SHAPE_CODE[sh],
                    "shapeName": SHAPE_NAME[sh],
                    "intact": bool((self.layer_mask >> i) & 1),
                })
            d["layers"] = layers
            d["layerMask"] = self.layer_mask
            d["allowedShapes"] = [SHAPE_CODE[s] for s in self.allowed_shapes()]
        return d


@dataclass(frozen=True)
class CaptureEffect:
    target_sq: int
    target_piece_id: int
    target_label: str
    kind: str            # M, A, E, B, S
    attacker_sq: int     # Primary attacker square (for Siege, -1 or triggering sq)
    attacker2_sq: int    # Second attacker square for Ambuscade, else -1
    removed_layer: int   # 0 = whole piece/whole Pyramid removed; >0 = specific layer value removed
    removed_value: int   # Value credited to capturer
    removed_digits: int  # Digit count credited to capturer
    removed_body: bool   # True iff entire piece removed
    explanation: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "targetSq": sq_name(self.target_sq),
            "targetId": self.target_piece_id,
            "targetLabel": self.target_label,
            "kind": self.kind,
            "kindName": CAP_NAME[self.kind],
            "attackerSq": sq_name(self.attacker_sq) if self.attacker_sq >= 0 else None,
            "attacker2Sq": sq_name(self.attacker2_sq) if self.attacker2_sq >= 0 else None,
            "removedLayer": self.removed_layer,
            "removedValue": self.removed_value,
            "removedDigits": self.removed_digits,
            "removedBody": self.removed_body,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class Move:
    action: str                      # ACT_MOVE, ACT_FLY, ACT_CAPTURE
    from_sq: int                     # Origin sq (for Siege stationary capture: -1)
    to_sq: int                       # Dest sq (for CAPTURE: target sq)
    # Stationary capture disambiguation
    cap_kind: str = CAP_NONE
    cap_layer: int = 0               # 0 = whole piece/Pyramid, else specific layer value
    attacker2_sq: int = -1           # Second attacker sq for stationary Ambuscade
    # Precomputed effects for UI preview & notation
    effects: Tuple[CaptureEffect, ...] = ()

    def notation(self) -> str:
        """Unambiguous wire notation matching docs/RULESET.md."""
        if self.action == ACT_MOVE:
            base = f"{sq_name(self.from_sq)}-{sq_name(self.to_sq)}"
            if self.effects:
                caps = ",".join(
                    f"{sq_name(e.target_sq)}" + (f"/{e.removed_layer}" if e.removed_layer else "")
                    for e in self.effects
                )
                return f"{base}x{caps}"
            return base
        if self.action == ACT_FLY:
            return f"{sq_name(self.from_sq)}~{sq_name(self.to_sq)}"
        # ACT_CAPTURE (stationary)
        layer_suffix = f":{self.cap_layer}" if self.cap_layer > 0 else ""
        if self.cap_kind == CAP_SIEGE:
            return f"x{sq_name(self.to_sq)}:S"
        if self.cap_kind == CAP_AMBUSCADE:
            return f"x{sq_name(self.from_sq)}+{sq_name(self.attacker2_sq)}@{sq_name(self.to_sq)}:B{layer_suffix}"
        return f"x{sq_name(self.from_sq)}@{sq_name(self.to_sq)}:{self.cap_kind}{layer_suffix}"

    def wire_key(self) -> str:
        """Canonical action key ignoring preview metadata."""
        return self.notation()

    def to_dict(self) -> Dict[str, object]:
        return {
            "notation": self.notation(),
            "action": self.action,
            "fromSq": sq_name(self.from_sq) if self.from_sq >= 0 else None,
            "toSq": sq_name(self.to_sq),
            "capKind": self.cap_kind or None,
            "capKindName": CAP_NAME[self.cap_kind] if self.cap_kind else None,
            "capLayer": self.cap_layer,
            "attacker2Sq": sq_name(self.attacker2_sq) if self.attacker2_sq >= 0 else None,
            "effects": [e.to_dict() for e in self.effects],
        }


@dataclass(frozen=True)
class GameOutcome:
    status: str                       # "ongoing", "win", "draw"
    winner: Optional[int] = None      # WHITE, BLACK, or None
    reason: str = ""                  # e.g., "Victoria Magna (Arithmetic Progression)"
    category: str = ""                # "proper", "common", "stalemate", "draw"
    tier: str = ""                    # "Magna", "Major", "Excellentissima", etc.
    progression_types: Tuple[str, ...] = ()
    winning_squares: Tuple[int, ...] = ()
    winning_values: Tuple[int, ...] = ()

    def to_dict(self) -> Dict[str, object]:
        return {
            "status": self.status,
            "winner": None if self.winner is None else ("white" if self.winner == WHITE else "black"),
            "reason": self.reason,
            "category": self.category,
            "tier": self.tier,
            "progressionTypes": list(self.progression_types),
            "winningSquares": [sq_name(s) for s in self.winning_squares],
            "winningValues": list(self.winning_values),
        }


@dataclass
class HistoryEntry:
    move: Move
    side: int
    prev_hash: int
    prev_no_capture_plies: int
    prev_bodies: List[int]
    prev_values: List[int]
    prev_digits: List[int]
    prev_outcome: GameOutcome
    moved_piece_sq_from: int
    moved_piece_sq_to: int
    # List of (sq, piece_copy_before_effect)
    restored_pieces: List[Tuple[int, Piece]]
    captured_items_added: List[Dict[str, object]]


def _build_initial_pieces() -> List[Tuple[int, Piece]]:
    """Build exact canonical 180-degree symmetric initial placement from docs/RULESET.md."""
    layout: List[Tuple[int, Piece]] = []
    pid = 0

    def add(file_ch: str, rank_1based: int, color: int, shape: int, val: int) -> None:
        nonlocal pid
        layer_mask = (1 << len(PYRAMID_LAYERS[color])) - 1 if shape == SHAPE_PYRAMID else 0
        sq = sq_index(ord(file_ch) - ord("a"), rank_1based - 1)
        layout.append((sq, Piece(pid, color, shape, val, layer_mask)))
        pid += 1

    # White (Evens) — ranks 1..4
    for ch, val in (("c", 2), ("d", 4), ("e", 6), ("f", 8)):
        add(ch, 4, WHITE, SHAPE_CIRCLE, val)
    for ch, val in (("a", 72), ("b", 42)):
        add(ch, 3, WHITE, SHAPE_TRIANGLE, val)
    for ch, val in (("c", 4), ("d", 16), ("e", 36), ("f", 64)):
        add(ch, 3, WHITE, SHAPE_CIRCLE, val)
    for ch, val in (("g", 20), ("h", 6)):
        add(ch, 3, WHITE, SHAPE_TRIANGLE, val)
    add("a", 2, WHITE, SHAPE_SQUARE, 153)
    add("b", 2, WHITE, SHAPE_PYRAMID, 91)
    for ch, val in (("c", 81), ("d", 49), ("e", 25), ("f", 9)):
        add(ch, 2, WHITE, SHAPE_TRIANGLE, val)
    for ch, val in (("g", 45), ("h", 15)):
        add(ch, 2, WHITE, SHAPE_SQUARE, val)
    for ch, val in (("a", 289), ("b", 169), ("g", 81), ("h", 25)):
        add(ch, 1, WHITE, SHAPE_SQUARE, val)

    # Black (Odds) — ranks 13..16 (180-degree rotationally symmetric)
    for ch, val in (("c", 9), ("d", 7), ("e", 5), ("f", 3)):
        add(ch, 13, BLACK, SHAPE_CIRCLE, val)
    for ch, val in (("a", 12), ("b", 30)):
        add(ch, 14, BLACK, SHAPE_TRIANGLE, val)
    for ch, val in (("c", 81), ("d", 49), ("e", 25), ("f", 9)):
        add(ch, 14, BLACK, SHAPE_CIRCLE, val)
    for ch, val in (("g", 56), ("h", 90)):
        add(ch, 14, BLACK, SHAPE_TRIANGLE, val)
    for ch, val in (("a", 28), ("b", 66)):
        add(ch, 15, BLACK, SHAPE_SQUARE, val)
    for ch, val in (("c", 16), ("d", 36), ("e", 64), ("f", 100)):
        add(ch, 15, BLACK, SHAPE_TRIANGLE, val)
    add("g", 15, BLACK, SHAPE_SQUARE, 120)
    add("h", 15, BLACK, SHAPE_PYRAMID, 190)
    for ch, val in (("a", 49), ("b", 121), ("g", 225), ("h", 361)):
        add(ch, 16, BLACK, SHAPE_SQUARE, val)

    return layout


class GameState:
    """Complete mutable Rithmomachia state with exact undo/redo and history tracking."""

    def __init__(self, victory_mode: str = "standard", setup_empty: bool = False) -> None:
        if victory_mode not in VICTORY_MODES:
            raise ValueError(f"Unknown victory mode: {victory_mode!r}")
        self.victory_mode: str = victory_mode
        self.board: List[Optional[Piece]] = [None] * NUM_SQUARES
        self.side_to_move: int = WHITE
        self.captured_bodies: List[int] = [0, 0]   # [by_white, by_black]
        self.captured_value: List[int] = [0, 0]
        self.captured_digits: List[int] = [0, 0]
        self.captured_log: List[List[Dict[str, object]]] = [[], []]
        self.no_capture_plies: int = 0
        self.ply: int = 0
        self.history: List[HistoryEntry] = []
        self.redo_stack: List[Move] = []
        self.position_counts: Dict[int, int] = {}
        self.outcome: GameOutcome = GameOutcome(status="ongoing")

        if not setup_empty:
            for sq, piece in _build_initial_pieces():
                self.board[sq] = piece
        self.zobrist_hash: int = self.compute_hash()
        self.position_counts[self.zobrist_hash] = 1

    def clone(self) -> "GameState":
        gs = GameState(victory_mode=self.victory_mode, setup_empty=True)
        gs.board = [p.copy() if p is not None else None for p in self.board]
        gs.side_to_move = self.side_to_move
        gs.captured_bodies = list(self.captured_bodies)
        gs.captured_value = list(self.captured_value)
        gs.captured_digits = list(self.captured_digits)
        gs.captured_log = [[dict(x) for x in lst] for lst in self.captured_log]
        gs.no_capture_plies = self.no_capture_plies
        gs.ply = self.ply
        gs.zobrist_hash = self.zobrist_hash
        gs.position_counts = dict(self.position_counts)
        gs.outcome = self.outcome
        return gs

    def place_piece(
        self,
        sq: int,
        color: int,
        shape: int,
        value: int,
        piece_id: Optional[int] = None,
        layer_mask: Optional[int] = None,
    ) -> Piece:
        """Helper for custom test positions and diagnostics."""
        if piece_id is None:
            used = {p.piece_id for p in self.board if p is not None}
            piece_id = 0
            while piece_id in used:
                piece_id += 1
        if shape == SHAPE_PYRAMID:
            full = (1 << len(PYRAMID_LAYERS[color])) - 1
            mask = full if layer_mask is None else layer_mask
            piece = Piece(piece_id, color, shape, value, mask)
        else:
            piece = Piece(piece_id, color, shape, value, 0)
        self.board[sq] = piece
        self.sync_hash()
        return piece

    def remove_piece(self, sq: int) -> None:
        self.board[sq] = None
        self.sync_hash()

    def sync_hash(self) -> None:
        self.zobrist_hash = self.compute_hash()
        self.position_counts = {self.zobrist_hash: 1}
        self.outcome = GameOutcome(status="ongoing")

    def compute_hash(self) -> int:
        h = 0
        for sq, p in enumerate(self.board):
            if p is not None:
                # Encode piece identity + pyramid layer mask deterministically
                k = ZOBRIST_SQ_KEYS[sq][p.piece_id]
                if p.is_pyramid:
                    k ^= _splitmix64((p.layer_mask << 8) | p.piece_id)
                h ^= k
        if self.side_to_move == BLACK:
            h ^= ZOBRIST_SIDE_KEY
        return h

    def _pieces_of(self, color: int) -> List[Tuple[int, Piece]]:
        return [(sq, p) for sq, p in enumerate(self.board) if p is not None and p.color == color]

    # ------------------------------------------------------------------
    # Geometry / reachability helpers
    # ------------------------------------------------------------------
    def can_reach_normal(self, from_sq: int, to_sq: int, piece: Optional[Piece] = None) -> bool:
        """True iff piece on from_sq can reach to_sq via an unobstructed normal move."""
        if piece is None:
            piece = self.board[from_sq]
        if piece is None or from_sq == to_sq:
            return False
        f1, r1 = sq_file(from_sq), sq_rank(from_sq)
        f2, r2 = sq_file(to_sq), sq_rank(to_sq)
        df = f2 - f1
        dr = r2 - r1
        adf, adr = abs(df), abs(dr)

        if adf == 1 and adr == 1:
            return piece.has_shape(SHAPE_CIRCLE)

        if (adf == 2 and adr == 0) or (adf == 0 and adr == 2):
            if not piece.has_shape(SHAPE_TRIANGLE):
                return False
            mid = sq_index(f1 + df // 2, r1 + dr // 2)
            return self.board[mid] is None

        if (adf == 3 and adr == 0) or (adf == 0 and adr == 3):
            if not piece.has_shape(SHAPE_SQUARE):
                return False
            sf = 0 if df == 0 else (1 if df > 0 else -1)
            sr = 0 if dr == 0 else (1 if dr > 0 else -1)
            return (
                self.board[sq_index(f1 + sf, r1 + sr)] is None
                and self.board[sq_index(f1 + 2 * sf, r1 + 2 * sr)] is None
            )
        return False

    def _normal_targets_from(self, from_sq: int, piece: Piece) -> List[int]:
        """Squares reachable by normal (non-flying) move vector with clear intermediates."""
        f, r = sq_file(from_sq), sq_rank(from_sq)
        out: List[int] = []
        if piece.has_shape(SHAPE_CIRCLE):
            for df, dr in DIAG_1:
                nf, nr = f + df, r + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    out.append(sq_index(nf, nr))
        if piece.has_shape(SHAPE_TRIANGLE):
            for df, dr in ORTH_2:
                nf, nr = f + df, r + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    mid = sq_index(f + df // 2, r + dr // 2)
                    if self.board[mid] is None:
                        out.append(sq_index(nf, nr))
        if piece.has_shape(SHAPE_SQUARE):
            for df, dr in ORTH_3:
                nf, nr = f + df, r + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    sf = 0 if df == 0 else (1 if df > 0 else -1)
                    sr = 0 if dr == 0 else (1 if dr > 0 else -1)
                    if (
                        self.board[sq_index(f + sf, r + sr)] is None
                        and self.board[sq_index(f + 2 * sf, r + 2 * sr)] is None
                    ):
                        out.append(sq_index(nf, nr))
        return out

    def _flying_targets_from(self, from_sq: int, piece: Piece) -> List[int]:
        """Empty squares reachable by flying leap (Triangle/Square/eligible Pyramid)."""
        f, r = sq_file(from_sq), sq_rank(from_sq)
        out: List[int] = []
        seen = set()
        if piece.has_shape(SHAPE_TRIANGLE):
            for df, dr in FLY_TRI:
                nf, nr = f + df, r + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    sq = sq_index(nf, nr)
                    if self.board[sq] is None and sq not in seen:
                        seen.add(sq)
                        out.append(sq)
        if piece.has_shape(SHAPE_SQUARE):
            for df, dr in FLY_SQ:
                nf, nr = f + df, r + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    sq = sq_index(nf, nr)
                    if self.board[sq] is None and sq not in seen:
                        seen.add(sq)
                        out.append(sq)
        return out

    def _is_besieged(self, target_sq: int, attacker_color: int) -> bool:
        """True iff all orthogonally adjacent in-bounds squares hold attacker_color."""
        f, r = sq_file(target_sq), sq_rank(target_sq)
        for df, dr in ORTH_1:
            nf, nr = f + df, r + dr
            if 0 <= nf < FILES and 0 <= nr < RANKS:
                p = self.board[sq_index(nf, nr)]
                if p is None or p.color != attacker_color:
                    return False
        return True

    def _orth_line_info(self, sq_a: int, sq_b: int) -> Optional[int]:
        """If sq_a and sq_b share a rank or file with only empty squares strictly between, return count d."""
        fa, ra = sq_file(sq_a), sq_rank(sq_a)
        fb, rb = sq_file(sq_b), sq_rank(sq_b)
        if fa != fb and ra != rb:
            return None
        df = 0 if fa == fb else (1 if fb > fa else -1)
        dr = 0 if ra == rb else (1 if rb > ra else -1)
        steps = max(abs(fb - fa), abs(rb - ra))
        d = steps - 1
        if d < 2:
            return None
        cf, cr = fa + df, ra + dr
        for _ in range(d):
            if self.board[sq_index(cf, cr)] is not None:
                return None
            cf += df
            cr += dr
        return d

    def _make_effect(
        self,
        target_sq: int,
        target: Piece,
        kind: str,
        attacker_sq: int,
        attacker2_sq: int,
        match_value: int,
        is_whole: bool,
        explanation: str,
    ) -> CaptureEffect:
        if target.is_pyramid:
            total = target.current_value()
            if is_whole or kind == CAP_SIEGE:
                return CaptureEffect(
                    target_sq=target_sq,
                    target_piece_id=target.piece_id,
                    target_label=target.label(),
                    kind=kind,
                    attacker_sq=attacker_sq,
                    attacker2_sq=attacker2_sq,
                    removed_layer=0,
                    removed_value=total,
                    removed_digits=count_digits(total),
                    removed_body=True,
                    explanation=explanation,
                )
            # Single layer peeled
            rem_layers = target.remaining_layers()
            is_last = len(rem_layers) == 1
            return CaptureEffect(
                target_sq=target_sq,
                target_piece_id=target.piece_id,
                target_label=target.label(),
                kind=kind,
                attacker_sq=attacker_sq,
                attacker2_sq=attacker2_sq,
                removed_layer=match_value,
                removed_value=match_value,
                removed_digits=count_digits(match_value),
                removed_body=is_last,
                explanation=explanation,
            )
        # Regular piece
        return CaptureEffect(
            target_sq=target_sq,
            target_piece_id=target.piece_id,
            target_label=target.label(),
            kind=kind,
            attacker_sq=attacker_sq,
            attacker2_sq=attacker2_sq,
            removed_layer=0,
            removed_value=target.value,
            removed_digits=count_digits(target.value),
            removed_body=True,
            explanation=explanation,
        )

    def _matching_values_against(self, target: Piece, candidate_val: int) -> List[Tuple[int, bool]]:
        """Return list of (val, is_whole) matching candidate_val on target."""
        if not target.is_pyramid:
            if target.value == candidate_val:
                return [(target.value, True)]
            return []
        matches: List[Tuple[int, bool]] = []
        total = target.current_value()
        if candidate_val == total:
            matches.append((total, True))
        spec = PYRAMID_LAYERS[target.color]
        for i, (lv, _sh) in enumerate(spec):
            if ((target.layer_mask >> i) & 1) and lv == candidate_val and lv != total:
                matches.append((lv, False))
        return matches

    def _attackers_reaching_normal(self, target_sq: int, attacker_color: int) -> List[Tuple[int, Piece]]:
        """All friendly pieces on the board that can reach target_sq via normal move."""
        tf, tr = sq_file(target_sq), sq_rank(target_sq)
        out: List[Tuple[int, Piece]] = []
        # Circles at DIAG_1
        for df, dr in DIAG_1:
            nf, nr = tf + df, tr + dr
            if 0 <= nf < FILES and 0 <= nr < RANKS:
                sq = sq_index(nf, nr)
                p = self.board[sq]
                if p is not None and p.color == attacker_color and p.has_shape(SHAPE_CIRCLE):
                    out.append((sq, p))
        # Triangles at ORTH_2
        for df, dr in ORTH_2:
            nf, nr = tf + df, tr + dr
            if 0 <= nf < FILES and 0 <= nr < RANKS:
                mid = sq_index(tf + df // 2, tr + dr // 2)
                if self.board[mid] is None:
                    sq = sq_index(nf, nr)
                    p = self.board[sq]
                    if p is not None and p.color == attacker_color and p.has_shape(SHAPE_TRIANGLE):
                        out.append((sq, p))
        # Squares at ORTH_3
        for df, dr in ORTH_3:
            nf, nr = tf + df, tr + dr
            if 0 <= nf < FILES and 0 <= nr < RANKS:
                sf = 0 if df == 0 else (1 if df > 0 else -1)
                sr = 0 if dr == 0 else (1 if dr > 0 else -1)
                if (
                    self.board[sq_index(tf + sf, tr + sr)] is None
                    and self.board[sq_index(tf + 2 * sf, tr + 2 * sr)] is None
                ):
                    sq = sq_index(nf, nr)
                    p = self.board[sq]
                    if p is not None and p.color == attacker_color and p.has_shape(SHAPE_SQUARE):
                        out.append((sq, p))
        out.sort(key=lambda pair: pair[0])
        return out

    def _ray_first_piece(self, from_sq: int, df: int, dr: int) -> Tuple[Optional[int], int]:
        """Walk orthogonally from from_sq in direction (df, dr). Return (piece_sq, empty_between)."""
        f, r = sq_file(from_sq) + df, sq_rank(from_sq) + dr
        d = 0
        while 0 <= f < FILES and 0 <= r < RANKS:
            sq = sq_index(f, r)
            if self.board[sq] is not None:
                return sq, d
            d += 1
            f += df
            r += dr
        return None, d

    def _effect_priority(self, eff: CaptureEffect) -> Tuple[int, int]:
        """Higher is better when resolving multiple matches on the same Pyramid."""
        return (eff.removed_value, 1 if eff.removed_body else 0)

    def _best_effect_for_target(
        self,
        existing: Dict[int, CaptureEffect],
        eff: CaptureEffect,
    ) -> None:
        prev = existing.get(eff.target_sq)
        if prev is None or self._effect_priority(eff) > self._effect_priority(prev):
            existing[eff.target_sq] = eff

    # ------------------------------------------------------------------
    # Triggered captures on a Normal Move (from_sq -> to_sq)
    # ------------------------------------------------------------------
    def compute_move_effects(self, from_sq: int, to_sq: int) -> Tuple[CaptureEffect, ...]:
        """Compute all captures automatically triggered by a normal move from_sq -> to_sq."""
        piece = self.board[from_sq]
        if piece is None:
            return ()
        mover = piece.color
        enemy = 1 - mover

        # Temporarily relocate piece to evaluate post-move geometry
        self.board[from_sq] = None
        self.board[to_sq] = piece
        try:
            best_by_target: Dict[int, CaptureEffect] = {}

            # 1. Assault & Eruption along the 4 orthogonal rays from to_sq
            a_vals = piece.active_values()
            for df, dr in ORTH_1:
                tsq, d = self._ray_first_piece(to_sq, df, dr)
                if tsq is None or d < 2:
                    continue
                target = self.board[tsq]
                if target is None or target.color != enemy:
                    continue
                for av in a_vals:
                    # Assault: av * d == target_val
                    prod = av * d
                    for mv, is_whole in self._matching_values_against(target, prod):
                        eff = self._make_effect(
                            tsq, target, CAP_ASSAULT, to_sq, -1, mv, is_whole,
                            f"Assault: {av} × {d} empty = {mv}",
                        )
                        self._best_effect_for_target(best_by_target, eff)
                    # Eruption: av == target_val * d
                    if av % d == 0:
                        quot = av // d
                        for mv, is_whole in self._matching_values_against(target, quot):
                            eff = self._make_effect(
                                tsq, target, CAP_ERUPTION, to_sq, -1, mv, is_whole,
                                f"Eruption: {av} ÷ {d} empty = {mv}",
                            )
                            self._best_effect_for_target(best_by_target, eff)

            # 2. Discovered Assault / Eruption along lines unblocked by vacating from_sq
            for df, dr in ((1, 0), (0, 1)):
                sq1, d1 = self._ray_first_piece(from_sq, df, dr)
                sq2, d2 = self._ray_first_piece(from_sq, -df, -dr)
                if sq1 is None or sq2 is None:
                    continue
                p1, p2 = self.board[sq1], self.board[sq2]
                if p1 is None or p2 is None or p1.color == p2.color:
                    continue
                if p1.color == mover:
                    fsq, fp, tsq, target = sq1, p1, sq2, p2
                else:
                    fsq, fp, tsq, target = sq2, p2, sq1, p1
                d = d1 + d2 + 1  # from_sq itself is now empty
                if d < 2:
                    continue
                for av in fp.active_values():
                    prod = av * d
                    for mv, is_whole in self._matching_values_against(target, prod):
                        eff = self._make_effect(
                            tsq, target, CAP_ASSAULT, fsq, -1, mv, is_whole,
                            f"Discovered Assault: {av} × {d} empty = {mv}",
                        )
                        self._best_effect_for_target(best_by_target, eff)
                    if av % d == 0:
                        quot = av // d
                        for mv, is_whole in self._matching_values_against(target, quot):
                            eff = self._make_effect(
                                tsq, target, CAP_ERUPTION, fsq, -1, mv, is_whole,
                                f"Discovered Eruption: {av} ÷ {d} empty = {mv}",
                            )
                            self._best_effect_for_target(best_by_target, eff)

            # 3. Ambuscade involving the moved piece on to_sq as one of the two attackers
            for tsq in self._normal_targets_from(to_sq, piece):
                target = self.board[tsq]
                if target is None or target.color != enemy:
                    continue
                allies = self._attackers_reaching_normal(tsq, mover)
                for a2_sq, a2 in allies:
                    if a2_sq == to_sq:
                        continue
                    a2_vals = a2.active_values()
                    for v1 in a_vals:
                        for v2 in a2_vals:
                            s = v1 + v2
                            for mv, is_whole in self._matching_values_against(target, s):
                                eff = self._make_effect(
                                    tsq, target, CAP_AMBUSCADE, to_sq, a2_sq, mv, is_whole,
                                    f"Ambuscade: {v1} + {v2} = {mv}",
                                )
                                self._best_effect_for_target(best_by_target, eff)
                            if v1 != v2:
                                diff = abs(v1 - v2)
                                for mv, is_whole in self._matching_values_against(target, diff):
                                    hi, lo = (v1, v2) if v1 > v2 else (v2, v1)
                                    eff = self._make_effect(
                                        tsq, target, CAP_AMBUSCADE, to_sq, a2_sq, mv, is_whole,
                                        f"Ambuscade: {hi} − {lo} = {mv}",
                                    )
                                    self._best_effect_for_target(best_by_target, eff)

            # 4. Siege on enemy pieces orthogonally adjacent to to_sq
            tf, tr = sq_file(to_sq), sq_rank(to_sq)
            for df, dr in ORTH_1:
                nf, nr = tf + df, tr + dr
                if 0 <= nf < FILES and 0 <= nr < RANKS:
                    nsq = sq_index(nf, nr)
                    target = self.board[nsq]
                    if target is not None and target.color == enemy and self._is_besieged(nsq, mover):
                        eff = self._make_effect(
                            nsq, target, CAP_SIEGE, to_sq, -1, 0, True,
                            "Siege: all orthogonal neighbors occupied",
                        )
                        self._best_effect_for_target(best_by_target, eff)

            return tuple(best_by_target[k] for k in sorted(best_by_target))
        finally:
            self.board[to_sq] = None
            self.board[from_sq] = piece

    # ------------------------------------------------------------------
    # Stationary capture generation
    # ------------------------------------------------------------------
    def _generate_stationary_captures(self, color: int) -> List[Move]:
        enemy = 1 - color
        moves: List[Move] = []
        seen_keys = set()

        def push(move: Move) -> None:
            key = (move.action, move.from_sq, move.to_sq, move.cap_kind, move.cap_layer, move.attacker2_sq)
            if key not in seen_keys:
                seen_keys.add(key)
                moves.append(move)

        for tsq, target in self._pieces_of(enemy):
            # 1. Siege (removes entire piece / whole Pyramid)
            if self._is_besieged(tsq, color):
                eff = self._make_effect(
                    tsq, target, CAP_SIEGE, -1, -1, 0, True,
                    "Siege: all orthogonal neighbors occupied",
                )
                push(Move(ACT_CAPTURE, -1, tsq, CAP_SIEGE, 0, -1, (eff,)))

            # 2. Meeting (normal reach + equal active value)
            reachers = self._attackers_reaching_normal(tsq, color)
            for asq, attacker in reachers:
                for av in attacker.active_values():
                    for mv, is_whole in self._matching_values_against(target, av):
                        layer_val = 0 if is_whole else mv
                        eff = self._make_effect(
                            tsq, target, CAP_MEETING, asq, -1, mv, is_whole,
                            f"Meeting: {av} = {mv}",
                        )
                        push(Move(ACT_CAPTURE, asq, tsq, CAP_MEETING, layer_val, -1, (eff,)))

            # 3. Ambuscade (pair of distinct reachers whose sum or diff matches)
            for i in range(len(reachers)):
                a1_sq, a1 = reachers[i]
                v1_list = a1.active_values()
                for j in range(i + 1, len(reachers)):
                    a2_sq, a2 = reachers[j]
                    v2_list = a2.active_values()
                    for v1 in v1_list:
                        for v2 in v2_list:
                            s = v1 + v2
                            for mv, is_whole in self._matching_values_against(target, s):
                                layer_val = 0 if is_whole else mv
                                eff = self._make_effect(
                                    tsq, target, CAP_AMBUSCADE, a1_sq, a2_sq, mv, is_whole,
                                    f"Ambuscade: {v1} + {v2} = {mv}",
                                )
                                push(Move(ACT_CAPTURE, a1_sq, tsq, CAP_AMBUSCADE, layer_val, a2_sq, (eff,)))
                            if v1 != v2:
                                diff = abs(v1 - v2)
                                hi, lo = (v1, v2) if v1 > v2 else (v2, v1)
                                for mv, is_whole in self._matching_values_against(target, diff):
                                    layer_val = 0 if is_whole else mv
                                    eff = self._make_effect(
                                        tsq, target, CAP_AMBUSCADE, a1_sq, a2_sq, mv, is_whole,
                                        f"Ambuscade: {hi} − {lo} = {mv}",
                                    )
                                    push(Move(ACT_CAPTURE, a1_sq, tsq, CAP_AMBUSCADE, layer_val, a2_sq, (eff,)))

            # 4. Assault & Eruption along orthogonal rays from target
            for df, dr in ORTH_1:
                asq, d = self._ray_first_piece(tsq, df, dr)
                if asq is None or d < 2:
                    continue
                attacker = self.board[asq]
                if attacker is None or attacker.color != color:
                    continue
                for av in attacker.active_values():
                    prod = av * d
                    for mv, is_whole in self._matching_values_against(target, prod):
                        layer_val = 0 if is_whole else mv
                        eff = self._make_effect(
                            tsq, target, CAP_ASSAULT, asq, -1, mv, is_whole,
                            f"Assault: {av} × {d} empty = {mv}",
                        )
                        push(Move(ACT_CAPTURE, asq, tsq, CAP_ASSAULT, layer_val, -1, (eff,)))
                    if av % d == 0:
                        quot = av // d
                        for mv, is_whole in self._matching_values_against(target, quot):
                            layer_val = 0 if is_whole else mv
                            eff = self._make_effect(
                                tsq, target, CAP_ERUPTION, asq, -1, mv, is_whole,
                                f"Eruption: {av} ÷ {d} empty = {mv}",
                            )
                            push(Move(ACT_CAPTURE, asq, tsq, CAP_ERUPTION, layer_val, -1, (eff,)))

        return moves

    def generate_legal_moves(self) -> List[Move]:
        """Generate every legal action for side_to_move."""
        if self.outcome.status != "ongoing":
            return []
        color = self.side_to_move
        moves: List[Move] = []

        # Normal moves (to empty squares) + Flying moves (to empty squares)
        for sq, piece in self._pieces_of(color):
            for tsq in self._normal_targets_from(sq, piece):
                if self.board[tsq] is None:
                    effects = self.compute_move_effects(sq, tsq)
                    moves.append(Move(ACT_MOVE, sq, tsq, effects=effects))
            for tsq in self._flying_targets_from(sq, piece):
                moves.append(Move(ACT_FLY, sq, tsq))

        # Stationary captures
        moves.extend(self._generate_stationary_captures(color))
        return moves

    def legal_moves_by_notation(self) -> Dict[str, Move]:
        return {m.notation(): m for m in self.generate_legal_moves()}

    # ------------------------------------------------------------------
    # Apply / Undo
    # ------------------------------------------------------------------
    def _apply_effect(
        self,
        eff: CaptureEffect,
        capturer_color: int,
        restored: List[Tuple[int, Piece]],
        log_added: List[Dict[str, object]],
    ) -> None:
        target = self.board[eff.target_sq]
        if target is None:
            return
        restored.append((eff.target_sq, target.copy()))

        if target.is_pyramid and eff.removed_layer > 0:
            # Remove one matching layer bit (lowest matching index for determinism)
            spec = PYRAMID_LAYERS[target.color]
            removed_idx = None
            for i, (lv, _sh) in enumerate(spec):
                if ((target.layer_mask >> i) & 1) and lv == eff.removed_layer:
                    removed_idx = i
                    break
            if removed_idx is None:
                raise RuntimeError(f"Pyramid layer {eff.removed_layer} not present on {target.label()}")
            target.layer_mask &= ~(1 << removed_idx)
            if target.layer_mask == 0:
                self.board[eff.target_sq] = None
        else:
            self.board[eff.target_sq] = None

        self.captured_value[capturer_color] += eff.removed_value
        self.captured_digits[capturer_color] += eff.removed_digits
        if eff.removed_body:
            self.captured_bodies[capturer_color] += 1
        entry = eff.to_dict()
        entry["ply"] = self.ply + 1
        entry["by"] = "white" if capturer_color == WHITE else "black"
        self.captured_log[capturer_color].append(entry)
        log_added.append(entry)

    def apply_move(self, move: Move, clear_redo: bool = True) -> GameOutcome:
        """Apply a validated legal Move and return the updated GameOutcome."""
        if self.outcome.status != "ongoing":
            raise ValueError("Game has already ended")

        side = self.side_to_move
        prev_hash = self.zobrist_hash
        prev_no_cap = self.no_capture_plies
        prev_bodies = list(self.captured_bodies)
        prev_values = list(self.captured_value)
        prev_digits = list(self.captured_digits)
        prev_outcome = self.outcome
        restored: List[Tuple[int, Piece]] = []
        log_added: List[Dict[str, object]] = []

        if move.action in (ACT_MOVE, ACT_FLY):
            piece = self.board[move.from_sq]
            if piece is None or piece.color != side:
                raise ValueError(f"No friendly piece on {sq_name(move.from_sq)}")
            if self.board[move.to_sq] is not None:
                raise ValueError(f"Destination {sq_name(move.to_sq)} is not empty")
            self.board[move.from_sq] = None
            self.board[move.to_sq] = piece
            for eff in move.effects:
                self._apply_effect(eff, side, restored, log_added)
            moved_from, moved_to = move.from_sq, move.to_sq
        elif move.action == ACT_CAPTURE:
            for eff in move.effects:
                self._apply_effect(eff, side, restored, log_added)
            moved_from, moved_to = -1, -1
        else:
            raise ValueError(f"Unknown move action: {move.action!r}")

        if move.effects:
            self.no_capture_plies = 0
        else:
            self.no_capture_plies += 1

        self.ply += 1
        self.side_to_move = 1 - side
        self.zobrist_hash = self.compute_hash()
        self.position_counts[self.zobrist_hash] = self.position_counts.get(self.zobrist_hash, 0) + 1

        self.history.append(HistoryEntry(
            move=move,
            side=side,
            prev_hash=prev_hash,
            prev_no_capture_plies=prev_no_cap,
            prev_bodies=prev_bodies,
            prev_values=prev_values,
            prev_digits=prev_digits,
            prev_outcome=prev_outcome,
            moved_piece_sq_from=moved_from,
            moved_piece_sq_to=moved_to,
            restored_pieces=restored,
            captured_items_added=log_added,
        ))
        if clear_redo:
            self.redo_stack.clear()

        self.outcome = self.evaluate_outcome(last_mover=side)
        return self.outcome

    def play_notation(self, notation: str) -> Move:
        """Find and execute a legal move by wire notation string."""
        legal = self.legal_moves_by_notation()
        if notation not in legal:
            raise ValueError(f"Illegal move notation: {notation!r}")
        move = legal[notation]
        self.apply_move(move)
        return move

    def undo(self) -> Optional[Move]:
        if not self.history:
            return None
        ent = self.history.pop()
        cur_cnt = self.position_counts.get(self.zobrist_hash, 0)
        if cur_cnt <= 1:
            self.position_counts.pop(self.zobrist_hash, None)
        else:
            self.position_counts[self.zobrist_hash] = cur_cnt - 1

        # Restore captured pieces/layers in reverse order
        for sq, piece_copy in reversed(ent.restored_pieces):
            self.board[sq] = piece_copy

        # Move piece back
        if ent.moved_piece_sq_from >= 0:
            self.board[ent.moved_piece_sq_from] = self.board[ent.moved_piece_sq_to]
            self.board[ent.moved_piece_sq_to] = None

        # Pop captured log entries
        if ent.captured_items_added:
            n = len(ent.captured_items_added)
            del self.captured_log[ent.side][-n:]

        self.side_to_move = ent.side
        self.ply -= 1
        self.zobrist_hash = ent.prev_hash
        self.no_capture_plies = ent.prev_no_capture_plies
        self.captured_bodies = ent.prev_bodies
        self.captured_value = ent.prev_values
        self.captured_digits = ent.prev_digits
        self.outcome = ent.prev_outcome
        self.redo_stack.append(ent.move)
        return ent.move

    def redo(self) -> Optional[Move]:
        if not self.redo_stack:
            return None
        mv = self.redo_stack.pop()
        self.apply_move(mv, clear_redo=False)
        return mv

    # ------------------------------------------------------------------
    # Victory & Draw detection
    # ------------------------------------------------------------------
    @staticmethod
    def check_triad(a: int, b: int, c: int) -> List[str]:
        """Given strictly ascending values a < b < c, return satisfied progression types."""
        found: List[str] = []
        if 2 * b == a + c:
            found.append("Arithmetic")
        if b * b == a * c:
            found.append("Geometric")
        if b * (a + c) == 2 * a * c:
            found.append("Harmonic")
        return found

    def find_best_proper_victory(self, color: int) -> Optional[GameOutcome]:
        """Check all collinear 3- and 4-piece subsets strictly inside the enemy half."""
        in_enemy = [
            (sq, p.current_value())
            for sq, p in self._pieces_of(color)
            if is_in_enemy_half(color, sq)
        ]
        if len(in_enemy) < 3:
            return None

        # Group pieces by every line passing through >= 3 pieces:
        # rank (r), file (f), main diag (f - r), anti diag (f + r)
        lines: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for sq, val in in_enemy:
            f, r = sq_file(sq), sq_rank(sq)
            for key in ((0, r), (1, f), (2, f - r), (3, f + r)):
                lines.setdefault(key, []).append((sq, val))

        best_rank = 0
        best_outcome: Optional[GameOutcome] = None

        for pts in lines.values():
            if len(pts) < 3:
                continue
            pts_sorted = sorted(pts, key=lambda x: (x[1], x[0]))
            n = len(pts_sorted)

            # Check 4-piece progressions first (Major / Excellentissima)
            if n >= 4:
                for i in range(n - 3):
                    s0, v0 = pts_sorted[i]
                    for j in range(i + 1, n - 2):
                        s1, v1 = pts_sorted[j]
                        if v1 <= v0:
                            continue
                        for k in range(j + 1, n - 1):
                            s2, v2 = pts_sorted[k]
                            if v2 <= v1:
                                continue
                            for m in range(k + 1, n):
                                s3, v3 = pts_sorted[m]
                                if v3 <= v2:
                                    continue
                                types = set()
                                for a, b, c in ((v0, v1, v2), (v0, v1, v3), (v0, v2, v3), (v1, v2, v3)):
                                    types.update(self.check_triad(a, b, c))
                                # Also recognize classical 4-term geometric proportion a:b = c:d
                                if v0 * v3 == v1 * v2:
                                    types.add("Geometric")
                                if len(types) >= 3 and best_rank < 3:
                                    best_rank = 3
                                    ordered = tuple(sorted(types))
                                    best_outcome = GameOutcome(
                                        status="win",
                                        winner=color,
                                        reason=f"Victoria Excellentissima ({', '.join(ordered)})",
                                        category="proper",
                                        tier="Excellentissima",
                                        progression_types=ordered,
                                        winning_squares=(s0, s1, s2, s3),
                                        winning_values=(v0, v1, v2, v3),
                                    )
                                elif len(types) == 2 and best_rank < 2:
                                    best_rank = 2
                                    ordered = tuple(sorted(types))
                                    best_outcome = GameOutcome(
                                        status="win",
                                        winner=color,
                                        reason=f"Victoria Major ({', '.join(ordered)})",
                                        category="proper",
                                        tier="Major",
                                        progression_types=ordered,
                                        winning_squares=(s0, s1, s2, s3),
                                        winning_values=(v0, v1, v2, v3),
                                    )

            # Check 3-piece progressions (Magna)
            if best_rank < 1:
                for i in range(n - 2):
                    s0, v0 = pts_sorted[i]
                    for j in range(i + 1, n - 1):
                        s1, v1 = pts_sorted[j]
                        if v1 <= v0:
                            continue
                        for k in range(j + 1, n):
                            s2, v2 = pts_sorted[k]
                            if v2 <= v1:
                                continue
                            types = self.check_triad(v0, v1, v2)
                            if types:
                                best_rank = 1
                                ordered = tuple(types)
                                best_outcome = GameOutcome(
                                    status="win",
                                    winner=color,
                                    reason=f"Victoria Magna ({', '.join(ordered)} Progression)",
                                    category="proper",
                                    tier="Magna",
                                    progression_types=ordered,
                                    winning_squares=(s0, s1, s2),
                                    winning_values=(v0, v1, v2),
                                )
                                break
                        if best_rank >= 1:
                            break
                    if best_rank >= 1:
                        break

        return best_outcome

    def evaluate_outcome(self, last_mover: Optional[int] = None) -> GameOutcome:
        cfg = VICTORY_MODES[self.victory_mode]
        check_order = [last_mover, 1 - last_mover] if last_mover is not None else [WHITE, BLACK]

        # 1. Proper Victory takes precedence
        if cfg["proper"]:
            for color in check_order:
                pv = self.find_best_proper_victory(color)
                if pv is not None:
                    return pv

        # 2. Common Victories
        bodies_req = cfg["bodies"]
        goods_req = cfg["goods"]
        honor_req = cfg["honor"]
        max_digits = cfg["max_digits"]

        for color in check_order:
            b = self.captured_bodies[color]
            v = self.captured_value[color]
            d = self.captured_digits[color]

            if bodies_req is not None and b >= int(bodies_req):
                return GameOutcome(
                    status="win",
                    winner=color,
                    reason=f"Victoria de Corpore ({b} bodies captured)",
                    category="common",
                    tier="De Corpore",
                )
            if goods_req is not None and v >= int(goods_req):
                if max_digits is None:
                    return GameOutcome(
                        status="win",
                        winner=color,
                        reason=f"Victoria de Bonis ({v} value captured)",
                        category="common",
                        tier="De Bonis",
                    )
                if d <= int(max_digits):
                    return GameOutcome(
                        status="win",
                        winner=color,
                        reason=f"Victoria de Lite ({v} value in {d} digits)",
                        category="common",
                        tier="De Lite",
                    )
            if honor_req is not None:
                hb, hv = honor_req  # type: ignore[misc]
                if b >= hb and v >= hv:
                    if max_digits is None:
                        return GameOutcome(
                            status="win",
                            winner=color,
                            reason=f"Victoria de Honore ({b} bodies, {v} value)",
                            category="common",
                            tier="De Honore",
                        )
                    if d <= int(max_digits):
                        return GameOutcome(
                            status="win",
                            winner=color,
                            reason=f"Victoria de Honore Liteque ({b} bodies, {v} value, {d} digits)",
                            category="common",
                            tier="De Honore Liteque",
                        )

        # 3. Draws
        if self.position_counts.get(self.zobrist_hash, 0) >= 3:
            return GameOutcome(
                status="draw",
                winner=None,
                reason="Draw by threefold repetition",
                category="draw",
                tier="Repetition",
            )
        if self.no_capture_plies >= MAX_NO_CAPTURE_PLIES:
            return GameOutcome(
                status="draw",
                winner=None,
                reason=f"Draw by {MAX_NO_CAPTURE_PLIES}-ply quiet move limit",
                category="draw",
                tier="Quiet Clock",
            )

        # 4. No legal action -> side to move loses
        prev_status = self.outcome
        self.outcome = GameOutcome(status="ongoing")
        has_move = bool(self.generate_legal_moves())
        self.outcome = prev_status
        if not has_move:
            winner = 1 - self.side_to_move
            return GameOutcome(
                status="win",
                winner=winner,
                reason="Opponent has no legal moves",
                category="stalemate",
                tier="Immobilization",
            )

        return GameOutcome(status="ongoing")

    def to_dict(self, include_legal_moves: bool = True) -> Dict[str, object]:
        board_items = []
        for sq, p in enumerate(self.board):
            if p is not None:
                d = p.to_dict()
                d["sq"] = sq_name(sq)
                d["sqIndex"] = sq
                d["file"] = sq_file(sq)
                d["rank"] = sq_rank(sq)
                board_items.append(d)

        history_items = []
        for idx, ent in enumerate(self.history):
            history_items.append({
                "ply": idx + 1,
                "side": "white" if ent.side == WHITE else "black",
                "move": ent.move.to_dict(),
            })

        return {
            "victoryMode": self.victory_mode,
            "victoryModeInfo": VICTORY_MODES[self.victory_mode],
            "victoryModes": {k: v["label"] for k, v in VICTORY_MODES.items()},
            "sideToMove": "white" if self.side_to_move == WHITE else "black",
            "ply": self.ply,
            "noCapturePlies": self.no_capture_plies,
            "maxNoCapturePlies": MAX_NO_CAPTURE_PLIES,
            "zobristHash": f"{self.zobrist_hash:016x}",
            "repetitionCount": self.position_counts.get(self.zobrist_hash, 1),
            "pieces": board_items,
            "captured": {
                "white": {
                    "bodies": self.captured_bodies[WHITE],
                    "value": self.captured_value[WHITE],
                    "digits": self.captured_digits[WHITE],
                    "log": self.captured_log[WHITE],
                },
                "black": {
                    "bodies": self.captured_bodies[BLACK],
                    "value": self.captured_value[BLACK],
                    "digits": self.captured_digits[BLACK],
                    "log": self.captured_log[BLACK],
                },
            },
            "outcome": self.outcome.to_dict(),
            "canUndo": len(self.history) > 0,
            "canRedo": len(self.redo_stack) > 0,
            "history": history_items,
            "legalMoves": [m.to_dict() for m in self.generate_legal_moves()] if include_legal_moves else [],
        }

    def ascii_board(self) -> str:
        lines = []
        for r in range(RANKS - 1, -1, -1):
            row = [f"{r + 1:2d}|"]
            for f in range(FILES):
                p = self.board[sq_index(f, r)]
                row.append(f"{p.label():>5s}" if p is not None else "    .")
            lines.append(" ".join(row))
            if r == 8:
                lines.append("  +" + "-" * 48)
        lines.append("     " + " ".join(f"   {chr(ord('a') + f)} " for f in range(FILES)))
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # RFN (Rithmomachia Forsyth Notation) & RGN (Game Notation) — v1.0
    # ------------------------------------------------------------------
    MODE_TO_RFN = {
        "standard": "std",
        "classic_proper": "prp",
        "honor": "hon",
        "de_corpore": "crp",
        "de_bonis": "bon",
        "de_lite": "lit",
        "de_honore_liteque": "hlq",
    }
    RFN_TO_MODE = {v: k for k, v in MODE_TO_RFN.items()}

    # Canonical twin IDs: only White Circle 4 (id 1 vs 6) and Black Circle 9 (id 24 vs 33) duplicate
    TWIN_SECOND_IDS = {6, 33}

    def to_rfn(self) -> str:
        """Serialize complete game state into a lossless single-line RFN v1.0 string."""
        rank_strs: List[str] = []
        for r in range(RANKS - 1, -1, -1):
            tokens: List[str] = []
            empty_run = 0
            for f in range(FILES):
                p = self.board[sq_index(f, r)]
                if p is None:
                    empty_run += 1
                    continue
                if empty_run > 0:
                    tokens.append(str(empty_run))
                    empty_run = 0
                ch = SHAPE_CODE[p.shape]
                if p.color == BLACK:
                    ch = ch.lower()
                if p.is_pyramid:
                    spec = PYRAMID_LAYERS[p.color]
                    layers = [str(val) for i, (val, _sh) in enumerate(spec) if (p.layer_mask >> i) & 1]
                    tokens.append(f"{ch}{p.current_value()}[{'.'.join(layers)}]")
                else:
                    suf = "b" if p.piece_id in self.TWIN_SECOND_IDS else ""
                    tokens.append(f"{ch}{p.value}{suf}")
            if empty_run > 0:
                tokens.append(str(empty_run))
            rank_strs.append(",".join(tokens))

        side = "w" if self.side_to_move == WHITE else "b"
        wt = f"{self.captured_bodies[WHITE]}/{self.captured_value[WHITE]}/{self.captured_digits[WHITE]}"
        bt = f"{self.captured_bodies[BLACK]}/{self.captured_value[BLACK]}/{self.captured_digits[BLACK]}"
        mode_code = self.MODE_TO_RFN[self.victory_mode]
        return f"{'/'.join(rank_strs)} {side} {wt} {bt} {self.no_capture_plies} {self.ply} {mode_code}"

    @classmethod
    def from_rfn(cls, rfn: str) -> "GameState":
        """Parse an RFN v1.0 string losslessly into a GameState."""
        parts = rfn.strip().split()
        if len(parts) != 7:
            raise ValueError(f"RFN must have 7 space-separated fields, got {len(parts)}")
        board_s, side_s, wt_s, bt_s, quiet_s, ply_s, mode_s = parts
        if mode_s not in cls.RFN_TO_MODE:
            raise ValueError(f"Unknown RFN victory mode code: {mode_s!r}")
        if side_s not in ("w", "b"):
            raise ValueError(f"Invalid RFN side: {side_s!r}")

        gs = cls(victory_mode=cls.RFN_TO_MODE[mode_s], setup_empty=True)
        gs.side_to_move = WHITE if side_s == "w" else BLACK

        # Lookup table from canonical (color, shape, value) -> list of canonical piece_ids
        init_map: Dict[Tuple[int, int, int], List[int]] = {}
        for _sq, bp in _build_initial_pieces():
            init_map.setdefault((bp.color, bp.shape, bp.value), []).append(bp.piece_id)
        used_ids = set()

        ranks = board_s.split("/")
        if len(ranks) != RANKS:
            raise ValueError(f"RFN must have {RANKS} ranks, got {len(ranks)}")
        shape_lookup = {"C": SHAPE_CIRCLE, "T": SHAPE_TRIANGLE, "S": SHAPE_SQUARE, "P": SHAPE_PYRAMID}

        for r_idx, r_str in enumerate(ranks):
            r = RANKS - 1 - r_idx
            f = 0
            if not r_str:
                raise ValueError(f"Empty rank string at rank {r + 1}")
            for tok in r_str.split(","):
                if tok.isdigit():
                    run = int(tok)
                    if not (1 <= run <= FILES):
                        raise ValueError(f"Invalid empty run {run} at rank {r + 1}")
                    f += run
                    continue
                if f >= FILES:
                    raise ValueError(f"Rank {r + 1} overflows {FILES} files")
                ch = tok[0]
                up = ch.upper()
                if up not in shape_lookup:
                    raise ValueError(f"Invalid piece token {tok!r} at rank {r + 1}")
                color = WHITE if ch.isupper() else BLACK
                shape = shape_lookup[up]
                if shape == SHAPE_PYRAMID:
                    lb = tok.find("[")
                    rb = tok.find("]")
                    if lb < 0 or rb != len(tok) - 1:
                        raise ValueError(f"Invalid Pyramid token {tok!r}")
                    total_claimed = int(tok[1:lb])
                    layer_vals = [int(x) for x in tok[lb + 1:rb].split(".") if x]
                    spec = PYRAMID_LAYERS[color]
                    val_to_idx = {v: i for i, (v, _s) in enumerate(spec)}
                    mask = 0
                    calc_sum = 0
                    for lv in layer_vals:
                        if lv not in val_to_idx:
                            raise ValueError(f"Invalid Pyramid layer {lv} in {tok!r}")
                        bit = 1 << val_to_idx[lv]
                        if mask & bit:
                            raise ValueError(f"Duplicate Pyramid layer {lv} in {tok!r}")
                        mask |= bit
                        calc_sum += lv
                    if calc_sum != total_claimed:
                        raise ValueError(f"Pyramid total mismatch: {total_claimed} != {calc_sum}")
                    pid = init_map[(color, shape, sum(v for v, _ in spec))][0]
                    if pid in used_ids:
                        raise ValueError(f"Duplicate Pyramid {tok!r}")
                    used_ids.add(pid)
                    base_val = sum(v for v, _ in spec)
                    gs.board[sq_index(f, r)] = Piece(pid, color, shape, base_val, mask)
                else:
                    is_twin_b = tok.endswith("b")
                    val_str = tok[1:-1] if is_twin_b else tok[1:]
                    val = int(val_str)
                    cands = init_map.get((color, shape, val), [])
                    if not cands:
                        raise ValueError(f"Unknown canonical piece token {tok!r}")
                    if is_twin_b:
                        if len(cands) < 2:
                            raise ValueError(f"Twin suffix 'b' invalid for {tok!r}")
                        pid = cands[1]
                    else:
                        pid = next((c for c in cands if c not in used_ids), cands[0])
                    if pid in used_ids:
                        raise ValueError(f"Duplicate piece ID for token {tok!r}")
                    used_ids.add(pid)
                    gs.board[sq_index(f, r)] = Piece(pid, color, shape, val, 0)
                f += 1
            if f != FILES:
                raise ValueError(f"Rank {r + 1} has {f} squares, expected {FILES}")

        def parse_tally(s: str) -> Tuple[int, int, int]:
            xs = s.split("/")
            if len(xs) != 3:
                raise ValueError(f"Invalid tally {s!r}")
            return int(xs[0]), int(xs[1]), int(xs[2])

        wb, wv, wd = parse_tally(wt_s)
        bb, bv, bd = parse_tally(bt_s)
        gs.captured_bodies = [wb, bb]
        gs.captured_value = [wv, bv]
        gs.captured_digits = [wd, bd]
        gs.no_capture_plies = int(quiet_s)
        gs.ply = int(ply_s)
        gs.sync_hash()
        gs.outcome = gs.evaluate_outcome(1 - gs.side_to_move)
        return gs

    def result_token(self) -> str:
        if self.outcome.status == "ongoing":
            return "*"
        if self.outcome.status == "draw":
            return "1/2-1/2"
        return "1-0" if self.outcome.winner == WHITE else "0-1"

    def to_rgn(
        self,
        headers: Optional[Dict[str, str]] = None,
        comments: Optional[Dict[int, str]] = None,
        start_rfn: Optional[str] = None,
    ) -> str:
        """Export full game history as portable RGN v1.0 text (PGN-equivalent)."""
        hdr: Dict[str, str] = {
            "Event": "Rithmomachia Game",
            "Site": "Local",
            "Date": "2026.12.27",
            "Round": "1",
            "White": "White",
            "Black": "Black",
            "Mode": self.MODE_TO_RFN[self.victory_mode],
            "Result": self.result_token(),
        }
        if self.outcome.status != "ongoing" and self.outcome.reason:
            hdr["Termination"] = self.outcome.reason
        if headers:
            hdr.update(headers)
        if start_rfn:
            hdr["RFN"] = start_rfn

        lines = [f'[{k} "{v}"]' for k, v in hdr.items()]
        lines.append("")

        toks: List[str] = []
        cmap = comments or {}
        for idx, ent in enumerate(self.history):
            ply_1 = idx + 1
            if ent.side == WHITE:
                toks.append(f"{idx // 2 + 1}.")
            elif idx == 0:
                toks.append("1...")
            toks.append(ent.move.notation())
            if ply_1 in cmap and cmap[ply_1].strip():
                toks.append("{" + cmap[ply_1].strip().replace("}", ")") + "}")
        toks.append(hdr["Result"])
        lines.append(" ".join(toks))
        return "\n".join(lines) + "\n"

    @classmethod
    def from_rgn(cls, text: str) -> Tuple["GameState", Dict[str, str], Dict[int, str]]:
        """Parse an RGN v1.0 game record and replay every move losslessly."""
        headers: Dict[str, str] = {}
        body_lines: List[str] = []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith("[") and line.endswith("]"):
                inner = line[1:-1]
                sp = inner.find(" ")
                if sp < 0:
                    raise ValueError(f"Malformed RGN tag: {raw_line!r}")
                key = inner[:sp].strip()
                val = inner[sp + 1:].strip()
                if val.startswith('"') and val.endswith('"'):
                    val = val[1:-1]
                headers[key] = val
            else:
                # Strip inline semicolon comments
                sc = line.find(";")
                if sc >= 0:
                    line = line[:sc]
                body_lines.append(line)

        if "RFN" in headers:
            gs = cls.from_rfn(headers["RFN"])
        else:
            mode_code = headers.get("Mode", "std")
            mode = cls.RFN_TO_MODE.get(mode_code, "standard")
            gs = cls(victory_mode=mode)

        movetext = " ".join(body_lines)
        comments: Dict[int, str] = {}
        i = 0
        n = len(movetext)
        while i < n:
            while i < n and movetext[i].isspace():
                i += 1
            if i >= n:
                break
            if movetext[i] == "{":
                end = movetext.find("}", i + 1)
                if end < 0:
                    raise ValueError("Unterminated RGN brace comment")
                comments[gs.ply] = movetext[i + 1:end].strip()
                i = end + 1
                continue
            j = i
            while j < n and not movetext[j].isspace() and movetext[j] != "{":
                j += 1
            tok = movetext[i:j]
            i = j
            if tok in ("1-0", "0-1", "1/2-1/2", "*"):
                break
            # Skip move number tokens like "1." or "1..."
            if tok.rstrip(".").isdigit():
                continue
            gs.play_notation(tok)

        return gs, headers, comments
