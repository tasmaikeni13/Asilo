"""Bit-exact differential fuzzer: Phase 2 Python core vs Phase 3 C++ engine.

Verifies identical Zobrist hashes, legal move sets, wire notations, capture tallies
(bodies/value/digits), quiet clocks, and terminal win/draw outcomes across:
  1. Startpos & opening sequences
  2. Handcrafted edge cases (Assault d=14, double-trigger Pyramid tie-break,
     Discovered Assault, Pyramid peeling to 0 / shape loss / opponent Proper Win,
     Corner Siege, canonical Proper Excellentissima & Major, stalemate, 3-fold
     repetition, 100-ply quiet clock draw, 5 server presets, strict RFN rejects)
  3. 60 randomized games (up to 75 plies, ~0.68 capture bias) hitting terminal states.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "game"))

from rithmomachia_core import (
    BLACK,
    SHAPE_CIRCLE,
    SHAPE_PYRAMID,
    SHAPE_SQUARE,
    SHAPE_TRIANGLE,
    WHITE,
    GameState,
    parse_sq,
)
from server import PRESET_LIST, _make_preset

ENGINE_EXE = ROOT / "engine" / "bin" / "asilo.exe"


class EngineClient:
    def __init__(self, exe: Path) -> None:
        self.proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def readline(self) -> str:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Engine exited unexpectedly. stderr={err}")
        return line.strip()

    def get_state(self) -> dict:
        self.send("state")
        return json.loads(self.readline())

    def close(self) -> None:
        try:
            self.send("quit")
        except Exception:
            pass
        self.proc.wait(timeout=5)


def gs_to_custom_cmd(gs: GameState) -> str:
    side = "w" if gs.side_to_move == WHITE else "b"
    items = []
    for sq, p in enumerate(gs.board):
        if p is not None:
            mask = p.layer_mask if p.is_pyramid else 255
            items.append(f"{p.piece_id} {sq} {mask}")
    return (
        f"position custom {side} "
        f"{gs.captured_bodies[0]} {gs.captured_value[0]} {gs.captured_digits[0]} "
        f"{gs.captured_bodies[1]} {gs.captured_value[1]} {gs.captured_digits[1]} "
        f"{gs.no_capture_plies} {len(items)} " + " ".join(items)
    )


def map_py_status(gs: GameState) -> tuple[int, int]:
    if gs.outcome.status == "ongoing":
        return 0, -1
    if gs.outcome.status == "draw":
        return 2, -1
    return 1, (-1 if gs.outcome.winner is None else gs.outcome.winner)


def assert_states_match(gs: GameState, cstate: dict, label: str) -> None:
    py_hash = f"{gs.zobrist_hash:016x}"
    assert cstate["hash"] == py_hash, f"[{label}] Hash mismatch: py={py_hash} cpp={cstate['hash']}"
    py_rfn = gs.to_rfn()
    assert cstate.get("rfn") == py_rfn, f"[{label}] RFN mismatch:\n  py ={py_rfn}\n  cpp={cstate.get('rfn')}"
    py_side = "white" if gs.side_to_move == WHITE else "black"
    assert cstate["side"] == py_side, f"[{label}] Side mismatch: py={py_side} cpp={cstate['side']}"
    assert cstate["bodies"] == gs.captured_bodies, f"[{label}] Bodies mismatch: py={gs.captured_bodies} cpp={cstate['bodies']}"
    assert cstate["value"] == gs.captured_value, f"[{label}] Value mismatch: py={gs.captured_value} cpp={cstate['value']}"
    assert cstate["digits"] == gs.captured_digits, f"[{label}] Digits mismatch: py={gs.captured_digits} cpp={cstate['digits']}"
    assert cstate["quiet"] == gs.no_capture_plies, f"[{label}] Quiet mismatch: py={gs.no_capture_plies} cpp={cstate['quiet']}"
    ps, pw = map_py_status(gs)
    assert cstate["status"] == ps and cstate["winner"] == pw, (
        f"[{label}] Outcome mismatch: py=({ps},{pw},{gs.outcome.reason}) cpp=({cstate['status']},{cstate['winner']})"
    )
    py_moves = sorted(m.notation() for m in gs.generate_legal_moves())
    cpp_moves = sorted(cstate["moves"])
    if py_moves != cpp_moves:
        only_py = sorted(set(py_moves) - set(cpp_moves))
        only_cpp = sorted(set(cpp_moves) - set(py_moves))
        raise AssertionError(
            f"[{label}] Move set mismatch!\n  only_py ({len(only_py)}): {only_py[:15]}\n"
            f"  only_cpp ({len(only_cpp)}): {only_cpp[:15]}\n{gs.ascii_board()}"
        )


def test_custom_edge_cases(eng: EngineClient) -> None:
    def check(name: str, setup_fn, moves: list[str] = []) -> None:
        gs = GameState(victory_mode="standard", setup_empty=True)
        setup_fn(gs)
        gs.sync_hash()
        gs.outcome = gs.evaluate_outcome(1 - gs.side_to_move)
        eng.send("position rfn " + gs.to_rfn())
        assert_states_match(gs, eng.get_state(), f"custom:{name}:init")
        for i, mv in enumerate(moves):
            gs.play_notation(mv)
            eng.send("position rfn " + gs.to_rfn())
            assert_states_match(gs, eng.get_state(), f"custom:{name}:step{i}:{mv}")

    # 1. Double-trigger on Black Pyramid (Disc. Assault 16*4=64 vs Ambuscade 20-4=16 -> tie-break removes 64)
    def setup_pyr_double_trigger(gs: GameState) -> None:
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 16, piece_id=7)
        gs.place_piece(parse_sq("d8"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_TRIANGLE, 20, piece_id=10)
        gs.place_piece(parse_sq("d10"), BLACK, SHAPE_PYRAMID, 190, piece_id=43)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    check("pyr_double_trigger", setup_pyr_double_trigger, ["d8-e9xd10/64"])

    # 1b. Pure Discovered Assault on Black Pyramid (16*4=64)
    def setup_pyr_disc(gs: GameState) -> None:
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 16, piece_id=7)
        gs.place_piece(parse_sq("d8"), WHITE, SHAPE_TRIANGLE, 25, piece_id=16)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_TRIANGLE, 9, piece_id=17)
        gs.place_piece(parse_sq("d10"), BLACK, SHAPE_PYRAMID, 190, piece_id=43)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    check("pyr_disc_assault", setup_pyr_disc, ["d8-b8xd10/64"])

    # 2. White Pyramid peeling + losing Triangle shape (only S25 remains)
    def setup_pyr_lose_shape(gs: GameState) -> None:
        # White Pyramid P91 bits: 0=C1, 1=C4, 2=T9, 3=T16, 4=S25, 5=S36
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_PYRAMID, 91, piece_id=13, layer_mask=(1 << 2) | (1 << 4))
        gs.place_piece(parse_sq("e6"), BLACK, SHAPE_CIRCLE, 9, piece_id=24)
        gs.place_piece(parse_sq("f13"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
        gs.side_to_move = BLACK
    gs_shape = GameState(victory_mode="standard", setup_empty=True)
    setup_pyr_lose_shape(gs_shape)
    gs_shape.sync_hash()
    gs_shape.outcome = gs_shape.evaluate_outcome(1 - gs_shape.side_to_move)
    eng.send("position rfn " + gs_shape.to_rfn())
    assert_states_match(gs_shape, eng.get_state(), "custom:pyr_shape_check:init")
    # Confirm Triangle moves exist while White is to move before peeling
    gs_shape_w = GameState(victory_mode="standard", setup_empty=True)
    setup_pyr_lose_shape(gs_shape_w)
    gs_shape_w.side_to_move = WHITE
    gs_shape_w.sync_hash()
    gs_shape_w.outcome = gs_shape_w.evaluate_outcome(1 - gs_shape_w.side_to_move)
    eng.send("position rfn " + gs_shape_w.to_rfn())
    cs_shape_w = eng.get_state()
    assert_states_match(gs_shape_w, cs_shape_w, "custom:pyr_shape_check:init_w")
    assert any(m.startswith("d5-d7") for m in cs_shape_w["moves"]) and "d5~e7" in cs_shape_w["moves"], (
        "Unpeeled Pyramid missing expected Triangle moves!"
    )
    # Reload Black-to-move position, peel T9, and confirm Triangle moves vanish while Square moves remain
    eng.send("position rfn " + gs_shape.to_rfn())
    gs_shape.play_notation("xe6@d5:M:9")
    eng.send("position rfn " + gs_shape.to_rfn())
    cs_shape = eng.get_state()
    assert_states_match(gs_shape, cs_shape, "custom:pyr_shape_check:after_peel")
    assert not any(m.startswith("d5-d7") for m in cs_shape["moves"]) and "d5~e7" not in cs_shape["moves"], (
        "Peeled Pyramid kept Triangle move!"
    )
    assert "d5-d8" in cs_shape["moves"] and "d5~e8" in cs_shape["moves"], "Peeled Pyramid lost Square move!"

    # 2b. Pyramid peel to 0 layers (removes entire piece and increments cap_bodies)
    def setup_pyr_peel_zero(gs: GameState) -> None:
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_PYRAMID, 91, piece_id=13, layer_mask=(1 << 2))
        gs.place_piece(parse_sq("e6"), BLACK, SHAPE_CIRCLE, 9, piece_id=24)
        gs.place_piece(parse_sq("f13"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
        gs.side_to_move = BLACK
    gs_zero = GameState(victory_mode="standard", setup_empty=True)
    setup_pyr_peel_zero(gs_zero)
    gs_zero.sync_hash()
    gs_zero.outcome = gs_zero.evaluate_outcome(1 - gs_zero.side_to_move)
    init_zero_rfn = gs_zero.to_rfn()
    eng.send("position rfn " + init_zero_rfn)
    assert_states_match(gs_zero, eng.get_state(), "custom:pyr_peel_zero:init")
    zero_move = next(
        m.notation() for m in gs_zero.generate_legal_moves()
        if m.action == "CAPTURE" and m.from_sq == parse_sq("e6") and m.to_sq == parse_sq("d5")
    )
    gs_zero.play_notation(zero_move)
    eng.send(f"position rfn {init_zero_rfn} moves {zero_move}")
    cs_zero = eng.get_state()
    assert_states_match(gs_zero, cs_zero, f"custom:pyr_peel_zero:{zero_move}")
    assert gs_zero.board[parse_sq("d5")] is None
    assert cs_zero["bodies"] == [0, 1] and cs_zero["value"] == [0, 9]

    # 2c. Pyramid peel inducing Proper Victory (AP 2, 6, 10) for the opponent (White)
    def setup_pyr_peel_proper_win(gs: GameState) -> None:
        # W P91 has C1 + T9 + S25 (= 35). B C25 peels S25 leaving 10 -> AP (2, 6, 10) on rank 12!
        gs.place_piece(parse_sq("a12"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_CIRCLE, 6, piece_id=2)
        gs.place_piece(parse_sq("c12"), WHITE, SHAPE_PYRAMID, 91, piece_id=13, layer_mask=(1 << 0) | (1 << 2) | (1 << 4))
        gs.place_piece(parse_sq("d13"), BLACK, SHAPE_CIRCLE, 25, piece_id=32)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
        gs.side_to_move = BLACK
    gs_pwin = GameState(victory_mode="standard", setup_empty=True)
    setup_pyr_peel_proper_win(gs_pwin)
    gs_pwin.sync_hash()
    gs_pwin.outcome = gs_pwin.evaluate_outcome(1 - gs_pwin.side_to_move)
    assert gs_pwin.outcome.status == "ongoing"
    init_pwin_rfn = gs_pwin.to_rfn()
    eng.send("position rfn " + init_pwin_rfn)
    assert_states_match(gs_pwin, eng.get_state(), "custom:pyr_peel_proper_win:init")
    gs_pwin.play_notation("xd13@c12:M:25")
    eng.send(f"position rfn {init_pwin_rfn} moves xd13@c12:M:25")
    cs_pwin = eng.get_state()
    assert_states_match(gs_pwin, cs_pwin, "custom:pyr_peel_proper_win:after")
    assert cs_pwin["status"] == 1 and cs_pwin["winner"] == WHITE and cs_pwin["category"] == 1

    # 3. Corner Siege on S361
    def setup_siege(gs: GameState) -> None:
        gs.place_piece(parse_sq("a1"), BLACK, SHAPE_SQUARE, 361, piece_id=47)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 5, piece_id=26)
        gs.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
    check("corner_siege", setup_siege, ["c2-b1xa1"])

    # 4. Full file Assault d=14
    def setup_d14(gs: GameState) -> None:
        gs.place_piece(parse_sq("b2"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("a16"), BLACK, SHAPE_SQUARE, 28, piece_id=36)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    check("assault_d14", setup_d14, ["b2-a1xa16"])

    # 5. Canonical White Victoria Excellentissima (2, 9, 16, 72): AP(2,9,16), HP(9,16,72), GP 2:9=16:72
    def setup_exc_w(gs: GameState) -> None:
        gs.place_piece(parse_sq("a12"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_TRIANGLE, 9, piece_id=17)
        gs.place_piece(parse_sq("d11"), WHITE, SHAPE_CIRCLE, 16, piece_id=7)
        gs.place_piece(parse_sq("f12"), WHITE, SHAPE_TRIANGLE, 72, piece_id=4)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    check("excellentissima_2_9_16_72", setup_exc_w, ["d11-c12"])

    # 6. Canonical White Victoria Major (4, 6, 8, 9)
    def setup_major_w(gs: GameState) -> None:
        gs.place_piece(parse_sq("b11"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_CIRCLE, 6, piece_id=2)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_CIRCLE, 8, piece_id=3)
        gs.place_piece(parse_sq("f12"), WHITE, SHAPE_TRIANGLE, 9, piece_id=17)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    check("major_4_6_8_9", setup_major_w, ["b11-a12"])

    # 7. Stalemate / immobilization (Black blocks White's sole Circle at a1 -> Black wins)
    def setup_stalemate(gs: GameState) -> None:
        gs.place_piece(parse_sq("a1"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("c3"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 5, piece_id=26)
        gs.side_to_move = BLACK
    gs_stale = GameState(victory_mode="standard", setup_empty=True)
    setup_stalemate(gs_stale)
    gs_stale.sync_hash()
    gs_stale.outcome = gs_stale.evaluate_outcome(1 - gs_stale.side_to_move)
    init_stale_rfn = gs_stale.to_rfn()
    eng.send("position rfn " + init_stale_rfn)
    assert_states_match(gs_stale, eng.get_state(), "custom:stalemate:init")
    gs_stale.play_notation("c3-b2")
    eng.send(f"position rfn {init_stale_rfn} moves c3-b2")
    cs_stale = eng.get_state()
    assert_states_match(gs_stale, cs_stale, "custom:stalemate:after")
    assert cs_stale["status"] == 1 and cs_stale["winner"] == BLACK and cs_stale["category"] == 3

    # 8. Threefold repetition draw via position rfn ... moves ...
    gs_rep = GameState(victory_mode="standard", setup_empty=True)
    gs_rep.place_piece(parse_sq("a1"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
    gs_rep.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    gs_rep.sync_hash()
    gs_rep.outcome = gs_rep.evaluate_outcome(1 - gs_rep.side_to_move)
    init_rep_rfn = gs_rep.to_rfn()
    rep_seq = ["a1-b2", "h16-g15", "b2-a1", "g15-h16", "a1-b2", "h16-g15", "b2-a1", "g15-h16"]
    played_rep: list[str] = []
    for i, mv in enumerate(rep_seq):
        gs_rep.play_notation(mv)
        played_rep.append(mv)
        eng.send(f"position rfn {init_rep_rfn} moves " + " ".join(played_rep))
        cs_rep = eng.get_state()
        assert_states_match(gs_rep, cs_rep, f"custom:rep3:ply{i + 1}:{mv}")
        if i < len(rep_seq) - 1:
            assert cs_rep["status"] == 0, f"Repetition draw triggered too early at ply {i + 1}"
        else:
            assert cs_rep["status"] == 2 and cs_rep["winner"] == -1 and cs_rep["category"] == 4 and cs_rep["tier"] == 1

    # 9. 100-ply quiet clock draw (starting at quiet=98)
    gs_clk = GameState(victory_mode="standard", setup_empty=True)
    gs_clk.place_piece(parse_sq("a1"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
    gs_clk.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    gs_clk.no_capture_plies = 98
    gs_clk.sync_hash()
    gs_clk.outcome = gs_clk.evaluate_outcome(1 - gs_clk.side_to_move)
    init_clk_rfn = gs_clk.to_rfn()
    eng.send("position rfn " + init_clk_rfn)
    assert_states_match(gs_clk, eng.get_state(), "custom:clock100:init")
    gs_clk.play_notation("a1-b2")
    eng.send(f"position rfn {init_clk_rfn} moves a1-b2")
    cs_clk1 = eng.get_state()
    assert_states_match(gs_clk, cs_clk1, "custom:clock100:ply99")
    assert cs_clk1["quiet"] == 99 and cs_clk1["status"] == 0
    gs_clk.play_notation("h16-g15")
    eng.send(f"position rfn {init_clk_rfn} moves a1-b2 h16-g15")
    cs_clk2 = eng.get_state()
    assert_states_match(gs_clk, cs_clk2, "custom:clock100:ply100")
    assert cs_clk2["quiet"] == 100 and cs_clk2["status"] == 2 and cs_clk2["category"] == 4 and cs_clk2["tier"] == 2


def test_presets_and_rfn_validation(eng: EngineClient) -> None:
    # Verify all 5 server.py presets match bit-for-bit in C++
    preset_ids = [p["id"] for p in PRESET_LIST]
    assert preset_ids == ["standard", "fork_demo", "pyramid_demo", "harmony_demo", "siege_demo"]
    for pid in preset_ids:
        gs = _make_preset(pid, "standard")
        eng.send("position rfn " + gs.to_rfn())
        assert_states_match(gs, eng.get_state(), f"preset:{pid}:rfn")
        if pid == "fork_demo":
            eng.send("position fork_demo")
            assert_states_match(gs, eng.get_state(), "preset:fork_demo:named")

    # Anchor a known valid state to verify rejected RFNs preserve prior state verbatim
    anchor_gs = GameState(victory_mode="standard")
    eng.send("position startpos")
    anchor_state = eng.get_state()
    assert_states_match(anchor_gs, anchor_state, "rfn_reject:anchor")

    # Duplicate Pyramid layer P8[4.4] must be rejected
    dup_pyr_rfn = "8/8/8/8/8/8/8/8/8/8/8/8/8/8/8/P8[4.4],7 w 0/0/0 0/0/0 0 0 std"
    eng.send("position rfn " + dup_pyr_rfn)
    resp = eng.readline()
    assert resp.startswith("error invalid_rfn"), f"Expected invalid_rfn for duplicate layer, got: {resp!r}"
    assert eng.get_state() == anchor_state, "Engine state changed after rejected duplicate-layer RFN!"

    # Non-std RFN mode codes must be rejected by C++ (which implements canonical standard ruleset only)
    base_rfn = anchor_gs.to_rfn()
    assert base_rfn.endswith(" std")
    for bad_mode in ("prp", "hon", "crp", "bon", "lit", "hlq", "xyz"):
        bad_rfn = base_rfn[:-3] + bad_mode
        eng.send("position rfn " + bad_rfn)
        resp = eng.readline()
        assert resp.startswith("error invalid_rfn"), f"Expected invalid_rfn for mode {bad_mode!r}, got: {resp!r}"
        assert eng.get_state() == anchor_state, f"Engine state changed after rejected mode {bad_mode!r}!"
    print("Presets (5/5) & strict RFN rejection checks passed!")


def test_random_games(eng: EngineClient, num_games: int = 60, max_plies: int = 75) -> int:
    rng = random.Random(1563)
    checked = 0
    captures_seen = 0
    wins_seen = 0
    draws_seen = 0
    for g in range(num_games):
        gs = GameState(victory_mode="standard")
        played: list[str] = []
        eng.send("position startpos")
        assert_states_match(gs, eng.get_state(), f"g{g}:ply0")
        checked += 1
        for ply in range(1, max_plies + 1):
            if gs.outcome.status != "ongoing":
                if gs.outcome.status == "draw":
                    draws_seen += 1
                else:
                    wins_seen += 1
                break
            legal = gs.generate_legal_moves()
            # Bias ~68% toward captures/stationary captures so edge cases & terminal states fire!
            caps = [m for m in legal if m.effects]
            if caps and rng.random() < 0.68:
                mv = rng.choice(caps)
                captures_seen += 1
            else:
                mv = rng.choice(legal)
            not_s = mv.notation()
            gs.play_notation(not_s)
            played.append(not_s)
            eng.send("position startpos moves " + " ".join(played))
            assert_states_match(gs, eng.get_state(), f"g{g}:ply{ply}:{not_s}")
            checked += 1
    assert wins_seen + draws_seen > 0, "Expected random fuzzing to hit at least one terminal state!"
    print(
        f"Fuzz passed: {checked} positions verified across {num_games} games "
        f"({captures_seen} capturing moves, {wins_seen} wins, {draws_seen} draws)."
    )
    return checked


def test_rfn_round_trip(eng: EngineClient) -> None:
    rng = random.Random(2027)
    gs = GameState(victory_mode="standard")
    samples = [gs.to_rfn()]
    for _ in range(30):
        if gs.outcome.status != "ongoing":
            break
        legal = gs.generate_legal_moves()
        caps = [m for m in legal if m.effects]
        gs.apply_move(rng.choice(caps) if (caps and rng.random() < 0.5) else rng.choice(legal))
        samples.append(gs.to_rfn())
    for idx, rfn in enumerate(samples):
        eng.send("position rfn " + rfn)
        cs = eng.get_state()
        assert cs["rfn"] == rfn, f"RFN round-trip mismatch at sample {idx}:\n  in ={rfn}\n  out={cs['rfn']}"
    print(f"RFN round-trip passed: {len(samples)} positions bit-exact through C++ position rfn!")


def test_perft_match(eng: EngineClient) -> None:
    gs = GameState()

    def py_perft(d: int) -> int:
        if d == 0:
            return 1
        if gs.outcome.status != "ongoing":
            return 0
        legal = gs.generate_legal_moves()
        if d == 1:
            return len(legal)
        tot = 0
        for m in legal:
            gs.apply_move(m)
            tot += py_perft(d - 1)
            gs.undo()
        return tot

    eng.send("position startpos")
    for d in (1, 2):
        py_n = py_perft(d)
        eng.send(f"perft {d}")
        line = eng.readline()
        toks = line.split()
        cpp_n = int(toks[3])
        assert py_n == cpp_n, f"Perft({d}) mismatch: py={py_n} cpp={cpp_n}"
        print(f"Perft({d}) EXACT MATCH: {cpp_n} nodes ({line})")


def main() -> None:
    if not ENGINE_EXE.is_file():
        raise FileNotFoundError(f"Engine binary not found: {ENGINE_EXE}")
    eng = EngineClient(ENGINE_EXE)
    try:
        test_custom_edge_cases(eng)
        print("Custom edge cases passed!")
        test_presets_and_rfn_validation(eng)
        test_perft_match(eng)
        test_rfn_round_trip(eng)
        test_random_games(eng, num_games=60, max_plies=75)
        print("ALL CROSS-VALIDATION CHECKS PASSED 100%!")
    finally:
        eng.close()


if __name__ == "__main__":
    main()
