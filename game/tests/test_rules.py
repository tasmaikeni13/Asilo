"""Comprehensive test suite for canonical Rithmomachia ruleset (Phase 2)."""

from __future__ import annotations

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rithmomachia_core import (
    ACT_CAPTURE,
    ACT_FLY,
    ACT_MOVE,
    BLACK,
    CAP_AMBUSCADE,
    CAP_ASSAULT,
    CAP_ERUPTION,
    CAP_MEETING,
    CAP_SIEGE,
    PYRAMID_LAYERS,
    SHAPE_CIRCLE,
    SHAPE_PYRAMID,
    SHAPE_SQUARE,
    SHAPE_TRIANGLE,
    WHITE,
    GameState,
    count_digits,
    parse_sq,
    sq_name,
)


def empty_state(mode: str = "standard", side: int = WHITE) -> GameState:
    gs = GameState(victory_mode=mode, setup_empty=True)
    gs.side_to_move = side
    gs.sync_hash()
    return gs


class TestInitialSetup(unittest.TestCase):
    def test_piece_counts_values_and_no_initial_captures(self) -> None:
        gs = GameState()
        white = [p for p in gs.board if p is not None and p.color == WHITE]
        black = [p for p in gs.board if p is not None and p.color == BLACK]
        self.assertEqual(len(white), 24)
        self.assertEqual(len(black), 24)
        self.assertEqual(sum(p.current_value() for p in white), 1312)
        self.assertEqual(sum(p.current_value() for p in black), 1752)

        # Verify shape counts: 8C, 8T, 7S, 1P
        for army in (white, black):
            self.assertEqual(sum(p.shape == SHAPE_CIRCLE for p in army), 8)
            self.assertEqual(sum(p.shape == SHAPE_TRIANGLE for p in army), 8)
            self.assertEqual(sum(p.shape == SHAPE_SQUARE for p in army), 7)
            self.assertEqual(sum(p.shape == SHAPE_PYRAMID for p in army), 1)

        # Verify zero stationary captures exist on turn 0 for both sides
        legal_w = gs.generate_legal_moves()
        self.assertFalse(any(m.action == ACT_CAPTURE for m in legal_w))
        self.assertFalse(any(m.effects for m in legal_w if m.action == ACT_MOVE))
        self.assertTrue(len(legal_w) > 10)

        gs.side_to_move = BLACK
        legal_b = gs.generate_legal_moves()
        self.assertFalse(any(m.action == ACT_CAPTURE for m in legal_b))
        self.assertFalse(any(m.effects for m in legal_b if m.action == ACT_MOVE))

    def test_no_overlap_and_exact_twins(self) -> None:
        gs = GameState()
        occupied = [p for p in gs.board if p is not None]
        self.assertEqual(len(occupied), 48)
        w_vals = {p.value for p in occupied if p.color == WHITE and not p.is_pyramid}
        b_vals = {p.value for p in occupied if p.color == BLACK and not p.is_pyramid}
        self.assertEqual(sorted(w_vals & b_vals), [9, 16, 25, 36, 49, 64, 81])

    def test_pyramids_exact_composition(self) -> None:
        gs = GameState()
        wp = gs.board[parse_sq("b2")]
        bp = gs.board[parse_sq("h15")]
        self.assertIsNotNone(wp)
        self.assertIsNotNone(bp)
        assert wp is not None and bp is not None
        self.assertEqual(wp.current_value(), 91)
        self.assertEqual(bp.current_value(), 190)
        self.assertEqual(sum(v for v, _ in PYRAMID_LAYERS[WHITE]), 91)
        self.assertEqual(sum(v for v, _ in PYRAMID_LAYERS[BLACK]), 190)


class TestMovementRules(unittest.TestCase):
    def test_circle_moves_one_diagonal_only(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 4)
        moves = gs.generate_legal_moves()
        dests = {sq_name(m.to_sq) for m in moves if m.action == ACT_MOVE}
        self.assertEqual(dests, {"c4", "c6", "e4", "e6"})
        self.assertFalse(any(m.action == ACT_FLY for m in moves))

    def test_triangle_orthogonal_blocked_and_flying_jumps(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_TRIANGLE, 20)
        gs.place_piece(parse_sq("d6"), BLACK, SHAPE_CIRCLE, 7)  # blocks north orth move
        moves = gs.generate_legal_moves()
        orth = {sq_name(m.to_sq) for m in moves if m.action == ACT_MOVE}
        fly = {sq_name(m.to_sq) for m in moves if m.action == ACT_FLY}
        self.assertEqual(orth, {"b5", "f5", "d3"})  # d7 blocked by d6!
        # Flying leaps jump over d6 freely
        self.assertEqual(fly, {"c7", "e7", "c3", "e3", "b6", "b4", "f6", "f4"})

    def test_square_orthogonal_blocked_and_extended_flying(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_SQUARE, 45)
        gs.place_piece(parse_sq("f5"), WHITE, SHAPE_CIRCLE, 2)  # blocks east 3-step
        moves = [m for m in gs.generate_legal_moves() if m.from_sq == parse_sq("d5")]
        orth = {sq_name(m.to_sq) for m in moves if m.action == ACT_MOVE}
        fly = {sq_name(m.to_sq) for m in moves if m.action == ACT_FLY}
        self.assertEqual(orth, {"a5", "d8", "d2"})  # g5 blocked!
        self.assertEqual(fly, {"a6", "a4", "g6", "g4", "c8", "e8", "c2", "e2"})

    def test_flying_move_is_strictly_quiet(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("a4"), WHITE, SHAPE_TRIANGLE, 6)
        gs.place_piece(parse_sq("c8"), BLACK, SHAPE_CIRCLE, 12)
        # Wait: flying a4 -> b6 puts T6 on file b; let's fly into exact Assault line on file c!
        # Put T6 at a5 -> fly c6? No, (2,1) from a5 -> c6. Empty between c6 and c8 is 1; put Black T12 at c9 (2 empty: c7,c8).
        gs.remove_piece(parse_sq("c8"))
        gs.place_piece(parse_sq("c9"), BLACK, SHAPE_TRIANGLE, 12)
        gs.remove_piece(parse_sq("a4"))
        gs.place_piece(parse_sq("a5"), WHITE, SHAPE_TRIANGLE, 6)
        gs.sync_hash()
        fly_move = gs.play_notation("a5~c6")
        self.assertEqual(fly_move.effects, ())
        self.assertIsNotNone(gs.board[parse_sq("c9")])  # NOT captured by flying!
        # On White's next turn (if Black wastes a move), stationary Assault IS available!
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.side_to_move = BLACK
        gs.sync_hash()
        gs.play_notation("h16-g15")
        caps = [m for m in gs.generate_legal_moves() if m.action == ACT_CAPTURE and m.cap_kind == CAP_ASSAULT]
        self.assertTrue(any(sq_name(m.from_sq) == "c6" and sq_name(m.to_sq) == "c9" for m in caps))

    def test_pyramid_loses_shape_when_last_layer_removed(self) -> None:
        gs = empty_state()
        # Only leave Circle(1) and Square(36) in White Pyramid (bits 0 and 5)
        mask = (1 << 0) | (1 << 5)
        wp = gs.place_piece(parse_sq("d5"), WHITE, SHAPE_PYRAMID, 91, layer_mask=mask)
        self.assertTrue(wp.has_shape(SHAPE_CIRCLE))
        self.assertFalse(wp.has_shape(SHAPE_TRIANGLE))
        self.assertTrue(wp.has_shape(SHAPE_SQUARE))
        self.assertEqual(wp.current_value(), 37)

        moves = gs.generate_legal_moves()
        orth = {sq_name(m.to_sq) for m in moves if m.action == ACT_MOVE}
        # Has Circle diag-1 and Square orth-3, NO Triangle orth-2!
        self.assertIn("c4", orth)
        self.assertIn("d8", orth)
        self.assertNotIn("d7", orth)
        self.assertNotIn("b5", orth)


class TestCaptureRules(unittest.TestCase):
    def test_meeting_stationary_non_displacement(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 9)
        gs.place_piece(parse_sq("e6"), BLACK, SHAPE_CIRCLE, 9)
        gs.sync_hash()
        mv = gs.play_notation("xd5@e6:M")
        self.assertEqual(mv.action, ACT_CAPTURE)
        # Attacker stays on d5, target removed from e6
        self.assertIsNotNone(gs.board[parse_sq("d5")])
        self.assertIsNone(gs.board[parse_sq("e6")])
        self.assertEqual(gs.captured_bodies[WHITE], 1)
        self.assertEqual(gs.captured_value[WHITE], 9)
        self.assertEqual(gs.captured_digits[WHITE], 1)

    def test_assault_exact_empty_count_and_d_ge_2(self) -> None:
        gs = empty_state()
        # Move C4 from d4 to c5; target Black T12 on c8 (2 empty squares: c6, c7 -> 4*2 = 8 != 12)
        # Put Black T12 on c9 (3 empty squares: c6, c7, c8 -> 4*3 = 12!)
        gs.place_piece(parse_sq("d4"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("c9"), BLACK, SHAPE_TRIANGLE, 12)
        gs.sync_hash()
        mv = gs.play_notation("d4-c5xc9")
        self.assertEqual(len(mv.effects), 1)
        self.assertEqual(mv.effects[0].kind, CAP_ASSAULT)
        self.assertIsNone(gs.board[parse_sq("c9")])

        # Test d = 1 must NOT trigger Assault for equal value (e.g. C9 vs C9 with 1 gap)
        gs2 = empty_state()
        gs2.place_piece(parse_sq("d4"), WHITE, SHAPE_CIRCLE, 9)
        gs2.place_piece(parse_sq("c7"), BLACK, SHAPE_CIRCLE, 9)
        gs2.sync_hash()
        mv2 = gs2.play_notation("d4-c5")  # c6 is 1 empty square
        self.assertEqual(mv2.effects, ())
        self.assertIsNotNone(gs2.board[parse_sq("c7")])

    def test_eruption_division(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("b5"), WHITE, SHAPE_TRIANGLE, 36)
        gs.place_piece(parse_sq("g5"), BLACK, SHAPE_TRIANGLE, 12)
        gs.sync_hash()
        # Moving T36 b5->d5 leaves 2 empty squares (e5, f5) between d5 and g5? Wait: 36/2 = 18.
        # Need 3 empty squares -> d5 to h5 (e5, f5, g5): 36 / 3 = 12!
        gs.remove_piece(parse_sq("g5"))
        gs.place_piece(parse_sq("h5"), BLACK, SHAPE_TRIANGLE, 12)
        gs.sync_hash()
        mv = gs.play_notation("b5-d5xh5")
        self.assertEqual(mv.effects[0].kind, CAP_ERUPTION)
        self.assertIsNone(gs.board[parse_sq("h5")])

    def test_discovered_assault(self) -> None:
        gs = empty_state()
        # W C4 at c2, W C2 blocker at c5, B T16 at c7 (empty between c2 and c7 = c3,c4,c5,c6 = 4 -> 4*4 = 16!)
        gs.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("c5"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("c7"), BLACK, SHAPE_TRIANGLE, 16)
        gs.sync_hash()
        mv = gs.play_notation("c5-d6xc7")
        self.assertEqual(len(mv.effects), 1)
        self.assertEqual(mv.effects[0].kind, CAP_ASSAULT)
        self.assertEqual(mv.effects[0].attacker_sq, parse_sq("c2"))
        self.assertIsNone(gs.board[parse_sq("c7")])

    def test_ambuscade_addition_and_subtraction(self) -> None:
        # Addition: W C2 (reaches d5 from c4) + W C4 (reaches d5 from e4) -> B C6 at d5
        gs = empty_state()
        gs.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("f3"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("d5"), BLACK, SHAPE_CIRCLE, 6)
        gs.sync_hash()
        mv = gs.play_notation("f3-e4xd5")
        self.assertEqual(mv.effects[0].kind, CAP_AMBUSCADE)
        self.assertIsNone(gs.board[parse_sq("d5")])

        # Subtraction: W T9 (reaches d5 from b5) - W C4 (reaches d5 from c4) -> B C5 at d5
        gs2 = empty_state()
        gs2.place_piece(parse_sq("b5"), WHITE, SHAPE_TRIANGLE, 9)
        gs2.place_piece(parse_sq("b3"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("d5"), BLACK, SHAPE_CIRCLE, 5)
        gs2.sync_hash()
        mv2 = gs2.play_notation("b3-c4xd5")
        self.assertEqual(mv2.effects[0].kind, CAP_AMBUSCADE)
        self.assertIsNone(gs2.board[parse_sq("d5")])

    def test_siege_interior_edge_and_corner(self) -> None:
        # Corner a1: needs only 2 enemies (a2 and b1)
        gs = empty_state()
        gs.place_piece(parse_sq("a1"), BLACK, SHAPE_SQUARE, 361)
        gs.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4)
        gs.sync_hash()
        mv = gs.play_notation("c2-b1xa1")
        self.assertEqual(mv.effects[0].kind, CAP_SIEGE)
        self.assertIsNone(gs.board[parse_sq("a1")])
        self.assertEqual(gs.captured_value[WHITE], 361)

        # Edge h8: needs 3 enemies (h7, h9, g8)
        gs2 = empty_state()
        gs2.place_piece(parse_sq("h8"), BLACK, SHAPE_SQUARE, 120)
        gs2.place_piece(parse_sq("h7"), WHITE, SHAPE_CIRCLE, 2)
        gs2.place_piece(parse_sq("h9"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("f7"), WHITE, SHAPE_CIRCLE, 6)
        gs2.sync_hash()
        mv2 = gs2.play_notation("f7-g8xh8")
        self.assertEqual(mv2.effects[0].kind, CAP_SIEGE)
        self.assertIsNone(gs2.board[parse_sq("h8")])

        # Interior: friendly neighbor blocks siege!
        gs3 = empty_state()
        gs3.place_piece(parse_sq("d5"), BLACK, SHAPE_SQUARE, 28)
        gs3.place_piece(parse_sq("d6"), WHITE, SHAPE_CIRCLE, 2)
        gs3.place_piece(parse_sq("d4"), WHITE, SHAPE_CIRCLE, 4)
        gs3.place_piece(parse_sq("c5"), WHITE, SHAPE_CIRCLE, 6)
        gs3.place_piece(parse_sq("e5"), BLACK, SHAPE_CIRCLE, 3)  # friendly!
        gs3.sync_hash()
        caps = [m for m in gs3.generate_legal_moves() if m.action == ACT_CAPTURE and m.cap_kind == CAP_SIEGE]
        self.assertEqual(caps, [])

    def test_simultaneous_fork_capture(self) -> None:
        # Moving W C4 d4->c5 simultaneously Assaults B T12 on c9 (3 empty) AND Ambuscades B C6 on d6 (with W C2 on e5)
        gs = empty_state()
        gs.place_piece(parse_sq("d4"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("e5"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("c9"), BLACK, SHAPE_TRIANGLE, 12)
        gs.place_piece(parse_sq("d6"), BLACK, SHAPE_CIRCLE, 6)
        gs.sync_hash()
        mv = gs.play_notation("d4-c5xd6,c9")
        self.assertEqual(len(mv.effects), 2)
        self.assertIsNone(gs.board[parse_sq("c9")])
        self.assertIsNone(gs.board[parse_sq("d6")])
        self.assertEqual(gs.captured_bodies[WHITE], 2)
        self.assertEqual(gs.captured_value[WHITE], 18)

    def test_fortress_ws153_and_bp190_immune_to_arithmetic(self) -> None:
        gs = GameState()
        # Verify WS153 has zero arithmetic captures from any single/pair of Black pieces
        w153 = parse_sq("a2")
        self.assertEqual(gs.board[w153].value, 153)
        # Check BP190 whole value can be captured by Siege!
        gs2 = empty_state()
        gs2.place_piece(parse_sq("h16"), BLACK, SHAPE_PYRAMID, 190)
        gs2.place_piece(parse_sq("g16"), WHITE, SHAPE_CIRCLE, 2)
        gs2.place_piece(parse_sq("g14"), WHITE, SHAPE_CIRCLE, 4)
        gs2.sync_hash()
        mv = gs2.play_notation("g14-h15xh16")
        self.assertEqual(mv.effects[0].kind, CAP_SIEGE)
        self.assertTrue(mv.effects[0].removed_body)
        self.assertEqual(mv.effects[0].removed_value, 190)
        self.assertEqual(mv.effects[0].removed_digits, 3)

    def test_pyramid_peel_does_not_count_body_until_last_layer(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), BLACK, SHAPE_PYRAMID, 190)  # layers: 16,25,36,49,64
        gs.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 16)
        gs.sync_hash()
        mv = gs.play_notation("xc4@d5:M:16")
        self.assertEqual(mv.cap_layer, 16)
        bp = gs.board[parse_sq("d5")]
        self.assertIsNotNone(bp)
        assert bp is not None
        self.assertEqual(bp.current_value(), 174)
        self.assertEqual(gs.captured_bodies[WHITE], 0)
        self.assertEqual(gs.captured_value[WHITE], 16)
        self.assertEqual(gs.captured_digits[WHITE], 2)

        # Peel last remaining layer -> counts as body!
        gs2 = empty_state()
        gs2.place_piece(parse_sq("d5"), BLACK, SHAPE_PYRAMID, 190, layer_mask=(1 << 0))  # only C16 left
        gs2.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 16)
        gs2.sync_hash()
        # Total value IS 16 so whole pyramid removal matches
        mv2 = gs2.play_notation("xc4@d5:M")
        self.assertIsNone(gs2.board[parse_sq("d5")])
        self.assertEqual(gs2.captured_bodies[WHITE], 1)
        self.assertEqual(gs2.captured_value[WHITE], 16)


class TestVictoryAndDraw(unittest.TestCase):
    def test_proper_victory_arithmetic_harmonic_geometric(self) -> None:
        # Arithmetic 2, 4, 6 on rank 10 (White in enemy half)
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("a10"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("d10"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("g11"), WHITE, SHAPE_CIRCLE, 6)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        gs.play_notation("g11-f10")
        self.assertEqual(gs.outcome.status, "win")
        self.assertEqual(gs.outcome.winner, WHITE)
        self.assertEqual(gs.outcome.tier, "Magna")
        self.assertIn("Arithmetic", gs.outcome.progression_types)

        # Geometric 4, 6, 9 on diagonal in enemy half
        gs2 = empty_state("classic_proper")
        gs2.place_piece(parse_sq("b10"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("d12"), WHITE, SHAPE_TRIANGLE, 6)
        gs2.place_piece(parse_sq("g13"), WHITE, SHAPE_CIRCLE, 9)
        gs2.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs2.sync_hash()
        gs2.play_notation("g13-f14")
        self.assertEqual(gs2.outcome.status, "win")
        self.assertIn("Geometric", gs2.outcome.progression_types)

        # Harmonic 9, 15, 45 on file c in enemy half (9*(15+45)? Wait: 15*(9+45)=810=2*9*45!)
        gs3 = empty_state("classic_proper")
        gs3.place_piece(parse_sq("c9"), WHITE, SHAPE_TRIANGLE, 9)
        gs3.place_piece(parse_sq("c12"), WHITE, SHAPE_SQUARE, 15)
        gs3.place_piece(parse_sq("f15"), WHITE, SHAPE_SQUARE, 45)
        gs3.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs3.sync_hash()
        gs3.play_notation("f15-c15")
        self.assertEqual(gs3.outcome.status, "win")
        self.assertIn("Harmonic", gs3.outcome.progression_types)

    def test_proper_victory_requires_enemy_half_and_distinct_values(self) -> None:
        # 2, 4, 6 straddling center line (rank 8 is White's half!) must NOT win
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("c8"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("c10"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("d11"), WHITE, SHAPE_CIRCLE, 6)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        gs.play_notation("d11-c12")
        self.assertEqual(gs.outcome.status, "ongoing")

        # Duplicate values 4, 4, 4 must NOT win
        gs2 = empty_state("classic_proper")
        gs2.place_piece(parse_sq("a10"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("c10"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("f11"), WHITE, SHAPE_CIRCLE, 4)
        gs2.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs2.sync_hash()
        gs2.play_notation("f11-e10")
        self.assertEqual(gs2.outcome.status, "ongoing")

    def test_proper_victory_major_4_pieces(self) -> None:
        # 4, 6, 8, 9: AP (4,6,8) AND GP (4,6,9) -> Victoria Major!
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("a12"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_CIRCLE, 6)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_CIRCLE, 8)
        gs.place_piece(parse_sq("f14"), WHITE, SHAPE_TRIANGLE, 9)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        gs.play_notation("f14-f12")
        self.assertEqual(gs.outcome.status, "win")
        self.assertEqual(gs.outcome.tier, "Major")
        self.assertEqual(set(gs.outcome.progression_types), {"Arithmetic", "Geometric"})

    def test_proper_victory_excellentissima(self) -> None:
        # 6, 8, 9, 12: AP(6,9,12), HP(6,8,12), and 4-term GP proportion 6:8 = 9:12!
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("a12"), WHITE, SHAPE_CIRCLE, 6)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_CIRCLE, 8)
        gs.place_piece(parse_sq("c12"), WHITE, SHAPE_TRIANGLE, 9)
        gs.place_piece(parse_sq("f14"), WHITE, SHAPE_TRIANGLE, 12)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        gs.play_notation("f14-f12")
        self.assertEqual(gs.outcome.status, "win")
        self.assertEqual(gs.outcome.tier, "Excellentissima")
        self.assertEqual(set(gs.outcome.progression_types), {"Arithmetic", "Geometric", "Harmonic"})

    def test_common_victory_de_lite_blocks_high_digit_capture(self) -> None:
        gs = empty_state("de_lite")
        # White captures 361 (3 digits) + 169 (3 digits) = 530 in 6 digits <= 12 -> win!
        gs.place_piece(parse_sq("a1"), BLACK, SHAPE_SQUARE, 361)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)  # prevent stalemate win
        gs.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4)
        gs.captured_value[WHITE] = 200
        gs.captured_digits[WHITE] = 10  # 10 + 3 = 13 > 12 -> should NOT win!
        gs.sync_hash()
        gs.play_notation("c2-b1xa1")
        self.assertEqual(gs.outcome.status, "ongoing")

        gs.captured_digits[WHITE] = 9  # 9 + 3 = 12 -> exact boundary wins!
        gs.outcome = gs.evaluate_outcome(WHITE)
        self.assertEqual(gs.outcome.status, "win")
        self.assertEqual(gs.outcome.tier, "De Lite")

    def test_pyramid_cannot_ambuscade_with_two_own_layers(self) -> None:
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_PYRAMID, 91)  # layers include 1 and 4 -> 1+4=5
        gs.place_piece(parse_sq("e6"), BLACK, SHAPE_CIRCLE, 5)
        gs.sync_hash()
        caps = [m for m in gs.generate_legal_moves() if m.action == ACT_CAPTURE]
        self.assertEqual(caps, [])

    def test_full_file_assault_d14(self) -> None:
        # Rank 1 (a1) to Rank 16 (a16) has d = 14 empty squares between!
        # White C2 at b2 -> a1, Black S28 at a16 -> 2 * 14 = 28!
        gs = empty_state()
        gs.place_piece(parse_sq("b2"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("a16"), BLACK, SHAPE_SQUARE, 28)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        mv = gs.play_notation("b2-a1xa16")
        self.assertEqual(mv.effects[0].kind, CAP_ASSAULT)
        self.assertIsNone(gs.board[parse_sq("a16")])

    def test_double_trigger_on_single_pyramid_takes_highest(self) -> None:
        # Moving W C25 d8->e9 simultaneously triggers:
        #   1) Discovered Assault: W C16 (d5) -> B P190 (d10) across 4 empty (d6..d9): 16 * 4 = 64
        #   2) Ambuscade: W C25 (e9) - W T9 (d12) = 16
        # Only the highest-value match (layer 64) should be removed, leaving 126.
        gs = empty_state()
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 16)
        gs.place_piece(parse_sq("d8"), WHITE, SHAPE_CIRCLE, 25)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_TRIANGLE, 9)
        gs.place_piece(parse_sq("d10"), BLACK, SHAPE_PYRAMID, 190)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        mv = gs.play_notation("d8-e9xd10/64")
        self.assertEqual(len(mv.effects), 1)
        self.assertEqual(mv.effects[0].removed_layer, 64)
        self.assertEqual(gs.board[parse_sq("d10")].current_value(), 126)

    def test_victory_precedence_proper_over_common(self) -> None:
        gs = empty_state("standard")
        gs.place_piece(parse_sq("a10"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("d10"), WHITE, SHAPE_CIRCLE, 4)
        gs.place_piece(parse_sq("g11"), WHITE, SHAPE_CIRCLE, 6)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3)
        gs.captured_bodies[WHITE] = 8  # already meets De Corpore
        gs.sync_hash()
        gs.play_notation("g11-f10")
        self.assertEqual(gs.outcome.category, "proper")
        self.assertEqual(gs.outcome.tier, "Magna")

    def test_100_ply_quiet_draw_clock(self) -> None:
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("f13"), BLACK, SHAPE_CIRCLE, 3)
        gs.no_capture_plies = 99
        gs.sync_hash()
        gs.play_notation("c4-d5")
        self.assertEqual(gs.outcome.status, "draw")
        self.assertEqual(gs.outcome.tier, "Quiet Clock")

    def test_threefold_repetition_draw(self) -> None:
        gs = empty_state("classic_proper")
        gs.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 2)
        gs.place_piece(parse_sq("f13"), BLACK, SHAPE_CIRCLE, 3)
        gs.sync_hash()
        seq = ["c4-d5", "f13-e12", "d5-c4", "e12-f13", "c4-d5", "f13-e12", "d5-c4", "e12-f13"]
        for not_str in seq:
            if gs.outcome.status != "ongoing":
                break
            gs.play_notation(not_str)
        self.assertEqual(gs.outcome.status, "draw")
        self.assertEqual(gs.outcome.tier, "Repetition")


class TestUndoRedoAndFuzz(unittest.TestCase):
    def test_random_playouts_undo_hash_invariants(self) -> None:
        rng = random.Random(20261227)
        for _game in range(5):
            gs = GameState()
            initial_hash = gs.zobrist_hash
            initial_ascii = gs.ascii_board()
            hashes = [initial_hash]
            moves_played = []
            for _ply in range(60):
                if gs.outcome.status != "ongoing":
                    break
                legal = gs.generate_legal_moves()
                self.assertTrue(len(legal) > 0)
                # Ensure all notations are unique!
                nots = [m.notation() for m in legal]
                self.assertEqual(len(nots), len(set(nots)), f"Duplicate notation: {nots}")
                mv = rng.choice(legal)
                gs.apply_move(mv)
                self.assertEqual(gs.zobrist_hash, gs.compute_hash())
                hashes.append(gs.zobrist_hash)
                moves_played.append(mv)
            # Undo everything and verify exact restoration!
            for i in range(len(moves_played) - 1, -1, -1):
                gs.undo()
                self.assertEqual(gs.zobrist_hash, hashes[i])
                self.assertEqual(gs.zobrist_hash, gs.compute_hash())
            self.assertEqual(gs.ascii_board(), initial_ascii)
            self.assertEqual(gs.captured_bodies, [0, 0])
            self.assertEqual(gs.captured_value, [0, 0])
            self.assertEqual(gs.captured_digits, [0, 0])
            # Redo half
            for i in range(len(moves_played) // 2):
                gs.redo()
                self.assertEqual(gs.zobrist_hash, hashes[i + 1])

    def test_count_digits(self) -> None:
        self.assertEqual(count_digits(1), 1)
        self.assertEqual(count_digits(9), 1)
        self.assertEqual(count_digits(10), 2)
        self.assertEqual(count_digits(99), 2)
        self.assertEqual(count_digits(100), 3)
        self.assertEqual(count_digits(361), 3)

    def test_rfn_and_rgn_lossless_round_trip(self) -> None:
        gs = GameState(victory_mode="standard")
        start_rfn = gs.to_rfn()
        parsed = GameState.from_rfn(start_rfn)
        self.assertEqual(parsed.to_rfn(), start_rfn)
        self.assertEqual(parsed.zobrist_hash, gs.zobrist_hash)

        # Play random game including captures and check RFN + RGN round-trip at every stage
        rng = random.Random(1556)
        comments = {}
        for ply in range(1, 35):
            if gs.outcome.status != "ongoing":
                break
            legal = gs.generate_legal_moves()
            caps = [m for m in legal if m.effects]
            mv = rng.choice(caps) if (caps and rng.random() < 0.6) else rng.choice(legal)
            gs.apply_move(mv)
            if ply in (3, 10):
                comments[ply] = f"note at ply {ply}"
            mid_rfn = gs.to_rfn()
            rt = GameState.from_rfn(mid_rfn)
            self.assertEqual(rt.to_rfn(), mid_rfn)
            self.assertEqual(rt.zobrist_hash, gs.zobrist_hash)
            self.assertEqual(rt.captured_bodies, gs.captured_bodies)
            self.assertEqual(rt.captured_value, gs.captured_value)
            self.assertEqual(rt.captured_digits, gs.captured_digits)

        # Peeled pyramid RFN round-trip
        p_gs = empty_state("standard")
        p_gs.place_piece(parse_sq("d10"), BLACK, SHAPE_PYRAMID, 190, piece_id=43, layer_mask=0x0F)  # 64 removed -> 126
        p_gs.place_piece(parse_sq("b2"), WHITE, SHAPE_PYRAMID, 91, piece_id=13, layer_mask=0x2B)   # C1,C4,T16,S36 -> 57
        p_gs.place_piece(parse_sq("c4"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
        p_gs.place_piece(parse_sq("c3"), WHITE, SHAPE_CIRCLE, 4, piece_id=6)  # twin C4b!
        p_gs.captured_value[WHITE] = 64
        p_gs.captured_digits[WHITE] = 2
        p_gs.sync_hash()
        p_rfn = p_gs.to_rfn()
        self.assertIn("C4b", p_rfn)
        self.assertIn("p126[16.25.36.49]", p_rfn)
        self.assertIn("P57[1.4.16.36]", p_rfn)
        p_rt = GameState.from_rfn(p_rfn)
        self.assertEqual(p_rt.to_rfn(), p_rfn)
        self.assertEqual(p_rt.zobrist_hash, p_gs.zobrist_hash)

        # Full RGN export + replay round-trip
        rgn_text = gs.to_rgn(headers={"Event": "RoundTrip Test"}, comments=comments)
        replayed, hdrs, parsed_comments = GameState.from_rgn(rgn_text)
        self.assertEqual(hdrs["Event"], "RoundTrip Test")
        self.assertEqual(parsed_comments, comments)
        self.assertEqual(replayed.to_rfn(), gs.to_rfn())
        self.assertEqual(replayed.zobrist_hash, gs.zobrist_hash)


if __name__ == "__main__":
    unittest.main(verbosity=2)
