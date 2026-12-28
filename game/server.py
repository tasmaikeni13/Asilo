"""Local HTTP server for the Rithmomachia study & play board.

Serves the Lichess/openIron-inspired warm-wood GUI from game/static/, enforces
canonical rules via rithmomachia_core.py, and optionally queries the compiled
Asilo C++20/NNUE engine (engine/bin/asilo.exe) via engine_bridge.py ONLY for
the live eval bar, PV arrow, and Play-vs-Engine mode.
"""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from engine_bridge import EngineBridge
from rithmomachia_core import (
    BLACK,
    SHAPE_CIRCLE,
    SHAPE_PYRAMID,
    SHAPE_SQUARE,
    SHAPE_TRIANGLE,
    VICTORY_MODES,
    WHITE,
    GameState,
    parse_sq,
)

STATIC_DIR = Path(__file__).parent / "static"


def _make_preset(preset_id: str, victory_mode: str) -> GameState:
    if preset_id == "standard":
        return GameState(victory_mode=victory_mode)
    gs = GameState(victory_mode=victory_mode, setup_empty=True)
    if preset_id == "fork_demo":
        # d4-c5xd7,c9 forks Black T12 (Assault 4*3=12) and Black C9 (Discovered Eruption 45/5=9).
        gs.place_piece(parse_sq("d4"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
        gs.place_piece(parse_sq("e5"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("d1"), WHITE, SHAPE_SQUARE, 45, piece_id=18)
        gs.place_piece(parse_sq("c9"), BLACK, SHAPE_TRIANGLE, 12, piece_id=28)
        gs.place_piece(parse_sq("d7"), BLACK, SHAPE_CIRCLE, 9, piece_id=24)
        gs.place_piece(parse_sq("g14"), BLACK, SHAPE_SQUARE, 66, piece_id=37)
        gs.place_piece(parse_sq("h15"), BLACK, SHAPE_PYRAMID, 190, piece_id=43)
        gs.side_to_move = WHITE
    elif preset_id == "pyramid_demo":
        # Multiple Pyramid peels on Black P190 at d10: 64 (Disc. Assault), 36 (Meeting), 25 (Meeting), 16 (Ambuscade).
        gs.place_piece(parse_sq("d5"), WHITE, SHAPE_CIRCLE, 16, piece_id=7)
        gs.place_piece(parse_sq("d8"), WHITE, SHAPE_TRIANGLE, 25, piece_id=16)
        gs.place_piece(parse_sq("d12"), WHITE, SHAPE_TRIANGLE, 9, piece_id=17)
        gs.place_piece(parse_sq("c9"), WHITE, SHAPE_CIRCLE, 36, piece_id=8)
        gs.place_piece(parse_sq("b2"), WHITE, SHAPE_PYRAMID, 91, piece_id=13)
        gs.place_piece(parse_sq("d10"), BLACK, SHAPE_PYRAMID, 190, piece_id=43)
        gs.place_piece(parse_sq("g14"), BLACK, SHAPE_CIRCLE, 7, piece_id=25)
        gs.side_to_move = WHITE
    elif preset_id == "harmony_demo":
        # Canonical White Victoria Excellentissima (2, 9, 16, 72) via d11-c12: AP(2,9,16), HP(9,16,72), GP 2:9=16:72.
        gs.place_piece(parse_sq("a12"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("b12"), WHITE, SHAPE_TRIANGLE, 9, piece_id=17)
        gs.place_piece(parse_sq("f12"), WHITE, SHAPE_TRIANGLE, 72, piece_id=4)
        gs.place_piece(parse_sq("d11"), WHITE, SHAPE_CIRCLE, 16, piece_id=7)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
        gs.place_piece(parse_sq("g15"), BLACK, SHAPE_SQUARE, 120, piece_id=42)
        gs.side_to_move = WHITE
    elif preset_id == "siege_demo":
        gs.place_piece(parse_sq("a1"), BLACK, SHAPE_SQUARE, 361, piece_id=47)
        gs.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 5, piece_id=26)
        gs.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
        gs.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
        gs.place_piece(parse_sq("e10"), WHITE, SHAPE_TRIANGLE, 20, piece_id=10)
        gs.side_to_move = WHITE
    else:
        return GameState(victory_mode=victory_mode)
    gs.sync_hash()
    return gs


PRESET_LIST = [
    {"id": "standard", "label": "Standard opening"},
    {"id": "fork_demo", "label": "Arithmetic fork"},
    {"id": "pyramid_demo", "label": "Pyramid peeling"},
    {"id": "harmony_demo", "label": "Harmony (2, 9, 16, 72)"},
    {"id": "siege_demo", "label": "Corner siege"},
]


class AppState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.game = GameState(victory_mode="standard")
        self.preset_id = "standard"
        self.engine = EngineBridge()
        self.eval_history: List[Dict[str, object]] = []  # indexed by ply

    def snapshot(self) -> Dict[str, object]:
        d = self.game.to_dict(include_legal_moves=True)
        d["presetId"] = self.preset_id
        d["presets"] = PRESET_LIST
        d["engineAvailable"] = self.engine.available
        d["engineCompatible"] = (self.game.victory_mode == "standard")
        d["evalHistory"] = self.eval_history
        d["rfn"] = self.game.to_rfn()
        d["rgn"] = self.game.to_rgn()
        return d

    def record_eval(self, ply: int, white_cp: int) -> None:
        while len(self.eval_history) <= ply:
            self.eval_history.append({"ply": len(self.eval_history), "whiteCp": 0})
        self.eval_history[ply] = {"ply": ply, "whiteCp": white_cp}


STATE = AppState()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: object) -> None:
        return

    def _send_json(self, code: int, payload: object) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, object]:
        length = int(self.headers.get("Content-Length", "0"))
        if length == 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            with STATE.lock:
                self._send_json(200, STATE.snapshot())
            return

        target = (STATIC_DIR / "index.html") if path in ("", "/") else (STATIC_DIR / path.lstrip("/"))
        if ".." in path or not target.is_file():
            self._send_json(404, {"error": "Not found"})
            return

        ctype, _ = mimetypes.guess_type(str(target))
        if target.suffix == ".svg":
            ctype = "image/svg+xml"
        elif ctype is None:
            ctype = "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        if ctype.startswith("text/") or ctype.endswith("javascript") or ctype == "image/svg+xml":
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        else:
            self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Invalid JSON body"})
            return

        try:
            if path == "/api/eval":
                with STATE.lock:
                    if not STATE.engine.available:
                        self._send_json(200, {"available": False})
                        return
                    if STATE.game.outcome.status != "ongoing":
                        w = STATE.game.outcome.winner
                        wcp = 0 if w is None else (30000 if w == WHITE else -30000)
                        STATE.record_eval(STATE.game.ply, wcp)
                        self._send_json(200, {
                            "available": True, "whiteCp": wcp, "bestMove": "none",
                            "pv": [], "depth": 0, "nodes": 0, "nps": 0, "ply": STATE.game.ply,
                        })
                        return
                    if STATE.game.victory_mode != "standard":
                        self._send_json(200, {"available": False, "reason": "Eval bar supports Standard mode"})
                        return
                    if STATE.preset_id == "standard":
                        moves_str = [h.move.notation() for h in STATE.game.history]
                        pos_cmd = "position startpos" if not moves_str else "position startpos moves " + " ".join(moves_str)
                    else:
                        pos_cmd = "position rfn " + STATE.game.to_rfn()
                    side_str = "white" if STATE.game.side_to_move == WHITE else "black"
                    ply = STATE.game.ply
                depth = int(body.get("depth", 5))
                depth = max(1, min(10, depth))
                movetime = int(body.get("movetime", 0))
                res = STATE.engine.analyze(pos_cmd, side_str, depth=depth, movetime_ms=movetime)
                with STATE.lock:
                    if STATE.game.ply == ply:
                        STATE.record_eval(ply, int(res["whiteCp"]))
                    res["available"] = True
                    res["ply"] = ply
                    res["evalHistory"] = STATE.eval_history
                self._send_json(200, res)
                return

            if path == "/api/engine_move":
                with STATE.lock:
                    if not STATE.engine.available or STATE.game.outcome.status != "ongoing":
                        self._send_json(200, STATE.snapshot())
                        return
                    if STATE.game.victory_mode != "standard":
                        self._send_json(400, {"error": "Engine supports Standard mode only"})
                        return
                    if STATE.preset_id == "standard":
                        moves_str = [h.move.notation() for h in STATE.game.history]
                        pos_cmd = "position startpos" if not moves_str else "position startpos moves " + " ".join(moves_str)
                    else:
                        pos_cmd = "position rfn " + STATE.game.to_rfn()
                    side_str = "white" if STATE.game.side_to_move == WHITE else "black"
                    ply = STATE.game.ply
                movetime = int(body.get("movetime", 220))
                depth = int(body.get("depth", 0))
                res = STATE.engine.analyze(pos_cmd, side_str, depth=depth, movetime_ms=movetime)
                with STATE.lock:
                    if STATE.game.ply == ply and res["bestMove"] != "none":
                        STATE.record_eval(ply, int(res["whiteCp"]))
                        STATE.game.play_notation(str(res["bestMove"]))
                    snap = STATE.snapshot()
                    snap["lastEval"] = res
                self._send_json(200, snap)
                return

            with STATE.lock:
                if path == "/api/move":
                    notation = str(body.get("notation", ""))
                    if not notation:
                        self._send_json(400, {"error": "Missing move notation"})
                        return
                    STATE.game.play_notation(notation)
                    # Truncate stale future eval entries when branching
                    del STATE.eval_history[STATE.game.ply + 1:]
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/jump":
                    target_ply = int(body.get("ply", STATE.game.ply))
                    target_ply = max(0, target_ply)
                    while STATE.game.ply > target_ply and STATE.game.history:
                        STATE.game.undo()
                    while STATE.game.ply < target_ply and STATE.game.redo_stack:
                        STATE.game.redo()
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/new":
                    mode = str(body.get("victoryMode", STATE.game.victory_mode))
                    if mode not in VICTORY_MODES:
                        self._send_json(400, {"error": f"Unknown victory mode: {mode}"})
                        return
                    preset = str(body.get("presetId", "standard"))
                    STATE.preset_id = preset
                    STATE.game = _make_preset(preset, mode)
                    STATE.eval_history = []
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/undo":
                    STATE.game.undo()
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/redo":
                    STATE.game.redo()
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/mode":
                    mode = str(body.get("victoryMode", "standard"))
                    if mode not in VICTORY_MODES:
                        self._send_json(400, {"error": f"Unknown victory mode: {mode}"})
                        return
                    STATE.game.victory_mode = mode
                    STATE.game.outcome = STATE.game.evaluate_outcome(None)
                    STATE.eval_history = []
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/load_rfn":
                    rfn = str(body.get("rfn", "")).strip()
                    if not rfn:
                        self._send_json(400, {"error": "Empty RFN string"})
                        return
                    gs = GameState.from_rfn(rfn)
                    STATE.game = gs
                    STATE.preset_id = "custom_rfn"
                    STATE.eval_history = []
                    self._send_json(200, STATE.snapshot())
                    return

                if path == "/api/load_rgn":
                    rgn = str(body.get("rgn", "")).strip()
                    if not rgn:
                        self._send_json(400, {"error": "Empty RGN text"})
                        return
                    gs, _hdrs, _comments = GameState.from_rgn(rgn)
                    STATE.game = gs
                    STATE.preset_id = "custom_rgn" if "RFN" in _hdrs else "standard"
                    STATE.eval_history = []
                    self._send_json(200, STATE.snapshot())
                    return

                self._send_json(404, {"error": "Unknown endpoint"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    host = "127.0.0.1"
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Asilo table (Rithmomachia) listening on http://{host}:{port} (engine={STATE.engine.available})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        STATE.engine.close()
        server.server_close()


if __name__ == "__main__":
    main()
