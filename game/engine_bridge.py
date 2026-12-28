"""Optional lightweight bridge to the Asilo C++20/NNUE Engine.

Used ONLY by server.py for the live eval bar, PV line, best-move arrow, and
optional Play-vs-Engine mode. game/rithmomachia_core.py remains 100% engine-free.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
ENGINE_EXE = ROOT / "engine" / "bin" / "asilo.exe"


def _parse_int_after(toks: List[str], key: str, default: int) -> int:
    try:
        idx = toks.index(key)
    except ValueError:
        return default
    if idx + 1 >= len(toks):
        return default
    try:
        return int(toks[idx + 1])
    except ValueError:
        return default


class EngineBridge:
    def __init__(self, exe_path: Path = ENGINE_EXE) -> None:
        self.exe_path = exe_path
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    @property
    def available(self) -> bool:
        return self.exe_path.is_file()

    def _ensure_proc(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self.available:
            raise FileNotFoundError(f"Engine binary not found: {self.exe_path}")
        proc = subprocess.Popen(
            [str(self.exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._proc = proc
        try:
            self._send("setoption name Preset value full")
            self._send("setoption name Hash value 32")
            self._sync_ready("engine initialization")
        except Exception:
            self._terminate_proc()
            raise
        return proc

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except Exception:
                pass

    def _send(self, line: str) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(line + "\n")
        self._proc.stdin.flush()

    def _sync_ready(self, context: str) -> None:
        """Send isready and consume until readyok, raising ValueError on any error lines."""
        assert self._proc is not None and self._proc.stdout is not None
        self._send("isready")
        errors: List[str] = []
        while True:
            ln = self._proc.stdout.readline()
            if not ln:
                self._terminate_proc()
                raise RuntimeError("Engine process terminated unexpectedly")
            s = ln.strip()
            if s.startswith("error "):
                errors.append(s)
            elif s == "readyok":
                break
        if errors:
            raise ValueError(f"Engine error during {context}: {'; '.join(errors)}")

    def analyze(
        self,
        pos_cmd: str,
        side_to_move: str,
        depth: int = 5,
        movetime_ms: int = 0,
    ) -> Dict[str, object]:
        """Run a synchronous bounded search and return White-perspective eval + PV."""
        if not pos_cmd or "\n" in pos_cmd or "\r" in pos_cmd or not pos_cmd.startswith("position "):
            raise ValueError(f"Invalid engine position command: {pos_cmd!r}")
        if side_to_move not in ("white", "black"):
            raise ValueError(f"Invalid side_to_move: {side_to_move!r}")
        depth = int(depth)
        movetime_ms = int(movetime_ms)
        if movetime_ms < 0:
            raise ValueError(f"Invalid movetime_ms: {movetime_ms}")
        if movetime_ms == 0 and depth < 1:
            raise ValueError(f"Invalid search depth: {depth}")

        with self._lock:
            self._ensure_proc()
            self._send(pos_cmd)
            self._sync_ready(f"position ({pos_cmd})")

            if movetime_ms > 0:
                self._send(f"go movetime {movetime_ms}")
            else:
                self._send(f"go depth {depth}")

            assert self._proc is not None and self._proc.stdout is not None
            last_pv: List[str] = []
            last_nps = 0
            last_nodes = 0
            last_depth = 0
            last_score = 0
            bestmove = "none"

            while True:
                ln = self._proc.stdout.readline()
                if not ln:
                    self._terminate_proc()
                    raise RuntimeError("Engine terminated during search")
                s = ln.strip()
                if s.startswith("error "):
                    raise ValueError(f"Engine error during search: {s}")
                if s.startswith("info "):
                    toks = s.split()
                    meta = toks
                    if "pv" in toks:
                        pv_idx = toks.index("pv")
                        last_pv = toks[pv_idx + 1:]
                        meta = toks[:pv_idx]
                    last_depth = _parse_int_after(meta, "depth", last_depth)
                    last_score = _parse_int_after(meta, "cp", last_score)
                    last_nodes = _parse_int_after(meta, "nodes", last_nodes)
                    last_nps = _parse_int_after(meta, "nps", last_nps)
                elif s.startswith("bestmove "):
                    toks = s.split()
                    bestmove = toks[1] if len(toks) >= 2 else "none"
                    last_score = _parse_int_after(toks, "score", last_score)
                    last_depth = _parse_int_after(toks, "depth", last_depth)
                    last_nodes = _parse_int_after(toks, "nodes", last_nodes)
                    break

            # Convert side-to-move POV score into White POV for eval bar & sparkline
            white_cp = last_score if side_to_move == "white" else -last_score
            return {
                "whiteCp": white_cp,
                "bestMove": bestmove,
                "pv": last_pv,
                "depth": last_depth,
                "nodes": last_nodes,
                "nps": last_nps,
            }

    def close(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    self._send("quit")
                    self._proc.wait(timeout=2)
                except Exception:
                    self._proc.kill()
            self._proc = None
