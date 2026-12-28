"""Parallel Pentanomial/Trinomial SPRT Arena for Asilo (Rithmomachia Engines).

Plays strictly fair color-swapped pairs from validated randomized openings
(either loaded from --openings or auto-generated via game.rithmomachia_core).
Validates every move and terminal outcome honestly against game/rithmomachia_core.py
by default, tracks per-engine nodes/time/NPS and victory categories, reports Elo
with 95% CI, LOS %, pentanomial breakdown, and SPRT LLR (H0/H1 early stopping),
and emits auditable JSON reports via --json-out.
"""

from __future__ import annotations

import argparse
import atexit
import collections
import concurrent.futures
import dataclasses
import datetime
import json
import math
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.rithmomachia_core import BLACK, WHITE, GameState

DEFAULT_EXE = ROOT / "engine" / "bin" / "asilo.exe"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_PROCS: set["UCIProcess"] = set()


def _cleanup_all_procs() -> None:
    with _ACTIVE_LOCK:
        procs = list(_ACTIVE_PROCS)
    for p in procs:
        try:
            p.close(force=True)
        except Exception:
            pass


atexit.register(_cleanup_all_procs)


class EngineError(RuntimeError):
    """Base exception for engine subprocess failures."""


class EngineCrashError(EngineError):
    """Engine exited unexpectedly or closed stdio pipes."""


class EngineTimeoutError(EngineError):
    """Engine failed to respond within the configured deadline."""


class EngineProtocolError(EngineError):
    """Engine emitted an explicit error line or invalid protocol response."""


def parse_options(spec: str) -> Dict[str, str]:
    """Parse UCI options from JSON dict string or comma-separated Key=Val pairs."""
    if not spec or not spec.strip():
        return {}
    s = spec.strip()
    if s.startswith("{"):
        data = json.loads(s)
        if not isinstance(data, dict):
            raise ValueError(f"JSON options must be an object, got {type(data).__name__}")
        out: Dict[str, str] = {}
        for k, v in data.items():
            if isinstance(v, bool):
                out[str(k)] = "true" if v else "false"
            else:
                out[str(k)] = str(v)
        return out

    out = {}
    for raw_part in s.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "=" not in part:
            raise ValueError(f"Invalid option entry {part!r}; expected Key=Val or JSON object")
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if not k:
            raise ValueError(f"Empty option name in {part!r}")
        out[k] = v
    return out


def parse_int_after(toks: Sequence[str], key: str, default: int) -> int:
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


def parse_score_cp(meta: Sequence[str], default: int) -> int:
    """Parse 'score cp X' or 'cp X' or 'score X' from UCI info/bestmove tokens."""
    for i in range(len(meta) - 1):
        if meta[i] == "score" and i + 2 < len(meta) and meta[i + 1] == "cp":
            try:
                return int(meta[i + 2])
            except ValueError:
                pass
    val = parse_int_after(meta, "cp", None)  # type: ignore[arg-type]
    if val is not None:
        return val
    return parse_int_after(meta, "score", default)


@dataclasses.dataclass
class SearchStats:
    move: str
    score_cp: int
    depth: int
    nodes: int
    elapsed_ms: float
    reported_time_ms: int
    reported_nps: int
    pv: List[str]


class UCIProcess:
    """Thread-safe Windows-friendly UCI subprocess wrapper with timeouts & clean shutdown."""

    def __init__(
        self,
        exe: Path,
        options: Dict[str, str],
        label: str,
        init_timeout: float = 20.0,
    ) -> None:
        self.exe = Path(exe)
        self.options = dict(options)
        self.label = label
        self.id_name = self.exe.name
        self._closed = False
        self._close_lock = threading.Lock()
        self._out_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_tail: "collections.deque[str]" = collections.deque(maxlen=60)

        if not self.exe.is_file():
            raise FileNotFoundError(f"Engine binary not found: {self.exe}")

        self.proc = subprocess.Popen(
            [str(self.exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.add(self)

        self._stdout_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._init_uci(init_timeout)
        except Exception:
            self.close(force=True)
            raise

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._out_q.put(line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            self._out_q.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            for line in self.proc.stderr:
                s = line.rstrip("\r\n")
                if s:
                    self._stderr_tail.append(s)
        except Exception:
            pass

    def _stderr_summary(self) -> str:
        return " | ".join(list(self._stderr_tail)[-6:])

    def send(self, line: str) -> None:
        if self._closed or self.proc.poll() is not None:
            raise EngineCrashError(
                f"Engine {self.label} not running (rc={self.proc.returncode}). stderr={self._stderr_summary()}"
            )
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError as exc:
            raise EngineCrashError(
                f"Failed writing to {self.label}: {exc}. stderr={self._stderr_summary()}"
            ) from exc

    def _readline(self, deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise EngineTimeoutError(f"Engine {self.label} timed out waiting for output")
        try:
            item = self._out_q.get(timeout=remaining)
        except queue.Empty as exc:
            raise EngineTimeoutError(f"Engine {self.label} timed out waiting for output") from exc
        if item is None:
            rc = self.proc.poll()
            raise EngineCrashError(
                f"Engine {self.label} terminated unexpectedly (rc={rc}). stderr={self._stderr_summary()}"
            )
        return item.strip()

    def _sync_ready(self, context: str, timeout: float = 20.0) -> None:
        self.send("isready")
        deadline = time.monotonic() + timeout
        errors: List[str] = []
        while True:
            ln = self._readline(deadline)
            if not ln:
                continue
            if ln.startswith("error "):
                errors.append(ln)
            elif ln == "readyok":
                break
        if errors:
            raise EngineProtocolError(f"{self.label} error during {context}: {'; '.join(errors)}")

    def _init_uci(self, timeout: float) -> None:
        self.send("uci")
        deadline = time.monotonic() + timeout
        errors: List[str] = []
        while True:
            ln = self._readline(deadline)
            if ln.startswith("id name "):
                self.id_name = ln[8:].strip()
            elif ln.startswith("error "):
                errors.append(ln)
            elif ln == "uciok":
                break
        if errors:
            raise EngineProtocolError(f"{self.label} error during uci: {'; '.join(errors)}")

        for key, val in self.options.items():
            self.send(f"setoption name {key} value {val}")
        self._sync_ready(f"setoption ({self.options})", timeout=timeout)

    def new_game(self, timeout: float = 20.0) -> None:
        self.send("newgame")
        self._sync_ready("newgame", timeout=timeout)

    def search(
        self,
        pos_cmd: str,
        *,
        nodes: int = 0,
        depth: int = 0,
        movetime_ms: int = 0,
        move_timeout: float = 30.0,
    ) -> SearchStats:
        self.send(pos_cmd)
        self._sync_ready("position", timeout=min(20.0, max(5.0, move_timeout)))

        go_parts = ["go"]
        if nodes > 0:
            go_parts.extend(["nodes", str(nodes)])
        if depth > 0:
            go_parts.extend(["depth", str(depth)])
        if movetime_ms > 0:
            go_parts.extend(["movetime", str(movetime_ms)])
        if len(go_parts) == 1:
            raise ValueError("Search requires at least one of nodes, depth, or movetime_ms > 0")

        t0 = time.perf_counter()
        self.send(" ".join(go_parts))
        deadline = time.monotonic() + move_timeout

        last_depth = 0
        last_score = 0
        last_nodes = 0
        last_nps = 0
        last_time_ms = 0
        last_pv: List[str] = []
        bestmove = "none"

        try:
            while True:
                ln = self._readline(deadline)
                if not ln:
                    continue
                if ln.startswith("error "):
                    raise EngineProtocolError(f"{self.label} error during go: {ln}")
                if ln.startswith("info "):
                    toks = ln.split()
                    meta = toks
                    pv_here: Optional[List[str]] = None
                    if "pv" in toks:
                        pv_idx = toks.index("pv")
                        pv_here = toks[pv_idx + 1:]
                        meta = toks[:pv_idx]
                    mpv = parse_int_after(meta, "multipv", 1)
                    if mpv == 1:
                        last_depth = parse_int_after(meta, "depth", last_depth)
                        last_score = parse_score_cp(meta, last_score)
                        last_nodes = parse_int_after(meta, "nodes", last_nodes)
                        last_nps = parse_int_after(meta, "nps", last_nps)
                        last_time_ms = parse_int_after(meta, "time", last_time_ms)
                        if pv_here is not None:
                            last_pv = pv_here
                elif ln.startswith("bestmove "):
                    toks = ln.split()
                    bestmove = toks[1] if len(toks) >= 2 else "none"
                    last_score = parse_score_cp(toks, last_score)
                    last_depth = parse_int_after(toks, "depth", last_depth)
                    last_nodes = parse_int_after(toks, "nodes", last_nodes)
                    last_time_ms = parse_int_after(toks, "time", last_time_ms)
                    last_nps = parse_int_after(toks, "nps", last_nps)
                    break
        except EngineTimeoutError:
            # Attempt cooperative stop before hard killing
            try:
                self.send("stop")
                stop_dl = time.monotonic() + 0.5
                while time.monotonic() < stop_dl:
                    ln = self._readline(stop_dl)
                    if ln.startswith("bestmove "):
                        break
            except Exception:
                pass
            self.close(force=True)
            raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if last_nps == 0 and last_nodes > 0:
            denom = last_time_ms if last_time_ms > 0 else max(0.05, elapsed_ms)
            last_nps = int(round(last_nodes * 1000.0 / denom))
        return SearchStats(
            move=bestmove,
            score_cp=last_score,
            depth=last_depth,
            nodes=last_nodes,
            elapsed_ms=elapsed_ms,
            reported_time_ms=last_time_ms,
            reported_nps=last_nps,
            pv=last_pv,
        )

    def state(self, pos_cmd: str, timeout: float = 15.0) -> Dict[str, Any]:
        self.send(pos_cmd)
        self.send("state")
        deadline = time.monotonic() + timeout
        while True:
            ln = self._readline(deadline)
            if ln.startswith("error "):
                raise EngineProtocolError(f"{self.label} error during state: {ln}")
            if ln.startswith("{"):
                return json.loads(ln)

    def close(self, force: bool = False) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        with _ACTIVE_LOCK:
            _ACTIVE_PROCS.discard(self)

        proc = self.proc
        if proc.poll() is None:
            if not force:
                try:
                    assert proc.stdin is not None
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=2.0)
                except Exception:
                    pass

        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass


@dataclasses.dataclass
class Opening:
    index: int
    base_cmd: str          # "position startpos" or "position rfn <7 fields>"
    rfn: Optional[str]     # None if startpos
    moves: List[str]       # prefix moves from base_cmd
    start_rfn: str         # exact RFN after prefix moves


def _pos_command(opening: Opening, game_moves: Sequence[str]) -> str:
    all_moves = list(opening.moves) + list(game_moves)
    if not all_moves:
        return opening.base_cmd
    return f"{opening.base_cmd} moves {' '.join(all_moves)}"


def _build_gamestate_from_opening(opening: Opening, game_moves: Sequence[str] = ()) -> GameState:
    gs = GameState.from_rfn(opening.rfn) if opening.rfn is not None else GameState()
    for mv in opening.moves:
        gs.play_notation(mv)
    for mv in game_moves:
        gs.play_notation(mv)
    return gs


def _has_immediate_win(gs: GameState) -> bool:
    if gs.outcome.status != "ongoing":
        return True
    for mv in gs.generate_legal_moves():
        out = gs.apply_move(mv)
        gs.undo()
        if out.status == "win":
            return True
    return False


def parse_opening_plies(spec: str) -> Tuple[int, int]:
    s = spec.strip()
    if "-" in s:
        a_s, b_s = s.split("-", 1)
        lo, hi = int(a_s), int(b_s)
    else:
        lo = hi = int(s)
    if lo < 0 or hi < lo:
        raise ValueError(f"Invalid opening-plies range: {spec!r}")
    return lo, hi


def _is_rfn_7fields(tokens: Sequence[str]) -> bool:
    return len(tokens) == 7 and tokens[0].count("/") == 15 and tokens[1] in ("w", "b")


def load_openings_file(path: Path) -> List[Opening]:
    text = path.read_text(encoding="utf-8")
    raw_entries: List[str] = []
    if path.suffix.lower() == ".json":
        data = json.loads(text)
        if isinstance(data, dict) and "openings" in data:
            data = data["openings"]
        if not isinstance(data, list):
            raise ValueError(f"JSON openings file must be a list, got {type(data).__name__}")
        for item in data:
            if isinstance(item, str):
                raw_entries.append(item.strip())
            elif isinstance(item, dict):
                if "rfn" in item:
                    mvs = item.get("moves") or []
                    if isinstance(mvs, str):
                        mvs = mvs.split()
                    if mvs:
                        raw_entries.append(f"rfn {item['rfn']} moves {' '.join(mvs)}")
                    else:
                        raw_entries.append(f"rfn {item['rfn']}")
                elif "moves" in item:
                    mvs = item["moves"]
                    if isinstance(mvs, list):
                        mvs = " ".join(mvs)
                    raw_entries.append(f"startpos moves {mvs}")
                else:
                    raise ValueError(f"Invalid opening object in {path}: {item!r}")
            else:
                raise ValueError(f"Invalid opening entry in {path}: {item!r}")
    else:
        for line in text.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            raw_entries.append(s)

    openings: List[Opening] = []
    for idx, entry in enumerate(raw_entries):
        toks = entry.split()
        if not toks:
            continue
        if toks[0] == "position":
            toks = toks[1:]
        if toks[0] == "rfn":
            if len(toks) < 8:
                raise ValueError(f"Opening #{idx + 1} invalid rfn entry: {entry!r}")
            rfn = " ".join(toks[1:8])
            moves: List[str] = []
            if len(toks) > 8:
                if toks[8] != "moves":
                    raise ValueError(f"Opening #{idx + 1} expected 'moves' token: {entry!r}")
                moves = toks[9:]
            op = Opening(index=idx, base_cmd=f"position rfn {rfn}", rfn=rfn, moves=moves, start_rfn="")
        elif toks[0] == "startpos":
            moves = []
            if len(toks) > 1:
                if toks[1] != "moves":
                    raise ValueError(f"Opening #{idx + 1} expected 'moves' token: {entry!r}")
                moves = toks[2:]
            op = Opening(index=idx, base_cmd="position startpos", rfn=None, moves=moves, start_rfn="")
        elif _is_rfn_7fields(toks):
            rfn = " ".join(toks)
            op = Opening(index=idx, base_cmd=f"position rfn {rfn}", rfn=rfn, moves=[], start_rfn="")
        else:
            op = Opening(index=idx, base_cmd="position startpos", rfn=None, moves=toks, start_rfn="")

        gs = _build_gamestate_from_opening(op)
        if gs.outcome.status != "ongoing":
            raise ValueError(f"Opening #{idx + 1} is already terminal ({gs.outcome.reason}): {entry!r}")
        op.start_rfn = gs.to_rfn()
        openings.append(op)

    if not openings:
        raise ValueError(f"No valid openings loaded from {path}")
    return openings


def generate_openings(count: int, plies_range: Tuple[int, int], seed: int) -> List[Opening]:
    """Generate diverse, non-terminal, non-mate-in-1 random legal opening prefixes."""
    lo, hi = plies_range
    rng = random.Random(seed)
    openings: List[Opening] = []
    seen_rfns: set[str] = set()
    max_attempts = max(count * 30, 100)

    for attempt in range(max_attempts):
        if len(openings) >= count:
            break
        target_plies = rng.randint(lo, hi)
        gs = GameState()
        prefix: List[str] = []
        ok = True
        for _ in range(target_plies):
            legal = gs.generate_legal_moves()
            if gs.outcome.status != "ongoing" or not legal:
                ok = False
                break
            mv = rng.choice(legal)
            gs.apply_move(mv)
            prefix.append(mv.notation())

        if not ok or gs.outcome.status != "ongoing":
            continue
        if max(gs.captured_bodies) >= 4 or max(gs.captured_value) >= 300:
            continue
        if abs(gs.captured_value[WHITE] - gs.captured_value[BLACK]) >= 250:
            continue
        rfn = gs.to_rfn()
        # Allow duplicate RFNs only if we've failed a lot (e.g., plies_range=(0,0))
        if lo > 0 and rfn in seen_rfns and attempt < max_attempts // 2:
            continue
        if target_plies > 0 and _has_immediate_win(gs):
            continue

        seen_rfns.add(rfn)
        openings.append(Opening(
            index=len(openings),
            base_cmd="position startpos",
            rfn=None,
            moves=prefix,
            start_rfn=rfn,
        ))

    if len(openings) < count:
        raise RuntimeError(
            f"Could only generate {len(openings)}/{count} valid non-terminal openings "
            f"for range {lo}-{hi} (seed={seed})"
        )
    return openings


# ----------------------------------------------------------------------
# Statistics: Elo, CI, LOS, Pentanomial/Trinomial GSPRT
# ----------------------------------------------------------------------
def elo_to_score(elo: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def score_to_elo(score: float) -> Tuple[float, bool]:
    if score >= 1.0:
        return 400.0 * math.log10(1.0 / 0.001 - 1.0), True
    if score <= 0.0:
        return -400.0 * math.log10(1.0 / 0.001 - 1.0), True
    return -400.0 * math.log10(1.0 / score - 1.0), False


def gsprt_profile_llr(counts: Sequence[int], s_vals: Sequence[float], s0: float, s1: float) -> float:
    n = sum(counts)
    if n <= 0:
        return 0.0
    mu = sum(c * s for c, s in zip(counts, s_vals)) / n
    var = sum(c * (s - mu) ** 2 for c, s in zip(counts, s_vals)) / n
    v0 = var + (mu - s0) ** 2
    v1 = var + (mu - s1) ** 2
    if v0 <= 0.0 or v1 <= 0.0:
        return 0.0
    return 0.5 * n * math.log(v0 / v1)


def compute_sprt_llr(
    counts: Sequence[int],
    s_vals: Sequence[float],
    elo0: float,
    elo1: float,
) -> float:
    """Empirical-likelihood GSPRT LLR (exact Owen/Van den Bergh dual) with profile fallback."""
    n = sum(counts)
    if n <= 0:
        return 0.0
    s0 = elo_to_score(elo0)
    s1 = elo_to_score(elo1)
    pdf = [c / n for c in counts]
    mu = sum(p * s for p, s in zip(pdf, s_vals))
    var = sum(p * (s - mu) ** 2 for p, s in zip(pdf, s_vals))
    if var < 1e-12:
        return gsprt_profile_llr(counts, s_vals, s0, s1)

    nonzero = [(c, p, s) for c, p, s in zip(counts, pdf, s_vals) if c > 0]
    s_min = min(s for _, _, s in nonzero)
    s_max = max(s for _, _, s in nonzero)

    def log_el(target: float) -> Optional[float]:
        if not (s_min < target < s_max):
            return None
        lo = -1.0 / (s_max - target) + 1e-12
        hi = -1.0 / (s_min - target) - 1e-12
        for _ in range(90):
            mid = 0.5 * (lo + hi)
            val = sum(p * (s - target) / (1.0 + mid * (s - target)) for _, p, s in nonzero)
            if val > 0.0:
                lo = mid
            else:
                hi = mid
        lam = 0.5 * (lo + hi)
        total = 0.0
        for c, _, s in nonzero:
            arg = 1.0 + lam * (s - target)
            if arg <= 0.0:
                return None
            total -= c * math.log(arg)
        return total

    l0 = log_el(s0)
    l1 = log_el(s1)
    if l0 is not None and l1 is not None:
        return l1 - l0
    return gsprt_profile_llr(counts, s_vals, s0, s1)


def compute_match_stats(
    w: int,
    d: int,
    l: int,
    pair_scores: Sequence[float],
    sprt_mode: str,
    sprt_bounds: Optional[Tuple[float, float]],
    alpha: float,
    beta: float,
) -> Dict[str, Any]:
    n = w + d + l
    if n == 0:
        return {
            "games": 0, "w": 0, "d": 0, "l": 0, "score_pct": 0.0, "draw_rate_pct": 0.0,
            "elo": 0.0, "elo_ci95": 0.0, "elo_saturated": False, "los_pct": 50.0,
            "los_trinomial_pct": 50.0, "se_source": sprt_mode, "llr": None,
            "sprt_lower": None, "sprt_upper": None, "sprt_decision": "none",
        }

    p_w, p_d, p_l = w / n, d / n, l / n
    mu = p_w + 0.5 * p_d
    tri_var = p_w * (1.0 - mu) ** 2 + p_d * (0.5 - mu) ** 2 + p_l * (0.0 - mu) ** 2
    tri_se = math.sqrt(max(1e-12, tri_var / n))
    los_tri = 50.0 * (1.0 + math.erf((w - l) / math.sqrt(2.0 * max(1, w + l)))) if (w + l) > 0 else 50.0

    # Pentanomial counts [LL=0, LD=0.25, DD/WL=0.5, WD=0.75, WW=1.0]
    penta = [0, 0, 0, 0, 0]
    for ps in pair_scores:
        bucket = int(round(ps * 4.0))
        bucket = max(0, min(4, bucket))
        penta[bucket] += 1

    use_penta = (sprt_mode == "penta" and len(pair_scores) >= 2)
    if use_penta:
        np_ = len(pair_scores)
        pmu = sum(pair_scores) / np_
        pvar = sum((x - pmu) ** 2 for x in pair_scores) / np_
        se = math.sqrt(max(1e-12, pvar / np_))
        se_source = "pentanomial"
    else:
        se = tri_se
        se_source = "trinomial"

    elo, saturated = score_to_elo(mu)
    lo_s = max(0.001, min(0.999, mu - 1.96 * se))
    hi_s = max(0.001, min(0.999, mu + 1.96 * se))
    elo_lo, _ = score_to_elo(lo_s)
    elo_hi, _ = score_to_elo(hi_s)
    elo_ci95 = (elo_hi - elo_lo) / 2.0
    los_pct = 50.0 * (1.0 + math.erf((mu - 0.5) / (math.sqrt(2.0) * se))) if se > 1e-6 else (100.0 if mu > 0.5 else (0.0 if mu < 0.5 else 50.0))

    llr = None
    lower = None
    upper = None
    decision = "disabled"
    if sprt_bounds is not None:
        elo0, elo1 = sprt_bounds
        lower = math.log(beta / (1.0 - alpha))
        upper = math.log((1.0 - beta) / alpha)
        if sprt_mode == "penta":
            llr = compute_sprt_llr(penta, [0.0, 0.25, 0.5, 0.75, 1.0], elo0, elo1)
        else:
            llr = compute_sprt_llr([l, d, w], [0.0, 0.5, 1.0], elo0, elo1)
        if llr >= upper:
            decision = "H1 accepted"
        elif llr <= lower:
            decision = "H0 accepted"
        else:
            decision = "inconclusive"

    return {
        "games": n,
        "w": w,
        "d": d,
        "l": l,
        "score_pct": round(mu * 100.0, 2),
        "draw_rate_pct": round(p_d * 100.0, 2),
        "elo": round(elo, 2),
        "elo_ci95": round(elo_ci95, 2),
        "elo_saturated": saturated,
        "los_pct": round(los_pct, 2),
        "los_trinomial_pct": round(los_tri, 2),
        "se_source": se_source,
        "llr": round(llr, 4) if llr is not None else None,
        "sprt_lower": round(lower, 4) if lower is not None else None,
        "sprt_upper": round(upper, 4) if upper is not None else None,
        "sprt_decision": decision,
        "sprt_formula": "empirical_likelihood_gsprt_with_profile_fallback",
    }


def classify_outcome(outcome: Any) -> str:
    """Map GameOutcome or engine state dict to canonical arena victory category."""
    if isinstance(outcome, dict):
        st = outcome.get("status", 0)
        cat = outcome.get("category", 0)
        tier = outcome.get("tier", 0)
        if st == 1:
            if cat == 1:  # proper
                if tier == 3:
                    return "proper_excellentissima"
                if tier == 2:
                    return "proper_major"
                return "proper_magna"
            if cat == 2:  # common
                if tier == 1:
                    return "de_corpore"
                if tier == 2:
                    return "de_bonis"
                return "common_other"
            if cat == 3:
                return "stalemate"
            return "win_other"
        if st == 2:
            if tier == 1:
                return "repetition"
            if tier == 2:
                return "quiet_clock"
            return "draw_other"
        return "max_plies_draw"

    # GameState GameOutcome dataclass
    if outcome.status == "win":
        cat = (outcome.category or "").lower()
        tier = (outcome.tier or "").lower()
        if cat == "proper":
            if "excellentissima" in tier:
                return "proper_excellentissima"
            if "major" in tier:
                return "proper_major"
            return "proper_magna"
        if cat == "common":
            if "corpore" in tier:
                return "de_corpore"
            if "bonis" in tier:
                return "de_bonis"
            return "common_other"
        if cat == "stalemate":
            return "stalemate"
        return "win_other"
    if outcome.status == "draw":
        tier = (outcome.tier or "").lower()
        if "repetition" in tier:
            return "repetition"
        if "quiet" in tier:
            return "quiet_clock"
        return "draw_other"
    return "max_plies_draw"


@dataclasses.dataclass
class EngineCounters:
    moves: int = 0
    nodes: int = 0
    wall_ms: float = 0.0
    reported_nps_sum: float = 0.0
    reported_nps_count: int = 0
    depth_sum: int = 0
    illegal: int = 0
    crash: int = 0
    timeout: int = 0
    protocol_error: int = 0

    def add_move(self, stats: SearchStats) -> None:
        self.moves += 1
        self.nodes += stats.nodes
        self.wall_ms += stats.elapsed_ms
        self.depth_sum += stats.depth
        if stats.reported_nps > 0:
            self.reported_nps_sum += stats.reported_nps
            self.reported_nps_count += 1

    def merge(self, other: "EngineCounters") -> None:
        self.moves += other.moves
        self.nodes += other.nodes
        self.wall_ms += other.wall_ms
        self.reported_nps_sum += other.reported_nps_sum
        self.reported_nps_count += other.reported_nps_count
        self.depth_sum += other.depth_sum
        self.illegal += other.illegal
        self.crash += other.crash
        self.timeout += other.timeout
        self.protocol_error += other.protocol_error

    def to_dict(self) -> Dict[str, Any]:
        avg_nodes = self.nodes / self.moves if self.moves else 0.0
        avg_ms = self.wall_ms / self.moves if self.moves else 0.0
        wall_nps = (self.nodes * 1000.0 / self.wall_ms) if self.wall_ms > 0 else 0.0
        rep_nps = (self.reported_nps_sum / self.reported_nps_count) if self.reported_nps_count else 0.0
        avg_depth = self.depth_sum / self.moves if self.moves else 0.0
        return {
            "moves": self.moves,
            "total_nodes": self.nodes,
            "total_wall_ms": round(self.wall_ms, 2),
            "avg_nodes_per_move": round(avg_nodes, 1),
            "avg_time_ms_per_move": round(avg_ms, 2),
            "avg_nps_wall": round(wall_nps, 0),
            "avg_nps_reported": round(rep_nps, 0),
            "avg_depth": round(avg_depth, 2),
            "errors": {
                "illegal": self.illegal,
                "crash": self.crash,
                "timeout": self.timeout,
                "protocol": self.protocol_error,
            },
        }


@dataclasses.dataclass
class GameResult:
    pair_idx: int
    game_idx: int
    a_is_white: bool
    opening_plies: int
    total_plies: int
    score_a: float       # 1.0 = A win, 0.5 = draw, 0.0 = B win
    category: str
    reason: str
    error_side: Optional[str] = None
    error_detail: Optional[str] = None
    counters_a: EngineCounters = dataclasses.field(default_factory=EngineCounters)
    counters_b: EngineCounters = dataclasses.field(default_factory=EngineCounters)


@dataclasses.dataclass
class PairResult:
    pair_idx: int
    opening_rfn: str
    game1: GameResult   # A = White
    game2: GameResult   # A = Black

    @property
    def pair_score_a(self) -> float:
        return 0.5 * (self.game1.score_a + self.game2.score_a)

    @property
    def label(self) -> str:
        def ch(s: float) -> str:
            return "W" if s == 1.0 else ("D" if s == 0.5 else "L")
        return ch(self.game1.score_a) + ch(self.game2.score_a)


def play_single_game(
    *,
    pair_idx: int,
    game_idx: int,
    opening: Opening,
    a_is_white: bool,
    eng_a: UCIProcess,
    eng_b: UCIProcess,
    nodes: int,
    depth: int,
    movetime_ms: int,
    max_plies: int,
    move_timeout: float,
    verify: bool,
) -> Tuple[GameResult, bool, bool]:
    """Play one game. Returns (GameResult, need_restart_a, need_restart_b)."""
    cnt_a = EngineCounters()
    cnt_b = EngineCounters()
    restart_a = False
    restart_b = False

    try:
        eng_a.new_game()
    except Exception as exc:
        cnt_a.crash += 1
        return GameResult(
            pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves),
            0.0, "crash", f"A new_game failed: {exc}", "A", str(exc), cnt_a, cnt_b
        ), True, False

    try:
        eng_b.new_game()
    except Exception as exc:
        cnt_b.crash += 1
        return GameResult(
            pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves),
            1.0, "crash", f"B new_game failed: {exc}", "B", str(exc), cnt_a, cnt_b
        ), False, True

    game_moves: List[str] = []
    white_is_a = a_is_white

    if verify:
        gs = _build_gamestate_from_opening(opening)
        for _ in range(max_plies):
            if gs.outcome.status != "ongoing":
                break
            mover_is_a = (gs.side_to_move == WHITE) == white_is_a
            mover = eng_a if mover_is_a else eng_b
            mcnt = cnt_a if mover_is_a else cnt_b
            side_tag = "A" if mover_is_a else "B"
            pos_cmd = _pos_command(opening, game_moves)
            try:
                stats = mover.search(
                    pos_cmd,
                    nodes=nodes,
                    depth=depth,
                    movetime_ms=movetime_ms,
                    move_timeout=move_timeout,
                )
            except EngineTimeoutError as exc:
                mcnt.timeout += 1
                if mover_is_a:
                    restart_a = True
                else:
                    restart_b = True
                return GameResult(
                    pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                    0.0 if mover_is_a else 1.0, "timeout", str(exc), side_tag, str(exc), cnt_a, cnt_b
                ), restart_a, restart_b
            except EngineProtocolError as exc:
                mcnt.protocol_error += 1
                return GameResult(
                    pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                    0.0 if mover_is_a else 1.0, "protocol_error", str(exc), side_tag, str(exc), cnt_a, cnt_b
                ), restart_a, restart_b
            except EngineCrashError as exc:
                mcnt.crash += 1
                if mover_is_a:
                    restart_a = True
                else:
                    restart_b = True
                return GameResult(
                    pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                    0.0 if mover_is_a else 1.0, "crash", str(exc), side_tag, str(exc), cnt_a, cnt_b
                ), restart_a, restart_b

            mcnt.add_move(stats)
            legal = gs.legal_moves_by_notation()
            if stats.move == "none" or stats.move not in legal:
                mcnt.illegal += 1
                detail = f"{side_tag} returned illegal move {stats.move!r} at ply {gs.ply}"
                return GameResult(
                    pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                    0.0 if mover_is_a else 1.0, "illegal", detail, side_tag, detail, cnt_a, cnt_b
                ), restart_a, restart_b

            gs.apply_move(legal[stats.move])
            game_moves.append(stats.move)

        out = gs.outcome
        cat = classify_outcome(out)
        if out.status == "win":
            a_won = (out.winner == WHITE) == white_is_a
            score_a = 1.0 if a_won else 0.0
            reason = out.reason
        elif out.status == "draw":
            score_a = 0.5
            reason = out.reason
        else:
            score_a = 0.5
            reason = f"Reached max plies ({max_plies})"
        return GameResult(
            pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
            score_a, cat, reason, None, None, cnt_a, cnt_b
        ), False, False

    # Fast --no-verify path using engine A's state oracle
    outcome_dict: Optional[Dict[str, Any]] = None
    for _ in range(max_plies):
        pos_cmd = _pos_command(opening, game_moves)
        try:
            st = eng_a.state(pos_cmd)
        except Exception as exc:
            cnt_a.crash += 1
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0, "crash", f"A state failed: {exc}", "A", str(exc), cnt_a, cnt_b
            ), True, False
        if st.get("status", 0) != 0:
            outcome_dict = st
            break
        mover_is_a = (st.get("side") == "white") == white_is_a
        mover = eng_a if mover_is_a else eng_b
        mcnt = cnt_a if mover_is_a else cnt_b
        side_tag = "A" if mover_is_a else "B"
        try:
            stats = mover.search(
                pos_cmd,
                nodes=nodes,
                depth=depth,
                movetime_ms=movetime_ms,
                move_timeout=move_timeout,
            )
        except EngineTimeoutError as exc:
            mcnt.timeout += 1
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0 if mover_is_a else 1.0, "timeout", str(exc), side_tag, str(exc), cnt_a, cnt_b
            ), mover_is_a, not mover_is_a
        except EngineProtocolError as exc:
            mcnt.protocol_error += 1
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0 if mover_is_a else 1.0, "protocol_error", str(exc), side_tag, str(exc), cnt_a, cnt_b
            ), False, False
        except EngineCrashError as exc:
            mcnt.crash += 1
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0 if mover_is_a else 1.0, "crash", str(exc), side_tag, str(exc), cnt_a, cnt_b
            ), mover_is_a, not mover_is_a
        mcnt.add_move(stats)
        if stats.move == "none" or stats.move not in st.get("moves", []):
            mcnt.illegal += 1
            detail = f"{side_tag} returned illegal move {stats.move!r}"
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0 if mover_is_a else 1.0, "illegal", detail, side_tag, detail, cnt_a, cnt_b
            ), False, False
        game_moves.append(stats.move)

    if outcome_dict is None:
        try:
            outcome_dict = eng_a.state(_pos_command(opening, game_moves))
        except Exception as exc:
            cnt_a.crash += 1
            return GameResult(
                pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
                0.0, "crash", f"A final state failed: {exc}", "A", str(exc), cnt_a, cnt_b
            ), True, False

    cat = classify_outcome(outcome_dict)
    if outcome_dict.get("status", 0) == 1:
        a_won = (outcome_dict.get("winner", 0) == 0) == white_is_a
        score_a = 1.0 if a_won else 0.0
        reason = f"status=win cat={outcome_dict.get('category')} tier={outcome_dict.get('tier')}"
    else:
        score_a = 0.5
        reason = f"status={outcome_dict.get('status')} tier={outcome_dict.get('tier')}"
    return GameResult(
        pair_idx, game_idx, a_is_white, len(opening.moves), len(opening.moves) + len(game_moves),
        score_a, cat, reason, None, None, cnt_a, cnt_b
    ), False, False


def _merge_engine_options(
    preset_shortcut: Optional[str],
    options_str: str,
    threads_shortcut: Optional[int],
    hash_shortcut: Optional[int],
) -> Dict[str, str]:
    opts: Dict[str, str] = {}
    if hash_shortcut is not None:
        opts["Hash"] = str(hash_shortcut)
    if threads_shortcut is not None:
        opts["Threads"] = str(threads_shortcut)
    if preset_shortcut:
        opts["Preset"] = preset_shortcut
    opts.update(parse_options(options_str))
    return opts


def _format_label(exe: Path, opts: Dict[str, str], explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    opt_s = ",".join(f"{k}={v}" for k, v in opts.items() if k != "Hash")
    return f"{exe.name}[{opt_s}]" if opt_s else exe.name


def main() -> int:
    default_workers = min(8, max(1, os.cpu_count() or 4))
    ap = argparse.ArgumentParser(description="Parallel Pentanomial/Trinomial SPRT Arena for Asilo / Rithmomachia")
    ap.add_argument("--engine-a", type=Path, default=DEFAULT_EXE, help="Path to Engine A binary")
    ap.add_argument("--engine-b", type=Path, default=DEFAULT_EXE, help="Path to Engine B binary")
    ap.add_argument("--options-a", default="", help="Engine A UCI options (JSON dict or Key=Val,...)")
    ap.add_argument("--options-b", default="", help="Engine B UCI options (JSON dict or Key=Val,...)")
    ap.add_argument("--a", default=None, help="Shortcut Preset for Engine A (e.g. full)")
    ap.add_argument("--b", default=None, help="Shortcut Preset for Engine B (e.g. baseline)")
    ap.add_argument("--name-a", default=None, help="Display label for Engine A")
    ap.add_argument("--name-b", default=None, help="Display label for Engine B")
    ap.add_argument("--games", type=int, default=20, help="Maximum games (even; played in color-swapped pairs)")
    ap.add_argument("--workers", type=int, default=default_workers, help=f"Parallel pair workers (default {default_workers})")
    ap.add_argument("--nodes", type=int, default=0, help="Fixed node limit per move (go nodes N)")
    ap.add_argument("--depth", type=int, default=0, help="Fixed depth limit per move (go depth D)")
    ap.add_argument("--movetime", type=int, default=0, help="Fixed movetime ms per move (go movetime M)")
    ap.add_argument("--threads", type=int, default=None, help="Shortcut setting Threads=T for both engines (if not in options)")
    ap.add_argument("--hash", type=int, default=32, help="Shortcut setting Hash=MB for both engines (if not in options)")
    ap.add_argument("--openings", type=Path, default=None, help="Optional file of openings (RFNs, moves, or JSON)")
    ap.add_argument("--opening-plies", default="6-10", help="Auto-gen opening ply count or range (default 6-10)")
    ap.add_argument("--seed", type=int, default=1563, help="PRNG seed for reproducible auto-generated openings")
    ap.add_argument("--max-plies", type=int, default=240, help="Max game plies after opening before max_plies_draw")
    ap.add_argument("--sprt", nargs=2, type=float, metavar=("ELO0", "ELO1"), default=None, help="Enable SPRT bounds check")
    ap.add_argument("--sprt-mode", choices=("penta", "tri"), default="penta", help="SPRT mode (default penta)")
    ap.add_argument("--alpha", type=float, default=0.05, help="SPRT alpha (default 0.05)")
    ap.add_argument("--beta", type=float, default=0.05, help="SPRT beta (default 0.05)")
    ap.add_argument("--move-timeout", type=float, default=0.0, help="Wall-clock timeout/move in seconds (0=auto)")
    ap.add_argument("--no-verify", action="store_true", help="Skip Python rithmomachia_core move validation (use engine A state)")
    ap.add_argument("--stop-on-error", action="store_true", help="Abort match immediately if any illegal/crash/timeout occurs")
    ap.add_argument("--verbose", action="store_true", help="Print every individual game result")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full auditable JSON report to this path")
    args = ap.parse_args()

    if args.games < 2:
        ap.error("--games must be >= 2 for color-swapped pairs")
    if args.games % 2 != 0:
        print(f"NOTE: --games {args.games} is odd; playing {args.games // 2} complete color-swapped pairs ({(args.games // 2) * 2} games).")
    total_pairs = args.games // 2
    workers = max(1, min(args.workers, total_pairs))

    if args.nodes == 0 and args.depth == 0 and args.movetime == 0:
        args.movetime = 80

    if not (0.0 < args.alpha < 0.5 and 0.0 < args.beta < 0.5):
        ap.error("--alpha and --beta must be strictly inside (0, 0.5)")
    sprt_bounds: Optional[Tuple[float, float]] = None
    if args.sprt is not None:
        elo0, elo1 = float(args.sprt[0]), float(args.sprt[1])
        if elo1 <= elo0:
            ap.error("--sprt requires ELO1 > ELO0")
        sprt_bounds = (elo0, elo1)

    opts_a = _merge_engine_options(args.a, args.options_a, args.threads, args.hash)
    opts_b = _merge_engine_options(args.b, args.options_b, args.threads, args.hash)
    label_a = _format_label(args.engine_a, opts_a, args.name_a)
    label_b = _format_label(args.engine_b, opts_b, args.name_b)

    t_a = int(opts_a.get("Threads", "1")) if opts_a.get("Threads", "1").isdigit() else 1
    t_b = int(opts_b.get("Threads", "1")) if opts_b.get("Threads", "1").isdigit() else 1
    cpu_cnt = os.cpu_count() or 1
    if workers * max(t_a, t_b) > cpu_cnt:
        print(
            f"WARNING: workers({workers}) * max_threads({max(t_a, t_b)}) = {workers * max(t_a, t_b)} "
            f"exceeds logical CPUs ({cpu_cnt}); timings/NPS may suffer contention."
        )

    move_timeout = args.move_timeout
    if move_timeout <= 0.0:
        move_timeout = max(30.0, (args.movetime / 1000.0) * 10.0 + 15.0) if args.movetime > 0 else 60.0

    # Prepare openings deterministically
    if args.openings is not None:
        base_openings = load_openings_file(args.openings)
        openings = [
            dataclasses.replace(base_openings[i % len(base_openings)], index=i)
            for i in range(total_pairs)
        ]
        opening_desc = f"file:{args.openings} ({len(base_openings)} unique)"
    else:
        plies_range = parse_opening_plies(args.opening_plies)
        openings = generate_openings(total_pairs, plies_range, args.seed)
        opening_desc = f"auto({plies_range[0]}-{plies_range[1]} plies, seed={args.seed})"

    verify = not args.no_verify
    tc_parts = []
    if args.nodes > 0:
        tc_parts.append(f"nodes={args.nodes}")
    if args.depth > 0:
        tc_parts.append(f"depth={args.depth}")
    if args.movetime > 0:
        tc_parts.append(f"movetime={args.movetime}ms")
    tc_desc = " ".join(tc_parts)

    print(f"=== Asilo Parallel SPRT Arena ===")
    print(f"Engine A: {label_a} ({args.engine_a})")
    print(f"Engine B: {label_b} ({args.engine_b})")
    print(f"Control : {tc_desc} | max_games={total_pairs * 2} ({total_pairs} pairs) | workers={workers} | verify={'ON' if verify else 'OFF'}")
    print(f"Openings: {opening_desc}")
    if sprt_bounds is not None:
        print(f"SPRT    : mode={args.sprt_mode} elo0={sprt_bounds[0]:g} elo1={sprt_bounds[1]:g} alpha={args.alpha} beta={args.beta}")
    print()

    # Probe options once on the main thread? Actually workers start immediately and propagate init errors loudly.
    pair_q: "queue.Queue[int]" = queue.Queue()
    for i in range(total_pairs):
        pair_q.put(i)

    stop_event = threading.Event()
    results_lock = threading.Lock()
    pair_results: List[PairResult] = []
    init_errors: List[BaseException] = []
    w = d = l = 0
    pair_scores: List[float] = []
    ww = wd = dd = wl = ld = ll = 0
    cat_counts: Dict[str, int] = collections.Counter()
    total_a = EngineCounters()
    total_b = EngineCounters()
    t_match_start = time.perf_counter()
    stop_reason = "completed"

    def worker_fn(worker_id: int) -> None:
        nonlocal w, d, l, ww, wd, dd, wl, ld, ll, stop_reason
        eng_a: Optional[UCIProcess] = None
        eng_b: Optional[UCIProcess] = None
        try:
            eng_a = UCIProcess(args.engine_a, opts_a, f"A#w{worker_id}")
            eng_b = UCIProcess(args.engine_b, opts_b, f"B#w{worker_id}")
        except BaseException as exc:
            with results_lock:
                init_errors.append(exc)
                stop_event.set()
            if eng_a is not None:
                eng_a.close(force=True)
            if eng_b is not None:
                eng_b.close(force=True)
            return

        try:
            while not stop_event.is_set():
                try:
                    pidx = pair_q.get_nowait()
                except queue.Empty:
                    break
                op = openings[pidx]

                g1, ra1, rb1 = play_single_game(
                    pair_idx=pidx, game_idx=pidx * 2 + 1, opening=op, a_is_white=True,
                    eng_a=eng_a, eng_b=eng_b, nodes=args.nodes, depth=args.depth,
                    movetime_ms=args.movetime, max_plies=args.max_plies,
                    move_timeout=move_timeout, verify=verify,
                )
                if ra1:
                    eng_a.close(force=True)
                    eng_a = UCIProcess(args.engine_a, opts_a, f"A#w{worker_id}")
                if rb1:
                    eng_b.close(force=True)
                    eng_b = UCIProcess(args.engine_b, opts_b, f"B#w{worker_id}")

                g2, ra2, rb2 = play_single_game(
                    pair_idx=pidx, game_idx=pidx * 2 + 2, opening=op, a_is_white=False,
                    eng_a=eng_a, eng_b=eng_b, nodes=args.nodes, depth=args.depth,
                    movetime_ms=args.movetime, max_plies=args.max_plies,
                    move_timeout=move_timeout, verify=verify,
                )
                if ra2:
                    eng_a.close(force=True)
                    eng_a = UCIProcess(args.engine_a, opts_a, f"A#w{worker_id}")
                if rb2:
                    eng_b.close(force=True)
                    eng_b = UCIProcess(args.engine_b, opts_b, f"B#w{worker_id}")

                pr = PairResult(pair_idx=pidx, opening_rfn=op.start_rfn, game1=g1, game2=g2)

                with results_lock:
                    pair_results.append(pr)
                    for g in (g1, g2):
                        if g.score_a == 1.0:
                            w += 1
                        elif g.score_a == 0.5:
                            d += 1
                        else:
                            l += 1
                        cat_counts[g.category] += 1
                        total_a.merge(g.counters_a)
                        total_b.merge(g.counters_b)

                    ps = pr.pair_score_a
                    pair_scores.append(ps)
                    s1, s2 = g1.score_a, g2.score_a
                    if ps == 1.0:
                        ww += 1
                    elif ps == 0.75:
                        wd += 1
                    elif ps == 0.5:
                        if s1 == 0.5 and s2 == 0.5:
                            dd += 1
                        else:
                            wl += 1
                    elif ps == 0.25:
                        ld += 1
                    else:
                        ll += 1

                    stats = compute_match_stats(
                        w, d, l, pair_scores, args.sprt_mode, sprt_bounds, args.alpha, args.beta
                    )
                    if args.verbose:
                        print(f"  Game {g1.game_idx:3d} [A=W] plies={g1.total_plies:3d} score={g1.score_a:.1f} {g1.category} ({g1.reason})")
                        print(f"  Game {g2.game_idx:3d} [A=B] plies={g2.total_plies:3d} score={g2.score_a:.1f} {g2.category} ({g2.reason})")
                    else:
                        llr_str = f" | LLR={stats['llr']:+.3f} [{stats['sprt_lower']:+.2f},{stats['sprt_upper']:+.2f}]" if stats["llr"] is not None else ""
                        elo_str = f">{stats['elo']:+.0f}" if stats["elo_saturated"] and stats["elo"] > 0 else (
                            f"<{stats['elo']:+.0f}" if stats["elo_saturated"] else f"{stats['elo']:+.1f}"
                        )
                        print(
                            f"Pair {len(pair_results):3d}/{total_pairs} (#{pidx + 1:3d} {pr.label}) | "
                            f"W={w} D={d} L={l} | Elo={elo_str}+/-{stats['elo_ci95']:.1f}{llr_str}",
                            flush=True,
                        )

                    if args.stop_on_error and (g1.error_side is not None or g2.error_side is not None):
                        stop_reason = "error"
                        stop_event.set()
                    elif sprt_bounds is not None and stats["sprt_decision"] in ("H1 accepted", "H0 accepted"):
                        stop_reason = stats["sprt_decision"]
                        stop_event.set()
        except BaseException as exc:
            with results_lock:
                init_errors.append(exc)
                stop_event.set()
        finally:
            if eng_a is not None:
                eng_a.close()
            if eng_b is not None:
                eng_b.close()

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(worker_fn, i) for i in range(workers)]
            for f in futs:
                f.result()
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        stop_event.set()
        _cleanup_all_procs()
        print("\nInterrupted by user; cleaned up all engine subprocesses.")

    if init_errors:
        print(f"\nFATAL: Worker failed: {init_errors[0]}", file=sys.stderr)
        _cleanup_all_procs()
        return 2

    wall_total_s = time.perf_counter() - t_match_start
    pair_results.sort(key=lambda pr: pr.pair_idx)
    stats = compute_match_stats(
        w, d, l, pair_scores, args.sprt_mode, sprt_bounds, args.alpha, args.beta
    )

    proper_total = (
        cat_counts.get("proper_excellentissima", 0)
        + cat_counts.get("proper_major", 0)
        + cat_counts.get("proper_magna", 0)
    )
    victory_breakdown = {
        "proper": proper_total,
        "proper_excellentissima": cat_counts.get("proper_excellentissima", 0),
        "proper_major": cat_counts.get("proper_major", 0),
        "proper_magna": cat_counts.get("proper_magna", 0),
        "de_corpore": cat_counts.get("de_corpore", 0),
        "de_bonis": cat_counts.get("de_bonis", 0),
        "common_other": cat_counts.get("common_other", 0),
        "stalemate": cat_counts.get("stalemate", 0),
        "repetition": cat_counts.get("repetition", 0),
        "quiet_clock": cat_counts.get("quiet_clock", 0),
        "max_plies_draw": cat_counts.get("max_plies_draw", 0),
        "draw_other": cat_counts.get("draw_other", 0),
        "illegal": cat_counts.get("illegal", 0),
        "crash": cat_counts.get("crash", 0),
        "timeout": cat_counts.get("timeout", 0),
        "protocol_error": cat_counts.get("protocol_error", 0),
    }

    a_dict = total_a.to_dict()
    b_dict = total_b.to_dict()
    total_errors = (
        victory_breakdown["illegal"]
        + victory_breakdown["crash"]
        + victory_breakdown["timeout"]
        + victory_breakdown["protocol_error"]
    )

    print("\n================ MATCH SUMMARY ================")
    print(f"A: {label_a}")
    print(f"B: {label_b}")
    print(f"Games: {stats['games']} ({len(pair_results)} pairs) | Elapsed: {wall_total_s:.2f}s | Stop: {stop_reason}")
    print(f"WDL  : {w} - {d} - {l} | Score: {stats['score_pct']:.2f}% | Draw rate: {stats['draw_rate_pct']:.2f}%")
    if stats["elo_saturated"]:
        sign = ">" if stats["elo"] > 0 else "<"
        print(f"Elo  : {sign}{stats['elo']:+.1f} (saturated; 95% CI approx +/-{stats['elo_ci95']:.1f}, {stats['se_source']}) | LOS: {stats['los_pct']:.2f}%")
    else:
        print(f"Elo  : {stats['elo']:+.1f} +/- {stats['elo_ci95']:.1f} (95% CI, {stats['se_source']}) | LOS: {stats['los_pct']:.2f}% (tri LOS: {stats['los_trinomial_pct']:.2f}%)")
    print(f"Penta: WW={ww} WD={wd} DD={dd} WL={wl} LD={ld} LL={ll} (LL/LD/0.5/WD/WW = [{ll}, {ld}, {dd + wl}, {wd}, {ww}])")
    if sprt_bounds is not None:
        print(f"SPRT : {stats['sprt_decision']} | LLR={stats['llr']:+.4f} bounds=[{stats['sprt_lower']:+.4f}, {stats['sprt_upper']:+.4f}] (elo0={sprt_bounds[0]:g}, elo1={sprt_bounds[1]:g}, mode={args.sprt_mode})")
    print(
        f"Stats A: avg_nodes={a_dict['avg_nodes_per_move']:.1f} avg_ms={a_dict['avg_time_ms_per_move']:.2f} "
        f"nps_wall={a_dict['avg_nps_wall']:.0f} nps_rep={a_dict['avg_nps_reported']:.0f} avg_depth={a_dict['avg_depth']:.2f}"
    )
    print(
        f"Stats B: avg_nodes={b_dict['avg_nodes_per_move']:.1f} avg_ms={b_dict['avg_time_ms_per_move']:.2f} "
        f"nps_wall={b_dict['avg_nps_wall']:.0f} nps_rep={b_dict['avg_nps_reported']:.0f} avg_depth={b_dict['avg_depth']:.2f}"
    )
    print(
        f"Outcomes: Proper={proper_total} (Exc={victory_breakdown['proper_excellentissima']}, "
        f"Maj={victory_breakdown['proper_major']}, Mag={victory_breakdown['proper_magna']}), "
        f"deCorpore={victory_breakdown['de_corpore']}, deBonis={victory_breakdown['de_bonis']}, "
        f"Stalemate={victory_breakdown['stalemate']}, Rep={victory_breakdown['repetition']}, "
        f"QuietClock={victory_breakdown['quiet_clock']}, MaxPlies={victory_breakdown['max_plies_draw']}, "
        f"Errors={total_errors} (illegal={victory_breakdown['illegal']}, crash={victory_breakdown['crash']}, "
        f"timeout={victory_breakdown['timeout']}, proto={victory_breakdown['protocol_error']})"
    )

    if args.json_out is not None:
        payload = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "engine_a": {"label": label_a, "path": str(args.engine_a), "options": opts_a},
            "engine_b": {"label": label_b, "path": str(args.engine_b), "options": opts_b},
            "config": {
                "max_games": total_pairs * 2,
                "workers": workers,
                "nodes": args.nodes,
                "depth": args.depth,
                "movetime_ms": args.movetime,
                "max_plies": args.max_plies,
                "move_timeout_s": move_timeout,
                "verify_core": verify,
                "openings": opening_desc,
                "seed": args.seed,
                "sprt": list(sprt_bounds) if sprt_bounds else None,
                "sprt_mode": args.sprt_mode,
                "alpha": args.alpha,
                "beta": args.beta,
            },
            "elapsed_s": round(wall_total_s, 3),
            "stop_reason": stop_reason,
            "summary": stats,
            "pentanomial": {
                "ww": ww, "wd": wd, "dd": dd, "wl": wl, "ld": ld, "ll": ll,
                "buckets_ll_to_ww": [ll, ld, dd + wl, wd, ww],
            },
            "victory_breakdown": victory_breakdown,
            "engine_stats": {"a": a_dict, "b": b_dict},
            "games": [
                {
                    "pair_idx": pr.pair_idx,
                    "opening_rfn": pr.opening_rfn,
                    "pair_label": pr.label,
                    "pair_score_a": pr.pair_score_a,
                    "results": [
                        {
                            "game_idx": g.game_idx,
                            "a_is_white": g.a_is_white,
                            "opening_plies": g.opening_plies,
                            "total_plies": g.total_plies,
                            "score_a": g.score_a,
                            "category": g.category,
                            "reason": g.reason,
                            "error_side": g.error_side,
                            "error_detail": g.error_detail,
                            "moves_a": g.counters_a.moves,
                            "moves_b": g.counters_b.moves,
                            "nodes_a": g.counters_a.nodes,
                            "nodes_b": g.counters_b.nodes,
                        }
                        for g in (pr.game1, pr.game2)
                    ],
                }
                for pr in pair_results
            ],
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
