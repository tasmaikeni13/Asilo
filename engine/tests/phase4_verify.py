"""Independent Phase 4 Audit & Verification Harness for Rithmomachia.

Owned exclusively by @verifier. Never modifies production code.
Baseline snapshot recorded before Phase 4 edits:
  - game/rithmomachia_core.py SHA-256:
      E65BD83DA0D8985A7815CE4E92E35E29106ED3DF5306BEDB4
  - game/tests/test_rules.py: 31/31 OK
  - engine/tests/cross_validate.py: 4521 fuzz positions, 100% PASS
  - engine/bin/rith_engine_p3.exe --perft 4: 5,011,214 nodes (43 ms, 116.5M NPS)
  - --bench 4 full: 41,656 nodes (q=20,114, 62 ms, 671,870 NPS)
  - --bench 6 full: 144,292 nodes (q=59,984, 189 ms, 763,449 NPS)
  - --bench 8 full: 1,008,324 nodes (q=385,434, 1,320 ms, 763,881 NPS)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import random
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "game"))

from engine_bridge import EngineBridge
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

BASELINE_CORE_SHA256 = "E65BD83DA0D8985A7815CE4E92E2805385A626653E35E29106ED3DF5306BEDB4"
ENGINE_EXE = ROOT / "engine" / "bin" / "asilo.exe"
ENGINE_P3 = ROOT / "engine" / "bin" / "rith_engine_p3.exe"
FORBIDDEN_DLL_SUBSTRINGS = (
    "libstdc++",
    "libgcc",
    "libwinpthread",
    "libgomp",
    "mingw",
    "vcruntime",
    "msvcp",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def find_gpp() -> Path:
    g = shutil.which("g++")
    if g:
        return Path(g)
    pkg_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if pkg_root.is_dir():
        for p in pkg_root.rglob("g++.exe"):
            return p
    raise FileNotFoundError("Could not locate g++.exe")


def check_core_hash() -> bool:
    core = ROOT / "game" / "rithmomachia_core.py"
    actual = sha256_file(core)
    ok = actual == BASELINE_CORE_SHA256
    print(f"[hash] rithmomachia_core.py SHA-256 = {actual} | expected = {BASELINE_CORE_SHA256} | {'PASS' if ok else 'FAIL'}")
    return ok


def check_static_dlls(exe: Path) -> Tuple[bool, List[str]]:
    gpp = find_gpp()
    objdump = gpp.parent / "objdump.exe"
    if not objdump.is_file():
        print(f"[dll] WARN: objdump.exe not found at {objdump}")
        return False, []
    proc = subprocess.run([str(objdump), "-p", str(exe)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        print(f"[dll] FAIL: objdump exited {proc.returncode}: {proc.stderr[:400]}")
        return False, []
    dlls: List[str] = []
    bad: List[str] = []
    for line in proc.stdout.splitlines():
        if "DLL Name:" in line:
            name = line.split("DLL Name:", 1)[1].strip()
            dlls.append(name)
            low = name.lower()
            if any(tok in low for tok in FORBIDDEN_DLL_SUBSTRINGS):
                bad.append(name)
    ok = len(bad) == 0 and len(dlls) > 0
    print(f"[dll] {exe.name}: {len(dlls)} DLL imports ({', '.join(dlls)}) | forbidden={bad} | {'PASS' if ok else 'FAIL'}")
    return ok, dlls


def check_builds() -> bool:
    gpp = find_gpp()
    src_dir = ROOT / "engine" / "src"
    srcs = sorted(str(p) for p in src_dir.glob("*.cpp"))
    print(f"[build] Found {len(srcs)} C++ source files using {gpp}")
    env = os.environ.copy()
    env["PATH"] = str(gpp.parent) + os.pathsep + env.get("PATH", "")

    ok_all = True
    out_dir = ROOT / "engine" / "tests"
    extra_defs = ["-DRITH_HAS_NNUE", "-DRITH_HAS_DATAGEN"]
    configs = [
        ("Debug", out_dir / "_audit_debug.exe", ["-std=c++20", "-O0", "-g", "-Wall", "-Wextra", "-Wno-unused-parameter", *extra_defs, "-pthread", "-static"]),
        ("Release", out_dir / "_audit_release.exe", ["-std=c++20", "-O3", "-march=native", "-flto", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-unused-parameter", *extra_defs, "-pthread", "-static"]),
        ("Scalar", out_dir / "_audit_scalar.exe", ["-std=c++20", "-O3", "-mno-avx2", "-DNO_AVX2", "-DNDEBUG", "-Wall", "-Wextra", "-Wno-unused-parameter", *extra_defs, "-pthread", "-static"]),
    ]
    for label, out_exe, flags in configs:
        cmd = [str(gpp), *srcs, *flags, "-o", str(out_exe)]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
        dt = time.monotonic() - t0
        stderr = proc.stderr.strip()
        warnings = [
            ln for ln in stderr.splitlines()
            if "warning:" in ln.lower() and "lto-wrapper" not in ln.lower()
        ]
        errors = [ln for ln in stderr.splitlines() if "error:" in ln.lower()]
        ok = proc.returncode == 0 and len(warnings) == 0 and len(errors) == 0
        print(f"[build:{label}] rc={proc.returncode} time={dt:.1f}s warnings={len(warnings)} errors={len(errors)} | {'PASS' if ok else 'FAIL'}")
        if stderr:
            print(stderr[:2500])
        if ok:
            dll_ok, _ = check_static_dlls(out_exe)
            ok = ok and dll_ok
        ok_all = ok_all and ok

    if ENGINE_EXE.is_file():
        dll_ok, _ = check_static_dlls(ENGINE_EXE)
        ok_all = ok_all and dll_ok
    return ok_all


def run_baseline_suite(exe: Path = ENGINE_EXE) -> bool:
    ok_all = True
    cmds = [
        ("test_rules", [sys.executable, str(ROOT / "game" / "tests" / "test_rules.py")]),
        ("cross_validate", [sys.executable, str(ROOT / "engine" / "tests" / "cross_validate.py")]),
        ("perft4", [str(exe), "--perft", "4"]),
        ("bench4", [str(exe), "--bench", "4", "full"]),
        ("bench6", [str(exe), "--bench", "6", "full"]),
        ("bench8", [str(exe), "--bench", "8", "full"]),
    ]
    for label, cmd in cmds:
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        dt = time.monotonic() - t0
        ok = proc.returncode == 0
        if label == "perft4":
            ok = ok and "nodes 5011214 " in proc.stdout
        print(f"[{label}] rc={proc.returncode} time={dt:.2f}s | {'PASS' if ok else 'FAIL'}")
        if label in ("perft4", "bench4", "bench6", "bench8"):
            print(proc.stdout.strip())
        elif not ok:
            print(proc.stdout[-1200:])
            print(proc.stderr[-1200:])
        ok_all = ok_all and ok
    return ok_all


class AsyncUCI:
    """Non-blocking UCI driver with background reader thread & strict timeouts."""

    def __init__(self, exe: Path) -> None:
        self.exe = exe
        self.proc = subprocess.Popen(
            [str(exe)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.q: queue.Queue[Optional[str]] = queue.Queue()
        self.stderr_lines: List[str] = []
        self._rt = threading.Thread(target=self._reader, daemon=True)
        self._et = threading.Thread(target=self._ereader, daemon=True)
        self._rt.start()
        self._et.start()

    def _reader(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            self.q.put(line.rstrip("\r\n"))
        self.q.put(None)

    def _ereader(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self.stderr_lines.append(line.rstrip("\r\n"))

    def send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def readline(self, timeout: float = 10.0) -> str:
        try:
            item = self.q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"Timeout ({timeout}s) waiting for output from {self.exe.name}")
        if item is None:
            raise RuntimeError(f"Engine {self.exe.name} exited unexpectedly. stderr={self.stderr_lines[-10:]}")
        return item

    def wait_prefix(self, prefix: str, timeout: float = 15.0) -> Tuple[str, List[str]]:
        lines: List[str] = []
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timeout waiting for {prefix!r}; saw {len(lines)} lines, last={lines[-3:]}")
            ln = self.readline(timeout=rem)
            lines.append(ln)
            if ln.startswith(prefix):
                return ln, lines

    def isready(self, timeout: float = 10.0) -> List[str]:
        self.send("isready")
        _, lines = self.wait_prefix("readyok", timeout=timeout)
        return lines

    def state(self, timeout: float = 5.0) -> Dict[str, Any]:
        self.send("state")
        ln = self.readline(timeout=timeout)
        return json.loads(ln)

    def close(self, timeout: float = 5.0) -> int:
        try:
            if self.proc.poll() is None:
                self.send("quit")
                return self.proc.wait(timeout=timeout)
        except Exception:
            self.proc.kill()
            return self.proc.wait(timeout=2)
        return self.proc.returncode or 0


def verify_pv_legal(rfn: str, pv: List[str], label: str) -> Tuple[bool, str]:
    gs = GameState.from_rfn(rfn)
    for i, mv_str in enumerate(pv):
        if gs.outcome.status != "ongoing":
            return False, f"[{label}] PV continues after terminal state at ply {i}: {mv_str} (remaining {pv[i:]})"
        legal = {m.notation() for m in gs.generate_legal_moves()}
        if mv_str not in legal:
            return False, f"[{label}] Illegal PV move at ply {i}: {mv_str!r} in PV={pv}"
        gs.play_notation(mv_str)
    return True, ""


def parse_multipv_infos(lines: List[str]) -> Tuple[int, Dict[int, List[str]]]:
    """Return max depth seen and latest PV per multipv index (default 1)."""
    best_depth = -1
    by_depth: Dict[int, Dict[int, List[str]]] = {}
    for ln in lines:
        if not ln.startswith("info "):
            continue
        toks = ln.split()
        if "pv" not in toks:
            continue
        pv_idx = toks.index("pv")
        meta = toks[:pv_idx]
        pv = toks[pv_idx + 1:]
        d = 0
        mpv = 1
        if "depth" in meta:
            di = meta.index("depth")
            if di + 1 < len(meta):
                d = int(meta[di + 1])
        if "multipv" in meta:
            mi = meta.index("multipv")
            if mi + 1 < len(meta):
                mpv = int(meta[mi + 1])
        by_depth.setdefault(d, {})[mpv] = pv
        if d > best_depth:
            best_depth = d
    if best_depth < 0:
        return 0, {}
    return best_depth, by_depth[best_depth]


def audit_protocol(exe: Path = ENGINE_EXE) -> bool:
    ok_all = True
    eng = AsyncUCI(exe)
    try:
        eng.send("uci")
        _, uci_lines = eng.wait_prefix("uciok", timeout=5.0)
        opts = [ln for ln in uci_lines if ln.startswith("option ")]
        print(f"[proto] uci ok, {len(opts)} options:")
        for o in opts:
            print("  " + o)

        opt_names = set()
        for o in opts:
            parts = o.split()
            if len(parts) >= 3 and parts[1] == "name":
                opt_names.add(parts[2])
        has_threads = "Threads" in opt_names
        has_multipv = "MultiPV" in opt_names
        has_evalmode = "EvalMode" in opt_names or "UseNNUE" in opt_names
        has_evalfile = "EvalFile" in opt_names

        # Anchor state & test malformed commands/RFNs/options preserve state verbatim
        eng.send("position startpos")
        anchor = eng.state()
        bad_cmds = [
            "setoption name Preset value bogus_preset",
            "setoption name Hash value 0",
            "setoption name Hash value 9999",
            "setoption name UnknownOpt value 1",
            "position rfn 8/8/8/8/8/8/8/8/8/8/8/8/8/8/8/P8[4.4],7 w 0/0/0 0/0/0 0 0 std",
            "position rfn not_an_rfn",
            "position startpos moves z9-z10",
            "go depth -1",
            "go movetime -5",
        ]
        if has_threads:
            bad_cmds += ["setoption name Threads value 0", "setoption name Threads value 999"]
        if has_multipv:
            bad_cmds += ["setoption name MultiPV value 0", "setoption name MultiPV value 999"]

        for cmd in bad_cmds:
            eng.send(cmd)
            lines = eng.isready(timeout=5.0)
            errs = [ln for ln in lines if ln.startswith("error ")]
            cur = eng.state()
            ok = len(errs) >= 1 and cur == anchor
            if not ok:
                print(f"[proto] FAIL bad_cmd={cmd!r} errs={errs} state_preserved={cur == anchor}")
                ok_all = False
        print(f"[proto] malformed command & state-preservation checks ({len(bad_cmds)} cases) done")

        # Check Asilo branding and default auto-loaded NNUE behavior
        id_lines = [ln for ln in uci_lines if ln.startswith("id name ")]
        print(f"[proto] identity: {id_lines}")
        ok_all = ok_all and any("Asilo" in ln for ln in id_lines)

        # Verify EvalFile <empty> clears auto-loaded net, EvalMode=nnue fails cleanly,
        # and fallback to classical stays safe!
        if has_evalfile:
            eng.send("setoption name EvalFile value <empty>")
            eng.isready(timeout=5.0)
            eng.send("setoption name EvalMode value nnue")
            nn_lines = eng.isready(timeout=5.0)
            nn_errs = [ln for ln in nn_lines if ln.startswith("error ")]
            if not nn_errs:
                print(f"[proto] FAIL EvalMode=nnue accepted without loaded net! lines={nn_lines}")
                ok_all = False
            else:
                print(f"[proto] EvalMode=nnue without net rejected cleanly: {nn_errs[0]}")
        # Invalid / corrupt .rnnue rejection
        if has_evalfile:
            with tempfile.TemporaryDirectory() as td:
                tdp = Path(td)
                corrupt_files = {
                    "missing": tdp / "does_not_exist.rnnue",
                    "empty": tdp / "empty.rnnue",
                    "bad_magic": tdp / "bad_magic.rnnue",
                    "truncated": tdp / "truncated.rnnue",
                    "garbage": tdp / "garbage.rnnue",
                }
                corrupt_files["empty"].write_bytes(b"")
                corrupt_files["bad_magic"].write_bytes(b"XXXX" + b"\x00" * 128)
                corrupt_files["truncated"].write_bytes(b"RNNU" + b"\x01\x00\x00\x00")
                corrupt_files["garbage"].write_bytes(os.urandom(4096))
                for label, path in corrupt_files.items():
                    eng.send(f"setoption name EvalFile value {path}")
                    lines = eng.isready(timeout=5.0)
                    errs = [ln for ln in lines if ln.startswith("error ")]
                    cur = eng.state()
                    # Also ensure EvalMode=nnue refuses to run corrupt file or stays classical safely
                    if not errs:
                        print(f"[proto] FAIL corrupt EvalFile ({label}) did not emit error line! lines={lines}")
                        ok_all = False
                    if cur != anchor:
                        print(f"[proto] FAIL corrupt EvalFile ({label}) mutated position state!")
                        ok_all = False
                # Restore classical safely and verify eval still responds
                if "EvalMode" in opt_names:
                    eng.send("setoption name EvalMode value classical")
                    eng.isready(timeout=5.0)
                eng.send("eval")
                ev_ln = eng.readline(timeout=5.0)
                if not ev_ln.startswith("eval cp "):
                    print(f"[proto] FAIL eval after corrupt EvalFile returned: {ev_ln!r}")
                    ok_all = False
                print(f"[proto] corrupt .rnnue rejection checks (5 cases) done; eval={ev_ln}")
                # Restore canonical champion NNUE if present
                canon_nnue = ROOT / "nnue" / "weights" / "gen1_nnue.rnnue"
                if canon_nnue.is_file():
                    eng.send(f"setoption name EvalFile value {canon_nnue}")
                    eng.isready(timeout=5.0)
        else:
            print("[proto] WARN: EvalFile option not advertised yet")

        # Preset-switching determinism vs fresh instance (Threads=1)
        fresh = AsyncUCI(exe)
        try:
            fresh.send("setoption name Preset value full")
            if has_threads:
                fresh.send("setoption name Threads value 1")
            if has_evalmode and "EvalMode" in opt_names:
                fresh.send("setoption name EvalMode value classical")
            fresh.isready()
            fresh.send("position startpos moves c4-d5 f13-e12 d5-e6 e12-d11")
            fresh.send("go depth 5")
            fresh_bm, _ = fresh.wait_prefix("bestmove ", timeout=30.0)
        finally:
            fresh.close()

        for p in ("baseline", "tt_pvs", "pruning", "full"):
            eng.send(f"setoption name Preset value {p}")
            if has_threads:
                eng.send("setoption name Threads value 1")
            eng.isready()
        if has_evalmode and "EvalMode" in opt_names:
            eng.send("setoption name EvalMode value classical")
        eng.send("newgame")
        eng.isready()
        eng.send("position startpos moves c4-d5 f13-e12 d5-e6 e12-d11")
        eng.send("go depth 5")
        sw_bm, _ = eng.wait_prefix("bestmove ", timeout=30.0)
        # Compare bestmove, score, depth, nodes (ignore wall time!)
        ft = fresh_bm.split()
        st = sw_bm.split()
        f_core = ft[:9] if len(ft) >= 9 else ft
        s_core = st[:9] if len(st) >= 9 else st
        det_ok = f_core == s_core
        print(f"[proto] preset-switch determinism (Threads=1): fresh={fresh_bm!r} vs switched={sw_bm!r} | {'PASS' if det_ok else 'FAIL'}")
        ok_all = ok_all and det_ok

        # MultiPV 3 & 5 checks
        if has_multipv:
            eng.send("setoption name Preset value full")
            if has_threads:
                eng.send("setoption name Threads value 1")
            eng.send("position startpos moves c4-d5 f13-e12")
            rfn = eng.state()["rfn"]
            for mpv in (3, 5):
                eng.send(f"setoption name MultiPV value {mpv}")
                eng.send("newgame")
                eng.isready()
                eng.send("go depth 4")
                bm_ln, lines = eng.wait_prefix("bestmove ", timeout=30.0)
                bm = bm_ln.split()[1]
                d_seen, pv_map = parse_multipv_infos(lines)
                missing = [i for i in range(1, mpv + 1) if i not in pv_map]
                first_moves = [pv_map[i][0] for i in sorted(pv_map) if pv_map[i]]
                distinct = len(set(first_moves)) == len(first_moves)
                pv1_matches = (1 in pv_map and pv_map[1] and pv_map[1][0] == bm)
                pvs_ok = True
                for i, pv in pv_map.items():
                    lok, err = verify_pv_legal(rfn, pv, f"MultiPV{mpv}.pv{i}")
                    if not lok:
                        print(f"[proto] FAIL {err}")
                        pvs_ok = False
                ok = (not missing) and distinct and pv1_matches and pvs_ok
                print(f"[proto] MultiPV={mpv} depth={d_seen} missing={missing} distinct={distinct} pv1==bm:{pv1_matches} pvs_legal={pvs_ok} | {'PASS' if ok else 'FAIL'}")
                ok_all = ok_all and ok
            eng.send("setoption name MultiPV value 1")
            eng.isready()

        # Non-blocking go infinite + stop + isready
        eng.send("position startpos moves c4-d5 f13-e12 d5-e6")
        inf_rfn = eng.state()["rfn"]
        eng.send("go infinite")
        time.sleep(0.18)
        t_stop = time.monotonic()
        eng.send("stop")
        bm_ln, lines = eng.wait_prefix("bestmove ", timeout=5.0)
        stop_ms = (time.monotonic() - t_stop) * 1000.0
        bm = bm_ln.split()[1]
        lok, err = verify_pv_legal(inf_rfn, [bm], "go_infinite_stop")
        ok = lok and stop_ms < 2000.0
        print(f"[proto] go infinite + stop (180ms): stop_latency={stop_ms:.1f}ms bm={bm} legal={lok} | {'PASS' if ok else 'FAIL'}")
        if err:
            print("  " + err)
        ok_all = ok_all and ok

        # Rapid go infinite + immediate stop (5x)
        for rep in range(5):
            eng.send("go infinite")
            time.sleep(0.005 * (rep + 1))
            eng.send("stop")
            bm_ln, _ = eng.wait_prefix("bestmove ", timeout=5.0)
            bm = bm_ln.split()[1]
            lok, err = verify_pv_legal(inf_rfn, [bm], f"rapid_stop_{rep}")
            if not lok:
                print(f"[proto] FAIL {err}")
                ok_all = False
        print("[proto] rapid go infinite + stop (5x) done")

        # Quit during go infinite (must terminate cleanly without hanging)
        eng.send("go infinite")
        time.sleep(0.05)
        t_q = time.monotonic()
        rc = eng.close(timeout=5.0)
        q_ms = (time.monotonic() - t_q) * 1000.0
        print(f"[proto] quit during go infinite: rc={rc} elapsed={q_ms:.1f}ms | {'PASS' if q_ms < 4000 else 'FAIL'}")
        ok_all = ok_all and (q_ms < 4000)
        return ok_all
    finally:
        if eng.proc.poll() is None:
            eng.close(timeout=3.0)


def build_diverse_positions(n_random: int = 18, seed: int = 2026) -> List[Tuple[str, str]]:
    """Return list of (label, rfn) diverse positions for SMP stress tests."""
    positions: List[Tuple[str, str]] = []
    for p in PRESET_LIST:
        gs = _make_preset(p["id"], "standard")
        positions.append((f"preset:{p['id']}", gs.to_rfn()))

    # Pyramid peel edge-case (partial & to-0)
    gs_peel = GameState(victory_mode="standard", setup_empty=True)
    gs_peel.place_piece(parse_sq("d5"), WHITE, SHAPE_PYRAMID, 91, piece_id=13, layer_mask=(1 << 2) | (1 << 4))
    gs_peel.place_piece(parse_sq("e6"), BLACK, SHAPE_CIRCLE, 9, piece_id=24)
    gs_peel.place_piece(parse_sq("f13"), BLACK, SHAPE_CIRCLE, 3, piece_id=27)
    gs_peel.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
    gs_peel.side_to_move = BLACK
    gs_peel.sync_hash()
    positions.append(("custom:pyr_peel_threat", gs_peel.to_rfn()))

    # Near de Bonis / trapped S361
    gs_s361 = GameState(victory_mode="standard", setup_empty=True)
    gs_s361.place_piece(parse_sq("a1"), BLACK, SHAPE_SQUARE, 361, piece_id=47)
    gs_s361.place_piece(parse_sq("h16"), BLACK, SHAPE_CIRCLE, 5, piece_id=26)
    gs_s361.place_piece(parse_sq("a2"), WHITE, SHAPE_CIRCLE, 2, piece_id=0)
    gs_s361.place_piece(parse_sq("c2"), WHITE, SHAPE_CIRCLE, 4, piece_id=1)
    gs_s361.captured_value[0] = 200
    gs_s361.captured_bodies[0] = 3
    gs_s361.side_to_move = WHITE
    gs_s361.sync_hash()
    positions.append(("custom:near_de_bonis_s361", gs_s361.to_rfn()))

    rng = random.Random(seed)
    for i in range(n_random):
        gs = GameState(victory_mode="standard")
        target = rng.randint(4, 34)
        for _ in range(target):
            if gs.outcome.status != "ongoing":
                break
            legal = gs.generate_legal_moves()
            caps = [m for m in legal if m.effects]
            gs.apply_move(rng.choice(caps) if (caps and rng.random() < 0.45) else rng.choice(legal))
        if gs.outcome.status == "ongoing":
            positions.append((f"rand:{i}:ply{gs.ply}", gs.to_rfn()))
    return positions


def audit_smp(exe: Path = ENGINE_EXE, threads_list: Tuple[int, ...] = (8, 10)) -> bool:
    positions = build_diverse_positions(n_random=18)
    print(f"[smp] Stress-testing {len(positions)} diverse positions across Threads={threads_list}")
    ok_all = True

    # First verify Threads=1 determinism on 5 positions
    eng = AsyncUCI(exe)
    try:
        eng.send("setoption name Preset value full")
        eng.send("setoption name Threads value 1")
        eng.isready()
        for label, rfn in positions[:5]:
            eng.send("newgame")
            eng.send(f"position rfn {rfn}")
            eng.send("go depth 5")
            bm1, _ = eng.wait_prefix("bestmove ", timeout=30.0)
            eng.send("newgame")
            eng.send(f"position rfn {rfn}")
            eng.send("go depth 5")
            bm2, _ = eng.wait_prefix("bestmove ", timeout=30.0)
            c1, c2 = bm1.split()[:9], bm2.split()[:9]
            if c1 != c2:
                print(f"[smp] FAIL Threads=1 non-deterministic on {label}: {bm1!r} vs {bm2!r}")
                ok_all = False
        print("[smp] Threads=1 determinism check complete")

        for th in threads_list:
            eng.send(f"setoption name Threads value {th}")
            eng.send("setoption name Hash value 64")
            eng.send("setoption name MultiPV value 1")
            eng.isready()
            for idx, (label, rfn) in enumerate(positions):
                eng.send("newgame")
                eng.send(f"position rfn {rfn}")
                if idx % 5 == 0:
                    eng.send("go infinite")
                    time.sleep(0.08)
                    eng.send("stop")
                    bm_ln, lines = eng.wait_prefix("bestmove ", timeout=10.0)
                elif idx % 5 == 1:
                    eng.send("setoption name MultiPV value 3")
                    eng.isready()
                    eng.send("go movetime 120")
                    bm_ln, lines = eng.wait_prefix("bestmove ", timeout=15.0)
                    eng.send("setoption name MultiPV value 1")
                    eng.isready()
                else:
                    eng.send("go movetime 100")
                    bm_ln, lines = eng.wait_prefix("bestmove ", timeout=15.0)
                bm = bm_ln.split()[1]
                lok, err = verify_pv_legal(rfn, [bm], f"T{th}:{label}:bm")
                if not lok:
                    print(f"[smp] FAIL {err}")
                    ok_all = False
                _, pv_map = parse_multipv_infos(lines)
                for mi, pv in pv_map.items():
                    plok, perr = verify_pv_legal(rfn, pv, f"T{th}:{label}:pv{mi}")
                    if not plok:
                        print(f"[smp] FAIL {perr}")
                        ok_all = False
            print(f"[smp] Threads={th} across {len(positions)} positions complete | ok_so_far={ok_all}")
    finally:
        eng.close()
    print(f"[smp] OVERALL: {'PASS' if ok_all else 'FAIL'}")
    return ok_all


def audit_server_smoke(exe: Path = ENGINE_EXE) -> bool:
    """Launch game/server.py on a free port, exercise all 5 presets + eval + engine_move + error paths."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    env = os.environ.copy()
    env["PORT"] = str(port)
    srv = subprocess.Popen(
        [sys.executable, str(ROOT / "game" / "server.py")],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    ok_all = True

    def req(method: str, path: str, body: Optional[dict] = None) -> Tuple[int, dict]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        r = urllib.request.Request(
            base + path,
            data=data,
            headers={"Content-Type": "application/json"} if data else {},
            method=method,
        )
        try:
            with urllib.request.urlopen(r, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    try:
        # Wait for startup
        ready = False
        for _ in range(40):
            try:
                code, st = req("GET", "/api/state")
                if code == 200 and st.get("engineAvailable"):
                    ready = True
                    break
            except Exception:
                time.sleep(0.1)
        if not ready:
            print("[server] FAIL: server failed to start or engineAvailable=False")
            return False

        for p in PRESET_LIST:
            pid = p["id"]
            c1, st = req("POST", "/api/new", {"presetId": pid, "victoryMode": "standard"})
            c2, ev = req("POST", "/api/eval", {"depth": 4})
            ok = c1 == 200 and c2 == 200 and ev.get("available") and isinstance(ev.get("whiteCp"), int)
            bm = ev.get("bestMove", "none")
            if st.get("outcome", {}).get("status") == "ongoing":
                lok, lerr = verify_pv_legal(st["rfn"], [bm], f"server:{pid}:eval_bm")
                if not lok:
                    print(f"[server] FAIL {lerr}")
                    ok = False
                if ev.get("pv"):
                    pok, perr = verify_pv_legal(st["rfn"], ev["pv"], f"server:{pid}:eval_pv")
                    if not pok:
                        print(f"[server] FAIL {perr}")
                        ok = False
            c3, mv_st = req("POST", "/api/engine_move", {"movetime": 100})
            ok = ok and c3 == 200 and mv_st.get("ply", 0) == st.get("ply", 0) + (1 if st.get("outcome", {}).get("status") == "ongoing" else 0)
            print(f"[server] preset={pid:14s} eval_cp={ev.get('whiteCp')} bm={bm} d={ev.get('depth')} nodes={ev.get('nodes')} | {'PASS' if ok else 'FAIL'}")
            ok_all = ok_all and ok

        # Error paths on server
        c_bad_mv, _ = req("POST", "/api/move", {"notation": "z9-z10"})
        c_bad_rfn, _ = req("POST", "/api/load_rfn", {"rfn": "garbage"})
        print(f"[server] error paths: bad_move={c_bad_mv} bad_rfn={c_bad_rfn} | {'PASS' if c_bad_mv == 400 and c_bad_rfn == 400 else 'FAIL'}")
        ok_all = ok_all and c_bad_mv == 400 and c_bad_rfn == 400
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=2)

    # EngineBridge direct error handling
    eb_missing = EngineBridge(exe_path=ROOT / "engine" / "bin" / "nonexistent_xyz.exe")
    assert not eb_missing.available
    eb = EngineBridge(exe_path=exe)
    try:
        bad_cases = 0
        for fn in (
            lambda: eb.analyze("bad command", "white", depth=2),
            lambda: eb.analyze("position rfn garbage", "white", depth=2),
            lambda: eb.analyze("position startpos", "purple", depth=2),
            lambda: eb.analyze("position startpos", "white", depth=0, movetime_ms=0),
        ):
            try:
                fn()
                print("[bridge] FAIL: expected ValueError")
                ok_all = False
            except ValueError:
                bad_cases += 1
        res = eb.analyze("position startpos", "white", depth=4)
        print(f"[bridge] error_cases={bad_cases}/4 valid_analyze_bm={res['bestMove']} cp={res['whiteCp']} | {'PASS' if bad_cases == 4 else 'FAIL'}")
        ok_all = ok_all and bad_cases == 4
    finally:
        eb.close()

    print(f"[server_smoke] OVERALL: {'PASS' if ok_all else 'FAIL'}")
    return ok_all


def audit_tactical_json(path: Path) -> bool:
    """Independently verify tactical_positions.json RFNs & objective ground truth."""
    if not path.is_file():
        print(f"[tactical_audit] MISSING {path}")
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else data.get("positions", [])
    print(f"[tactical_audit] Auditing {len(items)} positions from {path.name}")
    ok_all = True
    seen_rfns: Set[str] = set()
    for i, item in enumerate(items):
        pid = item.get("id", f"idx_{i}")
        rfn = item.get("rfn", "")
        cat = item.get("category", "")
        try:
            gs = GameState.from_rfn(rfn)
        except Exception as e:
            print(f"[tactical_audit] FAIL {pid}: invalid RFN ({e})")
            ok_all = False
            continue
        if rfn in seen_rfns:
            print(f"[tactical_audit] WARN {pid}: duplicate RFN")
        seen_rfns.add(rfn)
        if gs.outcome.status != "ongoing":
            print(f"[tactical_audit] FAIL {pid}: already terminal ({gs.outcome.reason})")
            ok_all = False
            continue
        legal = {m.notation(): m for m in gs.generate_legal_moves()}
        best_moves = item.get("best_moves") or item.get("solutions") or []
        if isinstance(best_moves, str):
            best_moves = [best_moves]
        for bm in best_moves:
            if bm not in legal:
                print(f"[tactical_audit] FAIL {pid}: solution {bm!r} is NOT legal!")
                ok_all = False
        # For mate-in-1 / win-in-1 categories, verify the move literally ends the game as a win!
        if "mate1" in cat.lower() or "win_in_1" in cat.lower() or item.get("mate_in") == 1:
            for bm in best_moves:
                if bm in legal:
                    gs2 = GameState.from_rfn(rfn)
                    gs2.play_notation(bm)
                    if gs2.outcome.status != "win" or gs2.outcome.winner != gs.side_to_move:
                        print(f"[tactical_audit] FAIL {pid}: claimed mate-in-1 {bm!r} does NOT win immediately (outcome={gs2.outcome})")
                        ok_all = False
    print(f"[tactical_audit] OVERALL: {'PASS' if ok_all else 'FAIL'} ({len(items)} positions, {len(seen_rfns)} unique RFNs)")
    return ok_all


def audit_split_json(split_path: Path) -> bool:
    if not split_path.is_file():
        print(f"[split] MISSING {split_path}")
        return False
    sp = json.loads(split_path.read_text(encoding="utf-8"))
    tr = set(sp.get("train_game_ids", []))
    va = set(sp.get("val_game_ids", []))
    overlap = tr & va
    ok = len(overlap) == 0 and len(tr) > 0 and len(va) > 0
    print(f"[split] {split_path.name}: train_games={len(tr)} val_games={len(va)} overlap={len(overlap)} | {'PASS' if ok else 'FAIL'}")
    return ok


def audit_dataset_independent(rbin_path: Path, split_json: Optional[Path] = None, spot_checks: int = 200) -> bool:
    """Independent raw-struct .rbin v1 auditor + rithmomachia_core spot-checker."""
    if not rbin_path.is_file():
        print(f"[dataset] MISSING {rbin_path}")
        return False
    hdr_fmt = "<4sIIIQQQIHH4I"
    rec_fmt = "<IHBBhBB48sBBBBHHBBBB"
    assert struct.calcsize(hdr_fmt) == 64, struct.calcsize(hdr_fmt)
    assert struct.calcsize(rec_fmt) == 72, struct.calcsize(rec_fmt)

    file_size = rbin_path.stat().st_size
    if file_size < 64:
        print(f"[dataset] FAIL {rbin_path.name}: file smaller than 64B header ({file_size})")
        return False

    actual_sha = sha256_file(rbin_path)
    manifest_path = Path(str(rbin_path) + ".json")
    if not manifest_path.is_file():
        manifest_path = Path(str(rbin_path) + ".manifest.json")
    if not manifest_path.is_file():
        alt = rbin_path.with_suffix(".json")
        manifest_path = alt if alt.is_file() else manifest_path

    ok_all = True
    if manifest_path.is_file():
        mf = json.loads(manifest_path.read_text(encoding="utf-8"))
        m_sha = str(mf.get("sha256", "")).upper()
        if m_sha:
            sha_ok = (m_sha == actual_sha)
            print(f"[dataset] manifest SHA-256 match: {sha_ok} ({actual_sha[:16]}...)")
            ok_all = ok_all and sha_ok
    else:
        print(f"[dataset] WARN: no manifest found next to {rbin_path.name}")

    with rbin_path.open("rb") as f:
        hdr = struct.unpack(hdr_fmt, f.read(64))
        magic, version, rec_size, flags, num_records, num_games, seed, nodes_pm, rp_min, rp_max, eval_tag, r0, r1, r2 = hdr
        expected_size = 64 + num_records * rec_size
        print(
            f"[dataset] {rbin_path.name}: magic={magic!r} ver={version} rec_size={rec_size} flags=0x{flags:x} "
            f"records={num_records:,} games={num_games:,} seed={seed} nodes={nodes_pm} rplies={rp_min}-{rp_max} "
            f"file_size={file_size:,} (expected {expected_size:,})"
        )
        if magic != b"RTHN" or version != 1 or rec_size != 72 or file_size != expected_size:
            print("[dataset] FAIL header/size mismatch!")
            return False

        # Build canonical piece_id -> (color, shape, value) lookup from standard GameState
        std_gs = GameState(victory_mode="standard")
        pid_info: Dict[int, Tuple[int, str, int]] = {}
        for p in std_gs.board:
            if p is not None:
                pid_info[p.piece_id] = (p.color, p.shape, p.value)
        assert len(pid_info) == 48, f"Expected 48 piece_ids, got {len(pid_info)}"

        rng = random.Random(156304)
        sample_indices = set(rng.sample(range(num_records), min(spot_checks, num_records))) if num_records else set()

        wdl = [0, 0, 0]
        win_kinds: Dict[int, int] = {}
        game_outcomes: Dict[int, int] = {}
        corrupt = 0
        min_sc, max_sc = 32767, -32768
        train_games: Set[int] = set()
        val_games: Set[int] = set()
        if split_json and split_json.is_file():
            sp = json.loads(split_json.read_text(encoding="utf-8"))
            train_games = set(sp.get("train_game_ids", []))
            val_games = set(sp.get("val_game_ids", []))
            if train_games & val_games:
                print(f"[dataset] FAIL split overlap: {len(train_games & val_games)} overlapping game_ids!")
                ok_all = False
        train_hashes: Set[bytes] = set()
        val_hashes: Set[bytes] = set()
        sampled_decoded = 0
        sampled_failed = 0

        # Stream in chunks for speed
        rec_struct = struct.Struct(rec_fmt)
        chunk_recs = 32768
        idx = 0
        while idx < num_records:
            take = min(chunk_recs, num_records - idx)
            buf = f.read(take * 72)
            if len(buf) != take * 72:
                print(f"[dataset] FAIL short read at idx={idx}")
                return False
            for j in range(take):
                gid, ply, stm, outcome, score_cp, win_kind, pos_flags, sqs, wmask, bmask, cb0, cb1, cv0, cv1, qc, cd0, cd1, pad = rec_struct.unpack_from(buf, j * 72)
                if gid >= num_games or stm > 1 or outcome > 2 or wmask >= 64 or bmask >= 32 or cb0 > 8 or cb1 > 8 or qc > 100 or abs(score_cp) > 30000:
                    corrupt += 1
                    continue
                if sqs[13] == 255 and wmask != 0:
                    corrupt += 1
                if sqs[13] != 255 and wmask == 0:
                    corrupt += 1
                if sqs[43] == 255 and bmask != 0:
                    corrupt += 1
                if sqs[43] != 255 and bmask == 0:
                    corrupt += 1
                # Duplicate square collision check
                seen_mask_lo = 0
                seen_mask_hi = 0
                coll = False
                for sq in sqs:
                    if sq == 255:
                        continue
                    if sq >= 128:
                        coll = True
                        break
                    bit = 1 << (sq & 63)
                    if sq < 64:
                        if seen_mask_lo & bit:
                            coll = True
                            break
                        seen_mask_lo |= bit
                    else:
                        if seen_mask_hi & bit:
                            coll = True
                            break
                        seen_mask_hi |= bit
                if coll:
                    corrupt += 1
                    continue

                if gid in game_outcomes:
                    if game_outcomes[gid] != outcome:
                        corrupt += 1
                else:
                    game_outcomes[gid] = outcome
                    wdl[outcome] += 1
                win_kinds[win_kind] = win_kinds.get(win_kind, 0) + 1
                if score_cp < min_sc:
                    min_sc = score_cp
                if score_cp > max_sc:
                    max_sc = score_cp

                # Position key for split leakage check (bytes 12..71: sq+masks+counters+quiet+stm)
                if train_games or val_games:
                    pkey = bytes([stm]) + sqs + bytes([wmask, bmask, cb0, cb1, cv0 & 255, cv0 >> 8, cv1 & 255, cv1 >> 8, qc])
                    if gid in train_games:
                        train_hashes.add(pkey)
                    elif gid in val_games:
                        val_hashes.add(pkey)

                rec_idx = idx + j
                if rec_idx in sample_indices:
                    gs = GameState(victory_mode="standard", setup_empty=True)
                    gs.side_to_move = stm
                    gs.captured_bodies = [cb0, cb1]
                    gs.captured_value = [cv0, cv1]
                    gs.captured_digits = [cd0, cd1]
                    gs.no_capture_plies = qc
                    for pid in range(48):
                        sq = sqs[pid]
                        if sq == 255:
                            continue
                        col, sh, val = pid_info[pid]
                        if sh == SHAPE_PYRAMID:
                            lm = wmask if col == WHITE else bmask
                            gs.place_piece(sq, col, sh, val, piece_id=pid, layer_mask=lm)
                        else:
                            gs.place_piece(sq, col, sh, val, piece_id=pid)
                    gs.sync_hash()
                    gs.outcome = gs.evaluate_outcome(1 - gs.side_to_move)
                    legal = gs.generate_legal_moves()
                    sampled_decoded += 1
                    if gs.outcome.status != "ongoing" or len(legal) == 0:
                        # Records should be non-terminal ongoing positions
                        sampled_failed += 1
            idx += take

    overlap_pos = len(train_hashes & val_hashes) if (train_games or val_games) else -1
    print(
        f"[dataset] corrupt={corrupt} games_seen={len(game_outcomes)} game_WDL(B/D/W)={wdl} "
        f"score_range=[{min_sc},{max_sc}] win_kinds={dict(sorted(win_kinds.items()))}"
    )
    print(
        f"[dataset] spot_check={sampled_decoded} non_ongoing_or_illegal={sampled_failed} "
        f"train_val_exact_pos_overlap={overlap_pos}"
    )
    ok = ok_all and corrupt == 0 and sampled_failed == 0
    if split_json and split_json.is_file():
        print(f"[dataset] split game_overlap={len(train_games & val_games)} (must be 0)")
        ok = ok and len(train_games & val_games) == 0
    print(f"[dataset] OVERALL: {'PASS' if ok else 'FAIL'}")
    return ok


def audit_anti_cheat(tactical_json: Path) -> bool:
    """Static checks for suspicious cheats/nerfs/leaks across engine & tools."""
    ok = check_core_hash()
    targets = [
        ROOT / "engine" / "src" / "search.cpp",
        ROOT / "engine" / "src" / "eval.cpp",
        ROOT / "engine" / "tools" / "arena.py",
    ]
    suspicious_tokens = ("opening_book", "book_table", "nerf", "cripple", "sleep_for")
    for p in targets:
        if not p.is_file():
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore").lower()
        hits = [tok for tok in suspicious_tokens if tok in txt]
        if hits:
            print(f"[anti_cheat] WARN {p.name} matched tokens: {hits}")
        else:
            print(f"[anti_cheat] {p.name}: clean of obvious cheat/nerf tokens")
    if tactical_json.is_file():
        ok = audit_tactical_json(tactical_json) and ok
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["hash", "builds", "baseline", "protocol", "smp", "server", "tactical", "split", "dataset", "anti_cheat", "all"])
    ap.add_argument("--exe", type=Path, default=ENGINE_EXE)
    ap.add_argument("--tactical-json", type=Path, default=ROOT / "engine" / "tools" / "tactical_positions.json")
    ap.add_argument("--split-json", type=Path, default=None)
    ap.add_argument("--dataset", type=Path, default=None)
    ap.add_argument("--spot-checks", type=int, default=200)
    args = ap.parse_args()

    ok = True
    if args.mode in ("hash", "all"):
        ok = check_core_hash() and ok
    if args.mode in ("builds", "all"):
        ok = check_builds() and ok
    if args.mode in ("baseline", "all"):
        ok = run_baseline_suite(args.exe) and ok
    if args.mode in ("protocol", "all"):
        ok = audit_protocol(args.exe) and ok
    if args.mode in ("smp", "all"):
        ok = audit_smp(args.exe) and ok
    if args.mode in ("server", "all"):
        ok = audit_server_smoke(args.exe) and ok
    if args.mode == "tactical":
        ok = audit_tactical_json(args.tactical_json) and ok
    if args.mode == "split":
        if args.split_json is None:
            print("Provide --split-json <path>")
            sys.exit(2)
        ok = audit_split_json(args.split_json) and ok
    if args.mode == "dataset":
        if args.dataset is None:
            print("Provide --dataset <path.rbin>")
            sys.exit(2)
        ok = audit_dataset_independent(args.dataset, args.split_json, args.spot_checks) and ok
    if args.mode == "anti_cheat":
        ok = audit_anti_cheat(args.tactical_json) and ok

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
