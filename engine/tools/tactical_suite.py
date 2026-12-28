"""Tactical & Lazy SMP Benchmark Suite for Asilo (Rithmomachia Engines).

Validates every position in engine/tools/tactical_positions.json against the
canonical Python ruleset (game/rithmomachia_core.py), runs one or more engine
configurations (binary + UCI options + search limits), and reports:
  - Solved count & exact best-move accuracy (avoiding any known blunder moves)
  - Per-category solve rates
  - Avg nodes, avg wall time, avg NPS, and avg depth reached
  - Side-by-side comparison mode (e.g., 1T vs 8T Lazy SMP speedup / depth / solve rate!)
  - Auditable JSON output via --json-out
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.tools.arena import DEFAULT_EXE, UCIProcess, parse_options
from game.rithmomachia_core import GameState

DEFAULT_SUITE = ROOT / "engine" / "tools" / "tactical_positions.json"


def load_and_validate_suite(path: Path, categories: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    positions = data["positions"] if isinstance(data, dict) else data
    if not isinstance(positions, list) or not positions:
        raise ValueError(f"No positions found in {path}")

    cat_filter = set(categories) if categories else None
    seen_ids: set[str] = set()
    validated: List[Dict[str, Any]] = []

    for pos in positions:
        pid = str(pos["id"])
        if pid in seen_ids:
            raise ValueError(f"Duplicate position id: {pid}")
        seen_ids.add(pid)
        cat = str(pos["category"])
        if cat_filter is not None and cat not in cat_filter:
            continue

        rfn = str(pos["rfn"])
        gs = GameState.from_rfn(rfn)
        rt = gs.to_rfn()
        if rt != rfn:
            raise ValueError(f"[{pid}] RFN did not round-trip losslessly:\n  in : {rfn}\n  out: {rt}")
        if gs.outcome.status != "ongoing":
            raise ValueError(f"[{pid}] position is already terminal ({gs.outcome.reason})")
        legal = gs.legal_moves_by_notation()
        for m in pos.get("expected_best", []):
            if m not in legal:
                raise ValueError(f"[{pid}] expected_best move {m!r} is illegal")
        for m in pos.get("avoid_moves", []):
            if m not in legal:
                raise ValueError(f"[{pid}] avoid_moves move {m!r} is illegal")
        validated.append(pos)

    if not validated:
        raise ValueError(f"No positions matched filter categories={categories}")
    return validated


def run_config(
    *,
    label: str,
    exe: Path,
    options: Dict[str, str],
    positions: Sequence[Dict[str, Any]],
    depth: int,
    movetime_ms: int,
    nodes: int,
    move_timeout: float,
    verbose: bool,
) -> Dict[str, Any]:
    eng = UCIProcess(exe, options, label)
    t_suite_start = time.perf_counter()
    results: List[Dict[str, Any]] = []
    tactical_total = 0
    tactical_solved = 0
    avoid_hits = 0
    illegal_count = 0
    cat_total: Dict[str, int] = collections.Counter()
    cat_solved: Dict[str, int] = collections.Counter()
    total_nodes = 0
    total_ms = 0.0
    total_depth = 0
    bench_nodes = 0
    bench_ms = 0.0
    bench_depth = 0
    bench_count = 0
    nps_rep_sum = 0.0
    nps_rep_cnt = 0

    try:
        for idx, pos in enumerate(positions):
            pid = str(pos["id"])
            cat = str(pos["category"])
            rfn = str(pos["rfn"])
            expected = list(pos.get("expected_best", []))
            avoid = set(pos.get("avoid_moves", []))
            is_tactical = len(expected) > 0

            eng.new_game()
            stats = eng.search(
                f"position rfn {rfn}",
                nodes=nodes,
                depth=depth,
                movetime_ms=movetime_ms,
                move_timeout=move_timeout,
            )

            gs = GameState.from_rfn(rfn)
            legal = gs.legal_moves_by_notation()
            is_legal = stats.move in legal
            if not is_legal:
                illegal_count += 1

            solved = bool(is_tactical and is_legal and stats.move in expected)
            hit_avoid = bool(is_legal and stats.move in avoid)
            if hit_avoid:
                avoid_hits += 1

            total_nodes += stats.nodes
            total_ms += stats.elapsed_ms
            total_depth += stats.depth
            if stats.reported_nps > 0:
                nps_rep_sum += stats.reported_nps
                nps_rep_cnt += 1

            cat_total[cat] += 1
            if is_tactical:
                tactical_total += 1
                if solved:
                    tactical_solved += 1
                    cat_solved[cat] += 1
            else:
                bench_count += 1
                bench_nodes += stats.nodes
                bench_ms += stats.elapsed_ms
                bench_depth += stats.depth

            results.append({
                "id": pid,
                "category": cat,
                "is_tactical": is_tactical,
                "move": stats.move,
                "legal": is_legal,
                "solved": solved if is_tactical else None,
                "hit_avoid": hit_avoid,
                "score_cp": stats.score_cp,
                "depth": stats.depth,
                "nodes": stats.nodes,
                "elapsed_ms": round(stats.elapsed_ms, 2),
                "nps": stats.reported_nps,
                "pv": stats.pv[:8],
            })
            if verbose:
                mark = "BENCH" if not is_tactical else ("PASS" if solved else ("AVOID" if hit_avoid else "FAIL"))
                if not is_legal:
                    mark = "ILLEGAL"
                print(
                    f"  [{idx + 1:2d}/{len(positions)}] {mark:7s} {pid:26s} "
                    f"mv={stats.move:16s} d={stats.depth:2d} sc={stats.score_cp:+6d} "
                    f"nd={stats.nodes:8d} ms={stats.elapsed_ms:6.1f}"
                )
    finally:
        eng.close()

    wall_s = time.perf_counter() - t_suite_start
    n = len(positions)
    avg_nodes = total_nodes / n if n else 0.0
    avg_ms = total_ms / n if n else 0.0
    avg_depth = total_depth / n if n else 0.0
    wall_nps = (total_nodes * 1000.0 / total_ms) if total_ms > 0 else 0.0
    rep_nps = (nps_rep_sum / nps_rep_cnt) if nps_rep_cnt else 0.0

    by_category: Dict[str, Dict[str, Any]] = {}
    for cat in sorted(cat_total):
        tot = cat_total[cat]
        sol = cat_solved.get(cat, 0)
        is_tac = any(r["category"] == cat and r["is_tactical"] for r in results)
        by_category[cat] = {
            "count": tot,
            "solved": sol if is_tac else None,
            "accuracy_pct": round(100.0 * sol / tot, 1) if (is_tac and tot) else None,
        }

    return {
        "label": label,
        "exe": str(exe),
        "options": options,
        "elapsed_s": round(wall_s, 3),
        "tactical_total": tactical_total,
        "tactical_solved": tactical_solved,
        "accuracy_pct": round(100.0 * tactical_solved / tactical_total, 2) if tactical_total else 0.0,
        "avoid_hits": avoid_hits,
        "illegal_count": illegal_count,
        "avg_nodes": round(avg_nodes, 1),
        "avg_ms": round(avg_ms, 2),
        "avg_depth": round(avg_depth, 2),
        "avg_nps_wall": round(wall_nps, 0),
        "avg_nps_reported": round(rep_nps, 0),
        "total_nodes": total_nodes,
        "total_ms": round(total_ms, 2),
        "bench_summary": {
            "count": bench_count,
            "avg_nodes": round(bench_nodes / bench_count, 1) if bench_count else 0.0,
            "avg_ms": round(bench_ms / bench_count, 2) if bench_count else 0.0,
            "avg_depth": round(bench_depth / bench_count, 2) if bench_count else 0.0,
            "nps_wall": round(bench_nodes * 1000.0 / bench_ms, 0) if bench_ms > 0 else 0.0,
        },
        "by_category": by_category,
        "positions": results,
    }


def _parse_config_spec(spec: str, default_exe: Path) -> Tuple[str, Path, Dict[str, str]]:
    """Parse 'label::exe::Key=Val,...' or 'label::Key=Val,...' or 'Key=Val,...'."""
    parts = spec.split("::")
    if len(parts) == 3:
        label, exe_s, opt_s = parts
        exe = Path(exe_s)
    elif len(parts) == 2:
        label, opt_s = parts
        exe = default_exe
    else:
        exe = default_exe
        opt_s = spec
        label = spec or default_exe.name
    opts = parse_options(opt_s) if opt_s else {}
    return label, exe, opts


def print_report(runs: Sequence[Dict[str, Any]], tc_desc: str) -> None:
    print(f"\n=== Asilo Tactical & SMP Suite Summary ({tc_desc}) ===")
    hdr = f"{'Config':28s} | {'Solved':10s} | {'Acc%':6s} | {'AvgD':5s} | {'AvgNodes':9s} | {'AvgMs':7s} | {'NPS(wall)':10s} | {'Avoid':5s} | {'Illeg':5s}"
    print(hdr)
    print("-" * len(hdr))
    for r in runs:
        sol_s = f"{r['tactical_solved']}/{r['tactical_total']}"
        print(
            f"{r['label'][:28]:28s} | {sol_s:10s} | {r['accuracy_pct']:5.1f}% | "
            f"{r['avg_depth']:5.2f} | {r['avg_nodes']:9.0f} | {r['avg_ms']:7.1f} | "
            f"{r['avg_nps_wall']:10.0f} | {r['avoid_hits']:5d} | {r['illegal_count']:5d}"
        )

    cats = sorted({c for r in runs for c in r["by_category"]})
    if cats:
        print("\nPer-Category Breakdown:")
        chdr = f"{'Category':24s} | " + " | ".join(f"{r['label'][:14]:14s}" for r in runs)
        print(chdr)
        print("-" * len(chdr))
        for cat in cats:
            row = [f"{cat:24s}"]
            for r in runs:
                info = r["by_category"].get(cat)
                if info is None:
                    row.append(f"{'-':14s}")
                elif info["solved"] is None:
                    row.append(f"{'(bench ' + str(info['count']) + ')':14s}")
                else:
                    row.append(f"{info['solved']}/{info['count']} ({info['accuracy_pct']:4.0f}%)".ljust(14))
            print(" | ".join(row))

    if len(runs) >= 2:
        base = runs[0]
        print(f"\nRelative Speedup / Scaling vs '{base['label']}':")
        for r in runs[1:]:
            time_ratio = (base["total_ms"] / r["total_ms"]) if r["total_ms"] > 0 else 0.0
            nps_ratio = (r["avg_nps_wall"] / base["avg_nps_wall"]) if base["avg_nps_wall"] > 0 else 0.0
            depth_delta = r["avg_depth"] - base["avg_depth"]
            bench_b = base["bench_summary"]
            bench_r = r["bench_summary"]
            b_speedup = (bench_b["avg_ms"] / bench_r["avg_ms"]) if bench_r["avg_ms"] > 0 else 0.0
            b_nps_x = (bench_r["nps_wall"] / bench_b["nps_wall"]) if bench_b["nps_wall"] > 0 else 0.0
            b_d_delta = bench_r["avg_depth"] - bench_b["avg_depth"]
            print(
                f"  {r['label']}: solved {r['tactical_solved'] - base['tactical_solved']:+d} | "
                f"time_speedup={time_ratio:.2f}x | nps_ratio={nps_ratio:.2f}x | avg_depth={depth_delta:+.2f} | "
                f"quiet_bench(time={b_speedup:.2f}x, nps={b_nps_x:.2f}x, depth={b_d_delta:+.2f})"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Asilo Tactical & Lazy SMP Benchmark Suite")
    ap.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="Path to tactical_positions.json")
    ap.add_argument("--engine", type=Path, default=DEFAULT_EXE, help="Default engine binary path")
    ap.add_argument("--options", default="Preset=full,Hash=64", help="UCI options for single-engine run")
    ap.add_argument("--label", default=None, help="Display label for single-engine run")
    ap.add_argument(
        "--config",
        action="append",
        default=[],
        help="Repeatable comparison spec: 'label::exe::Key=Val,...' or 'label::Key=Val,...'",
    )
    ap.add_argument("--compare-threads", nargs="+", type=int, default=None, help="Quickly compare Threads values (e.g. 1 8)")
    ap.add_argument("--depth", type=int, default=0, help="Fixed depth per position")
    ap.add_argument("--movetime", type=int, default=0, help="Fixed movetime ms per position")
    ap.add_argument("--nodes", type=int, default=0, help="Fixed node limit per position")
    ap.add_argument("--category", action="append", default=None, help="Filter to specific category (repeatable)")
    ap.add_argument("--move-timeout", type=float, default=60.0, help="Per-position timeout in seconds")
    ap.add_argument("--validate-only", action="store_true", help="Validate suite JSON against rithmomachia_core.py and exit")
    ap.add_argument("--verbose", action="store_true", help="Print per-position results")
    ap.add_argument("--json-out", type=Path, default=None, help="Write full JSON report")
    args = ap.parse_args()

    positions = load_and_validate_suite(args.suite, args.category)
    tactical_cnt = sum(1 for p in positions if p.get("expected_best"))
    bench_cnt = len(positions) - tactical_cnt
    print(f"Loaded & validated {len(positions)} positions from {args.suite} ({tactical_cnt} tactical, {bench_cnt} quiet benchmark).")
    if args.validate_only:
        return 0

    if args.depth == 0 and args.movetime == 0 and args.nodes == 0:
        args.depth = 5

    tc_parts = []
    if args.depth > 0:
        tc_parts.append(f"depth={args.depth}")
    if args.movetime > 0:
        tc_parts.append(f"movetime={args.movetime}ms")
    if args.nodes > 0:
        tc_parts.append(f"nodes={args.nodes}")
    tc_desc = " ".join(tc_parts)

    specs: List[Tuple[str, Path, Dict[str, str]]] = []
    if args.config:
        for raw in args.config:
            specs.append(_parse_config_spec(raw, args.engine))
    elif args.compare_threads:
        base_opts = parse_options(args.options)
        for t in args.compare_threads:
            opts = dict(base_opts)
            opts["Threads"] = str(t)
            lbl = f"{args.label or args.engine.name}-T{t}"
            specs.append((lbl, args.engine, opts))
    else:
        opts = parse_options(args.options)
        lbl = args.label or f"{args.engine.name}[{args.options}]"
        specs.append((lbl, args.engine, opts))

    runs: List[Dict[str, Any]] = []
    for lbl, exe, opts in specs:
        print(f"\nRunning: {lbl} ({exe}, opts={opts}, {tc_desc}) ...")
        r = run_config(
            label=lbl,
            exe=exe,
            options=opts,
            positions=positions,
            depth=args.depth,
            movetime_ms=args.movetime,
            nodes=args.nodes,
            move_timeout=args.move_timeout,
            verbose=args.verbose,
        )
        runs.append(r)

    print_report(runs, tc_desc)

    if args.json_out is not None:
        payload = {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "suite_path": str(args.suite),
            "control": {"depth": args.depth, "movetime_ms": args.movetime, "nodes": args.nodes},
            "runs": runs,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON report: {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
