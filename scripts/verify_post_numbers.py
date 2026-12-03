#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the numbers in a post against runs/*.json (standard library only).

  python3 scripts/verify_post_numbers.py "GLM-5.3 on two nodes: 29.02 tok/s"
  python3 scripts/verify_post_numbers.py --file post.txt --run glm53
  python3 scripts/verify_post_numbers.py --check-runs

A match means "this value, with this unit, exists in a run file". It does NOT prove
that the sentence uses it in the right context: read the listed run, row and caveats.

Exit codes: 0 all checked numbers found, 1 something not found / wrong unit /
invalid run file, 2 nothing to check or bad usage.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"
TOP_KEYS = ("run_id", "date", "hardware", "runtime", "model", "quant", "context_tokens",
            "metrics", "command", "caveats", "verified_by")
METRIC_KEYS = ("context_tokens", "decode_tok_s", "prefill_tok_s", "ttft_s", "peak_memory_gib", "wall_power_w")
# Text blocks are not evidence: only structured numeric fields count.
SKIP_KEYS = {"caveats", "command", "verified_by", "runtime", "date", "run_id"}

NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?!\.?\d)")
UNIT = re.compile(
    r"(?P<unit>\s?(?:tok/s|tokens/s|t/s|GiB|GB|MiB|µs|us\b|seconds?\b|s\b|W\b|%)|(?:k|K)\b|\s?(?:x\b|×))"
)
FRACTION = re.compile(r"(?<![\w./])(\d+)\s?/\s?(\d+)(?![\w/]|\.\d)")


def unit_of(key: str) -> str | None:
    if key == "tokens_per_cycle":
        return "tok/cycle"
    if key.endswith("_tok_s"):
        return "tok/s"
    if key.endswith("_gib"):
        return "GiB"
    if key.endswith("_gb") or "_gb_" in key:
        return "GB"
    if key.endswith("_mb"):
        return "MB"
    if key.endswith("_w"):
        return "W"
    if key.endswith("_pct"):
        return "%"
    if key.endswith("_tokens"):
        return "tokens"
    if key.endswith("_s"):
        return "s"
    return None


def load_runs(directory: Path, wanted: str | None = None) -> list[dict]:
    runs = [json.loads(p.read_text(encoding="utf-8"), parse_float=Decimal)
            for p in sorted(directory.glob("*.json"))]
    return [r for r in runs if not wanted or wanted in r.get("run_id", "")]


def index_runs(runs: list[dict]) -> tuple[list[tuple], set[tuple]]:
    """Returns (values, fractions): values are (Decimal, unit, where)."""
    values: list[tuple] = []
    fractions: set[tuple] = set()

    def walk(node, key, where):
        if isinstance(node, dict):
            if isinstance(node.get("passed"), int) and isinstance(node.get("total"), int):
                fractions.add((node["passed"], node["total"]))
            label = node.get("label")
            if label:
                extra = node.get("probe") or node.get("context_tokens")
                where = f"{where} [{label}{', ' + str(extra) if extra else ''}]"
            for k, v in node.items():
                if k not in SKIP_KEYS:
                    walk(v, k, where)
        elif isinstance(node, list):
            for v in node:
                walk(v, key, where)
        elif isinstance(node, (int, Decimal)) and not isinstance(node, bool):
            values.append((Decimal(node), unit_of(key), f"{where} {key}={node}"))

    for run in runs:
        walk(run, "", run["run_id"])
    return values, fractions


def clean(text: str) -> str:
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", text)
    # "21.4-21.9" is a range, not a negative number or a name.
    return re.sub(r"(?<=\d)\s?[–—-]\s?(?=\d)", " to ", text)


def check_text(text: str, runs: list[dict]) -> list[dict]:
    values, fractions = index_runs(runs)
    text = clean(text)
    results: list[dict] = []

    def fraction(match):
        pair = (int(match.group(1)), int(match.group(2)))
        results.append({"claim": match.group(0), "status": "OK" if pair in fractions else "NOT-FOUND", "where": []})
        return " "

    text = FRACTION.sub(fraction, text)
    for m in NUMBER.finditer(text):
        before = text[:m.start()]
        if re.search(r"[A-Za-z]-$", before):          # GLM-5.3, V4.1
            continue
        rest = text[m.end():]
        um = UNIT.match(rest)
        if not um and re.match(r"-?[A-Za-z]", rest):  # 4-bit, 64-agent
            continue
        unit = um.group("unit").strip() if um else None
        raw = m.group(0)
        claim = f"{raw} {unit}" if unit else raw
        if unit in ("k", "K"):
            results.append({"claim": raw + unit, "status": "SKIPPED", "where": [], "note": "rounded context label"})
            continue
        if unit in ("x", "×") or (unit == "%" and "accept" not in rest[:20]):
            results.append({"claim": claim, "status": "DERIVED", "where": [], "note": "ratio or percentage, not checked"})
            continue
        unit = {"tokens/s": "tok/s", "t/s": "tok/s", "second": "s", "seconds": "s", "us": "µs"}.get(unit, unit)
        number = Decimal(raw.replace(",", ""))
        step = Decimal(1).scaleb(-len(m.group(2)) + 1) if m.group(2) else Decimal(1)
        if unit is None and not m.group(2) and number < 100:
            results.append({"claim": claim, "status": "SKIPPED", "where": [], "note": "small count without unit"})
            continue
        # Stored values are already rounded, so an exact tie (59.95 vs 59.9) is accepted either way.
        hits = [(u, w) for v, u, w in values if abs(v - number) <= step / 2]
        if unit is None:
            status, where = ("WEAK" if hits else "NOT-FOUND"), [w for _, w in hits]
        else:
            where = [w for u, w in hits if u == unit]
            if where:
                status = "OK"
            elif unit in ("GB", "GiB") and any(u in ("GB", "GiB") for u, _ in hits):
                status, where = "UNIT-MISMATCH", [w for u, w in hits if u in ("GB", "GiB")]
            else:
                status = "NOT-FOUND"
        results.append({"claim": claim, "status": status, "where": where})
    return results


def check_runs(directory: Path) -> list[str]:
    problems: list[str] = []
    files = sorted(directory.glob("*.json"))
    if not files:
        return [f"no run files in {directory.name}/"]
    for path in files:
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as error:
            problems.append(f"{path.name}: unreadable ({type(error).__name__})")
            continue
        problems += [f"{path.name}: missing key {k}" for k in TOP_KEYS if k not in run]
        if run.get("run_id") != path.stem:
            problems.append(f"{path.name}: run_id does not match file name")
        rows = run.get("metrics") or []
        if not rows:
            problems.append(f"{path.name}: no metric rows")
        for i, row in enumerate(rows):
            problems += [f"{path.name}: row {i} missing {k} (use null)" for k in METRIC_KEYS if k not in row]
            gb, gib = row.get("peak_memory_gb_as_reported"), row.get("peak_memory_gib")
            if gb is not None and (gib is None or abs(gb * 1e9 / 2**30 - gib) > 0.006):
                problems.append(f"{path.name}: row {i} GB to GiB conversion is wrong")
        if sorted({r.get("context_tokens") for r in rows} - {None}) != run.get("context_tokens"):
            problems.append(f"{path.name}: context_tokens does not match the rows")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="?", help="post text (otherwise --file or stdin)")
    parser.add_argument("--file", type=Path, help="read the post text from a UTF-8 file")
    parser.add_argument("--run", help="only compare against runs whose run_id contains this")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--check-runs", action="store_true", help="validate the run files themselves")
    parser.add_argument("--json", action="store_true", help="machine readable output")
    args = parser.parse_args(argv)

    if args.check_runs:
        problems = check_runs(args.runs_dir)
        print("\n".join(problems) if problems else f"OK: {len(list(args.runs_dir.glob('*.json')))} run files valid")
        return 1 if problems else 0

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        return 2
    runs = load_runs(args.runs_dir, args.run)
    if not runs:
        print("no matching run files", file=sys.stderr)
        return 2
    results = check_text(text, runs)
    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for r in results:
            print(f"{r['status']:<14}{r['claim']}" + (f"  ({r['note']})" if r.get("note") else ""))
            for where in r["where"][:4]:
                print(f"{'':<16}{where}")
            if len(r["where"]) > 4:
                print(f"{'':<16}... and {len(r['where']) - 4} more (narrow with --run)")
    if any(r["status"] in ("NOT-FOUND", "UNIT-MISMATCH") for r in results):
        return 1
    if not any(r["status"] in ("OK", "WEAK") for r in results):
        print("nothing was verified", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
