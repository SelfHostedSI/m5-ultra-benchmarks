# SPDX-License-Identifier: MIT
import contextlib
import io
import json
import sys
import tempfile
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import verify_post_numbers as v  # noqa: E402

EXAMPLES = {
    "qwen38": "64 agents: 557.8 tok/s, 31.5 GiB per node. 30/32 first try, 32/32 after 3.28 s; 44.60 s total.",
    "glm53": "418.32 GB model: 26.29 tok/s on one node, 33.26 tok/s on two, 29.02 tok/s and 203.66 GiB at 32k.",
    "muse-spark": "532.78 GB: 21.98 tok/s vs 10.68 tok/s, pipeline prefill 1,259.62 tok/s.",
    "inkling2": "366 GB, 339.4 GiB RSS, 1,809 tok/s in, 37.1 tok/s out; reference 3,897 tok/s.",
    "mimo": "573.5 GB, loads in 59.9 s at 274.1 GiB. Prefill 1,142 tok/s, MTP Python 30.2 tok/s.",
}


def run_cli(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = v.main(list(args))
    return code, out.getvalue()


class VerifyTest(unittest.TestCase):
    def test_five_run_files_are_valid(self):
        self.assertEqual(len(list(v.RUNS_DIR.glob("*.json"))), 5)
        self.assertEqual(v.check_runs(v.RUNS_DIR), [])

    def test_every_run_confirms_its_own_numbers(self):
        for run, text in EXAMPLES.items():
            with self.subTest(run=run):
                code, out = run_cli(text, "--run", run)
                self.assertEqual(code, 0, out)

    def test_wrong_number_fails(self):
        self.assertEqual(run_cli("GLM-5.3: 41.00 tok/s", "--run", "glm53")[0], 1)

    def test_gb_written_as_gib_is_reported(self):
        code, out = run_cli("218.68 GiB per node", "--run", "glm53")
        self.assertEqual(code, 1)
        self.assertIn("UNIT-MISMATCH", out)

    def test_right_value_with_wrong_unit_fails(self):
        self.assertEqual(run_cli("29.02 s", "--run", "glm53")[0], 1)

    def test_names_are_not_read_as_numbers(self):
        claims = [r["claim"] for r in v.check_text("GLM-5.3 4-bit on M5 with oMLX 0.8.4, 64-agent",
                                                    v.load_runs(v.RUNS_DIR))]
        self.assertEqual(claims, [])

    def test_nothing_to_check_is_not_success(self):
        self.assertEqual(run_cli("no numbers here")[0], 2)

    def test_unknown_run_is_reported(self):
        self.assertEqual(run_cli("1 tok/s", "--run", "does-not-exist")[0], 2)

    def test_broken_new_run_file_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "new-unknown.json").write_text(json.dumps({"run_id": "new-unknown"}), encoding="utf-8")
            self.assertTrue(v.check_runs(Path(tmp)))

    def test_readme_table_matches_the_run_files(self):
        run_id = None
        checked = 0
        for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
            if not line.startswith("|") or "not logged" not in line:
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if "](runs/" in cells[0]:
                run_id = cells[0].split("](runs/")[1].split(".json")[0]
            run = v.load_runs(v.RUNS_DIR, run_id)[0]
            values = {u: [] for u in ("tok/s", "s", "GiB", "tokens")}
            for value, unit, _ in v.index_runs([run])[0]:
                values.setdefault(unit, []).append(value)
            for column, unit in ((2, "tokens"), (3, "tok/s"), (4, "tok/s"), (5, "s"), (6, "GiB")):
                for match in v.NUMBER.finditer(cells[column].rstrip("¹²³ ")):
                    number = Decimal(match.group(0).replace(",", ""))
                    step = Decimal(1).scaleb(number.as_tuple().exponent)
                    with self.subTest(line=line, value=match.group(0)):
                        self.assertIn(number, [x.quantize(step, ROUND_HALF_UP) for x in values[unit]])
                    checked += 1
        self.assertGreater(checked, 60)


if __name__ == "__main__":
    unittest.main()
