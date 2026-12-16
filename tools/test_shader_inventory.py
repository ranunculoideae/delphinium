"""Reconcile shader inventory totals directly from the report."""
import csv
import io
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import shader_paths


class InventoryTests(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            keys = [f"{n:016x}" for n in range(5)]
            (root / f"{keys[0]}.compute.hlsl").touch()
            (root / "inventory").write_text("".join(f"{key}\n" for key in keys))
            (root / "scenes").touch()
            for name, verdicts in {
                "windows": ["differs", "narrowed", "fusion-sensitive", None, None],
                "linux": ["equal", "equal", "equal", "equal", "no-coverage"],
                "hand": ["equal"],
            }.items():
                (root / name).write_text("".join(
                    f"{keys[i]}\t{verdict}\tshader\tdetail\n"
                    for i, verdict in enumerate(verdicts) if verdict
                ))
            files = ["inventory", "windows", "linux", "hand", "hand", "scenes", "."]
            args = ["shader_paths", *(str(root / name) for name in files)]
            out, err = io.StringIO(), io.StringIO()
            with patch("sys.argv", args), redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(shader_paths.main(), 1)
            self.rows = list(csv.DictReader(io.StringIO(out.getvalue()), delimiter="\t"))
            self.totals = {(device, status): int(n) for device, status, n in
                           csv.reader(io.StringIO(err.getvalue()), delimiter="\t")}
            self.keys = keys

    def test_each_device_reports_every_key_once(self):
        for device in ("windows", "linux"):
            rows = [row for row in self.rows if row["device"] == device]
            self.assertCountEqual([row["program"] for row in rows], self.keys)
            counts = Counter(row["status"] for row in rows)
            self.assertEqual(counts, {s: n for (d, s), n in self.totals.items() if d == device})

    def test_combined_totals_count_each_key_once(self):
        self.assertEqual({s: n for (d, s), n in self.totals.items() if d == "combined"}, {
            "exact on compared words": 1, "conditional": 1, "unresolved": 2, "pending": 1,
        })

    def test_missing_windows_results_remain_visible(self):
        pending = [row["program"] for row in self.rows
                   if row["device"] == "windows" and row["status"] == "pending"]
        self.assertCountEqual(pending, self.keys[3:])

    def test_fusion_sensitive_is_excluded_from_conditional(self):
        self.assertEqual(self.totals["windows", "conditional"], 1)
        self.assertEqual(self.totals["windows", "unresolved"], 1)
        self.assertEqual([r["translation"] for r in self.rows if r["status"] == "conditional"],
                         ["narrowed"])
