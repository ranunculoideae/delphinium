"""Reconcile the published snapshot even without the local device logs."""
import re
import unittest
from pathlib import Path


AUDIT = Path(__file__).resolve().parents[1] / "docs" / "shader-difference-audit.md"
ARCHIVE_KEYS = 25_889


def counts(heading, columns):
    lines = iter(AUDIT.read_text(encoding="utf-8").splitlines())
    next(line for line in lines if line.startswith(f"| {heading} |"))
    next(lines)  # Markdown alignment row
    for line in lines:
        if not line.startswith("|"):
            break
        fields = [field.strip() for field in line.strip("|").split("|")]
        yield fields[0], [int(value.replace(",", "")) for value in fields[1:1 + columns]]


class InventoryTests(unittest.TestCase):
    def test_each_snapshot_column_covers_the_archive_once(self):
        for heading, width in (("Selected implementation", 3), ("Verdict", 2)):
            with self.subTest(table=heading):
                rows = [values for _, values in counts(heading, width)]
                self.assertEqual([sum(col) for col in zip(*rows, strict=True)], [ARCHIVE_KEYS] * width)

    def test_windows_breakdown_accounts_for_every_unresolved_path(self):
        rows = dict(counts("Selected implementation", 3))
        reasons = counts("Reason the selected Windows path remained unresolved", 1)
        self.assertEqual(sum(values[0] for _, values in reasons), rows["Unresolved"][0])

    def test_pending_stages_match_selected_windows_paths(self):
        pending = dict(counts("Selected implementation", 3))["Pending"][0]
        match = re.search(
            r"At the ([\d,]+) pending checkpoint, ([\d,]+) pixel translations and ([\d,]+)\s+mesh translations",
            AUDIT.read_text(encoding="utf-8"),
        )
        self.assertIsNotNone(match)
        reported, pixel, mesh = (int(n.replace(",", "")) for n in match.groups())
        self.assertEqual(reported, pending)
        self.assertEqual(pixel + mesh, pending)

    def test_translation_conditional_totals_exclude_open_fusion_cases(self):
        rows = dict(counts("Verdict", 2))
        excluded = {"Equal on compared words", "Unresolved", "Fusion-sensitive", "Pending"}
        self.assertTrue(excluded <= rows.keys())
        conditional = [v for label, v in rows.items() if label not in excluded]
        windows, linux = (sum(col) for col in zip(*conditional, strict=True))
        self.assertIn(
            f"{windows:,} Windows and {linux:,} Linux conditional results",
            AUDIT.read_text(encoding="utf-8"),
        )
