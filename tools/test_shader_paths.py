import tempfile
import unittest
from pathlib import Path

from shader_paths import combined_status, evidence, replacements, scenes


class PathTests(unittest.TestCase):
    def test_combined_status_counts_the_least_complete_evidence_on_either_device(self):
        statuses = ["exact on compared words", "conditional", "pending", "unresolved"]
        for i, a in enumerate(statuses):
            for j, b in enumerate(statuses):
                self.assertEqual(combined_status(a, b), statuses[max(i, j)])

    def test_rejected_heap_moves_keep_the_raw_translation_verdict(self):
        key = "39998898c90889b2"
        for verdict, expected in [("equal", "conditional"), ("pending", "pending"), ("differs", "unresolved")]:
            base = {key: (verdict, "Relocate")}
            row = evidence(key, "linux", {}, {}, base, {})
            self.assertEqual(row[3:5], (expected, verdict))
        hand = {key: ("equal", "Relocate")}
        row = evidence(key, "linux", {key: "hand"}, {}, {}, hand)
        self.assertEqual(row[3], "exact on compared words")

    def test_hand_result_is_independent_of_translation(self):
        paths = {"a": "hand"}
        base = {"a": ("equal", "Water")}
        row = evidence("a", "windows", paths, {}, base, {})
        self.assertEqual(row[3:6], ("pending", "equal", "pending"))
        row = evidence("a", "linux", paths, {}, {"a": ("differs", "Water")}, base)
        self.assertEqual(row[3:6], ("exact on compared words", "differs", "equal"))
        row = evidence("a", "linux", paths, {}, base, {"a": ("no-coverage", "Water")})
        self.assertEqual(row[3], "unresolved")

    def test_scene_needs_coverage_on_the_right_path_and_device(self):
        paths = {"a": "scene+heap"}
        records = {("a", "translation"): {"linux": "equal"},
                   ("a", "replacement"): {"linux": "equal", "linux_scene_words": "1"}}
        def check():
            return evidence("a", "linux", paths, records, {}, {})[3]
        self.assertEqual(check(), "pending")
        for result, words, expected in [
            ("weak-equal", "5", "unresolved"), ("equal", "0", "unresolved"),
            ("differs", "1", "unresolved"), ("equal-but-append-order", "5", "conditional"),
            ("equal-but-allocation-order", "5", "conditional"),
            ("equal", "5", "exact on compared words"),
        ]:
            records["a", "heap"] = {"linux": result, "linux_scene_words": words}
            self.assertEqual(check(), expected)
        self.assertEqual(evidence("a", "windows", paths, records, {}, {})[3], "pending")

    def test_source_names_select_the_required_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            key = "0123456789abcdef"
            shader = folder / f"Cloud.{key}.compute.hlsl"
            shader.touch()
            self.assertEqual(replacements(folder), {key: "hand"})
            shader.with_suffix(".views").write_text("# heap\n", encoding="utf-8")
            self.assertEqual(replacements(folder), {key: "scene"})
            shader.with_suffix(".views").write_text("heap\n", encoding="utf-8")
            self.assertEqual(replacements(folder), {key: "scene+heap"})
            table = folder / "rt.tsv"
            table.write_text("program\tpath\n" + f"{key}\theap\n" * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                scenes(table, replacements(folder))
            (folder / f"{key}.compute.hlsl").touch()
            with self.assertRaisesRegex(ValueError, "duplicate"):
                replacements(folder)
