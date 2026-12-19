import tempfile
import unittest
from pathlib import Path

from shader_report import compare, read_results


class ReportTests(unittest.TestCase):
    def test_missing_on_both_and_one_host(self):
        rows = list(compare({"b", "a"}, {}, {"a": ("narrowed", "one")}))
        self.assertEqual(rows, [("a", "pending", "narrowed", "one"), ("b", "pending", "pending", "")])

    def test_autofocus_is_a_feedback_candidate(self):
        from shader_report import audit_row
        row = audit_row("a", "linux", "equal-within-approximations",
                        "Autofocus:CS_ComputeLensParameters", "")
        self.assertEqual(row[5], "yes")

    def test_wrong_inventory(self):
        with self.assertRaises(ValueError):
            list(compare({"a"}, {"b": ("equal", "two")}, {}))
        with self.assertRaises(ValueError):
            list(compare(set(), {}, {}))

    def test_incomplete_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.tsv"
            row = "a\tequal\tone\tseed 1\n"
            path.write_text(row + "b\tequal\ttwo\tseed", encoding="utf-8")
            self.assertEqual(read_results(path), {"a": ("equal", "one")})
            path.write_text(row + row, encoding="utf-8")
            with self.assertRaises(ValueError):
                read_results(path)

    def test_audit_keeps_primary_counters_separate_from_warp(self):
        from shader_report import audit_row
        row = audit_row("a", "windows", "narrowed", "TemporalResolve",
                        "4 seeds, 2 dropped; of the 40 dwords the host wrote 3 are not the console's"
                        " (WARP: equal: 5 seeds, 1 dropped; 0 differently between host runs, 42 decided by the order)")
        self.assertEqual(row[3:10], ["conditional", "RTZ accepted unless error accumulates. Secondary rules unknown", "yes", 4, 2, "", ""])

    def test_audit_keeps_exclusions_and_never_approves_an_unknown_verdict(self):
        from shader_report import audit_row
        row = audit_row("a", "linux", "equal", "pass",
                        "4 seeds, 0 dropped; 1 differently between host runs, 12 decided by the order")
        self.assertEqual(row[6:10], [4, 0, 1, 12])
        self.assertEqual(audit_row("b", "linux", "new-kind", "", "")[3], "unresolved")

    def test_multiple_rules_and_signed_errors_survive_the_primary_verdict(self):
        from shader_report import audit_row, RULES
        channel = "f32[1.2] up=1 down=1 signed=0.0e0 absolute=5.0e-1 magnitude=-5.0e-1"
        row = audit_row("a", "linux", "unfused", "PreProjection",
                        "2 seeds, 0 dropped; rules float=0 unfused=4 narrowed=2 noisy=1 excluded=3; " + channel)
        self.assertEqual(row[5], "")
        self.assertEqual(row[8:10], ["1", "3"])
        self.assertEqual(row[11 + RULES.index("narrowed")], "2")
        self.assertEqual(row[-1], channel)
        peak = " peak=2.50000000e-1 seed=7 dword=12 reference=-1e0 host=-7.5e-1"
        row = audit_row("a", "windows", "narrowed", "Alpha",
                        "2 seeds, 0 dropped; " + channel + peak + " (WARP: " + channel + ")")
        self.assertEqual(row[-1], channel + peak)

    def test_fusion_sensitivity_needs_a_replay_even_inside_the_interval(self):
        from shader_report import audit_row
        bounded = "4 seeds, 0 dropped; 2 lie strictly between the fused and unfused references"
        row = audit_row("a", "linux", "fusion-sensitive", "Skin", bounded)
        self.assertEqual(row[3], "unresolved")
        self.assertIn("needs replay", row[4])
        legacy = audit_row("a", "windows", "fusion-sensitive", "Skin", "old (WARP: " + bounded + ")")
        self.assertEqual(legacy[3], "unresolved")
        self.assertIn("Rerun required", legacy[4])

    def test_mixed_fusion_is_a_subset_of_unfused(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "windows", "unfused", "Mirror",
                        "4 seeds, 0 dropped; rules unfused=4372 narrowed=5244 mixed_fma=226"
                        " (WARP: unfused; rules mixed_fma=99)")
        self.assertEqual(row[3], "conditional")
        self.assertIn("entire live channel and explains 226 of the unfused count", row[4])
        self.assertIn("bias", row[4])
        self.assertIn("RTZ", row[4])
        self.assertEqual(row[11 + RULES.index("unfused")], "4372")

    def test_exact_fusion_replay_is_a_subset_of_float_differences(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "windows", "equal-within-approximations", "Hair",
                        "16 seeds, 0 dropped; rules float=7 fusion=0 fusion_replay=2"
                        " (WARP: equal-within-approximations; rules fusion_replay=5)")
        self.assertEqual(row[3], "conditional")
        self.assertIn("reproduced 2 float differences", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "7")

    def test_sample_rounding_is_a_subset_of_narrowed(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "narrowed", "Octa",
                        "12 seeds, 0 dropped; rules narrowed=61 sample_rtz=28")
        self.assertEqual(row[3], "conditional")
        self.assertIn("implicit texture samples explains 28 of the narrowed count", row[4])
        self.assertEqual(row[11 + RULES.index("narrowed")], "61")

    def test_log_rounding_is_a_subset_of_narrowed(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "windows", "narrowed", "Studio",
                        "5 seeds, 0 dropped; rules narrowed=201 log_rtz=3 (WARP: narrowed; rules log_rtz=9)")
        self.assertEqual(row[3], "conditional")
        self.assertIn("complete RGB triples and explain 3", row[4])
        self.assertIn("bias", row[4])
        self.assertEqual(row[11 + RULES.index("narrowed")], "201")

    def test_pixel_reciprocal_replay_still_requires_bias_review(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "equal-within-approximations", "Mirror",
                        "16 seeds, 0 dropped; rules float=496 pixel_reciprocal=1")
        self.assertEqual(row[3], "conditional")
        self.assertIn("Pixel reciprocal replay explains 1 of the float count", row[4])
        self.assertIn("bias", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "496")

    def test_perturbed_reference_counts_are_subsets_of_float(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "equal-within-approximations", "Displace",
                        "4 seeds, 0 dropped; rules float=64 nudge_match=56 nudge_interval=2"
                        " (WARP: unfused; rules nudge_match=77)")
        self.assertEqual(row[3], "conditional")
        self.assertIn("56 float words matched", row[4])
        self.assertIn("covered 2 float words", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "64")

    def test_perturbed_reference_reports_exact_subset_separately(self):
        from shader_report import audit_row
        row = audit_row("a", "linux", "equal-within-approximations", "Displace",
                        "4 seeds, 0 dropped; rules float=64 nudge_match=56 nudge_interval=2 nudge_exact=51")
        self.assertEqual(row[3], "conditional")
        self.assertIn("51 matched a perturbed reference bit for bit", row[4])
        self.assertIn("5 matched only within tolerance", row[4])
        self.assertIn("covered 2 float words", row[4])

    def test_packed_triangle_edge_replay_is_conditional(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "equal-within-approximations", "Shadow",
                        "190 seeds, 0 dropped; rules float=346 triangle_edge=346")
        self.assertEqual(row[3], "conditional")
        self.assertIn("Triangle edge replay matched 346 packed words exactly", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "346")

    def test_divergent_lod_is_reported_separately_inside_the_float_count(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "equal-within-approximations", "Weathering",
                        "4 seeds, 0 dropped; rules float=195 fine_lod=1")
        self.assertEqual(row[3], "conditional")
        self.assertIn("Divergent LOD replay matched all affected words exactly", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "195")

    def test_mesh_midpoint_count_is_a_subset_of_float_differences(self):
        from shader_report import audit_row, RULES
        row = audit_row("a", "linux", "equal-but-zero-signs", "Skin",
                        "156 dwords differ only in the signs of zeros; rules float=129 zero=156 rsq_half=129")
        self.assertEqual(row[3], "conditional")
        self.assertIn("RTZ replay explains 129 float differences", row[4])
        self.assertEqual(row[11 + RULES.index("float")], "129")
        self.assertEqual(row[11 + RULES.index("zero")], "156")

    def test_rtz_exception_is_local_to_the_rounding_rule(self):
        from shader_report import audit_row, RULES
        detail = "; rules " + " ".join(f"{rule}={int(rule == 'narrowed')}" for rule in RULES)
        row = audit_row("a", "linux", "narrowed", "smh_sim_1:CS_WavePerSplineConstraint", detail)
        self.assertEqual(row[3:6], ["conditional", "RTZ accepted unless error accumulates", "yes"])
        mixed = audit_row("a", "linux", "narrowed", "pass", detail.replace("float=0", "float=1"))
        self.assertIn("Review other differences separately", mixed[4])

    def test_empty_compute_requires_the_device_proof(self):
        from shader_report import audit_row
        proof = "; empty compute, console termination and DXIL return verified"
        self.assertIn("Empty compute verified", audit_row("a", "linux", "equal", "pass", "4 seeds" + proof)[4])
        self.assertEqual(audit_row("a", "windows", "no-coverage", "pass", "4 seeds (WARP: equal" + proof + ")")[3:5],
                         ["unresolved", ""])

    def test_read_only_compute_requires_device_evidence(self):
        from shader_report import audit_row
        proof = "; read-only compute, console and DXIL effects checked, dispatch unchanged"
        self.assertIn("Read-only compute verified", audit_row("a", "linux", "equal", "pass", "16 seeds" + proof)[4])
        self.assertEqual(audit_row("a", "windows", "no-coverage", "pass", "16 seeds (WARP: equal" + proof + ")")[3:5],
                         ["unresolved", ""])

    def test_discard_proof_belongs_to_the_device_that_ran_it(self):
        from shader_report import audit_row
        marker = "; unconditional discard, 1024 marker words verified"
        self.assertEqual(audit_row("a", "linux", "equal", "pass", "4 seeds" + marker)[4],
                         "Unconditional discard verified with 1024 marker words")
        self.assertEqual(audit_row("a", "windows", "no-coverage", "pass", "4 seeds (WARP: equal" + marker + ")")[3:5],
                         ["unresolved", ""])
