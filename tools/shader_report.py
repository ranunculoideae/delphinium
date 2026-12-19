"""Compare two shader-diff --resume files against one archive's key list.

Use the same build, archive and input flags on both hosts. The inventory is
one key per line, optionally followed by tab-separated stage and name.
Only complete lines from live result files are counted. Exit 0 requires an
'equal' verdict on both hosts for every key, including keys missing on both.
"""
import argparse
import csv
import re
from collections import Counter
from pathlib import Path
import sys


def read_results(path, details=None):
    rows = {}
    with path.open(encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            if not line.endswith("\n"):
                print(f"{path} line {number} is incomplete, ignoring it", file=sys.stderr)
                break
            fields = line.rstrip("\n").split("\t", 3)
            if len(fields) != 4 or not fields[0] or not fields[1]:
                raise ValueError(f"{path} line {number} is malformed")
            key, kind, name, detail = fields
            if key in rows:
                raise ValueError(f"{path} contains duplicate key {key}")
            rows[key] = kind, name
            if details is not None:
                details[key] = detail
    return rows


def compare(keys, windows, linux):
    if not keys:
        raise ValueError("Empty shader inventory")
    extras = (windows.keys() | linux.keys()) - keys
    if extras:
        raise ValueError(f"{len(extras)} unexpected keys, first is {min(extras)}")
    for key in sorted(keys):
        win, win_name = windows.get(key, ("pending", ""))
        lin, lin_name = linux.get(key, ("pending", ""))
        yield key, win, lin, win_name or lin_name


# Each legacy verdict reports one primary reason. Other differences can
# coexist. Nothing in a one-frame count establishes zero bias or stability.
REVIEW = {
    "narrowed": "RTZ accepted unless error accumulates",
    "equal-within-approximations": "float tolerance or alternate rounding",
    "unfused": "separate multiply and add",
    "regrouped": "arithmetic reassociation",
    "equal-but-zero-signs": "zero sign can change a reciprocal or branch",
    "nan-pick": "NaN operand selection",
    "legacy-products": "zero times a nonfinite operand",
    "equal-but-allocation-order": "check downstream use of recycled records",
    "equal-but-append-order": "check downstream order dependence",
}
FEEDBACK = re.compile(r"autofocus|temporal|history|accumul|(?<!p)reproject|adaptation|exposure|simulation|(?:^|_)(?:taa|sim_|update|solve|cache)", re.I)
RULES = ("float", "zero", "fusion", "regrouped", "nan", "unfused", "legacy", "narrowed", "append")


def audit_row(key, device, kind, name, detail):
    # A software-renderer note can have its own, unrelated counters.
    primary = detail.partition(" (WARP:")[0]
    rules = dict(re.findall(r"(\w+)=(\d+)", primary.partition("; rules ")[2].partition(";")[0]))
    channels = re.findall(
        r"f32\[\d+\.\d+\] up=\d+ down=\d+ signed=\S+ absolute=\S+ magnitude=[-+.\de]+"
        r"(?: peak=[-+.\de]+ seed=\d+ dword=\d+ reference=[-+.\de]+ host=[-+.\de]+)?",
        primary,
    )

    def count(pattern):
        found = re.search(pattern, primary)
        return int(found[1]) if found else ""

    status = {"equal": "exact on compared words", "pending": "pending"}.get(
        kind, "conditional" if kind in REVIEW else "unresolved")
    review = REVIEW.get(kind, "")
    if kind == "fusion-sensitive":
        review = ("Between fused and unfused references. Mixed fusion still needs replay"
                  if "lie strictly between the fused and unfused references" in primary
                  else "Legacy fusion check did not bound the host result. Rerun required")
    marker = count(r"; unconditional discard, (\d+) marker words verified")
    if kind == "equal" and marker:
        review = f"Unconditional discard verified with {marker} marker words"
    if kind == "equal" and "; empty compute, console termination and DXIL return verified" in primary:
        review = "Empty compute verified by console termination, DXIL return and device dispatch"
    if kind == "equal" and "; read-only compute, console and DXIL effects checked, dispatch unchanged" in primary:
        review = "Read-only compute verified by instruction checks and unchanged device dispatch"
    if kind == "narrowed":
        if any(int(rules.get(rule, 0)) for rule in RULES if rule != "narrowed"):
            review += ". Review other differences separately"
        elif not all(rule in rules for rule in RULES):
            review += ". Secondary rules unknown"
    elif int(rules.get("narrowed", 0)):
        review += ". RTZ accepted unless error accumulates"
    if int(rules.get("mixed_fma", 0)):
        review += f". A fixed mix of fused and split operations matched the entire live channel and explains {rules['mixed_fma']} of the unfused count. Check directional bias"
    if int(rules.get("fusion_replay", 0)):
        review += f". Per-site probes reproduced {rules['fusion_replay']} float differences between fused and unfused results bit for bit"
    if int(rules.get("rsq_half", 0)):
        review += f". Mesh reciprocal square root and RTZ replay explains {rules['rsq_half']} float differences"
    if int(rules.get("sample_rtz", 0)):
        review += f". RTZ replay including implicit texture samples explains {rules['sample_rtz']} of the narrowed count"
    if int(rules.get("log_rtz", 0)):
        review += f". RTZ and a one-step log2 replay matched complete RGB triples and explain {rules['log_rtz']} of the narrowed count. Check directional bias"
    matched = int(rules.get("nudge_match", 0))
    if matched and "nudge_exact" in rules:
        exact = int(rules["nudge_exact"])
        review += (f". Of {matched} float words beyond direct tolerance, {exact} matched a perturbed reference"
                   f" bit for bit and {matched - exact} matched only within tolerance")
    elif matched:
        review += f". Beyond direct tolerance, {matched} float words matched a perturbed reference within tolerance"
    if int(rules.get("nudge_interval", 0)):
        review += f". Only the range of perturbed references covered {rules['nudge_interval']} float words. Check error magnitude and bias"
    if int(rules.get("pixel_reciprocal", 0)):
        review += f". Pixel reciprocal replay explains {rules['pixel_reciprocal']} of the float count. Check directional bias"
    if int(rules.get("fine_lod", 0)):
        review += f". Divergent LOD replay matched all affected words exactly and explains {rules['fine_lod']} of the float count"
    if int(rules.get("triangle_edge", 0)):
        if kind == "equal-within-approximations" and rules.get("float") == rules["triangle_edge"]:
            review = "Geometry boundary"
        review += f". Triangle edge replay matched {rules['triangle_edge']} packed words exactly on repeated dispatches. These count toward the approximation total"
    return [key, device, kind, status, review,
            "yes" if FEEDBACK.search(name) else "",
            count(r"^(\d+) seeds,"), rules.get("dropped", count(r"(\d+) dropped")),
            rules.get("noisy", count(r"(\d+) differently between host runs")),
            rules.get("excluded", count(r"(\d+) decided by the order")), name,
            *(rules.get(rule, "") for rule in RULES), " | ".join(channels)]


def write_audit(path, rows, details):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["program", "device", "primary_verdict", "status", "review",
                         "possible_feedback_by_name", "inputs", "dropped", "host_variation_words",
                         "excluded_words", "name", *(rule + "_words" for rule in RULES),
                         "float_channel_sums"])
        for key, win, lin, name in rows:
            for device, verdict in (("windows", win), ("linux", lin)):
                writer.writerow(audit_row(key, device, verdict, name, details[device].get(key, "")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "windows", "linux"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--list", action="store_true", help="Print unresolved keys as TSV on stdout")
    parser.add_argument("--audit", type=Path, help="Write one TSV row per shader and device. Blank counts are unknown.")
    args = parser.parse_args()
    if args.audit and args.audit.exists() and any(
            args.audit.samefile(source) for source in (args.inventory, args.windows, args.linux)):
        parser.error("The audit output would overwrite an input")
    with args.inventory.open(encoding="utf-8") as source:
        keys = {line.strip().split("\t")[0] for line in source if line.strip()}
    counts = Counter()
    details = {"windows": {}, "linux": {}}
    windows = read_results(args.windows, details["windows"])
    linux = read_results(args.linux, details["linux"])
    rows = list(compare(keys, windows, linux))
    if args.audit:
        write_audit(args.audit, rows, details)
    for key, win, lin, name in rows:
        counts[win, lin] += 1
        if args.list and (win, lin) != ("equal", "equal"):
            print(key, win, lin, name, sep="\t")
    for device, index in (("Windows", 1), ("Linux", 2)):
        counts_by_rule = Counter(row[index] for row in rows if row[index] in REVIEW)
        print(f"{device} conditional by primary verdict ({sum(counts_by_rule.values())})", file=sys.stderr)
        for kind, count in counts_by_rule.most_common():
            print(kind, count, REVIEW[kind], sep="\t", file=sys.stderr)
    print("Windows\tLinux\tPrograms", file=sys.stderr)
    for (win, lin), count in counts.most_common():
        print(win, lin, count, sep="\t", file=sys.stderr)
    both = counts["equal", "equal"]
    print(f"{both}/{len(keys)} equal on both hosts", file=sys.stderr)
    return int(both != len(keys))


if __name__ == "__main__":
    sys.exit(main())
