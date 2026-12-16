"""Report archive evidence for the implementation selected by the source tree.

Supply shader-diff --resume files for translations and --hand runs against
the reference (never --versus), using an empty file for a pending batch.
Use the scene comparison table for ray-query shaders. Results must come
from the same sources and archive. Keys alone cannot establish freshness.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re
import sys

from shader_report import REVIEW, read_results

# Rejected heap moves read unwritten LDS. The comparison excludes the
# page bucket where the interpreter and GPU diverge. See the heap audit
# in docs/shader-difference-audit.md and the heap_check example.
HEAP_REJECTION = {
    "39998898c90889b2", "c042a10ed3428758", "d89ff746914b8cf7", "e5d3e62bd4dfc1fb",
}


def replacements(folder):
    paths = {}
    for source in sorted(folder.rglob("*.hlsl")):
        match = re.search(r"(?:^|\.)([0-9a-f]{16})\.(compute|pixel|vertex|mesh)\.hlsl$", source.name)
        if not match or match[1] in paths:
            raise ValueError(f"Invalid or duplicate replacement {source}")
        views = source.with_suffix(".views")
        if views.is_file():
            heap = any(line.split()[:1] == ["heap"] for line in views.read_text(encoding="utf-8").splitlines())
            paths[match[1]] = "scene+heap" if heap else "scene"
        else:
            paths[match[1]] = "hand"
    if not paths:
        raise ValueError(f"No replacements in {folder}")
    return paths


def scenes(path, paths):
    results = {}
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            key, mode = row["program"], row["path"]
            if paths.get(key) not in ("scene", "scene+heap") or mode not in ("replacement", "translation", "heap"):
                raise ValueError(f"Unexpected scene record {key} {mode}")
            if mode == "heap" and paths[key] != "scene+heap":
                raise ValueError(f"Unexpected heap result {key}")
            if (key, mode) in results:
                raise ValueError(f"Duplicate scene record {key} {mode}")
            results[key, mode] = row
    return results


def status(verdict):
    if verdict == "equal":
        return "exact on compared words"
    if verdict == "pending":
        return "pending"
    if verdict in REVIEW:
        return "conditional"
    return "unresolved"


def evidence(key, device, paths, scene, translated, hand):
    mode = paths.get(key, "translation")
    baseline, name = translated.get(key, ("pending", ""))
    replacement = heap = scene_translation = words = heap_words = ""
    if mode == "translation":
        verdict = baseline
    elif mode == "hand":
        replacement, label = hand.get(key, ("pending", ""))
        name = name or label
        verdict = replacement
    else:
        row = scene.get((key, "replacement"), {})
        name = name or row.get("name", "")
        replacement = row.get(device, "pending")
        words = row.get(device + "_scene_words", "")
        scene_translation = scene.get((key, "translation"), {}).get(device, "")
        verdict = replacement
        checks = [(replacement, words)]
        if mode == "scene+heap":
            row = scene.get((key, "heap"), {})
            heap = row.get(device, "pending")
            heap_words = row.get(device + "_scene_words", "")
            checks.append((heap, heap_words))
        # Keep a discrepancy visible even when another required run is missing.
        if any(status(v.removeprefix("weak-")) == "unresolved" for v, _ in checks):
            verdict = "unresolved"
        elif any(v == "pending" for v, _ in checks):
            verdict = "pending"
        elif any(int(n) <= 0 or v.startswith("weak-") for v, n in checks):
            verdict = "insufficient-coverage"
        elif any(v != "equal" for v, _ in checks):
            verdict = next(v for v, _ in checks if v != "equal")
    result = status(verdict)
    if mode == "translation" and verdict == "equal" and key in HEAP_REJECTION:
        result = "conditional"
    return (key, device, mode, result, baseline, replacement, words, heap, heap_words, scene_translation, name)


def combined_status(windows, linux):
    """Count a key once, keeping a known failure visible during a pending replay."""
    for result in ("unresolved", "pending", "conditional"):
        if result in (windows, linux):
            return result
    if windows == linux == "exact on compared words":
        return windows
    raise ValueError(f"Unknown device statuses {windows!r}, {linux!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inventory", "windows", "linux", "windows_hand", "linux_hand", "scene_table", "replacement_dir"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    keys = {line.split()[0] for line in args.inventory.read_text(encoding="utf-8").splitlines() if line.strip()}
    paths = replacements(args.replacement_dir)
    if not keys or paths.keys() - keys:
        parser.error("Replacement sources do not match the inventory")
    scene = scenes(args.scene_table, paths)
    counts = Counter()
    windows = {}
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    writer.writerow(("program", "device", "path", "status", "translation", "replacement", "scene_words",
                     "heap", "heap_scene_words", "scene_translation", "name"))
    for device in ("windows", "linux"):
        translated = read_results(getattr(args, device))
        hand = read_results(getattr(args, device + "_hand"))
        if translated.keys() - keys or any(paths.get(k) != "hand" for k in hand):
            parser.error(f"Unexpected {device} keys or implementation")
        for key in sorted(keys):
            row = evidence(key, device, paths, scene, translated, hand)
            writer.writerow(row)
            counts[device, row[3]] += 1
            if device == "windows":
                windows[key] = row[3]
            else:
                counts["combined", combined_status(windows[key], row[3])] += 1
    for (device, result), count in sorted(counts.items()):
        print(device, result, count, sep="\t", file=sys.stderr)
    return int(any(result != "exact on compared words" for _, result in counts))


if __name__ == "__main__":
    sys.exit(main())
