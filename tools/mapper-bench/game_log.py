"""Summarize Delphinium's real title frame reports and submitted transfer counters."""
import argparse
import json
import re
from pathlib import Path


FRAME = re.compile(
    r"\b([\d.]+) fps, ([\d.]+) ms/frame \(([\d.]+) ms preparing: "
    r"copies ([\d.]+) ms ([\d.]+) MB; ([\d.]+) ms on the GPU; "
    r"([\d.]+) ms copying back ([\d.]+) MB\), (\d+) draws/frame;"
)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELDS = ("direct_upload_bytes", "direct_download_bytes", "staged_shadow_upload_bytes", "fed_heap_upload_bytes")


def summarize(lines):
    previous = None
    frame = None
    reports = []
    peak_draws = 0
    frame_reports = 0
    for line in lines:
        line = ANSI.sub("", line)
        if match := FRAME.search(line):
            frame = dict(zip(("fps", "ms_per_frame", "prepare_ms", "copy_ms", "copy_mb",
                              "gpu_ms", "copy_back_ms", "copy_back_mb"), map(float, match.groups()[:8])))
            frame["draws_per_frame"] = int(match[9])
            frame_reports += 1
            peak_draws = max(peak_draws, frame["draws_per_frame"])
        if "GPU buffer transfers since launch" not in line:
            continue
        fields = dict(re.findall(r"\b(\w+_bytes)=(\d+)\b", line))
        missing = set(FIELDS) - fields.keys()
        if missing:
            raise ValueError(f"transfer report missing counters: {sorted(missing)}")
        counts = {key: int(value) for key, value in fields.items()}
        if previous and (counts.keys() != previous.keys() or any(counts[k] < previous[k] for k in counts)):
            raise ValueError("counter reset within one run; supply one process log")
        reports.append({"time": line.split()[0], "frame": frame, "cumulative": counts,
                        "change_since_report": {key: counts[key] - previous[key] for key in counts} if previous else None})
        previous = counts
        frame = None
    return {"frame_reports": frame_reports, "peak_draws_per_frame": peak_draws, "transfer_reports": len(reports),
            "cumulative": previous, "intervals": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open("rb") as raw:
        encoding = "utf-16" if raw.read(2) in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    with args.log.open(encoding=encoding, errors="replace") as log:
        print(json.dumps(summarize(log), indent=2))
