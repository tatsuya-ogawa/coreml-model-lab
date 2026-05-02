#!/usr/bin/env python3
"""Append Core ML benchmark records and render a Markdown summary.

The source of truth is JSON Lines: one benchmark run per line. The renderer keeps
the human-facing report stable while allowing Swift stdout logs to be ingested
with model-specific metadata.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
KV_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_]*):\s*(.+?)\s*$")
KV_KEYS = [
    "compile_ms",
    "compute_unit",
    "depth_finite_count",
    "depth_max",
    "depth_mean",
    "depth_min",
    "depth_shape",
    "focal_pixels",
    "footprint_end",
    "footprint_peak_sampled",
    "footprint_start",
    "hardware_cpu",
    "hardware_platform",
    "image_size",
    "input",
    "load_ms",
    "model",
    "preprocess_ms",
    "preview",
    "resident_end",
    "resident_peak_kernel",
    "resident_peak_sampled",
    "resident_start",
]
KV_KEY_PATTERNS = [re.escape(key) for key in KV_KEYS] + [r"prediction_\d+_ms"]
EMBEDDED_KV_RE = re.compile(rf"(?<!\n)(?<![A-Za-z_])(?=({'|'.join(KV_KEY_PATTERNS)}):\s)")
SHARP_METRIC_RE = re.compile(
    r"^\[metrics\]\s+(.+?):\s+([0-9.]+)\s+s"
    r"(?:\s+\|\s+resident\s+([^|]+?)\s+\|\s+footprint\s+(.+))?$"
)
REPO_ROOT = Path(__file__).resolve().parents[1]
ABSOLUTE_PATH_RE = re.compile(r"(^|[\s\"'=])(/[^\s\"'|]+)")
PATH_FIELDS = {"input", "model_path", "preview"}
PRIVATE_HARDWARE_FIELDS = {
    "hardware_active_processors",
    "hardware_machine",
    "hardware_model",
    "hardware_os",
    "hardware_physical_memory",
    "hardware_physical_memory_mib",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    render = subparsers.add_parser("render", help="Render BENCHMARKS.md from JSONL results.")
    render.add_argument("--results", default="benchmarks/results.jsonl")
    render.add_argument("--output", default="BENCHMARKS.md")

    add = subparsers.add_parser("add", help="Append one parsed benchmark log to JSONL.")
    add.add_argument("--results", default="benchmarks/results.jsonl")
    add.add_argument("--log", required=True, help="Swift stdout log to parse.")
    add.add_argument("--suite", required=True, help="Subproject, such as depthanything_v3_coreml.")
    add.add_argument("--model-name", required=True, help="Human-readable model name.")
    add.add_argument("--variant", required=True, help="Variant label, such as fp16 or palettize4.")
    add.add_argument("--target", default="")
    add.add_argument("--precision", default="")
    add.add_argument("--compression", default="")
    add.add_argument("--status", default="pass")
    add.add_argument("--size", default="")
    add.add_argument("--parity", default="")
    add.add_argument("--notes", default="")
    add.add_argument("--command-line", default="", help="Command used to produce the log.")
    add.add_argument("--model-path", default="")
    add.add_argument("--input", default="")
    add.add_argument("--image-size", default="")
    add.add_argument("--compute-unit", default="")
    add.add_argument("--focal-pixels", default="")
    add.add_argument("--render-output", default="", help="Render Markdown after appending.")
    return parser.parse_args()


def read_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(normalize_record_paths(json.loads(stripped)))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return records


def append_result(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(normalize_record_paths(clean_record(record)), ensure_ascii=False, sort_keys=True))
        handle.write("\n")


def clean_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if key not in PRIVATE_HARDWARE_FIELDS and value not in (None, "", [], {})
    }


def normalize_record_paths(record: dict[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in record.items():
        if key in PATH_FIELDS and isinstance(value, str):
            normalized[key] = normalize_path_text(value)
        elif key == "command_line" and isinstance(value, str):
            normalized[key] = normalize_paths_in_text(value)
        elif isinstance(value, dict):
            normalized[key] = normalize_nested_paths(value)
        elif isinstance(value, list):
            normalized[key] = [normalize_nested_paths(item) for item in value]
        else:
            normalized[key] = value
    return normalized


def normalize_nested_paths(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: normalize_nested_paths(item) for key, item in value.items()}
    if isinstance(value, list):
        return [normalize_nested_paths(item) for item in value]
    if isinstance(value, str):
        return normalize_paths_in_text(value)
    return value


def normalize_path_text(text: str) -> str:
    if not text.startswith("/"):
        return text
    return normalize_absolute_path(text)


def normalize_paths_in_text(text: str) -> str:
    return ABSOLUTE_PATH_RE.sub(
        lambda match: match.group(1) + normalize_absolute_path(match.group(2)),
        text,
    )


def normalize_absolute_path(path_text: str) -> str:
    path = Path(path_text)
    try:
        return path.resolve(strict=False).relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return f"<external>/{path.name}"


def parse_log(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    parsed = parse_key_value_log(text)
    sharp = parse_sharp_metrics(text)
    parsed.update({key: value for key, value in sharp.items() if key not in parsed})
    return parsed


def parse_key_value_log(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    predictions: dict[int, float] = {}
    for line in EMBEDDED_KV_RE.sub("\n", text).splitlines():
        match = KV_RE.match(line)
        if not match:
            continue
        key, value = match.groups()
        if prediction_match := re.match(r"prediction_(\d+)_ms$", key):
            predictions[int(prediction_match.group(1))] = parse_float(value)
            continue
        if key in {"compile_ms", "load_ms", "preprocess_ms"}:
            parsed[key] = parse_float(value)
        elif key in {"model", "input", "compute_unit", "depth_shape", "preview"}:
            parsed[key if key != "model" else "model_path"] = value
        elif key in {"hardware_platform", "hardware_cpu"}:
            parsed[key] = value
        elif key == "image_size":
            parsed[key] = parse_int(value)
        elif key == "focal_pixels":
            parsed[key] = parse_float(value)
        elif key in {"depth_min", "depth_max", "depth_mean"}:
            parsed[key] = parse_float(value)
        elif key in {
            "resident_peak_kernel",
            "resident_peak_sampled",
            "footprint_peak_sampled",
        }:
            parsed[f"{key}_mib"] = parse_bytes_to_mib(value)

    if predictions:
        parsed["prediction_ms"] = [predictions[index] for index in sorted(predictions)]
        parsed["prediction_count"] = len(predictions)
    if "resident_peak_sampled_mib" in parsed:
        parsed["resident_peak_mib"] = parsed["resident_peak_sampled_mib"]
    elif "resident_peak_kernel_mib" in parsed:
        parsed["resident_peak_mib"] = parsed["resident_peak_kernel_mib"]
    if "footprint_peak_sampled_mib" in parsed:
        parsed["footprint_peak_mib"] = parsed["footprint_peak_sampled_mib"]
    return parsed


def parse_sharp_metrics(text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    predictions: dict[int, float] = {}
    timings: dict[str, float] = {}
    peak_resident_mib: float | None = None
    peak_footprint_mib: float | None = None

    for line in text.splitlines():
        if line.startswith("[swift-example] loading model:"):
            parsed["model_path"] = line.split(":", 1)[1].strip()
            continue
        if line.startswith("[swift-example] preparing image:"):
            parsed["input"] = line.split(":", 1)[1].strip()
            continue

        match = SHARP_METRIC_RE.match(line)
        if not match:
            continue
        name, seconds, resident, footprint = match.groups()
        milliseconds = float(seconds) * 1000.0
        timings[name] = milliseconds
        if resident:
            peak_resident_mib = max_optional(peak_resident_mib, parse_bytes_to_mib(resident))
        if footprint:
            peak_footprint_mib = max_optional(peak_footprint_mib, parse_bytes_to_mib(footprint))

        if name == "compile/load model":
            parsed["load_ms"] = milliseconds
        elif name == "prepare image":
            parsed["preprocess_ms"] = milliseconds
        elif prediction_match := re.match(r"prediction\s+(\d+)/\d+$", name):
            predictions[int(prediction_match.group(1))] = milliseconds

        if name == "peak resident" and resident is None:
            # This branch is intentionally unused for current logs; kept for parser safety.
            continue

    peak_match = re.search(
        r"^\[metrics\]\s+peak resident\s+(.+?)\s+\|\s+peak footprint\s+(.+)$",
        text,
        re.MULTILINE,
    )
    if peak_match:
        peak_resident_mib = max_optional(peak_resident_mib, parse_bytes_to_mib(peak_match.group(1)))
        peak_footprint_mib = max_optional(peak_footprint_mib, parse_bytes_to_mib(peak_match.group(2)))

    if predictions:
        parsed["prediction_ms"] = [predictions[index] for index in sorted(predictions)]
        parsed["prediction_count"] = len(predictions)
    if peak_resident_mib is not None:
        parsed["resident_peak_mib"] = peak_resident_mib
    if peak_footprint_mib is not None:
        parsed["footprint_peak_mib"] = peak_footprint_mib
    if timings:
        parsed["timings_ms"] = timings
    return parsed


def max_optional(current: float | None, value: float | None) -> float | None:
    if value is None:
        return current
    if current is None:
        return value
    return max(current, value)


def parse_float(text: str) -> float:
    match = NUMBER_RE.search(text.replace(",", ""))
    if not match:
        raise ValueError(f"Could not parse number from {text!r}")
    return float(match.group(0))


def parse_int(text: str) -> int:
    return int(parse_float(text))


def parse_optional_int(value: Any) -> int | None:
    if value in (None, ""):
        return None
    return int(parse_float(str(value)))


def parse_optional_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    return parse_float(str(value))


def parse_bytes_to_mib(text: str) -> float | None:
    if not text:
        return None
    parenthetical = re.search(r"\(([0-9.]+)\s+MiB\)", text)
    if parenthetical:
        return float(parenthetical.group(1))
    value = parse_float(text)
    normalized = text.lower()
    if "gib" in normalized:
        return value * 1024.0
    if "mib" in normalized:
        return value
    if "bytes" in normalized:
        return value / 1_048_576.0
    return value


def build_record(args: argparse.Namespace, parsed: dict[str, Any]) -> dict[str, Any]:
    record: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suite": args.suite,
        "model_name": args.model_name,
        "variant": args.variant,
        "target": args.target,
        "precision": args.precision,
        "compression": args.compression,
        "status": args.status,
        "size": args.size,
        "parity": args.parity,
        "notes": args.notes,
        "command_line": args.command_line,
    }
    record.update(parsed)
    for key, value in {
        "model_path": args.model_path,
        "input": args.input,
        "image_size": parse_optional_int(args.image_size),
        "compute_unit": args.compute_unit,
        "focal_pixels": parse_optional_float(args.focal_pixels),
    }.items():
        if value not in (None, ""):
            record[key] = value
    return clean_record(record)


def render_markdown(records: list[dict[str, Any]]) -> str:
    latest = latest_records(records)
    lines = [
        "# Benchmark Summary",
        "",
            "This file is generated from `benchmarks/results.jsonl`.",
            "",
            "Current standard input image is `coala.jpg`, downloaded from Unsplash photo P3sEj29SHD8 by `make download-inputs`.",
            "",
            "Regenerate it with:",
        "",
        "```bash",
        "make benchmark-report",
        "```",
        "",
        "Run the standard benchmarks for all subprojects and refresh this report with:",
        "",
        "```bash",
        "make benchmark-all",
        "```",
        "",
        "## Headline",
        "",
        markdown_table(
            [
                "Project",
                "Model",
                "Variant",
                "Status",
                "Target",
                "Compression",
                "Compute",
                "Size",
                "Pred 1",
                "Steady Pred",
                "Footprint",
                "Notes",
            ],
            [headline_row(record) for record in latest],
        ),
        "",
        "## Latest Detail",
        "",
        markdown_table(
            [
                "Project",
                "Model",
                "Variant",
                "Hardware",
                "Image",
                "Compile",
                "Load",
                "Preprocess",
                "Predictions",
                "Resident",
                "Footprint",
                "Parity",
            ],
            [detail_row(record) for record in latest],
        ),
        "",
    ]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in latest:
        grouped[str(record.get("suite", "unknown"))].append(record)

    for suite in sorted(grouped):
        lines.extend(
            [
                f"## {suite}",
                "",
                markdown_table(
                    [
                        "Model",
                        "Variant",
                        "Target",
                        "Hardware",
                        "Precision",
                        "Compression",
                        "Image Size",
                        "Pred 1",
                        "Steady Pred",
                        "Memory",
                        "Status",
                    ],
                    [suite_row(record) for record in grouped[suite]],
                ),
                "",
            ]
        )

    lines.extend(
        [
            "## Recording A Run",
            "",
            "Capture Swift stdout, then append it with metadata:",
            "",
            "```bash",
            "mkdir -p models/depthanything_v3_coreml/runs",
            "cd models/depthanything_v3_coreml",
            "make benchmark > runs/latest.log",
            "cd ../..",
            "make benchmark-add \\",
            "  LOG=models/depthanything_v3_coreml/runs/latest.log \\",
            "  SUITE=depthanything_v3_coreml \\",
            "  MODEL_NAME='DA3 Small Depth' \\",
            "  VARIANT=fp16 \\",
            "  TARGET=iOS17 \\",
            "  PRECISION=float16 \\",
            "  COMPRESSION=none \\",
            "  STATUS=pass",
            "```",
            "",
            "Use `status` values such as `pass`, `fails_prediction`, `converts_only`, `not_measured`, or `blocked`.",
            "",
        ]
    )
    return "\n".join(lines)


def latest_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for record in records:
        key = (
            record.get("suite"),
            record.get("model_name"),
            record.get("variant"),
            record.get("target"),
            record.get("compression"),
            record.get("compute_unit"),
            record.get("image_size"),
            record.get("focal_pixels"),
            record.get("hardware_cpu"),
            record.get("hardware_platform"),
        )
        latest_by_key[key] = record
    return sorted(
        latest_by_key.values(),
        key=lambda item: (
            str(item.get("suite", "")),
            str(item.get("model_name", "")),
            str(item.get("variant", "")),
            str(item.get("compression", "")),
        ),
    )


def headline_row(record: dict[str, Any]) -> list[str]:
    return [
        cell(record.get("suite")),
        cell(record.get("model_name")),
        cell(record.get("variant")),
        cell(record.get("status")),
        cell(record.get("target")),
        cell(record.get("compression")),
        cell(record.get("compute_unit")),
        cell(record.get("size")),
        format_ms(first_prediction(record)),
        format_ms(steady_prediction(record)),
        format_mib(record.get("footprint_peak_mib")),
        cell(record.get("notes")),
    ]


def detail_row(record: dict[str, Any]) -> list[str]:
    return [
        cell(record.get("suite")),
        cell(record.get("model_name")),
        cell(record.get("variant")),
        hardware_cell(record),
        image_cell(record),
        format_ms(record.get("compile_ms")),
        format_ms(record.get("load_ms")),
        format_ms(record.get("preprocess_ms")),
        prediction_cell(record),
        format_mib(record.get("resident_peak_mib")),
        format_mib(record.get("footprint_peak_mib")),
        cell(record.get("parity")),
    ]


def suite_row(record: dict[str, Any]) -> list[str]:
    memory = " / ".join(
        part
        for part in [
            f"resident {format_mib(record.get('resident_peak_mib'))}",
            f"footprint {format_mib(record.get('footprint_peak_mib'))}",
        ]
        if "N/A" not in part
    )
    return [
        cell(record.get("model_name")),
        cell(record.get("variant")),
        cell(record.get("target")),
        hardware_cell(record),
        cell(record.get("precision")),
        cell(record.get("compression")),
        cell(record.get("image_size")),
        format_ms(first_prediction(record)),
        format_ms(steady_prediction(record)),
        memory or "N/A",
        cell(record.get("status")),
    ]


def image_cell(record: dict[str, Any]) -> str:
    image_size = record.get("image_size")
    input_path = record.get("input")
    focal = record.get("focal_pixels")
    parts = []
    if image_size:
        parts.append(str(image_size))
    if focal is not None:
        parts.append(f"focal {format_number(focal)}")
    if input_path:
        parts.append(input_name(input_path))
    return cell(", ".join(parts))


def hardware_cell(record: dict[str, Any]) -> str:
    parts = []
    cpu = record.get("hardware_cpu")
    platform = record.get("hardware_platform")
    if cpu:
        parts.append(str(cpu))
    if platform and platform != cpu:
        parts.append(str(platform))
    return cell(" / ".join(parts))


def input_name(input_path: Any) -> str:
    name = Path(str(input_path)).name
    if name.startswith("Unsplash_-5wkyNA2BPc_"):
        return "legacy sample"
    return name


def prediction_cell(record: dict[str, Any]) -> str:
    predictions = record.get("prediction_ms")
    if not isinstance(predictions, list) or not predictions:
        return "N/A"
    return ", ".join(format_ms(value) for value in predictions)


def first_prediction(record: dict[str, Any]) -> float | None:
    predictions = record.get("prediction_ms")
    if isinstance(predictions, list) and predictions:
        return as_float(predictions[0])
    return None


def steady_prediction(record: dict[str, Any]) -> float | None:
    predictions = record.get("prediction_ms")
    if not isinstance(predictions, list) or not predictions:
        return None
    if len(predictions) == 1:
        return as_float(predictions[0])
    values = [as_float(value) for value in predictions[1:] if as_float(value) is not None]
    if not values:
        return None
    return sum(values) / len(values)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    alignments = ["---"] * len(headers)
    numeric_names = {
        "Size",
        "Pred 1",
        "Steady Pred",
        "Footprint",
        "Compile",
        "Load",
        "Preprocess",
        "Resident",
        "Image Size",
    }
    alignments = ["---:" if header in numeric_names else "---" for header in headers]
    table = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    if rows:
        table.extend("| " + " | ".join(row) + " |" for row in rows)
    else:
        table.append("| " + " | ".join("N/A" for _ in headers) + " |")
    return "\n".join(table)


def cell(value: Any) -> str:
    if value is None or value == "":
        return "N/A"
    return str(value).replace("|", "\\|")


def format_ms(value: Any) -> str:
    number = as_float(value)
    if number is None:
        return "N/A"
    if number >= 1000:
        return f"{number / 1000:.3f} s"
    return f"{number:.1f} ms"


def format_mib(value: Any) -> str:
    number = as_float(value)
    if number is None:
        return "N/A"
    if number >= 1024:
        return f"{number / 1024:.2f} GiB"
    return f"{number:.1f} MiB"


def format_number(value: Any) -> str:
    number = as_float(value)
    if number is None:
        return cell(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.3f}"


def as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def main() -> None:
    args = parse_args()
    if args.command == "render":
        records = read_results(Path(args.results))
        Path(args.output).write_text(render_markdown(records), encoding="utf-8")
        return

    if args.command == "add":
        parsed = parse_log(Path(args.log))
        record = build_record(args, parsed)
        append_result(Path(args.results), record)
        if args.render_output:
            records = read_results(Path(args.results))
            Path(args.render_output).write_text(render_markdown(records), encoding="utf-8")
        return

    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    main()
