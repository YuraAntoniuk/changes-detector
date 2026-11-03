"""Plain-file experiment records under results/ (JSON + CSV).

Everything needed for the thesis tables is written here as text files, so
results can be read without TensorBoard or a Python session:

    results/<run>/env.json          hardware and library versions
    results/<run>/config.json       full training configuration
    results/<run>/train_log.csv     one row per epoch (time, losses, val metrics)
    results/<run>/train_summary.json best epoch, best val F1, total time
    results/<run>/eval_<split>.json  test/val/train metrics, spike rates, op counts
    results/summary.csv             one row per evaluate.py call, all runs together
"""
import csv
import dataclasses
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch


def env_info() -> dict:
    info = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }
    try:
        import snntorch

        info["snntorch"] = snntorch.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_memory_gb"] = round(props.total_memory / 1024**3, 1)
    return info


def _default(o):
    if dataclasses.is_dataclass(o):
        return dataclasses.asdict(o)
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, torch.Tensor):
        return o.tolist()
    return str(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    tmp.replace(path)


def append_csv_row(path: Path, row: dict) -> None:
    """Append one row; the header is taken from the first row ever written.
    New keys in later rows are appended to the header (file is rewritten)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, header = [], list(row.keys())
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            header = list(reader.fieldnames or []) + [k for k in row if k not in (reader.fieldnames or [])]
    rows.append({k: _fmt(v) for k, v in row.items()})
    _write_csv(path, header, rows)


def truncate_csv(path: Path, keep) -> None:
    """Keep only rows for which keep(row) is true (used when a run is resumed)."""
    if not path.exists():
        return
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        header, rows = list(reader.fieldnames or []), [r for r in reader if keep(r)]
    _write_csv(path, header, rows)


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)
