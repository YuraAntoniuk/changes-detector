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
import argparse
import csv
import dataclasses
import json
import os
import platform
import statistics
import time
from pathlib import Path

import torch

from src.config import RESULTS_DIR
from src.metrics import ENERGY_PER_AC_J, ENERGY_PER_MAC_J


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


def build_comparison(summary_path: Path, out_path: Path, baseline_run: str, split: str = "test") -> list[dict]:
    """One row per run (its latest evaluation), with operations and energy
    relative to the baseline's dense MACs. An SNN's own `energy_ratio_vs_ann`
    compares it with its own structure, which for a single-stream model is not
    the two-branch baseline."""
    with summary_path.open(newline="", encoding="utf-8") as f:
        latest = {r["run_name"]: r for r in csv.DictReader(f) if r["split"] == split}
    base_macs = float(latest[baseline_run]["dense_macs_per_pass"])
    table = []
    for run, r in latest.items():
        is_snn = r["model"] == "snn"
        ac = float(r["ac_per_sample"]) if is_snn else 0.0
        mac = float(r["mac_per_sample"]) if is_snn else float(r["dense_macs_per_pass"])
        table.append({
            "run_name": run,
            "encoding": r["encoding"],
            "time_steps": r["time_steps"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1"],
            "f1_std": r["f1_std"],
            "iou": r["iou"],
            "spike_rate": r["spike_rate"],
            "spike_rate_changed": r.get("spike_rate_changed", ""),
            "spike_rate_unchanged": r.get("spike_rate_unchanged", ""),
            "ac": _fmt(ac),
            "mac": _fmt(mac),
            "ops_vs_baseline": _fmt((ac + mac) / base_macs),
            "energy_vs_baseline": _fmt((ac * ENERGY_PER_AC_J + mac * ENERGY_PER_MAC_J) / (base_macs * ENERGY_PER_MAC_J)),
        })
    _write_csv(out_path, list(table[0]), table)
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="build the E1-E4 comparison table from results/summary.csv")
    parser.add_argument("--baseline", default="E1_baseline")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    for row in build_comparison(RESULTS_DIR / "summary.csv", RESULTS_DIR / "comparison.csv", args.baseline, args.split):
        print(row)
