"""The full workflow on the synthetic dataset: train -> resume -> evaluate ->
UI inference -> self-check. Small enough to run on CPU in seconds."""
import sys

import pytest

import app
import evaluate
import train
from src.pipeline import load_checkpoint
from src.selfcheck import run_checks
from tests.conftest import PATCH_SIZE


@pytest.fixture
def out_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "CHECKPOINT_DIR", tmp_path / "checkpoints")
    monkeypatch.setattr(train, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(train, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(evaluate, "RESULTS_DIR", tmp_path / "results")
    return tmp_path


def run_cli(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, args)])
    module.main()


@pytest.mark.parametrize("model_kind", ["snn", "baseline"])
def test_train_resume_evaluate(model_kind, levir_root, out_dirs, monkeypatch, capsys):
    common = ["--data-root", levir_root, "--num-workers", 0]
    run_cli(
        train, monkeypatch, "--model", model_kind, "--patch-size", PATCH_SIZE, "--crops-per-image", 2,
        "--batch-size", 2, "--epochs", 2, "--time-steps", 2, "--max-steps-per-epoch", 2,
        "--run-name", "smoke", *common,
    )
    last = out_dirs / "checkpoints" / "smoke" / "last.pt"
    assert (out_dirs / "checkpoints" / "smoke" / "best.pt").exists()
    assert any((out_dirs / "runs" / "smoke").iterdir()), "no TensorBoard events written"
    ckpt = load_checkpoint(last)
    assert ckpt["epoch"] == 1 and ckpt["config"].model == model_kind
    assert isinstance(ckpt["config"].data.root, str)

    # resuming a finished run is a no-op that must still load cleanly
    run_cli(train, monkeypatch, "--resume", last, *common)
    assert "resumed smoke from epoch 1" in capsys.readouterr().out

    run_cli(evaluate, monkeypatch, "--checkpoint", last, "--split", "test", "--batch-size", 2, *common)
    out = capsys.readouterr().out
    assert "[test] segmentation metrics" in out
    assert ("spike rates" in out) == (model_kind == "snn")

    # plain-text records for the thesis
    res = out_dirs / "results"
    log_rows = (res / "smoke" / "train_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_rows) == 1 + 2, "header + one row per epoch, no duplicates after resume"
    for name in ("env.json", "config.json", "train_summary.json", "eval_test.json"):
        assert (res / "smoke" / name).exists(), name

    run_cli(evaluate, monkeypatch, "--checkpoint", last, "--split", "train", "--batch-size", 2,
            "--seeds", 0, 1, *common)
    assert "± " in capsys.readouterr().out
    assert (res / "smoke" / "eval_train.json").exists()
    summary = (res / "summary.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(summary) == 1 + 2 and summary[0].startswith("timestamp,run_name,split")


def test_ui_detection_and_selfcheck(levir_root, out_dirs, monkeypatch):
    run_cli(
        train, monkeypatch, "--patch-size", PATCH_SIZE, "--crops-per-image", 1, "--batch-size", 2,
        "--epochs", 1, "--time-steps", 2, "--max-steps-per-epoch", 1, "--run-name", "ui",
        "--data-root", levir_root, "--num-workers", 0,
    )
    monkeypatch.setattr(app, "DATA_ROOT", levir_root)
    monkeypatch.setattr(app, "PROJECT_ROOT", out_dirs)
    monkeypatch.setattr(app, "CHECKPOINT_DIR", out_dirs / "checkpoints")
    monkeypatch.setattr(app, "RUNS_DIR", out_dirs / "runs")
    app.cached_model.cache_clear()

    choices = app.list_checkpoints()
    assert choices == ["checkpoints/ui/best.pt", "checkpoints/ui/last.pt", app.UNTRAINED]
    assert "epoch 0" in app.checkpoint_markdown(choices[0])

    no_progress = lambda *a, **k: None
    a, b, gt, prob, over, metrics, spikes, eff, state = app.run_detection(
        choices[0], "Dataset sample", "test", 1, None, None, None, "Full image", 0, 0.5, progress=no_progress
    )
    assert a.shape == prob.shape == over.shape == (64, 64, 3)
    assert "| f1 |" in metrics and "energy ratio" in eff and spikes is not None
    # moving the threshold re-renders without re-running the model
    over2, metrics2 = app.rethreshold(state, 0.9)
    assert over2.shape == over.shape and "| f1 |" in metrics2

    # uploaded pair without ground truth
    *_, metrics3, _, _, _ = app.run_detection(
        app.UNTRAINED, "Upload images", "test", 0, a, b, None, "Full image", 0, 0.5, progress=no_progress
    )
    assert "No ground truth" in metrics3

    fig, summary = app.training_curves("ui")
    assert fig is not None and "best val F1" in summary

    results = run_checks(levir_root, checkpoint_dir=out_dirs / "checkpoints", overfit=False)
    failed = [r for r in results if r.status == "FAIL"]
    assert not failed, failed


def test_early_stopping(levir_root, out_dirs, monkeypatch, capsys):
    """With a huge --min-delta no epoch counts as an improvement after the
    first one, so training must stop after `patience` further epochs, well
    before --epochs, and say why in the summary."""
    import json

    common = ["--data-root", levir_root, "--num-workers", 0]
    run_cli(
        train, monkeypatch, "--model", "baseline", "--patch-size", PATCH_SIZE,
        "--crops-per-image", 1, "--batch-size", 2, "--epochs", 20, "--max-steps-per-epoch", 1,
        "--patience", 2, "--lr-patience", 1, "--min-delta", 10, "--run-name", "es", *common,
    )
    assert "early stopping" in capsys.readouterr().out
    res = out_dirs / "results" / "es"
    rows = (res / "train_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1 + 3, "epoch 0 sets the reference, epochs 1-2 exhaust patience=2"
    summary = json.loads((res / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["stop_reason"].startswith("early stopping") and summary["epochs_logged"] == 3

    # resuming a run that already stopped must not train further
    run_cli(train, monkeypatch, "--resume", out_dirs / "checkpoints" / "es" / "last.pt", *common)
    assert "already finished" in capsys.readouterr().out
    rows_after = (res / "train_log.csv").read_text(encoding="utf-8").strip().splitlines()
    assert rows_after == rows


def test_event_density_script(levir_root, out_dirs, monkeypatch, capsys):
    import event_density

    monkeypatch.setattr(event_density, "RESULTS_DIR", out_dirs / "results")
    run_cli(event_density, monkeypatch, "--split", "val", "--data-root", levir_root,
            "--thresholds", 0.1, 0.3, "--dilations", 0, 2)
    out = capsys.readouterr().out
    assert "coverage" in out
    rows = (out_dirs / "results" / "event_density_val.csv").read_text(encoding="utf-8").strip().splitlines()
    assert len(rows) == 1 + 4


@pytest.mark.parametrize("model_args", [
    ["--model", "snn", "--encoding", "direct", "--time-steps", 1, "--neuron", "ilif", "--levels", 4],
    ["--model", "baseline"],
])
def test_spike_zones_script(model_args, levir_root, out_dirs, monkeypatch, capsys):
    import json

    import spike_zones

    monkeypatch.setattr(spike_zones, "RESULTS_DIR", out_dirs / "results")
    common = ["--data-root", levir_root, "--num-workers", 0]
    run_cli(train, monkeypatch, *model_args, "--patch-size", PATCH_SIZE, "--crops-per-image", 2,
            "--batch-size", 2, "--epochs", 1, "--max-steps-per-epoch", 2, "--run-name", "zones", *common)
    best = out_dirs / "checkpoints" / "zones" / "best.pt"
    run_cli(evaluate, monkeypatch, "--checkpoint", best, "--split", "test", "--batch-size", 2, *common)
    run_cli(spike_zones, monkeypatch, "--checkpoint", best, "--split", "test", "--batch-size", 2, *common)
    out = capsys.readouterr().out
    assert "activity by zone" in out and "operations per tile" in out

    res = out_dirs / "results" / "zones"
    zones = json.loads((res / "spike_zones_test.json").read_text(encoding="utf-8"))
    ev = json.loads((res / "eval_test.json").read_text(encoding="utf-8"))
    # per-tile operation counts must add up to the OpCounter totals of evaluate.py
    n = zones["num_tiles"]
    tiles = [t for t in zones["tiles"] if t["tiles"]]
    assert sum(t["tiles"] for t in tiles) == n
    ops_mean = sum(t["ops_ratio"] * t["tiles"] for t in tiles) / n
    m = ev["mean"]
    assert ops_mean == pytest.approx((m["ac_per_sample"] + m["mac_per_sample"]) / ev["dense_macs_per_pass"], rel=1e-6)
    assert 0 <= zones["layers"]["overall"]["active_change"] <= 1
    assert (out_dirs / "results" / "spike_zones_tiles.csv").exists()
