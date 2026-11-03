import argparse

import torch
from torch.utils.data import DataLoader

from src.metrics import OpCounter, SegMetricsAccumulator, summarize_spike_rates
from src.config import RESULTS_DIR, DataConfig, TrainConfig
from src.data.dataset import LEVIRCDDataset
from src.encoding.encoders import difference_probs, event_mask
from src.pipeline import build_model, forward_pass, load_checkpoint
from src.results import append_csv_row, env_info, mean_std, write_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="test",
                   help="'train' evaluates the full tile grid of the training images (overfitting check)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--data-root", type=str, default=DataConfig().root)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="evaluate once per seed (spike encoding is random) and report mean/std; e.g. --seeds 0 1 2",
    )
    p.add_argument("--per-layer", action="store_true", help="print per-layer operation counts")
    return p.parse_args()


def evaluate_once(model, dl, cfg: TrainConfig, device, seed: int) -> dict:
    # rate/difference encoding samples spikes at random: seed for repeatable numbers
    torch.manual_seed(seed)
    if hasattr(model, "reset_spike_stats"):
        model.reset_spike_stats()
    ops = OpCounter(model)
    metrics = SegMetricsAccumulator()
    num_samples = 0
    e = cfg.encoding
    event_based = cfg.model != "baseline" and e.kind in ("difference", "gated")
    ev = {"pixels": 0.0, "event": 0.0, "mask": 0.0, "change": 0.0, "change_in_mask": 0.0}
    with torch.no_grad():
        for img1, img2, label in dl:
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            logits = forward_pass(model, img1, img2, cfg)
            metrics.update(logits, label)
            num_samples += img1.shape[0]
            if event_based:
                on_off = difference_probs(img1, img2, e.diff_threshold, e.diff_gain)
                events = event_mask(on_off, 0)
                mask = event_mask(on_off, e.mask_dilation) if e.kind == "gated" else events
                ev["pixels"] += label.numel()
                ev["event"] += events.sum().item()
                ev["mask"] += mask.sum().item()
                ev["change"] += label.sum().item()
                ev["change_in_mask"] += (label * mask).sum().item()
    ops.remove()

    is_snn = hasattr(model, "spike_rate_report")
    time_steps = cfg.encoding.time_steps if is_snn else 1
    return {
        "seed": seed,
        "num_samples": num_samples,
        "metrics": metrics.compute(),
        "spike_rates": summarize_spike_rates(model.spike_rate_report()) if is_snn else None,
        "efficiency": ops.summary(num_samples, time_steps=time_steps),
        # share of pixels with an ON/OFF event, share inside the (dilated) input
        # mask, and share of true change pixels that the mask covers at all
        "events": {
            "event_fraction": ev["event"] / ev["pixels"],
            "mask_fraction": ev["mask"] / ev["pixels"],
            "change_coverage": ev["change_in_mask"] / max(1.0, ev["change"]),
        } if event_based else None,
    }


def main() -> None:
    args = parse_args()
    seeds = args.seeds or [args.seed]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg: TrainConfig = ckpt["config"]
    # the saved root is the training machine's path; use this machine's data
    cfg.data.root = args.data_root

    ds = LEVIRCDDataset(cfg.data.root, args.split, patch_size=cfg.data.patch_size, train=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    is_snn = hasattr(model, "spike_rate_report")
    time_steps = cfg.encoding.time_steps if is_snn else 1

    runs = [evaluate_once(model, dl, cfg, device, s) for s in seeds]
    last = runs[-1]

    print(f"[{args.split}] segmentation metrics:", last["metrics"])
    if len(runs) > 1:
        for k in ("precision", "recall", "f1", "iou"):
            m, s = mean_std([r["metrics"][k] for r in runs])
            print(f"  {k}: {m:.4f} ± {s:.4f} over seeds {seeds}")
    if is_snn:
        unit = "mean integer spike 0..D" if cfg.model_cfg.neuron == "ilif" else "spikes"
        print(f"spike rates (output, {unit} per neuron per step):", last["spike_rates"])
    if last["events"]:
        print("input events:", {k: round(v, 4) for k, v in last["events"].items()})

    eff = last["efficiency"]
    p = cfg.data.patch_size
    print(f"efficiency per {p}x{p} sample:")
    print(f"  dense MACs per pass (ANN-equivalent): {eff['dense_macs_per_pass']:.3e}")
    if is_snn:
        print(f"  SNN ops over T={time_steps}: AC={eff['ac_per_sample']:.3e} MAC={eff['mac_per_sample']:.3e}")
        print(
            f"  energy: SNN={eff['energy_j_per_sample']:.3e} J  ANN-equivalent={eff['ann_equivalent_energy_j']:.3e} J"
            f"  ratio={eff['energy_ratio_vs_ann']:.3f}"
        )
    else:
        print(f"  energy (dense MACs): {eff['ann_equivalent_energy_j']:.3e} J")
    if args.per_layer:
        for name, s in eff["per_layer"].items():
            print(f"  {name:45s} AC={s['ac']:.3e} MAC={s['mac']:.3e} dense={s['dense_macs']:.3e}")

    # ---- plain-text records (see src/results.py) ----
    run_name = cfg.run_name or "unnamed"
    agg = {}
    for k in ("precision", "recall", "f1", "iou", "overall_accuracy"):
        agg[k], agg[f"{k}_std"] = mean_std([r["metrics"][k] for r in runs])
    for k in ("ac_per_sample", "mac_per_sample", "energy_ratio_vs_ann"):
        agg[k], agg[f"{k}_std"] = mean_std([r["efficiency"][k] for r in runs])
    if is_snn:
        agg["spike_rate_overall"], agg["spike_rate_overall_std"] = mean_std(
            [r["spike_rates"]["overall"] for r in runs]
        )

    write_json(RESULTS_DIR / run_name / f"eval_{args.split}.json", {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "split": args.split,
        "model": cfg.model,
        "encoding": cfg.encoding.kind if cfg.model != "baseline" else None,
        "time_steps": time_steps,
        "patch_size": p,
        "num_parameters": sum(t.numel() for t in model.parameters()),
        "dense_macs_per_pass": eff["dense_macs_per_pass"],
        "seeds": seeds,
        "mean": agg,
        "per_seed": runs,
        "env": env_info(),
    })
    append_csv_row(RESULTS_DIR / "summary.csv", {
        "timestamp": env_info()["timestamp"],
        "run_name": run_name,
        "split": args.split,
        "model": cfg.model,
        "encoding": cfg.encoding.kind if cfg.model != "baseline" else "",
        "time_steps": time_steps,
        "epoch": ckpt.get("epoch"),
        "n_seeds": len(seeds),
        "precision": agg["precision"],
        "recall": agg["recall"],
        "f1": agg["f1"],
        "f1_std": agg["f1_std"],
        "iou": agg["iou"],
        "iou_std": agg["iou_std"],
        "spike_rate": agg.get("spike_rate_overall", ""),
        "ac_per_sample": agg["ac_per_sample"],
        "mac_per_sample": agg["mac_per_sample"],
        "dense_macs_per_pass": eff["dense_macs_per_pass"],
        "energy_ratio_vs_ann": agg["energy_ratio_vs_ann"] if is_snn else "",
        "mask_fraction": last["events"]["mask_fraction"] if last["events"] else "",
        "change_coverage": last["events"]["change_coverage"] if last["events"] else "",
        "num_parameters": sum(t.numel() for t in model.parameters()),
    })
    print(f"saved: {RESULTS_DIR / run_name / f'eval_{args.split}.json'} and {RESULTS_DIR / 'summary.csv'}")


if __name__ == "__main__":
    main()
