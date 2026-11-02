import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.config import CHECKPOINT_DIR, RESULTS_DIR, RUNS_DIR, TrainConfig
from src.data.dataset import LEVIRCDDataset
from src.losses import BCEDiceLoss
from src.metrics import SegMetricsAccumulator
from src.pipeline import build_model, enable_spike_tracking, forward_pass, load_checkpoint, spike_rate_penalty
from src.results import append_csv_row, env_info, truncate_csv, write_json


def parse_args() -> tuple[TrainConfig, Path | None]:
    defaults = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "snn"], default=defaults.model)
    p.add_argument("--encoding", choices=["rate", "multilevel", "difference", "direct", "spectral"], default=defaults.encoding.kind)
    p.add_argument("--time-steps", type=int, default=defaults.encoding.time_steps)
    p.add_argument("--diff-threshold", type=float, default=defaults.encoding.diff_threshold)
    p.add_argument("--diff-gain", type=float, default=defaults.encoding.diff_gain)
    p.add_argument("--diff-reduce", choices=["max", "mean"], default=defaults.encoding.diff_reduce)
    p.add_argument("--beta", type=float, default=defaults.model_cfg.beta)
    p.add_argument("--lif-threshold", type=float, default=defaults.model_cfg.lif_threshold)
    p.add_argument("--no-bias", action="store_true", help="spiking convs without bias")
    p.add_argument("--no-bn", action="store_true", help="spiking blocks without BatchNorm")
    p.add_argument("--neuron", choices=["lif", "ilif"], default=defaults.model_cfg.neuron)
    p.add_argument("--spike-levels", type=int, default=defaults.model_cfg.spike_levels, help="D of the ilif neuron")
    p.add_argument("--norm", choices=["batch", "group"], default=defaults.model_cfg.norm)
    p.add_argument("--bn-per-step", action="store_true", help="separate norm for each time step")
    p.add_argument("--spike-slope", type=float, default=defaults.model_cfg.spike_slope, help="surrogate gradient slope")
    p.add_argument("--bn-scale-threshold", action="store_true", help="tdBN: BatchNorm weight starts at the threshold")
    p.add_argument("--readout", choices=["spike", "membrane"], default=defaults.model_cfg.readout)
    p.add_argument("--spike-reg", type=float, default=defaults.spike_reg, help="spike-rate penalty weight")
    p.add_argument("--upsample", choices=["nearest", "transpose"], default=defaults.model_cfg.upsample)
    p.add_argument("--patch-size", type=int, default=defaults.data.patch_size)
    p.add_argument("--crops-per-image", type=int, default=defaults.data.crops_per_image)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = full epoch")
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--min-lr", type=float, default=defaults.min_lr)
    p.add_argument("--change-class-weight", type=float, default=defaults.change_class_weight)
    p.add_argument("--num-workers", type=int, default=defaults.data.num_workers)
    p.add_argument("--data-root", type=str, default=defaults.data.root, help="LEVIR-CD root (with train/val/test)")
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--use-checkpointing", action="store_true", help="per-time-step gradient checkpointing (SNN)")
    p.add_argument("--run-name", type=str, default=None)
    p.add_argument(
        "--resume",
        type=str,
        default=None,
        help="checkpoint (e.g. checkpoints/<run>/last.pt) to continue; its saved config is used, "
        "other flags are ignored except --num-workers and --data-root",
    )
    args = p.parse_args()
    if args.spike_reg and args.use_checkpointing:
        p.error("--spike-reg cannot be combined with --use-checkpointing")

    cfg = TrainConfig(
        model=args.model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        min_lr=args.min_lr,
        change_class_weight=args.change_class_weight,
        spike_reg=args.spike_reg,
        seed=args.seed,
        use_checkpointing=args.use_checkpointing,
        max_steps_per_epoch=args.max_steps_per_epoch,
    )
    cfg.data.patch_size = args.patch_size
    cfg.data.crops_per_image = args.crops_per_image
    cfg.data.num_workers = args.num_workers
    cfg.data.root = str(args.data_root)
    cfg.encoding.kind = args.encoding
    cfg.encoding.time_steps = args.time_steps
    cfg.encoding.diff_threshold = args.diff_threshold
    cfg.encoding.diff_gain = args.diff_gain
    cfg.encoding.diff_reduce = args.diff_reduce
    cfg.model_cfg.beta = args.beta
    cfg.model_cfg.lif_threshold = args.lif_threshold
    cfg.model_cfg.bias = not args.no_bias
    cfg.model_cfg.use_bn = not args.no_bn
    cfg.model_cfg.neuron = args.neuron
    cfg.model_cfg.spike_levels = args.spike_levels
    cfg.encoding.levels = args.spike_levels
    cfg.model_cfg.norm = args.norm
    cfg.model_cfg.bn_per_step = args.bn_per_step
    cfg.model_cfg.spike_slope = args.spike_slope
    cfg.model_cfg.bn_scale_threshold = args.bn_scale_threshold
    cfg.model_cfg.readout = args.readout
    cfg.model_cfg.upsample = args.upsample
    cfg.run_name = args.run_name or f"{cfg.model}_{cfg.encoding.kind}_{int(time.time())}"
    return cfg, Path(args.resume) if args.resume else None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_atomic(obj: dict, path: Path) -> None:
    # write-then-rename: an instance killed mid-save keeps the previous file intact
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main() -> None:
    cfg, resume_path = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = None
    if resume_path is not None:
        ckpt = load_checkpoint(resume_path)
        # machine-specific settings come from this invocation, not the checkpoint
        num_workers, data_root = cfg.data.num_workers, cfg.data.root
        cfg = ckpt["config"]
        cfg.data.num_workers, cfg.data.root = num_workers, data_root
    seed_everything(cfg.seed)

    train_ds = LEVIRCDDataset(
        cfg.data.root, "train", patch_size=cfg.data.patch_size, train=True,
        crops_per_image=cfg.data.crops_per_image,
    )
    val_ds = LEVIRCDDataset(cfg.data.root, "val", patch_size=cfg.data.patch_size, train=False)
    persistent = cfg.data.num_workers > 0
    train_dl = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.data.num_workers,
        drop_last=True, pin_memory=True, persistent_workers=persistent,
    )
    val_dl = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.data.num_workers,
        pin_memory=True, persistent_workers=persistent,
    )

    model = build_model(cfg).to(device)
    use_spike_reg = cfg.model == "snn" and cfg.spike_reg > 0
    if use_spike_reg:
        enable_spike_tracking(model)
    loss_fn = BCEDiceLoss(
        pos_weight=cfg.change_class_weight, bce_weight=cfg.bce_weight, dice_weight=cfg.dice_weight
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)

    start_epoch, global_step, best_f1 = 0, 0, -1.0
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_f1 = ckpt["best_f1"]
        set_rng_state(ckpt["rng_state"])
        print(f"resumed {cfg.run_name} from epoch {ckpt['epoch']} (best val f1 {best_f1:.4f})")
        del ckpt

    run_dir = RUNS_DIR / cfg.run_name
    ckpt_dir = CHECKPOINT_DIR / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # purge_step drops events logged after the last checkpoint of an interrupted run
    writer = SummaryWriter(log_dir=str(run_dir), purge_step=global_step if start_epoch else None)

    # plain-text records for the thesis (see src/results.py)
    results_dir = RESULTS_DIR / cfg.run_name
    log_csv = results_dir / "train_log.csv"
    env = env_info()
    env["num_parameters"] = sum(p.numel() for p in model.parameters())
    env["train_patches_per_epoch"] = len(train_ds)
    env["val_patches"] = len(val_ds)
    write_json(results_dir / "env.json", env)
    write_json(results_dir / "config.json", cfg)
    # drop epochs logged after the last checkpoint of an interrupted run
    truncate_csv(log_csv, lambda r: int(r["epoch"]) < start_epoch)
    run_started = time.time()

    for epoch in range(start_epoch, cfg.epochs):
        epoch_started = time.time()
        train_loss_total, train_batches = 0.0, 0
        model.train()
        for step, (img1, img2, label) in enumerate(train_dl):
            if cfg.max_steps_per_epoch and step >= cfg.max_steps_per_epoch:
                break
            img1, img2, label = (t.to(device, non_blocking=True) for t in (img1, img2, label))

            logits = forward_pass(model, img1, img2, cfg)
            loss = loss_fn(logits, label)
            if use_spike_reg:
                loss = loss + cfg.spike_reg * spike_rate_penalty(model)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            writer.add_scalar("train/loss", loss.item(), global_step)
            train_loss_total += loss.item()
            train_batches += 1
            global_step += 1

        lr_epoch = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/lr", lr_epoch, epoch)
        scheduler.step()

        model.eval()
        val_metrics = SegMetricsAccumulator()
        val_loss_total, val_batches = 0.0, 0
        with torch.no_grad():
            for step, (img1, img2, label) in enumerate(val_dl):
                if cfg.max_steps_per_epoch and step >= cfg.max_steps_per_epoch:
                    break
                img1, img2, label = (t.to(device, non_blocking=True) for t in (img1, img2, label))
                logits = forward_pass(model, img1, img2, cfg)
                val_loss_total += loss_fn(logits, label).item()
                val_batches += 1
                val_metrics.update(logits, label)

        metrics = val_metrics.compute()
        writer.add_scalar("val/loss", val_loss_total / max(1, val_batches), epoch)
        for k, v in metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        is_best = metrics["f1"] > best_f1
        if is_best:
            best_f1 = metrics["f1"]
        epoch_seconds = time.time() - epoch_started
        print(
            f"epoch {epoch} ({epoch_seconds:.0f}s): val_loss={val_loss_total / max(1, val_batches):.4f} "
            + " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            + (" *best*" if is_best else "")
        )

        state = {
            "epoch": epoch,
            "global_step": global_step,
            "best_f1": best_f1,
            "val_metrics": metrics,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "rng_state": rng_state(),
            "config": cfg,
        }
        save_atomic(state, ckpt_dir / "last.pt")
        if is_best:
            save_atomic(state, ckpt_dir / "best.pt")
        writer.flush()

        append_csv_row(log_csv, {
            "epoch": epoch,
            "epoch_seconds": epoch_seconds,
            "lr": lr_epoch,
            "train_loss": train_loss_total / max(1, train_batches),
            "val_loss": val_loss_total / max(1, val_batches),
            **{f"val_{k}": v for k, v in metrics.items()},
            "is_best": int(is_best),
        })

    writer.close()

    if log_csv.exists():
        with log_csv.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            best = max(rows, key=lambda r: float(r["val_f1"]))
            write_json(results_dir / "train_summary.json", {
                "run_name": cfg.run_name,
                "model": cfg.model,
                "encoding": cfg.encoding.kind if cfg.model == "snn" else None,
                "time_steps": cfg.encoding.time_steps if cfg.model == "snn" else None,
                "epochs_logged": len(rows),
                "best_epoch": int(best["epoch"]),
                "best_val_f1": float(best["val_f1"]),
                "best_val_iou": float(best["val_iou"]),
                "mean_epoch_seconds": sum(float(r["epoch_seconds"]) for r in rows) / len(rows),
                "this_session_seconds": time.time() - run_started,
            })


if __name__ == "__main__":
    main()
