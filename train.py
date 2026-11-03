import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import CHECKPOINT_DIR, RESULTS_DIR, RUNS_DIR, TrainConfig
from src.data.dataset import LEVIRCDDataset
from src.losses import BCEDiceLoss
from src.metrics import SegMetricsAccumulator
from src.pipeline import build_model, forward_pass, load_checkpoint
from src.results import append_csv_row, env_info, truncate_csv, write_json


def parse_args() -> tuple[TrainConfig, Path | None]:
    defaults = TrainConfig()
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["baseline", "snn", "ann_twin"], default=defaults.model)
    p.add_argument("--encoding", choices=["rate", "direct", "multilevel", "difference", "gated", "spectral"], default=defaults.encoding.kind)
    p.add_argument("--time-steps", type=int, default=defaults.encoding.time_steps)
    p.add_argument("--input-levels", type=int, default=defaults.encoding.input_levels,
                   help="multilevel encoding: input spikes 0..N per step")
    p.add_argument("--diff-threshold", type=float, default=defaults.encoding.diff_threshold)
    p.add_argument("--diff-gain", type=float, default=defaults.encoding.diff_gain,
                   help="gain gamma of the ON/OFF difference encoding (eq. 2.5)")
    p.add_argument("--mask-dilation", type=int, default=defaults.encoding.mask_dilation,
                   help="gated encoding: grow the event mask by this many pixels")
    p.add_argument("--beta", type=float, default=defaults.model_cfg.beta)
    p.add_argument("--upsample", choices=["nearest", "transpose"], default=defaults.model_cfg.upsample)
    p.add_argument("--neuron", choices=["lif", "ilif"], default=defaults.model_cfg.neuron,
                   help="lif: binary spikes; ilif: integer spikes 0..--levels (I-LIF)")
    p.add_argument("--levels", type=int, default=defaults.model_cfg.levels, help="D for --neuron ilif")
    p.add_argument("--patch-size", type=int, default=defaults.data.patch_size)
    p.add_argument("--crops-per-image", type=int, default=defaults.data.crops_per_image)
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--epochs", type=int, default=defaults.epochs,
                   help="maximum epochs (with --scheduler plateau training usually stops earlier)")
    p.add_argument("--scheduler", choices=["plateau", "cosine"], default=defaults.scheduler)
    p.add_argument("--patience", type=int, default=defaults.patience,
                   help="early stopping: epochs without val-F1 improvement of at least --min-delta")
    p.add_argument("--lr-patience", type=int, default=defaults.lr_patience)
    p.add_argument("--min-delta", type=float, default=defaults.min_delta)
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

    cfg = TrainConfig(
        model=args.model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        scheduler=args.scheduler,
        patience=args.patience,
        lr_patience=args.lr_patience,
        min_delta=args.min_delta,
        lr=args.lr,
        min_lr=args.min_lr,
        change_class_weight=args.change_class_weight,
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
    cfg.encoding.input_levels = args.input_levels
    cfg.encoding.diff_threshold = args.diff_threshold
    cfg.encoding.diff_gain = args.diff_gain
    cfg.encoding.mask_dilation = args.mask_dilation
    cfg.model_cfg.beta = args.beta
    cfg.model_cfg.upsample = args.upsample
    cfg.model_cfg.neuron = args.neuron
    cfg.model_cfg.levels = args.levels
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
    loss_fn = BCEDiceLoss(
        pos_weight=cfg.change_class_weight, bce_weight=cfg.bce_weight, dice_weight=cfg.dice_weight
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    if cfg.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=cfg.lr_factor, patience=cfg.lr_patience,
            threshold=cfg.min_delta, threshold_mode="abs", min_lr=cfg.min_lr,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.min_lr)

    start_epoch, global_step, best_f1 = 0, 0, -1.0
    # early stopping state: last val F1 that counted as an improvement (by >= min_delta)
    es_ref_f1, epochs_without_improvement = float("-inf"), 0
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        best_f1 = ckpt["best_f1"]
        es_ref_f1 = ckpt.get("es_ref_f1", best_f1)
        epochs_without_improvement = ckpt.get("epochs_without_improvement", 0)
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
    stop_reason = f"reached the maximum of {cfg.epochs} epochs"
    if cfg.scheduler == "plateau" and epochs_without_improvement >= cfg.patience:
        # resuming a run that has already stopped early: nothing left to train
        stop_reason = (f"early stopping: no val-F1 improvement >= {cfg.min_delta} "
                       f"for {cfg.patience} epochs")
        print(f"{cfg.run_name} already finished ({stop_reason})")
        start_epoch = cfg.epochs

    for epoch in range(start_epoch, cfg.epochs):
        epoch_started = time.time()
        train_loss_total, train_batches = 0.0, 0
        model.train()
        n_train = min(len(train_dl), cfg.max_steps_per_epoch or len(train_dl))
        bar = tqdm(train_dl, total=n_train, desc=f"epoch {epoch} train", leave=False, dynamic_ncols=True)
        for step, (img1, img2, label) in enumerate(bar):
            if cfg.max_steps_per_epoch and step >= cfg.max_steps_per_epoch:
                break
            img1, img2, label = (t.to(device, non_blocking=True) for t in (img1, img2, label))

            logits = forward_pass(model, img1, img2, cfg)
            loss = loss_fn(logits, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            writer.add_scalar("train/loss", loss.item(), global_step)
            train_loss_total += loss.item()
            train_batches += 1
            global_step += 1

        lr_epoch = optimizer.param_groups[0]["lr"]
        writer.add_scalar("train/lr", lr_epoch, epoch)
        if cfg.scheduler == "cosine":
            scheduler.step()

        model.eval()
        val_metrics = SegMetricsAccumulator()
        val_loss_total, val_batches = 0.0, 0
        with torch.no_grad():
            n_val = min(len(val_dl), cfg.max_steps_per_epoch or len(val_dl))
            vbar = tqdm(val_dl, total=n_val, desc=f"epoch {epoch} val", leave=False, dynamic_ncols=True)
            for step, (img1, img2, label) in enumerate(vbar):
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
        if metrics["f1"] >= es_ref_f1 + cfg.min_delta:
            es_ref_f1, epochs_without_improvement = metrics["f1"], 0
        else:
            epochs_without_improvement += 1
        if cfg.scheduler == "plateau":
            scheduler.step(metrics["f1"])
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
            "es_ref_f1": es_ref_f1,
            "epochs_without_improvement": epochs_without_improvement,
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
            "epochs_without_improvement": epochs_without_improvement,
        })

        if cfg.scheduler == "plateau" and epochs_without_improvement >= cfg.patience:
            stop_reason = (f"early stopping: no val-F1 improvement >= {cfg.min_delta} "
                           f"for {cfg.patience} epochs")
            print(f"{stop_reason} (stopped after epoch {epoch})")
            break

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
                "max_epochs": cfg.epochs,
                "scheduler": cfg.scheduler,
                "patience": cfg.patience if cfg.scheduler == "plateau" else None,
                "min_delta": cfg.min_delta if cfg.scheduler == "plateau" else None,
                "stop_reason": stop_reason,
                "best_epoch": int(best["epoch"]),
                "best_val_f1": float(best["val_f1"]),
                "best_val_iou": float(best["val_iou"]),
                "mean_epoch_seconds": sum(float(r["epoch_seconds"]) for r in rows) / len(rows),
                "this_session_seconds": time.time() - run_started,
            })


if __name__ == "__main__":
    main()
