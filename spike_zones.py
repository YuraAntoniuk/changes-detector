"""Where does the network work and where does it "sleep"? (evaluation only)

For a trained model, over every 128x128 tile of a split:

1. Per layer, activity inside change zones vs. unchanged zones.
   The label is reduced to the layer's resolution (a cell counts as "change"
   if any pixel in it changed). Reported per zone:
     active   share of neuron outputs that are non-zero
              (SNN: neurons that spiked; CNN: non-zero ReLU outputs)
     mean     mean output per neuron (SNN I-LIF: mean integer spike 0..D)

2. Per tile, the operation count (same rules as OpCounter: integer input k =
   k accumulates, other non-zero input = one MAC, zero = nothing) relative to
   the dense MACs of the CNN, grouped by the share of changed pixels in the
   tile. Shows whether a tile without changes is cheaper to process.

    python spike_zones.py --checkpoint checkpoints/E6_snn_ilif_D4/best.pt
    python spike_zones.py --checkpoint ... --split val

Writes results/<run>/spike_zones_<split>.json and adds rows to
results/spike_zones_layers.csv and results/spike_zones_tiles.csv.
"""
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.config import RESULTS_DIR, DataConfig
from src.data.dataset import LEVIRCDDataset
from src.metrics import ENERGY_PER_AC_J, ENERGY_PER_MAC_J, _dense_macs
from src.models.blocks import ConvBlock, SpikingConvBlock
from src.pipeline import build_model, forward_pass, load_checkpoint
from src.results import append_csv_row, env_info, write_json

# share of changed pixels in a tile: [lo, hi)
TILE_BINS = [(0.0, 1e-12, "0 %"), (1e-12, 0.01, "0-1 %"), (0.01, 0.05, "1-5 %"),
             (0.05, 0.20, "5-20 %"), (0.20, 1.01, "> 20 %")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-root", type=str, default=DataConfig().root)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


class ZoneProbe:
    """Hooks on every conv block (activity by zone) and every conv layer
    (operations per sample). `label` must be set before each forward."""

    def __init__(self, model: nn.Module):
        self.label = None
        self.layers: dict[str, dict[str, float]] = {}
        self.ops = None  # per-sample [ac, mac, dense] of the current batch
        self.handles = []
        for name, m in model.named_modules():
            if isinstance(m, (SpikingConvBlock, ConvBlock)):
                self.handles.append(m.register_forward_hook(self._block_hook(name)))
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                self.handles.append(m.register_forward_hook(self._conv_hook))

    def start_batch(self, label: torch.Tensor) -> None:
        self.label = label
        self.ops = torch.zeros(label.shape[0], 3, device=label.device, dtype=torch.float64)

    def _block_hook(self, name: str):
        def hook(m, inp, out):
            y = out[0] if isinstance(out, tuple) else out  # SNN block returns (spk, mem)
            change = F.adaptive_max_pool2d(self.label, y.shape[-2:]) > 0.5  # [B,1,h,w]
            change = change.expand_as(y)
            s = self.layers.setdefault(name, {k: 0.0 for k in (
                "n_change", "n_static", "active_change", "active_static", "sum_change", "sum_static")})
            active = y != 0
            s["n_change"] += change.sum().item()
            s["n_static"] += (~change).sum().item()
            s["active_change"] += (active & change).sum().item()
            s["active_static"] += (active & ~change).sum().item()
            s["sum_change"] += y[change].sum().item()
            s["sum_static"] += y[~change].sum().item()

        return hook

    def _conv_hook(self, m, inp, out):
        x = inp[0]
        fanout = _dense_macs(m, x, out) / x.numel()
        nonzero = x != 0
        is_int = nonzero & (x > 0) & (x == torch.round(x))
        b = x.shape[0]
        ac = torch.where(is_int, x, torch.zeros_like(x)).reshape(b, -1).sum(1)
        mac = (nonzero & ~is_int).reshape(b, -1).sum(1)
        self.ops[:, 0] += ac.double() * fanout
        self.ops[:, 1] += mac.double() * fanout
        self.ops[:, 2] += x[0].numel() * fanout

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = load_checkpoint(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    cfg.data.root = args.data_root
    run_name = cfg.run_name or "unnamed"
    is_snn = cfg.model == "snn"
    time_steps = cfg.encoding.time_steps if is_snn else 1

    ds = LEVIRCDDataset(cfg.data.root, args.split, patch_size=cfg.data.patch_size, train=False)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    torch.manual_seed(args.seed)
    probe = ZoneProbe(model)
    tile_rows = []  # (change share, ac, mac, dense)
    with torch.no_grad():
        for i, (img1, img2, label) in enumerate(dl):
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            probe.start_batch(label)
            forward_pass(model, img1, img2, cfg)
            share = label.flatten(1).mean(1)
            tile_rows += torch.cat([share[:, None].double(), probe.ops], 1).cpu().tolist()
            print(f"\r{i + 1}/{len(dl)} batches", end="", flush=True)
    print()
    probe.remove()

    # ---- 1. activity by zone, per layer ----
    layers = {}
    tot = {k: 0.0 for k in ("n_change", "n_static", "active_change", "active_static", "sum_change", "sum_static")}
    for name, s in probe.layers.items():
        for k in tot:
            tot[k] += s[k]
        layers[name] = _zone_row(s)
    layers["overall"] = _zone_row(tot)

    unit = "mean integer 0..D" if is_snn and cfg.model_cfg.neuron == "ilif" else (
        "mean spike" if is_snn else "mean ReLU output")
    print(f"\n{run_name} [{args.split}]  activity by zone (active = non-zero outputs; mean = {unit})")
    print(f"{'layer':32s} {'active chg':>10} {'active st':>10} {'ratio':>6} {'mean chg':>9} {'mean st':>8} {'ratio':>6}")
    for name, r in layers.items():
        print(f"{name:32s} {r['active_change']:10.3f} {r['active_static']:10.3f} {r['active_ratio']:6.2f} "
              f"{r['mean_change']:9.3f} {r['mean_static']:8.3f} {r['mean_ratio']:6.2f}")

    # ---- 2. operations per tile by share of changes ----
    def energy(ac, mac):
        return ac * ENERGY_PER_AC_J + mac * ENERGY_PER_MAC_J

    dense_e = tile_rows[0][3] / time_steps * ENERGY_PER_MAC_J
    tiles = []
    for lo, hi, label_txt in TILE_BINS:
        sel = [r for r in tile_rows if lo <= r[0] < hi]
        if not sel:
            tiles.append({"bin": label_txt, "tiles": 0})
            continue
        n = len(sel)
        dense = sel[0][3] / time_steps
        tiles.append({
            "bin": label_txt,
            "tiles": n,
            "tile_share": n / len(tile_rows),
            "ops_ratio": sum((r[1] + r[2]) for r in sel) / n / dense,
            "ac_ratio": sum(r[1] for r in sel) / n / dense,
            "mac_ratio": sum(r[2] for r in sel) / n / dense,
            "energy_ratio": sum(energy(r[1], r[2]) for r in sel) / n / dense_e,
        })
    ops = torch.tensor([(r[1] + r[2]) for r in tile_rows], dtype=torch.float64)
    share = torch.tensor([r[0] for r in tile_rows], dtype=torch.float64)
    corr = torch.corrcoef(torch.stack([share, ops]))[0, 1].item() if ops.std() > 0 else float("nan")

    print(f"\noperations per tile relative to the dense CNN (pearson r(change share, ops) = {corr:.3f})")
    print(f"{'changed px':>10} {'tiles':>6} {'% tiles':>8} {'ops':>6} {'AC':>6} {'MAC':>6} {'energy':>7}")
    for t in tiles:
        if t["tiles"]:
            print(f"{t['bin']:>10} {t['tiles']:6d} {100 * t['tile_share']:8.1f} {t['ops_ratio']:6.3f} "
                  f"{t['ac_ratio']:6.3f} {t['mac_ratio']:6.3f} {t['energy_ratio']:7.3f}")

    out = RESULTS_DIR / run_name / f"spike_zones_{args.split}.json"
    write_json(out, {
        "checkpoint": str(args.checkpoint), "checkpoint_epoch": ckpt.get("epoch"), "split": args.split,
        "model": cfg.model, "neuron": cfg.model_cfg.neuron if is_snn else None,
        "levels": cfg.model_cfg.levels if is_snn and cfg.model_cfg.neuron == "ilif" else None,
        "unit": unit, "layers": layers, "tiles": tiles, "pearson_change_share_vs_ops": corr,
        "num_tiles": len(tile_rows), "env": env_info(),
    })
    stamp = env_info()["timestamp"]
    for name, r in layers.items():
        append_csv_row(RESULTS_DIR / "spike_zones_layers.csv",
                       {"timestamp": stamp, "run_name": run_name, "split": args.split, "layer": name, **r})
    for t in tiles:
        append_csv_row(RESULTS_DIR / "spike_zones_tiles.csv",
                       {"timestamp": stamp, "run_name": run_name, "split": args.split, **t, "pearson": corr})
    print(f"saved: {out}, {RESULTS_DIR / 'spike_zones_layers.csv'}, {RESULTS_DIR / 'spike_zones_tiles.csv'}")


def _zone_row(s: dict) -> dict:
    def div(a, b):
        return a / b if b else float("nan")

    ac, ast = div(s["active_change"], s["n_change"]), div(s["active_static"], s["n_static"])
    mc, mst = div(s["sum_change"], s["n_change"]), div(s["sum_static"], s["n_static"])
    return {
        "change_cell_share": div(s["n_change"], s["n_change"] + s["n_static"]),
        "active_change": ac, "active_static": ast, "active_ratio": div(ac, ast),
        "mean_change": mc, "mean_static": mst, "mean_ratio": div(mc, mst),
    }


if __name__ == "__main__":
    main()
