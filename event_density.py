"""How sparse is the event input on LEVIR-CD? (no model, no training)

For every threshold theta and mask dilation d, over whole 1024x1024 scenes:

    event_fraction   share of pixels with an ON/OFF event (|t2 - t1| > theta in any band)
    mask_fraction    share of pixels inside the event mask grown by d pixels
                     (= share of the image the gated encoding feeds to the network)
    change_coverage  share of true change pixels (label = 1) inside that mask;
                     changes outside the mask are invisible to the gated model
    change_share     share of masked pixels that are true changes

    python event_density.py --split val
    python event_density.py --split train --max-images 100

Writes results/event_density_<split>.csv and prints the same table.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from src.config import RESULTS_DIR, DataConfig
from src.data.dataset import LEVIRCDDataset
from src.encoding.encoders import difference_probs, event_mask
from src.results import append_csv_row


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "val", "test"], default="val")
    p.add_argument("--data-root", type=str, default=DataConfig().root)
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.05, 0.1, 0.15, 0.2, 0.3])
    p.add_argument("--dilations", type=int, nargs="+", default=[0, 3, 5])
    p.add_argument("--max-images", type=int, default=0, help="0 = all images of the split")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # the dataset object only builds/locates the per-scene cache; whole scenes
    # are then read straight from it (patch_size 32 divides any LEVIR-like size)
    ds = LEVIRCDDataset(args.data_root, args.split, patch_size=32, train=False)
    names = ds.names[: args.max_images] if args.max_images else ds.names

    keys = [(t, d) for t in args.thresholds for d in args.dilations]
    acc = {k: np.zeros(4) for k in keys}  # event, mask, change_in_mask, total change
    pixels = 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with torch.no_grad():
        for i, name in enumerate(names):
            arr = torch.from_numpy(np.load(ds._cache_path(name))).to(device)
            img1 = arr[0:3].unsqueeze(0).float() / 255.0
            img2 = arr[3:6].unsqueeze(0).float() / 255.0
            label = arr[6:7].unsqueeze(0).float()
            pixels += label.numel()
            for t in args.thresholds:
                on_off = difference_probs(img1, img2, t, gain=1.0)
                events = event_mask(on_off, 0)
                for d in args.dilations:
                    mask = events if d == 0 else event_mask(on_off, d)
                    acc[(t, d)] += [
                        events.sum().item(),
                        mask.sum().item(),
                        (label * mask).sum().item(),
                        label.sum().item(),
                    ]
            print(f"\r{i + 1}/{len(names)} images", end="", flush=True)
    print()

    out = RESULTS_DIR / f"event_density_{args.split}.csv"
    if out.exists():
        out.unlink()
    print(f"{'theta':>6} {'dil':>4} {'events %':>9} {'mask %':>8} {'coverage %':>11} {'change share %':>15}")
    for (t, d), (ev, mk, cin, ch) in acc.items():
        row = {
            "split": args.split,
            "images": len(names),
            "threshold": t,
            "dilation": d,
            "event_fraction": ev / pixels,
            "mask_fraction": mk / pixels,
            "change_coverage": cin / max(1.0, ch),
            "change_share_in_mask": cin / max(1.0, mk),
            "change_fraction": ch / pixels,
        }
        append_csv_row(out, row)
        print(f"{t:6.2f} {d:4d} {100 * ev / pixels:9.1f} {100 * mk / pixels:8.1f} "
              f"{100 * cin / max(1.0, ch):11.1f} {100 * cin / max(1.0, mk):15.1f}")
    print(f"true change pixels: {100 * acc[keys[0]][3] / pixels:.2f} % of all pixels")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
