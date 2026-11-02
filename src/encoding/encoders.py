from typing import Literal

import torch
import snntorch.spikegen as spikegen

from src.config import EncodingConfig

# Sentinel-2 band -> role, for spectral-index coding once OSCD is ingested.
SENTINEL2_BANDS = {
    "red": "B04",
    "green": "B03",
    "nir": "B08",
    "swir1": "B11",
}


def rate_encode(img: torch.Tensor, time_steps: int, gain: float = 1.0) -> torch.Tensor:
    """img: [B,C,H,W] in [0,1] -> [T,B,C,H,W] spikes in {0,1}."""
    return spikegen.rate(img, num_steps=time_steps, gain=gain)


def rate_encode_pair(
    img_t1: torch.Tensor, img_t2: torch.Tensor, time_steps: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rate-code both dates with shared random numbers, so a pixel with equal
    values fires identically in both trains and |S1-S2| has rate |x1-x2|
    (independent sampling would give x1+x2-2*x1*x2 on unchanged pixels)."""
    u = torch.rand((time_steps, *img_t1.shape), device=img_t1.device)
    return (u < img_t1).float(), (u < img_t2).float()


def multilevel_encode_pair(
    img_t1: torch.Tensor, img_t2: torch.Tensor, time_steps: int, levels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer spike counts in {0..levels}: floor(x * levels + u), so the mean over
    time is unbiased in x. The noise u is shared across dates as in rate_encode_pair."""
    u = torch.rand((time_steps, *img_t1.shape), device=img_t1.device)
    return (img_t1 * levels + u).floor(), (img_t2 * levels + u).floor()


def difference_encode(
    img_t1: torch.Tensor,
    img_t2: torch.Tensor,
    time_steps: int,
    threshold: float,
    gain: float = 1.0,
    reduce: Literal["max", "mean"] = "max",
) -> torch.Tensor:
    """img_t1, img_t2: [B,C,H,W] in [0,1] -> [T,B,2,H,W] spikes in {0,1}.

    Two event channels, ON (t2 brighter) and OFF (t2 darker). The colour channels
    are reduced to one signed value by the largest per-channel change ("max") or
    their mean ("mean"). P(spike) = min(1, gain * max(0, +-diff - threshold) / (1 - threshold)),
    so sub-threshold pixels never fire and the spike train is magnitude-modulated.
    """
    diff = img_t2 - img_t1
    if reduce == "max":
        on, off = diff.amax(dim=1, keepdim=True), (-diff).amax(dim=1, keepdim=True)
    else:
        on = diff.mean(dim=1, keepdim=True)
        off = -on
    prob = torch.cat([on, off], dim=1)
    prob = (gain * (prob - threshold).clamp(min=0) / max(1e-6, 1 - threshold)).clamp(max=1)
    return spikegen.rate(prob, num_steps=time_steps)


def compute_spectral_indices(
    bands: dict[str, torch.Tensor],
    indices: tuple[str, ...] = ("ndvi", "ndwi", "ndbi"),
    eps: float = 1e-6,
) -> torch.Tensor:
    """bands: {"red","nir","green","swir1"} -> [B, len(indices), H, W] each rescaled to [0,1].

    Requires multispectral input (e.g. OSCD/Sentinel-2); not usable on LEVIR-CD (RGB only).
    """
    out = []
    for idx in indices:
        if idx == "ndvi":
            num, den = bands["nir"] - bands["red"], bands["nir"] + bands["red"]
        elif idx == "ndwi":
            num, den = bands["green"] - bands["nir"], bands["green"] + bands["nir"]
        elif idx == "ndbi":
            num, den = bands["swir1"] - bands["nir"], bands["swir1"] + bands["nir"]
        else:
            raise ValueError(f"unknown spectral index {idx!r}")
        raw = num / (den + eps)
        out.append((raw + 1) / 2)
    return torch.cat(out, dim=1)


def encode_batch(
    img_t1: torch.Tensor, img_t2: torch.Tensor, cfg: EncodingConfig
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch on cfg.kind. Return shape signals the model family to use:
    tuple -> two-branch Siamese model, single Tensor -> single-stream model.
    """
    if cfg.kind == "rate":
        return rate_encode_pair(img_t1, img_t2, cfg.time_steps)
    if cfg.kind == "multilevel":
        return multilevel_encode_pair(img_t1, img_t2, cfg.time_steps, cfg.levels)
    if cfg.kind == "direct":
        return tuple(img.unsqueeze(0).expand(cfg.time_steps, *img.shape) for img in (img_t1, img_t2))
    if cfg.kind == "difference":
        return difference_encode(
            img_t1, img_t2, cfg.time_steps, cfg.diff_threshold, cfg.diff_gain, cfg.diff_reduce
        )
    if cfg.kind == "spectral":
        raise NotImplementedError(
            "spectral-index encoding needs multispectral bands (NIR/SWIR); "
            "not available for LEVIR-CD (RGB only) -- pending OSCD ingestion"
        )
    raise ValueError(f"unknown encoding kind {cfg.kind!r}")
