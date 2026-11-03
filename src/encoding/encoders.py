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
    """Rate coding of both dates with shared random numbers.

    img_t1, img_t2: [B,C,H,W] in [0,1] -> two [T,B,C,H,W] spike trains.
    A spike is emitted where u < x for one uniform draw u per pixel, channel and
    step, used for both dates: equal pixels give identical trains, so the
    Siamese difference |S1 - S2| is silent on unchanged pixels.
    """
    u = torch.rand((time_steps, *img_t1.shape), device=img_t1.device, dtype=img_t1.dtype)
    return (u < img_t1).to(img_t1.dtype), (u < img_t2).to(img_t2.dtype)


def multilevel_encode_pair(
    img_t1: torch.Tensor, img_t2: torch.Tensor, time_steps: int, levels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Integer input spikes: [B,C,H,W] in [0,1] -> two [T,B,C,H,W] tensors in {0..levels}.

    S = floor(x * levels + u) with one uniform u per pixel, channel and step,
    shared by both dates (as in rate_encode_pair): the mean of S over the noise
    is exactly x * levels, and equal pixels give equal spikes, so |S1 - S2| is
    silent on unchanged pixels. An integer k is sent as k binary spikes over
    `levels` virtual steps, like an I-LIF output, so the first convolution
    also performs accumulates only.
    """
    u = torch.rand((time_steps, *img_t1.shape), device=img_t1.device, dtype=img_t1.dtype)
    return tuple(torch.floor(img * levels + u).clamp(0, levels) for img in (img_t1, img_t2))


def difference_probs(
    img_t1: torch.Tensor, img_t2: torch.Tensor, threshold: float, gain: float = 1.0
) -> torch.Tensor:
    """ON/OFF spike probabilities of thesis eq. 2.5: [B,C,H,W] x2 -> [B,2C,H,W] in [0,1].

    ON channels: brighter in t2, OFF channels: darker in t2. This is also the
    expected per-step spike rate of the difference encoding, so the ANN twin of
    the event-coded SNN (model "ann_twin") receives exactly this map.
    """
    diff = img_t2 - img_t1
    on = (diff - threshold).clamp(min=0) / max(1e-6, 1 - threshold)
    off = (-diff - threshold).clamp(min=0) / max(1e-6, 1 - threshold)
    return (gain * torch.cat([on, off], dim=1)).clamp(max=1.0)


def difference_encode(
    img_t1: torch.Tensor,
    img_t2: torch.Tensor,
    time_steps: int,
    threshold: float,
    reduce: Literal["max", "mean"] = "max",
    polarity: bool = False,
    gain: float = 1.0,
) -> torch.Tensor:
    """img_t1, img_t2: [B,C,H,W] in [0,1] -> spikes in {0,1}.

    polarity=True  (thesis eq. 2.5): [T,B,2C,H,W], ON channels for t2 > t1 and
                   OFF channels for t2 < t1, per input channel.
    polarity=False (old): [T,B,1,H,W], single stream from max/mean |t2-t1|.

    The change above `threshold` is rescaled to [0,1], multiplied by `gain`,
    clipped to 1 and rate-coded, so sub-threshold pixels never fire while
    above-threshold pixels get a magnitude-modulated spike train.
    """
    if polarity:
        return spikegen.rate(difference_probs(img_t1, img_t2, threshold, gain), num_steps=time_steps)

    diff = (img_t2 - img_t1).abs()
    mag = diff.amax(dim=1, keepdim=True) if reduce == "max" else diff.mean(dim=1, keepdim=True)
    mag = (mag - threshold).clamp(min=0) / max(1e-6, 1 - threshold)
    return spikegen.rate(mag, num_steps=time_steps)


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


def event_mask(on_off: torch.Tensor, dilation: int) -> torch.Tensor:
    """[B,2C,H,W] ON/OFF probabilities -> [B,1,H,W] binary mask of pixels that
    have an event in any channel, grown by `dilation` pixels in every direction
    (max-pooling with a (2d+1)x(2d+1) window) so object edges and the immediate
    surroundings of a change are included."""
    m = (on_off.amax(dim=1, keepdim=True) > 0).to(on_off.dtype)
    if dilation > 0:
        m = torch.nn.functional.max_pool2d(m, kernel_size=2 * dilation + 1, stride=1, padding=dilation)
    return m


def gated_probs(
    img_t1: torch.Tensor, img_t2: torch.Tensor, threshold: float, gain: float, dilation: int
) -> torch.Tensor:
    """Event-gated appearance: [B,C,H,W] x2 -> [B,4C,H,W] in [0,1].

    Channels: ON/OFF events (2C, eq. 2.5) + appearance of t1 (C) + appearance
    of t2 (C), the appearance channels kept only inside the dilated event mask.
    Pixels far from any change are exactly zero in all channels, so they emit
    no spikes; inside the mask the network sees what was there before and what
    is there now, which the event channels alone do not tell.
    """
    on_off = difference_probs(img_t1, img_t2, threshold, gain)
    m = event_mask(on_off, dilation)
    return torch.cat([on_off, img_t1 * m, img_t2 * m], dim=1)


def encode_batch(
    img_t1: torch.Tensor, img_t2: torch.Tensor, cfg: EncodingConfig
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch on cfg.kind. Return shape signals the model family to use:
    tuple -> two-branch Siamese model, single Tensor -> single-stream model.
    """
    if cfg.kind == "direct":
        t = cfg.time_steps
        return img_t1.unsqueeze(0).expand(t, *img_t1.shape), img_t2.unsqueeze(0).expand(t, *img_t2.shape)
    if cfg.kind == "multilevel":
        return multilevel_encode_pair(img_t1, img_t2, cfg.time_steps, cfg.input_levels)
    if cfg.kind == "rate":
        if cfg.shared_noise:
            return rate_encode_pair(img_t1, img_t2, cfg.time_steps)
        return rate_encode(img_t1, cfg.time_steps), rate_encode(img_t2, cfg.time_steps)
    if cfg.kind == "difference":
        return difference_encode(
            img_t1, img_t2, cfg.time_steps, cfg.diff_threshold,
            polarity=cfg.polarity, gain=cfg.diff_gain,
        )
    if cfg.kind == "gated":
        probs = gated_probs(img_t1, img_t2, cfg.diff_threshold, cfg.diff_gain, cfg.mask_dilation)
        return spikegen.rate(probs, num_steps=cfg.time_steps)
    if cfg.kind == "spectral":
        raise NotImplementedError(
            "spectral-index encoding needs multispectral bands (NIR/SWIR); "
            "not available for LEVIR-CD (RGB only) -- pending OSCD ingestion"
        )
    raise ValueError(f"unknown encoding kind {cfg.kind!r}")
