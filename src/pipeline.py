import pathlib
import pickle
import types
from pathlib import Path

import torch

from src.config import TrainConfig
from src.encoding.encoders import difference_probs, encode_batch, gated_probs
from src.models.baseline_cnn import FCEF, FCSiamDiff, SingleStreamUNet
from src.models.snn_unet import SiameseSpikingUNet, SpikingUNet

# encoding.kind -> (siamese model builder, single-stream model builder)
_MODEL_BUILDERS = {
    "snn": (SiameseSpikingUNet, SpikingUNet),
    "baseline": (FCSiamDiff, FCEF),
}


def _single_stream_in_ch(cfg: TrainConfig) -> int:
    """Input channels of the single-stream models for 3-band (RGB) images."""
    if cfg.encoding.kind == "gated":
        return 12  # ON/OFF (6) + gated t1 (3) + gated t2 (3)
    return 6 if cfg.encoding.polarity else 1


def build_model(cfg: TrainConfig) -> torch.nn.Module:
    mc = cfg.model_cfg
    if cfg.model == "ann_twin":
        return SingleStreamUNet(
            in_ch=_single_stream_in_ch(cfg),
            channels=mc.channels, bottleneck=mc.bottleneck, upsample=mc.upsample,
        )
    siamese_cls, single_stream_cls = _MODEL_BUILDERS[cfg.model]
    kwargs = {"channels": mc.channels, "bottleneck": mc.bottleneck, "upsample": mc.upsample}
    if cfg.model == "snn":
        kwargs["beta"] = mc.beta
        kwargs["use_checkpointing"] = cfg.use_checkpointing
        kwargs["neuron"] = mc.neuron
        kwargs["levels"] = mc.levels
    if cfg.encoding.kind in ("difference", "gated"):
        if cfg.model == "snn":
            kwargs["in_ch"] = _single_stream_in_ch(cfg)
        elif cfg.encoding.kind == "gated":
            raise ValueError("gated encoding is for --model snn or ann_twin")
        return single_stream_cls(**kwargs)
    return siamese_cls(fusion_mode=mc.fusion_mode, **kwargs)


def forward_pass(model: torch.nn.Module, img1: torch.Tensor, img2: torch.Tensor, cfg: TrainConfig):
    # Only the SNN models consume spike-encoded input; the ANN baselines
    # (FCSiamDiff / FCEF) always take raw pixel tensors directly.
    if cfg.model == "ann_twin":
        e = cfg.encoding
        if e.kind == "gated":
            return model(gated_probs(img1, img2, e.diff_threshold, e.diff_gain, e.mask_dilation))
        if not e.polarity:
            raise ValueError("ann_twin needs ON/OFF polarity")
        return model(difference_probs(img1, img2, e.diff_threshold, e.diff_gain))
    if cfg.model != "snn":
        return model(img1, img2)
    encoded = encode_batch(img1, img2, cfg.encoding)
    if isinstance(encoded, tuple):
        return model(*encoded)
    return model(encoded)


class _PortableUnpickler(pickle.Unpickler):
    # Checkpoints written before DataConfig.root became a str hold a concrete
    # WindowsPath/PosixPath, which only unpickles on the OS that wrote it.
    # The pure variants load anywhere; load_checkpoint turns them into str.
    def find_class(self, module, name):
        if module.startswith("pathlib") and name in ("WindowsPath", "PosixPath"):
            return getattr(pathlib, "Pure" + name)
        return super().find_class(module, name)


_portable_pickle = types.SimpleNamespace(
    Unpickler=_PortableUnpickler, load=lambda f, **kw: _PortableUnpickler(f, **kw).load(), __name__="pickle"
)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    """torch.load for our own checkpoints (full pickle, trusted files only),
    readable regardless of which OS wrote them."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False, pickle_module=_portable_pickle)
    cfg = ckpt.get("config")
    if cfg is not None:
        cfg.data.root = str(cfg.data.root)
        # checkpoints from before ModelConfig.upsample existed were trained with
        # transposed-conv upsampling; without this they would pick up the new
        # class default and no longer match their weights
        if "upsample" not in vars(cfg.model_cfg):
            cfg.model_cfg.upsample = "transpose"
        # checkpoints from before these options existed used the old encodings
        enc = vars(cfg.encoding)
        enc.setdefault("polarity", False)
        enc.setdefault("diff_gain", 1.0)
        enc.setdefault("shared_noise", False)
        enc.setdefault("mask_dilation", 3)
        enc.setdefault("input_levels", 4)
        mcfg = vars(cfg.model_cfg)
        mcfg.setdefault("neuron", "lif")
        mcfg.setdefault("levels", 4)
        # checkpoints from before early stopping existed used cosine annealing
        if "scheduler" not in vars(cfg):
            cfg.scheduler = "cosine"
            cfg.patience, cfg.lr_patience, cfg.lr_factor, cfg.min_delta = 15, 5, 0.5, 0.005
    return ckpt
