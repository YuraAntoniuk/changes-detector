from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"

LEVIR_CD_DIR = DATA_DIR / "levir-cd"


@dataclass
class DataConfig:
    # str, not Path: the config is pickled into every checkpoint, and a pickled
    # WindowsPath/PosixPath cannot be unpickled on the other OS
    root: str = str(LEVIR_CD_DIR)
    # 128 keeps a 4-level spiking Siamese U-Net (T=8) within ~6GB VRAM;
    # bump to 256 only on a bigger GPU (see PROJECT_PLAN.md section 3).
    patch_size: int = 128
    # random training crops drawn from each 1024px image per epoch
    # (16 x 128^2 = 1/4 of the scene area per epoch)
    crops_per_image: int = 16
    num_workers: int = 2


@dataclass
class EncodingConfig:
    # "rate" | "direct" | "multilevel" | "difference" | "gated" | "spectral"
    #   direct:   both images fed unchanged at every time step; the first
    #             spiking layer turns them into spikes (MACs only in that layer)
    #   multilevel: integer input spikes floor(x * input_levels + u) in
    #             0..input_levels with noise u shared by both dates; every
    #             layer, the first included, then receives spikes (no MACs)
    #   gated:    ON/OFF events + appearance of both dates inside the dilated
    #             event mask (event-gated appearance coding, 12 channels)
    #   spectral: needs multispectral bands, not available for LEVIR-CD
    kind: str = "rate"
    time_steps: int = 8
    # "multilevel": largest input spike count per step
    input_levels: int = 4
    # threshold on normalized (0-1) absolute pixel difference, used by "difference" encoding
    diff_threshold: float = 0.1
    # "difference": separate ON (brighter) and OFF (darker) spike channels per
    # input channel (2C channels, thesis eq. 2.5); False = old single-channel
    # magnitude encoding
    polarity: bool = True
    # "difference": gain gamma in eq. 2.5, spike probability = min(1, gamma * scaled change).
    # gamma = 1 left real changes too sparse to learn from (run E3_snn_onoff, 01.11):
    # a 0.3 brightness change fired on only ~22 % of time steps.
    diff_gain: float = 4.0
    # "rate": both dates share the same random numbers, so an unchanged pixel
    # produces identical spike trains in t1 and t2 and |S1 - S2| = 0 there;
    # False = independent noise (old behaviour, |S1 - S2| fires on unchanged pixels)
    shared_noise: bool = True
    # "gated": the event mask is grown by this many pixels in every direction
    mask_dilation: int = 3


@dataclass
class ModelConfig:
    channels: tuple[int, ...] = (16, 32, 64, 128)
    bottleneck: int = 256
    beta: float = 0.9  # LIF membrane decay (SNN models only)
    fusion_mode: str = "absdiff"  # "absdiff" | "concat" | "both" -- see FeatureFusion
    # decoder upsampling: "nearest" keeps spike maps binary, so every SNN decoder
    # conv is driven by spikes (accumulates only); "transpose" (learnable
    # ConvTranspose2d) emits real values that cost a full MAC at every time step
    upsample: str = "nearest"
    # spiking neuron: "lif" = binary spikes (snnTorch Leaky, fast-sigmoid surrogate);
    # "ilif" = integer spikes 0..levels (I-LIF, SpikeYOLO), usually with T=1
    neuron: str = "lif"
    levels: int = 4  # D, maximum integer spike of I-LIF (= virtual time steps at inference)


@dataclass
class TrainConfig:
    # "baseline": FC-Siam-diff / FC-EF CNN on raw pixels
    # "snn":      spiking U-Net (Siamese for "rate", single-stream for "difference")
    # "ann_twin": non-spiking single-stream U-Net with the same structure as the
    #             "difference" SNN, fed with the ON/OFF probability map (the
    #             expected spike rate of the SNN input); isolates the effect of
    #             spiking from the effect of the difference encoding
    model: str = "snn"
    batch_size: int = 4
    # maximum number of epochs; with scheduler="plateau" training usually stops
    # earlier by the early-stopping rule below
    epochs: int = 100
    lr: float = 1e-3
    min_lr: float = 1e-5  # lower bound of the learning rate for both schedulers
    # "plateau": keep lr while val F1 improves, halve it after `lr_patience` epochs
    #            without improvement, stop after `patience` epochs without improvement
    #            (Prechelt 1998; Goodfellow et al. 2016, sec. 7.8)
    # "cosine":  cosine annealing over exactly `epochs` epochs, no early stopping
    scheduler: str = "plateau"
    patience: int = 15  # early stopping: epochs without val-F1 improvement
    lr_patience: int = 5  # lr reduction: epochs without val-F1 improvement
    lr_factor: float = 0.5
    min_delta: float = 0.005  # smaller val-F1 gains count as "no improvement"
    change_class_weight: float = 3.0
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    seed: int = 0
    run_name: str = ""
    max_steps_per_epoch: int = 0  # 0 = full epoch
    # per-time-step gradient checkpointing escape hatch if VRAM is tight; see PROJECT_PLAN.md section 3
    use_checkpointing: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
