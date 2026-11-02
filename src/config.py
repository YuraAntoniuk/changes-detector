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
    # "rate" | "multilevel" | "difference" | "direct" (raw pixels each step: first conv costs MACs) | "spectral" (spectral needs multispectral bands, not available for LEVIR-CD)
    kind: str = "rate"
    time_steps: int = 8
    levels: int = 4  # largest input spike count per step, used by "multilevel" encoding
    # threshold on normalized (0-1) absolute pixel difference, used by "difference" encoding
    diff_threshold: float = 0.1
    diff_gain: float = 1.0  # gamma of the ON/OFF spike probability
    diff_reduce: str = "max"  # "max" | "mean": how RGB differences become one signed value


@dataclass
class ModelConfig:
    channels: tuple[int, ...] = (16, 32, 64, 128)
    bottleneck: int = 256
    beta: float = 0.9  # LIF membrane decay (SNN models only)
    lif_threshold: float = 1.0  # higher: fewer spikes (SNN models only)
    # bias=False and use_bn=False let a neuron with no input spikes stay silent (SNN models only)
    bias: bool = True
    use_bn: bool = True
    neuron: str = "lif"  # "lif" (binary spikes) | "ilif" (integer spikes, see IntegerLIF) (SNN models only)
    spike_levels: int = 4  # D, the largest integer an "ilif" neuron emits
    norm: str = "batch"  # "batch" | "group": group needs no batch statistics at eval (SNN models only)
    bn_per_step: bool = False  # separate norm for each time step, see PerStepNorm (SNN models only)
    spike_slope: float = 25.0  # fast-sigmoid surrogate slope; lower: wider gradient (SNN models only)
    bn_scale_threshold: bool = False  # tdBN: BatchNorm weight starts at the LIF threshold (SNN models only)
    # head input: "spike" keeps the whole model on accumulates; "membrane" reads
    # the last decoder layer's real-valued potential at a small MAC cost (SNN models only)
    readout: str = "spike"
    fusion_mode: str = "absdiff"  # "absdiff" | "concat" | "both" -- see FeatureFusion
    # decoder upsampling: "nearest" keeps spike maps binary, so every SNN decoder
    # conv is driven by spikes (accumulates only); "transpose" (learnable
    # ConvTranspose2d) emits real values that cost a full MAC at every time step
    upsample: str = "nearest"


@dataclass
class TrainConfig:
    # "baseline" | "snn"
    model: str = "snn"
    batch_size: int = 4
    epochs: int = 30
    lr: float = 1e-3
    min_lr: float = 1e-5  # cosine annealing floor
    change_class_weight: float = 3.0
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    spike_reg: float = 0.0  # lambda of the spike-rate penalty added to the loss (SNN models only)
    seed: int = 0
    run_name: str = ""
    max_steps_per_epoch: int = 0  # 0 = full epoch
    # per-time-step gradient checkpointing escape hatch if VRAM is tight; see PROJECT_PLAN.md section 3
    use_checkpointing: bool = False
    data: DataConfig = field(default_factory=DataConfig)
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
