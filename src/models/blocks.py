from typing import Literal

import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, use_bn: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch) if use_bn else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


def _make_norm(kind: str, num_features: int) -> nn.Module:
    if kind == "batch":
        return nn.BatchNorm2d(num_features)
    if kind == "group":
        # per-sample statistics: train and eval modes compute the same function
        return nn.GroupNorm(8, num_features)
    raise ValueError(f"unknown norm {kind!r}")


class PerStepNorm(nn.Module):
    """One norm per time step (BNTT, Kim & Panda 2021): layer activity grows
    over the first steps as membranes charge, so statistics shared across T fit
    no single step. The owning model sets `step` before each time step.
    """

    def __init__(self, kind: str, num_features: int, time_steps: int):
        super().__init__()
        self.norms = nn.ModuleList(_make_norm(kind, num_features) for _ in range(time_steps))
        self.step = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norms[self.step](x)


class IntegerLIF(nn.Module):
    """I-LIF (Luo et al. 2024, SpikeYOLO): emits clip(round(mem), 0, levels).

    An output of k stands for k binary spikes over `levels` virtual time steps
    at inference, so it costs k accumulates per synapse (see OpCounter). The
    clamp alone carries the gradient: a rectangular window over [0, levels].
    """

    def __init__(self, beta: float, levels: int):
        super().__init__()
        self.beta = beta
        self.levels = levels

    def init_leaky(self) -> torch.Tensor:
        return torch.zeros(())

    def forward(self, cur: torch.Tensor, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mem = self.beta * mem + cur
        clipped = mem.clamp(0, self.levels)
        spk = clipped + (clipped.round() - clipped).detach()
        return spk, mem - spk.detach()


class SpikingConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        beta: float = 0.9,
        use_bn: bool = True,
        spike_grad=None,
        threshold: float = 1.0,
        bias: bool = True,
        bn_steps: int = 1,
        spike_slope: float = 25.0,
        bn_scale_threshold: bool = False,
        norm: str = "batch",
        neuron: str = "lif",
        spike_levels: int = 4,
    ):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=bias)
        if not use_bn:
            self.bn = nn.Identity()
        elif bn_steps > 1:
            self.bn = PerStepNorm(norm, out_ch, bn_steps)
        else:
            self.bn = _make_norm(norm, out_ch)
        if bn_scale_threshold:
            # tdBN (Zheng et al. 2021): start the current's std at the LIF threshold
            for m in self.bn.modules():
                if isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, threshold)
        if neuron == "ilif":
            self.lif = IntegerLIF(beta, spike_levels)
        else:
            self.lif = snn.Leaky(
                beta=beta,
                threshold=threshold,
                spike_grad=spike_grad or surrogate.fast_sigmoid(slope=spike_slope),
                init_hidden=False,
            )
        # differentiable spike rate for the regularizer, see spike_rate_penalty
        self.track_rate = False
        self.rate_sum, self.rate_steps = 0.0, 0
        # integer inputs arrive as real binary spikes over virtual steps, see _binary_current
        self.binary_inference = False
        # float64: at float32 small increments vanish once the totals reach ~1e9
        self.register_buffer("spike_count", torch.zeros((), dtype=torch.float64))
        self.register_buffer("neuron_count", torch.zeros((), dtype=torch.float64))

    def init_mem(self) -> torch.Tensor:
        return self.lif.init_leaky()

    def _binary_current(self, x: torch.Tensor) -> torch.Tensor:
        """Integer spike counts unrolled into 0/1 frames, one conv per virtual
        step (SpikeYOLO, eqs. 12-15). The bias applies once, as in one real step."""
        levels = self.lif.levels
        cur = sum(self.conv((x >= d).float()) for d in range(1, levels + 1))
        if self.conv.bias is not None:
            cur = cur - (levels - 1) * self.conv.bias.view(1, -1, 1, 1)
        return cur

    def forward(self, x: torch.Tensor, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cur = self._binary_current(x) if self.binary_inference else self.conv(x)
        cur = self.bn(cur)
        spk, mem = self.lif(cur, mem)
        if self.track_rate and self.training:
            self.rate_sum = self.rate_sum + spk.mean()
            self.rate_steps += 1
        # eval-only: keeps training fast and avoids double counting when
        # gradient checkpointing recomputes a time step
        if not self.training:
            self.spike_count += spk.sum().detach()
            self.neuron_count += spk.numel()
        return spk, mem

    def reset_spike_stats(self) -> None:
        self.spike_count.zero_()
        self.neuron_count.zero_()


class EncoderStage(nn.Module):
    """One U-Net downsampling level: block followed by 2x2 maxpool.

    Works with either `ConvBlock` (baseline, no `mem`) or `SpikingConvBlock`
    (SNN, explicit `mem` threading) via the `spiking` flag.
    """

    def __init__(self, block: nn.Module, spiking: bool):
        super().__init__()
        self.block = block
        self.spiking = spiking
        self.pool = nn.MaxPool2d(2)

    def forward(self, x, mem=None):
        if self.spiking:
            skip, mem = self.block(x, mem)
            return skip, self.pool(skip), mem
        skip = self.block(x)
        return skip, self.pool(skip), None


class DecoderStage(nn.Module):
    """One U-Net upsampling level: upsample, concat skip, then block.

    upsample="nearest" repeats each value 2x2, so a binary spike map stays
    binary; "transpose" is a learnable ConvTranspose2d with real-valued output.
    """

    def __init__(
        self,
        in_ch: int,
        skip_ch: int,
        out_ch: int,
        block_factory,
        spiking: bool,
        upsample: Literal["nearest", "transpose"] = "nearest",
    ):
        super().__init__()
        self.spiking = spiking
        if upsample == "nearest":
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
        elif upsample == "transpose":
            self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)
        else:
            raise ValueError(f"unknown upsample mode {upsample!r}")
        self.block = block_factory(in_ch + skip_ch, out_ch)

    def forward(self, x, skip, mem=None):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        if self.spiking:
            return self.block(x, mem)
        return self.block(x), None


def build_encoder(in_ch: int, channels: tuple[int, ...], bottleneck: int, block_factory, spiking: bool):
    stages = nn.ModuleList()
    prev = in_ch
    for ch in channels:
        stages.append(EncoderStage(block_factory(prev, ch), spiking))
        prev = ch
    bottleneck_block = block_factory(prev, bottleneck)
    return stages, bottleneck_block


def build_decoder(
    channels: tuple[int, ...],
    skip_channels: tuple[int, ...],
    decoder_in_ch: int,
    block_factory,
    spiking: bool,
    upsample: str = "nearest",
):
    stages = nn.ModuleList()
    prev = decoder_in_ch
    for ch, skip_ch in zip(reversed(channels), reversed(skip_channels)):
        stages.append(DecoderStage(prev, skip_ch, ch, block_factory, spiking, upsample))
        prev = ch
    return stages


class FeatureFusion(nn.Module):
    def __init__(self, mode: Literal["absdiff", "concat", "both"] = "absdiff"):
        super().__init__()
        self.mode = mode

    def forward(self, s1: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
        if self.mode == "absdiff":
            return (s1 - s2).abs()
        if self.mode == "concat":
            return torch.cat([s1, s2], dim=1)
        return torch.cat([s1, s2, (s1 - s2).abs()], dim=1)

    def out_channels(self, in_channels: int) -> int:
        if self.mode == "absdiff":
            return in_channels
        if self.mode == "concat":
            return 2 * in_channels
        return 3 * in_channels
