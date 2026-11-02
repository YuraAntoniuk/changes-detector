import pytest
import torch
import torch.nn as nn

from src.config import TrainConfig
from src.data.dataset import LEVIRCDDataset
from src.encoding.encoders import difference_encode, encode_batch, rate_encode
from src.losses import BCEDiceLoss
from src.metrics import OpCounter, RegionSpikeCounter, SegMetricsAccumulator
from src.models.blocks import IntegerLIF, PerStepNorm
from src.pipeline import build_model, enable_spike_tracking, forward_pass, spike_rate_penalty
from tests.conftest import IMAGE_SIZE, PATCH_SIZE


def test_rate_encode_is_binary_with_rate_tracking_intensity():
    img = torch.tensor([0.0, 0.5, 1.0]).view(1, 3, 1, 1).expand(1, 3, 20, 20)
    torch.manual_seed(0)
    spikes = rate_encode(img, time_steps=200)
    assert spikes.shape == (200, 1, 3, 20, 20)
    assert set(spikes.unique().tolist()) <= {0.0, 1.0}
    rates = spikes.mean(dim=(0, 1, 3, 4))
    assert rates[0] == 0 and rates[2] == 1 and abs(rates[1] - 0.5) < 0.02


def test_difference_encode_is_silent_where_nothing_changed():
    img1 = torch.rand(2, 3, 16, 16)
    img2 = img1.clone()
    img2[:, :, :8] = (img2[:, :, :8] + 0.6).clamp(max=1.0)
    spikes = difference_encode(img1, img2, time_steps=8, threshold=0.1)
    assert spikes.shape == (8, 2, 2, 16, 16)
    assert spikes[:, :, :, 8:].sum() == 0
    assert spikes[:, :, :, :8].sum() > 0


def test_difference_encode_separates_polarity_and_applies_gain():
    img1 = torch.full((1, 3, 8, 8), 0.5)
    img2 = img1.clone()
    img2[:, :, :4] = 1.0  # brighter: ON only
    img2[:, :, 4:] = 0.0  # darker: OFF only
    spikes = difference_encode(img1, img2, time_steps=8, threshold=0.1, gain=10.0)
    on, off = spikes[:, :, 0], spikes[:, :, 1]
    assert on[:, :, :4].mean() == 1 and off[:, :, :4].sum() == 0
    assert off[:, :, 4:].mean() == 1 and on[:, :, 4:].sum() == 0


def test_rate_pair_shares_randomness():
    img1 = torch.rand(2, 3, 32, 32)
    img2 = img1.clone()
    img2[:, :, 16:] = 1 - img2[:, :, 16:]
    s1, s2 = encode_batch(img1, img2, TrainConfig().encoding)
    assert (s1 != s2)[:, :, :, :16].sum() == 0, "unchanged pixels must fire identically"
    assert (s1 != s2)[:, :, :, 16:].sum() > 0


def test_spike_rate_penalty_is_differentiable_and_clears_state():
    cfg = TrainConfig()
    cfg.encoding.time_steps = 2
    model = build_model(cfg)
    enable_spike_tracking(model)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    forward_pass(model, img1, img2, cfg)
    penalty = spike_rate_penalty(model)
    assert 0 <= penalty.item() <= 1
    penalty.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert all(m.rate_steps == 0 for m in model.modules() if hasattr(m, "rate_steps"))


def test_silent_input_stays_silent_without_bias_and_bn():
    cfg = TrainConfig()
    cfg.encoding.kind = "difference"
    cfg.encoding.time_steps = 2
    cfg.model_cfg.bias = False
    cfg.model_cfg.use_bn = False
    model = build_model(cfg).eval()
    img = torch.rand(1, 3, 32, 32)
    with torch.no_grad():
        forward_pass(model, img, img, cfg)
    assert all(s == 0 for s, _ in model.spike_rate_report().values())


@pytest.mark.parametrize("encoding", ["rate", "difference"])
def test_per_step_batchnorm_gives_each_time_step_its_own_statistics(encoding):
    cfg = TrainConfig()
    cfg.encoding.kind = encoding
    cfg.encoding.time_steps = 3
    cfg.model_cfg.bn_per_step = True
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    forward_pass(model, img1, img2, cfg).sum().backward()
    per_step = [m for m in model.modules() if isinstance(m, PerStepNorm)]
    assert per_step and all(len(m.norms) == 3 for m in per_step)
    for m in per_step:
        assert all(n.num_batches_tracked > 0 and n.weight.grad is not None for n in m.norms)
    # membranes charge over time, so deep layers must not share one mean across steps
    means = [n.running_mean for n in per_step[-1].norms]
    assert not torch.equal(means[0], means[1])


def test_per_step_batchnorm_survives_gradient_checkpointing():
    cfg = TrainConfig()
    cfg.encoding.time_steps = 2
    cfg.model_cfg.bn_per_step = True
    cfg.use_checkpointing = True
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    forward_pass(model, img1, img2, cfg).sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("encoding", ["rate", "difference"])
def test_group_norm_gives_identical_output_in_train_and_eval(encoding):
    cfg = TrainConfig()
    cfg.encoding.kind = encoding
    cfg.encoding.time_steps = 3
    cfg.model_cfg.norm = "group"
    cfg.model_cfg.bn_per_step = True
    model = build_model(cfg)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    outs = []
    for train in (True, False):
        model.train(train)
        torch.manual_seed(0)
        with torch.no_grad():
            outs.append(forward_pass(model, img1, img2, cfg))
    assert torch.equal(outs[0], outs[1])


def test_integer_lif_rounds_clips_and_passes_gradient_inside_the_window():
    lif = IntegerLIF(beta=0.5, levels=4)
    cur = torch.tensor([-1.0, 0.4, 1.6, 9.0], requires_grad=True)
    spk, mem = lif(cur, lif.init_leaky())
    assert spk.tolist() == [0, 0, 2, 4]
    assert mem.detach().tolist() == pytest.approx([-1.0, 0.4, -0.4, 5.0])
    spk.sum().backward()
    assert cur.grad.tolist() == [0, 1, 1, 0]


@pytest.mark.parametrize("time_steps", [1, 2])
def test_integer_snn_on_direct_input_costs_macs_only_in_the_first_conv(time_steps):
    cfg = TrainConfig()
    cfg.encoding.kind = "direct"
    cfg.encoding.time_steps = time_steps
    cfg.model_cfg.neuron = "ilif"
    cfg.model_cfg.norm = "group"
    cfg.model_cfg.bn_per_step = True
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    forward_pass(model, img1, img2, cfg).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, img1, img2, cfg)
    ops.remove()
    assert ops.stats["encoder_stages.0.block.conv"]["mac"] > 0
    rest = {k: s for k, s in ops.stats.items() if k != "encoder_stages.0.block.conv"}
    assert all(s["mac"] == 0 for s in rest.values())
    assert sum(s["ac"] for s in rest.values()) > 0


def test_multilevel_encoding_is_unbiased_integer_and_shares_noise():
    cfg = TrainConfig().encoding
    cfg.kind = "multilevel"
    cfg.time_steps = 400
    cfg.levels = 4
    img = torch.tensor([0.0, 0.3, 1.0]).view(1, 3, 1, 1).expand(1, 3, 8, 8)
    s1, s2 = encode_batch(img, img.clone(), cfg)
    assert torch.equal(s1, s2)
    assert set(s1.unique().tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    means = s1.mean(dim=(0, 1, 3, 4))
    assert means[0] == 0 and means[2] == 4 and abs(means[1] - 1.2) < 0.05


@pytest.mark.parametrize("norm", ["group", "batch"])
def test_real_binary_spikes_reproduce_the_integer_network(norm):
    cfg = TrainConfig()
    cfg.encoding.kind = "multilevel"
    cfg.encoding.time_steps = 2
    cfg.model_cfg.neuron = "ilif"
    cfg.model_cfg.norm = norm
    cfg.model_cfg.bn_per_step = True
    model = build_model(cfg).eval()
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    outs = []
    for binary in (False, True):
        for m in model.modules():
            if hasattr(m, "binary_inference"):
                m.binary_inference = binary
        torch.manual_seed(0)
        with torch.no_grad():
            outs.append(forward_pass(model, img1, img2, cfg))
    assert torch.allclose(outs[0], outs[1], atol=1e-4)
    # every conv input of the spiking blocks is now 0/1
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, img1, img2, cfg)
    ops.remove()
    assert all(s["mac"] == 0 for s in ops.stats.values())


def test_op_counter_counts_integer_k_as_k_accumulates():
    conv = nn.Conv2d(1, 4, 3, padding=1)
    ops = OpCounter(conv)
    x = torch.zeros(1, 1, 4, 4)
    x[0, 0, 0, 0] = 3.0
    conv(x)
    ops.remove()
    assert ops.stats[""]["ac"] == 3 * 4 * 9
    assert ops.stats[""]["mac"] == 0


def test_bn_per_step_off_keeps_checkpoint_layout():
    keys = build_model(TrainConfig()).state_dict().keys()
    assert "encoder_stages.0.block.bn.weight" in keys


@pytest.mark.parametrize("encoding", ["rate", "difference"])
def test_membrane_readout_costs_macs_only_in_the_head(encoding):
    cfg = TrainConfig()
    cfg.encoding.kind = encoding
    cfg.encoding.time_steps = 2
    cfg.model_cfg.readout = "membrane"
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    forward_pass(model, img1, img2, cfg).sum().backward()
    assert all(p.grad is not None for p in model.parameters())
    model.eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, img1, img2, cfg)
    ops.remove()
    assert ops.stats["head"]["mac"] > 0
    assert all(s["mac"] == 0 for name, s in ops.stats.items() if name != "head")


def test_bn_scale_threshold_initialises_every_norm():
    cfg = TrainConfig()
    cfg.encoding.time_steps = 2
    cfg.model_cfg.lif_threshold = 2.0
    cfg.model_cfg.bn_per_step = True
    cfg.model_cfg.bn_scale_threshold = True
    norms = [m for m in build_model(cfg).modules() if isinstance(m, nn.BatchNorm2d)]
    assert norms and all((n.weight == 2.0).all() for n in norms)


def test_region_spike_counter_splits_by_mask():
    layer = nn.Identity()
    counter = RegionSpikeCounter([layer])
    mask = torch.zeros(1, 1, 4, 4)
    mask[:, :, :2] = 1
    counter.set_mask(mask)
    spk = torch.zeros(1, 2, 4, 4)
    spk[:, :, :2] = 1
    # the hook reads out[0], as SpikingConvBlock returns (spk, mem)
    counter._hook(layer, None, (spk, None))
    s = counter.summary(1)
    assert s["rate_changed"] == 1 and s["rate_unchanged"] == 0
    assert s["neuron_updates_per_sample"] == 32


def test_encode_batch_dispatch_and_spectral_guard():
    cfg = TrainConfig().encoding
    img = torch.rand(1, 3, 8, 8)
    assert isinstance(encode_batch(img, img, cfg), tuple)
    cfg.kind = "difference"
    assert isinstance(encode_batch(img, img, cfg), torch.Tensor)
    cfg.kind = "spectral"
    with pytest.raises(NotImplementedError):
        encode_batch(img, img, cfg)


@pytest.mark.parametrize("upsample", ["nearest", "transpose"])
@pytest.mark.parametrize("model_kind,encoding", [
    ("snn", "rate"), ("snn", "difference"), ("baseline", "rate"), ("baseline", "difference"),
])
def test_every_model_runs_forward_and_backward(model_kind, encoding, upsample):
    cfg = TrainConfig(model=model_kind)
    cfg.encoding.kind = encoding
    cfg.encoding.time_steps = 2
    cfg.model_cfg.upsample = upsample
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    label = (torch.rand(2, 1, 32, 32) > 0.9).float()
    logits = forward_pass(model, img1, img2, cfg)
    assert logits.shape == (2, 1, 32, 32)
    BCEDiceLoss()(logits, label).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_segmentation_metrics_on_known_counts():
    target = torch.tensor([1.0, 1.0, 0.0, 0.0]).view(1, 1, 2, 2)
    logits = torch.tensor([5.0, -5.0, 5.0, -5.0]).view(1, 1, 2, 2)  # 1 TP, 1 FN, 1 FP, 1 TN
    acc = SegMetricsAccumulator()
    acc.update(logits, target)
    m = acc.compute()
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["iou"] == pytest.approx(1 / 3)
    assert m["overall_accuracy"] == pytest.approx(0.5)


def test_op_counter_counts_spikes_as_accumulates_and_reals_as_macs():
    conv = nn.Conv2d(1, 4, 3, padding=1)
    ops = OpCounter(conv)
    x = torch.zeros(1, 1, 4, 4)
    x[0, 0, 0, :3] = 1.0  # 3 spikes
    x[0, 0, 1, 0] = 0.5  # 1 real value
    conv(x)
    ops.remove()
    s = ops.stats[""]
    fanout = 4 * 9  # out_channels * kernel area
    assert s["ac"] == 3 * fanout
    assert s["mac"] == 1 * fanout
    assert s["dense_macs"] == 16 * fanout


def test_dataset_tiles_eval_split_and_crops_train_split(levir_root):
    val = LEVIRCDDataset(levir_root, "val", patch_size=PATCH_SIZE)
    grid = IMAGE_SIZE // PATCH_SIZE
    assert len(val) == 2 * grid * grid
    img1, img2, label = val[0]
    assert img1.shape == img2.shape == (3, PATCH_SIZE, PATCH_SIZE)
    assert label.shape == (1, PATCH_SIZE, PATCH_SIZE)
    assert 0 <= img1.min() and img1.max() <= 1 and set(label.unique().tolist()) <= {0.0, 1.0}
    # the tiles of one image must hold exactly its label pixels (16x16 building)
    assert sum(val[i][2].sum().item() for i in range(grid * grid)) == 16 * 16

    train = LEVIRCDDataset(levir_root, "train", patch_size=PATCH_SIZE, train=True, crops_per_image=3)
    assert len(train) == 4 * 3
    assert train[0][0].shape == (3, PATCH_SIZE, PATCH_SIZE)


@pytest.mark.parametrize("encoding", ["rate", "difference"])
def test_snn_with_nearest_upsampling_is_driven_by_spikes_only(encoding):
    # every conv input must be binary: no multiply-accumulates anywhere
    cfg = TrainConfig(model="snn")
    cfg.encoding.kind = encoding
    cfg.encoding.time_steps = 2
    model = build_model(cfg).eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32), cfg)
    ops.remove()
    s = ops.summary(1, time_steps=2)
    assert s["mac_per_sample"] == 0
    assert s["energy_ratio_vs_ann"] < 1


def test_transpose_upsampling_feeds_real_values_to_the_decoder():
    cfg = TrainConfig(model="snn")
    cfg.encoding.time_steps = 2
    cfg.model_cfg.upsample = "transpose"
    model = build_model(cfg).eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32), cfg)
    ops.remove()
    assert all(ops.stats[f"decoder_stages.{i}.block.conv"]["mac"] > 0 for i in range(4))
