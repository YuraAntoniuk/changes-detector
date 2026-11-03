import pytest
import torch
import torch.nn as nn

from src.config import TrainConfig
from src.data.dataset import LEVIRCDDataset
from src.encoding.encoders import difference_encode, encode_batch, gated_probs, rate_encode, rate_encode_pair
from src.losses import BCEDiceLoss
from src.metrics import OpCounter, SegMetricsAccumulator
from src.pipeline import build_model, forward_pass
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
    assert spikes.shape == (8, 2, 1, 16, 16)
    assert spikes[:, :, :, 8:].sum() == 0
    assert spikes[:, :, :, :8].sum() > 0


def test_difference_encode_on_off_polarity():
    img1 = torch.full((1, 3, 8, 8), 0.5)
    img2 = img1.clone()
    img2[:, :, :4] = 1.0  # top half brighter
    img2[:, 0, 4:] = 0.0  # bottom half darker in channel 0 only
    spikes = difference_encode(img1, img2, time_steps=50, threshold=0.1, polarity=True, gain=5.0)
    assert spikes.shape == (50, 1, 6, 8, 8)
    on, off = spikes[:, :, :3], spikes[:, :, 3:]
    assert on[..., :4, :].mean() == 1 and on[..., 4:, :].sum() == 0
    assert off[:, :, 0, 4:].mean() == 1 and off[:, :, 1:].sum() == 0 and off[..., :4, :].sum() == 0


def test_shared_noise_rate_is_silent_on_unchanged_pixels():
    img1 = torch.rand(2, 3, 16, 16)
    img2 = img1.clone()
    img2[:, :, :4] = 1 - img2[:, :, :4]
    s1, s2 = rate_encode_pair(img1, img2, time_steps=16)
    assert s1.shape == s2.shape == (16, 2, 3, 16, 16)
    assert (s1 - s2)[..., 4:, :].abs().sum() == 0
    assert (s1 - s2)[..., :4, :].abs().sum() > 0
    # rate still tracks intensity
    s, _ = rate_encode_pair(torch.full((1, 1, 32, 32), 0.3), torch.zeros(1, 1, 32, 32), 400)
    assert abs(s.mean().item() - 0.3) < 0.01


def test_old_checkpoint_configs_keep_old_encodings(tmp_path):
    from src.pipeline import load_checkpoint

    cfg = TrainConfig(model="snn")
    cfg.encoding.kind = "difference"
    for k in ("polarity", "diff_gain", "shared_noise"):
        delattr(cfg.encoding, k)  # simulate a config pickled before these fields existed
    torch.save({"config": cfg}, tmp_path / "old.pt")
    loaded = load_checkpoint(tmp_path / "old.pt")["config"]
    assert loaded.encoding.polarity is False and loaded.encoding.shared_noise is False
    assert build_model(loaded).encoder_stages[0].block.conv.in_channels == 1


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
    ("ann_twin", "difference"), ("snn", "gated"), ("ann_twin", "gated"), ("snn", "direct"),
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


def test_ann_twin_mirrors_the_difference_snn():
    cfg = TrainConfig(model="snn")
    cfg.encoding.kind = "difference"
    snn = build_model(cfg)
    cfg.model = "ann_twin"
    ann = build_model(cfg)
    # identical layer structure and parameter count: only LIF vs ReLU differs
    assert sum(p.numel() for p in snn.parameters()) == sum(p.numel() for p in ann.parameters())
    img1 = torch.rand(1, 3, 32, 32)
    assert forward_pass(ann, img1, img1, cfg).shape == (1, 1, 32, 32)


def test_gated_encoding_is_silent_far_from_changes_and_shows_appearance_near_them():
    img1 = torch.full((1, 3, 32, 32), 0.4)
    img2 = img1.clone()
    img2[:, :, 10:14, 10:14] = 0.9  # a small new bright object
    probs = gated_probs(img1, img2, threshold=0.1, gain=4.0, dilation=2)
    assert probs.shape == (1, 12, 32, 32)
    assert probs[..., 20:, :].sum() == 0 and probs[..., :, 20:].sum() == 0  # far away: silent
    on, t1, t2 = probs[:, 0:3], probs[:, 6:9], probs[:, 9:12]
    assert on[..., 11, 11].min() > 0
    # appearance of both dates inside the object and in the 2-pixel ring, not beyond
    assert torch.allclose(t1[..., 9, 9], torch.tensor(0.4)) and torch.allclose(t2[..., 11, 11], torch.tensor(0.9))
    assert t1[..., 7, 11].sum() == 0  # 3 pixels away: outside the dilated mask
    spikes = encode_batch(img1, img2, TrainConfig(model="snn").encoding.__class__(kind="gated", time_steps=4))
    assert spikes.shape == (4, 1, 12, 32, 32)
    assert spikes[..., 20:, :].sum() == 0


def test_ilif_emits_clipped_integers_with_straight_through_gradient():
    from src.models.blocks import ILIF

    n = ILIF(beta=0.9, levels=4)
    u = torch.tensor([-1.0, 0.4, 0.6, 2.2, 3.7, 9.0], requires_grad=True)
    s, mem = n(u, n.init_leaky())
    assert s.tolist() == [0.0, 0.0, 1.0, 2.0, 4.0, 4.0]
    assert torch.allclose(mem, u - s)  # soft reset keeps the remainder
    s.sum().backward()
    assert u.grad.tolist() == [0.0, 1.0, 1.0, 1.0, 1.0, 0.0]


def test_ilif_siamese_model_trains_and_counts_integer_spikes_as_accumulates():
    cfg = TrainConfig(model="snn")
    cfg.encoding.kind = "direct"
    cfg.encoding.time_steps = 1
    cfg.model_cfg.neuron = "ilif"
    cfg.model_cfg.levels = 4
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    label = (torch.rand(2, 1, 32, 32) > 0.9).float()
    BCEDiceLoss()(forward_pass(model, img1, img2, cfg), label).backward()
    assert all(p.grad is not None for p in model.parameters())

    model.eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, img1, img2, cfg)
    ops.remove()
    eff = ops.summary(2, time_steps=1)
    first = [v for k, v in eff["per_layer"].items() if k.startswith("encoder_stages.0")][0]
    assert first["mac"] > 0 and first["ac"] == 0  # direct coding: raw pixels -> MACs only in layer 1
    deeper = [v for k, v in eff["per_layer"].items() if not k.startswith("encoder_stages.0") and k != "head"]
    assert sum(v["mac"] for v in deeper) == 0 and sum(v["ac"] for v in deeper) > 0


def test_op_counter_integer_input_counts_k_accumulates():
    conv = nn.Conv2d(1, 1, 1, bias=False)
    ops = OpCounter(conv)
    conv(torch.tensor([[[[0.0, 1.0], [3.0, 0.5]]]]))
    ops.remove()
    s = ops.stats[""]
    assert s["ac"] == 4 and s["mac"] == 1  # 1 + 3 accumulates, 0.5 is a MAC


def test_old_checkpoints_default_to_binary_lif(tmp_path):
    from src.pipeline import load_checkpoint

    cfg = TrainConfig(model="snn")
    for k in ("neuron", "levels"):
        delattr(cfg.model_cfg, k)
    torch.save({"config": cfg}, tmp_path / "old.pt")
    assert load_checkpoint(tmp_path / "old.pt")["config"].model_cfg.neuron == "lif"


def test_multilevel_encoding_is_integer_unbiased_and_silent_on_equal_pixels():
    from src.encoding.encoders import multilevel_encode_pair

    x = torch.tensor([0.0, 0.3, 0.55, 1.0]).view(1, 4, 1, 1).expand(1, 4, 50, 50).contiguous()
    torch.manual_seed(0)
    s1, s2 = multilevel_encode_pair(x, x, time_steps=200, levels=4)
    assert s1.shape == (200, 1, 4, 50, 50)
    assert set(s1.unique().tolist()) <= {0.0, 1.0, 2.0, 3.0, 4.0}
    assert torch.equal(s1, s2)  # shared noise: unchanged pixels give no difference
    means = s1.mean(dim=(0, 1, 3, 4)) / 4
    assert torch.allclose(means, x[0, :, 0, 0], atol=0.01)
    assert s1[:, :, 0].max() == 0 and s1[:, :, 3].min() == 4  # 0 and 1 are exact


def test_multilevel_siamese_ilif_has_no_macs_at_all():
    cfg = TrainConfig(model="snn")
    cfg.encoding.kind = "multilevel"
    cfg.encoding.time_steps = 1
    cfg.encoding.input_levels = 4
    cfg.model_cfg.neuron = "ilif"
    cfg.model_cfg.levels = 4
    model = build_model(cfg)
    img1, img2 = torch.rand(2, 2, 3, 32, 32)
    label = (torch.rand(2, 1, 32, 32) > 0.9).float()
    BCEDiceLoss()(forward_pass(model, img1, img2, cfg), label).backward()
    assert all(p.grad is not None for p in model.parameters())

    model.eval()
    ops = OpCounter(model)
    with torch.no_grad():
        forward_pass(model, img1, img2, cfg)
    ops.remove()
    eff = ops.summary(2, time_steps=1)
    first = [v for k, v in eff["per_layer"].items() if k.startswith("encoder_stages.0")][0]
    assert first["ac"] > 0 and first["mac"] == 0  # integer input spikes -> accumulates in layer 1
    print({k: v["mac"] for k, v in eff["per_layer"].items() if v["mac"]})
    assert eff["mac_per_sample"] == 0
