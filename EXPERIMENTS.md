# Experiments

Every experiment has its own one-click script, run name, checkpoint folder and
results folder, so any of them can be re-run or re-evaluated at any time
without touching the others.

| Exp | Script | Run name | Model | Encoding | T | Role |
|---|---|---|---|---|---|---|
| E1 | `run_E1.bat` | `E1_baseline_es` | FC-Siam-diff (CNN), ReLU | raw pixels | – | ANN twin of E2/E6/E7: accuracy and dense MACs (done: test F1 0.785) |
| E2 | `run_E2.bat` | `E2_snn_lif_direct_T4` | Siamese spiking U-Net, binary LIF | direct | 4 | classic SNN baseline |
| E6 | `run_E6.bat` | `E6_snn_ilif_D4` | Siamese spiking U-Net, integer spikes I-LIF, D = 4 | direct | 1 | proposed method |
| E7 | `run_E7.bat` | `E7_snn_ilif_D2` | as E6, D = 2 | direct | 1 | accuracy vs. operations trade-off |
| E8 | `run_E8.bat` | `E8_snn_ilif_D1` | as E6, D = 1 (binary spikes) | direct | 1 | D = 1/2/4 curve; cheap stand-in for E2 (done: test F1 0.636, energy 0.07 of E1; val F1 unstable, best epoch 6) |
| E6-cos50 | `run_E6_cos50.bat` | `E6_snn_ilif_D4_cos50` | E6 with cosine schedule, fixed 50 epochs | direct | 1 | pair for `E1_baseline_50ep` (F1 0.801): sensitivity to the training schedule (done: test F1 0.785 vs E1 0.801; all runs: E1 mean 0.789, E6 mean 0.798 - same level) |
| E9 | `run_E9.bat` | `E9_snn_ilif_D4_multilevel` | as E6, input spikes floor(4x + u) with shared noise | multilevel | 1 | fully spiking variant (no MACs at all): price of dropping raw-pixel input |
| seeds | `run_E1_seed1.bat`, `run_E6_seed1.bat` | `*_seed1` | E1 / E6 with `--seed 1` | | | run-to-run spread (done: E1 0.783 ± 0.004, E6 0.804 ± 0.005) |

I-LIF (Luo et al., SpikeYOLO, ECCV 2024): during training a neuron outputs
an integer 0..D (straight-through gradient); on spike-driven hardware an
integer k is sent as k binary spikes over D virtual steps, so every layer after
the first performs only accumulates. OpCounter counts an integer input k as k
accumulates. With direct coding the first layer receives raw pixels and is the
only one with MACs.

Abandoned directions (kept for the thesis as justification):

| Exp | Run name | Result | Why abandoned |
|---|---|---|---|
| E3 (γ = 1) | `E3_snn_onoff` | val F1 ≈ 0 after 5 epochs | too few spikes for real changes |
| E3-ANN | `E3_ann_twin_g4` | val F1 ≈ 0.62 | ON/OFF pixel events lose what changed (~17 pp below E1) |
| E5 (gated) | not run | – | `run_density.bat`: at θ = 0.1 events cover 74 % of pixels, the dilated mask 98 %; changed pixels are 4.2 %; event pixels are only 4.4–6.8 % true changes, so pixel events are neither sparse nor informative on LEVIR-CD |

Common settings (all experiments): LEVIR-CD, 128×128 patches, 16 random crops
per image per epoch, batch 4, Adam 1e-3, BCE + Dice (change weight 3),
early stopping (lr ×0.5 after 5 epochs without val-F1 gain ≥ 0.005, stop after
15, max 100 epochs), seed 0, `--num-workers 0`. Test model = `best.pt`
(best validation F1); test metrics averaged over seeds 0, 1, 2.

## Where things are

| What | Path |
|---|---|
| model weights | `checkpoints/<run>/best.pt`, `last.pt` |
| per-epoch log | `results/<run>/train_log.csv` |
| why/when training stopped | `results/<run>/train_summary.json` |
| test / train metrics, spike rates, operation counts | `results/<run>/eval_test.json`, `eval_train.json` |
| all runs in one table | `results/summary.csv` |
| hardware and versions | `results/<run>/env.json` |

## Going back to an experiment

- **Re-evaluate only** (e.g. after a change to `evaluate.py`): run the script
  again. A finished run is not retrained; only evaluation is repeated and a new
  row is added to `results/summary.csv`.
- **Retrain from scratch:** rename or delete `checkpoints/<run>/` (and
  `results/<run>/`), then run the script.
- **Continue an interrupted run:** run the script again; it resumes from
  `checkpoints/<run>/last.pt`.
- **Second seed** (to measure run-to-run spread): copy the script, change
  `RUN=` to e.g. `E1_baseline_es_seed1` and add `--seed 1` to the train line.

## Compatibility notes

- E1 does not use spike encoding, so the SNN changes (ON/OFF polarity, shared
  noise) do not affect it.
- Checkpoints saved before these options existed load with the settings they
  were trained with: cosine schedule, single-channel difference coding,
  independent rate noise.
- Earlier exploratory runs, kept for reference only: `E1_baseline`
  (30 epochs, cosine), `E1_baseline_50ep` (50 epochs, cosine),
  `E3_snn_onoff` (γ = 1, stopped by hand after 5 epochs: val F1 ≈ 0, train
  loss 1.36 → 1.28; real changes produced too few spikes — the reason for
  γ = 4).
