---
license: apache-2.0
library_name: transformers
base_model: Qwen/Qwen3-ASR-0.6B
tags:
  - automatic-speech-recognition
  - qwen3-asr
  - latent-reasoning
  - test-time-compute
  - parameter-efficient
datasets:
  - google/fleurs
  - facebook/voxpopuli
metrics:
  - wer
  - cer
---

# latentASR

`latentASR` is the release repo for **Listen, Think, Transcribe: Continuous
Latent Test-Time Scaling for ASR**. The method adds a small trainable latent
adapter and value head on top of a frozen `Qwen/Qwen3-ASR-0.6B` backbone.

The released checkpoint is an adapter-only artifact. It does not redistribute
the Qwen3-ASR base weights.

[Examples](examples) · [Audio input](audio_input.py) · [Evaluation](eval.py) · [Result audit](audit_results.py)

## What Is Included

- Core model/training/evaluation code: `model.py`, `train.py`, `eval.py`.
- Paper-aligned adapter checkpoint: `checkpoints/latentASR_adapter.pth`.
- Experiment runners: `experiments/`.
- Analysis and summarization scripts: `scripts/`.
- Reproducibility artifacts: `results/`.
- Documentation: `docs/`.

## Method Summary

LatentASR inserts `N=4` latent prefix positions before transcript generation.
At each latent step, a frozen decoder hidden state is projected into a bounded
delta, gated, and added around a fixed latent-token embedding. A value head
predicts whether further latent computation is useful and halts dynamically.

The frozen ASR backbone is never updated in the LatentASR setting. The adapter
has 5,251,077 trainable parameters.

## Check the reported numbers offline

Recompute both clean English results for the **released adapter** using
the Python standard library. No model download is needed.

```bash
python3 -S audit_results.py --require-release --bootstrap results/replication_cpu/*.json
```

In this separate CPU evaluation, FLEURS word errors fell from 703 to 695
over 14,490 reference words (4.851622% to 4.796411%). On VoxPopuli,
word errors fell from 3,970 to 3,964 over 44,437 words (8.933996% to
8.920494%), even though more clips regressed than improved. **Both
paired 95% intervals include zero.** Read the
[replication and its limits](docs/RESULTS.md#independent-cpu-evaluation)
before interpreting the difference. Use `--json` for machine-readable
comparisons or `--metric cer` to switch metrics. Negative means lower error.

To inspect the older results, run `python3 -S audit_results.py`.

The two bundled `main_*.json` files are **auxiliary** runs using
`n4_epoch10.pth`. For example, FLEURS WER changes from 4.899931% to
4.858523% (−0.041408 percentage points). The paper reports 4.776% for a
different checkpoint. See [what can be verified](docs/RESULTS.md).

## Install

```bash
git clone https://github.com/voidful/latentASR.git
cd latentASR
git lfs pull --include=checkpoints/latentASR_adapter.pth
python3 -S audit_results.py --check-adapter checkpoints/latentASR_adapter.pth
python -m pip install -r requirements.txt
```

Install [Git LFS](https://git-lfs.com/) before fetching the adapter. Check
its hash before loading. Use a clean environment with Python 3.10+ and
the matching `qwen-asr` and `transformers` versions in `requirements.txt`.

## Quick Evaluation

Evaluate the released adapter on FLEURS English:

```bash
python eval.py \
  --model-id Qwen/Qwen3-ASR-0.6B \
  --dataset-name google/fleurs \
  --configs en_us \
  --split test \
  --latent-ckpt checkpoints/latentASR_adapter.pth \
  --dynamic-halt-threshold 0.0 \
  --skip-baseline-ft \
  --skip-prompt-tuning \
  --skip-lora-r16 \
  --output-json eval_runs/fleurs_en_us.json
```

Start with `--max-samples-per-config 2` for a smoke test. Add `--streaming`
for a sequential read or `--device cpu --dtype float32` for CPU inference.
Check the saved comparison with
`python3 -S audit_results.py --require-release eval_runs/fleurs_en_us.json`.
See [input matching and scoring](docs/REPRODUCIBILITY.md#checking-a-new-run)
before comparing these values with historical results.

## Single-File Transcription

```bash
python examples/transcribe_file.py path/to/audio.wav \
  --latent-ckpt checkpoints/latentASR_adapter.pth \
  --theta 0.0
```

## Training

The paper-aligned minimal-data activation setting uses:

- `N_LATENT=4`
- `TRAIN_MAX_SAMPLES=500`
- effective batch size 16
- 10 epochs
- value forced-negative probability `0.3`
- latent input noise `0.5`
- latent-loop dropout `0.15`

Run the maintained sequential baseline/adapter trainer:

```bash
./experiments/run_all_training_modes.sh
```

Run the paper ablation checkpoint retraining suite:

```bash
./experiments/run_paper_tbd_retrain.sh
```

## Result Scope

The clean benchmark deltas are single-run point estimates. They are reported as
directional, not statistically established, and should be confirmed with paired
multi-seed testing before making strong claims.

ASCEND is included only as an overlap-confounded in-domain diagnostic because
ASCEND contributes 5/500 activation utterances and speaker-disjointness was not
enforced.

## Important Files

- `docs/METHOD.md`: architecture and loss details.
- `docs/REPRODUCIBILITY.md`: exact commands and evaluation workflow.
- `docs/RESULTS.md`: headline tables and caveats.
- `model_metadata.json`: released checkpoint metadata.

