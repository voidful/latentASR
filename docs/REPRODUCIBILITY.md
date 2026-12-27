# Reproducibility

This document describes how to run the released code and adapter checkpoint.

## Environment

```bash
python -m pip install -r requirements.txt
```

Recommended runtime:

- Python 3.10+
- CUDA GPU with bfloat16 support for practical speed
- `qwen-asr==0.0.6` with `transformers==4.57.6`

## Released Adapter

The released checkpoint is:

```text
checkpoints/latentASR_adapter.pth
```

It was copied from:

```text
activation_500_epoch10.pth
```

Metadata:

- Base model: `Qwen/Qwen3-ASR-0.6B`
- Latent budget: `N=4`
- Activation size: 500 utterances
- Adapter parameters: 5,251,077
- SHA256: `f0ce39fa5e6952fced6992508f3e2b32ea8467442b545678781a0f04e64f2430`

## Main Evaluation

FLEURS English:

```bash
python eval.py \
  --model-id Qwen/Qwen3-ASR-0.6B \
  --dataset-name google/fleurs \
  --configs en_us \
  --split test \
  --latent-ckpt checkpoints/latentASR_adapter.pth \
  --dynamic-halt-threshold 0.0 \
  --max-samples-per-config 0 \
  --skip-baseline-ft \
  --skip-prompt-tuning \
  --skip-lora-r16 \
  --output-json eval_runs/fleurs_en_us.json
```

VoxPopuli English:

```bash
python eval.py \
  --model-id Qwen/Qwen3-ASR-0.6B \
  --dataset-name facebook/voxpopuli \
  --configs en \
  --split test \
  --latent-ckpt checkpoints/latentASR_adapter.pth \
  --dynamic-halt-threshold 0.0 \
  --max-samples-per-config 0 \
  --skip-baseline-ft \
  --skip-prompt-tuning \
  --skip-lora-r16 \
  --output-json eval_runs/voxpopuli_en.json
```

## Threshold Sweep

```bash
LATENT_CKPT=checkpoints/latentASR_adapter.pth \
./experiments/run_threshold_sweep.sh
```

## Minimal-Data Activation Training

```bash
TRAIN_MODE=latent \
N_LATENT=4 \
TRAIN_MAX_SAMPLES=500 \
BATCH_SIZE=4 \
GRAD_ACCUM_STEPS=4 \
NUM_EPOCHS=10 \
python train.py
```

The sequential comparison runner defaults to the paper-aligned protocol:

```bash
./experiments/run_all_training_modes.sh
```

## Notes

- The clean benchmark improvements are small single-run point estimates.
- The ASCEND diagnostic is overlap-confounded and should not be treated as
  speaker-independent generalization evidence.
- Results in `results/` are included for transparency and summarization, not as
  a substitute for rerunning evaluation in your environment.


## Checking a new run

Run the base and latent modes together. An output directory is created as
needed. For multiple noise levels, add `--snr-db 0 10` to the FLEURS command
and check `eval_runs/fleurs_en_us_snr0db.json` and `eval_runs/fleurs_en_us_snr10db.json`
separately. A single level keeps the requested filename. Noise starts from
the same seed per mode and configuration. Old noisy runs drew different
noise across modes, so avoid mixing those comparisons.

```bash
python3 -S audit_results.py --check-adapter checkpoints/latentASR_adapter.pth
python3 -S audit_results.py --require-release eval_runs/fleurs_en_us.json
python3 -S audit_results.py --metric cer --json eval_runs/fleurs_en_us.json
python -m unittest discover -s tests
```

The first command hashes the file without loading it. `--require-release`
checks the recorded hash against `model_metadata.json`. This checks adapter
identity only. Compare the base revision, dataset revision, split, sample
limit, decoding parameters, normalization, precision and device independently.
Keep the two source revisions with your experiment log.

New runs record a digest over ordered indices, sample rates, post-noise
audio and normalized references for each mode. A mismatch aborts the
comparison. For each metric, `units_errors_by_sample` contains pairs of
reference length and edit count in evaluation order. The audit checks the
counts against the aggregate rates and reports how often errors decreased,
stayed equal or increased. These counts omit transcripts and audio.

The `--json` output keeps two questions separate. Each `error_counts` entry
lists edits (substitutions + deletions + insertions) for one configuration
and the number of reference words for WER or characters for CER. Its
`delta_errors` is latent minus baseline. The `paired_errors` object counts
utterances with fewer, equal or more edits. A single utterance can change
by several edits. `paired_edit_totals` sums the magnitudes of the
decreases and increases across the corresponding clips. For example,
31 fewer edits across 18 clips and 25 more across 22 clips give a net
decrease of six. Older rate-only files return `null` for all three fields.
For multiple configurations the displayed rate still weights each
configuration by sample count. Do not divide pooled edits by pooled units
to reconstruct this weighted rate.
The checks establish internal consistency. They cannot authenticate a
modified report or determine statistical significance.

Use `--print-samples 0` to suppress example transcripts in the console.
Audio is decoded through SoundFile and resampled with SciPy. Compare both
modes in the same run when changing decoders.

The default `english` setting applies the legacy contraction rules. If you
supply `english_normalizer.json` beside `eval.py`, Transformers uses its
English spelling map. Without a local map, the old remote lookup could
fail silently. The evaluator now warns and consistently uses
`BasicTextNormalizer` plus those contraction rules. `--text-normalizer basic`
omits the extra rewrite. Check `normalizer_class`, `english_contractions`
and `normalizer_mapping_sha256` before comparing runs.

## Replicating the CPU evaluation

The separate results under `results/replication_cpu/` use the
[Qwen3-ASR-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/tree/5eb144179a02acc5e5ba31e748d22b0cf3e303b0)
and the released `checkpoints/latentASR_adapter.pth`. For FLEURS use the
[en_us test parquet](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd/parquet-data/en_us).
For VoxPopuli use the [English test parquet](https://huggingface.co/datasets/facebook/voxpopuli/tree/42f01879c780b4a2e90ec0b4f616c2ece526e4f1/en).
See `model_revision`, `dataset_revision`, `parquet_sha256`, `versions`
and `inference_files_sha256` in the result for the exact inputs.

1. Use the main evaluation command above with the pinned local model directory
   as `--model-id`. Supply the test parquet in split order. The original CPU
   run used a local Hugging Face dataset directory `google/fleurs/` with
   `parquet-data/en_us/test-00000-of-00001.parquet` and the following
   `README.md` front matter. Run from the directory containing `google/`,
   referring to the evaluator and adapter by absolute path if necessary.

   ```yaml
   ---
   configs:
   - config_name: en_us
     data_files:
     - split: test
       path: parquet-data/en_us/test-00000-of-00001.parquet
   ---
   ```

   For VoxPopuli use `--dataset-name facebook/voxpopuli --configs en`. In
   `facebook/voxpopuli/README.md` use the same front matter with
   `config_name: en` and `path: en/test-00000-of-00001.parquet`. Start in
   the directory containing `facebook/`. Use separate output paths.

2. Add `--streaming --device cpu --dtype float32 --max-new-tokens 128 --print-samples 0`.
   Use `OMP_NUM_THREADS=3`, the default seed 42, no local spelling map,
   default language hint and the English contraction rules. Record the actual
   normalizer class. Hardware and library changes can affect decoding.
3. Run the following check with the evaluation dependencies installed. It
   reads the local parquet once without loading model weights. It checks the
   file digest, decoded inputs in order, reference word counts and group mapping.

   ```sh
   python verify_replication.py results/replication_cpu/fleurs_en_us.json google/fleurs/parquet-data/en_us/test-00000-of-00001.parquet
   python verify_replication.py results/replication_cpu/voxpopuli_en.json facebook/voxpopuli/en/test-00000-of-00001.parquet
   ```

The archived JSON replaces absolute filenames with portable identifiers.
Each sample's `[reference units, errors]` comes from the alignment. After
the run, the same parquet was streamed again, checking its waveform and
reference digest against both modes. `resampling.groups` assigns a number
in order of first occurrence to each value of `resampling.group_by`. For
FLEURS this is `id`, shared by readings of the same text. VoxPopuli uses
`speaker_id` to keep all clips of each speaker together. Only anonymous
group indices are included in the archived results.

The optional `--bootstrap` audit requires one configuration with those
labels. Each of 10,000 draws (Python random seed 42) resamples as many
groups as observed with replacement, taking both modes together. It
divides the sum of latent minus base errors by all reference units drawn
and multiplies by 100. Endpoints use linearly interpolated 2.5th and
97.5th percentiles. They describe uncertainty conditional on this run,
grouping and checkpoint. They do not cover training variation, model
selection or comparisons across multiple benchmarks.
