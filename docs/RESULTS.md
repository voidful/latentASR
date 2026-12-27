# Results

This release includes JSON and Markdown outputs under `results/`. The most
important caveat is that the clean benchmark gains are single-run directional
point estimates, not statistically established improvements.

## Independent CPU evaluation

On 2026-12-27 we evaluated the frozen baseline and the released adapter
on the same ordered waveforms. This is a new run. The paper values and
the earlier auxiliary runs are kept separately below.

| Clean test | Mode | Errors / reference units | Rate | Latent minus baseline |
| --- | --- | ---: | ---: | ---: |
| [FLEURS en_us](../results/replication_cpu/fleurs_en_us.json) | Base WER | 703 / 14,490 | 4.851622% | |
| | Latent WER | 695 / 14,490 | 4.796411% | −0.055210 pp |
| | Base CER | 1,940 / 83,791 | 2.315284% | |
| | Latent CER | 1,907 / 83,791 | 2.275901% | −0.039384 pp |

The FLEURS adapter had fewer word errors on 10 clips, the same number
on 631 and more on 6. The 647 clips cover 350 distinct transcription
IDs. Resampling those IDs together gives a 95% percentile interval of
**[−0.165761, +0.046077] pp** for WER and **[−0.126193, +0.038127] pp**
for CER. Both include zero. A lower point estimate here does not establish
a reliable gain. Text grouping does not control for shared speakers.

```sh
python3 -S audit_results.py --require-release --bootstrap results/replication_cpu/fleurs_en_us.json
python3 -S audit_results.py --require-release --bootstrap --metric cer results/replication_cpu/fleurs_en_us.json
```

The test counts, input hashes and grouping can be checked independently.
[Reproduction steps and versions](REPRODUCIBILITY.md#replicating-the-cpu-evaluation)
explain how. Audio, reference text and model hypotheses are omitted.
Recomputing alignments requires inference. Use each run's own baseline
because the normalization and numerical settings can change the scores.

## Earlier auxiliary runs

Run these commands from the repository root.

```bash
python3 -S audit_results.py
python3 -S audit_results.py --metric cer --json
```

The default files under [the main evaluation folder](../results/paper500_main_eval_20260518/)
record an **auxiliary adapter** named `n4_epoch10.pth`. The tool recomputes
the following values from configuration rates and sample counts.

| Run | Samples | Baseline WER | Auxiliary WER | Change in percentage points | Relative change |
| --- | ---: | ---: | ---: | ---: | ---: |
| [FLEURS](../results/paper500_main_eval_20260518/main_fleurs_en_us.json) | 647 | 4.899931% | 4.858523% | −0.041408 | −0.8451% |
| [VoxPopuli](../results/paper500_main_eval_20260518/main_voxpopuli_en.json) | 1,842 | 9.037514% | 8.974503% | −0.063011 | −0.6972% |

Each file is evaluated separately. The paper convention here is latent
minus baseline, so negative is better. The saved `latent_reasoning_vs_base_model_weighted_wer`
field uses the opposite sign. Relative change divides the difference by
baseline WER and is undefined at zero. When there are multiple configurations,
`eval.py` weights each rate by the number of samples in its configuration.
Pooling word counts across configurations would produce a different statistic.

The [paper evaluation notes](../results/paper500_main_eval_20260518/paper500_complete_results.md)
identify `activation_500_epoch10.pth` as the paper checkpoint, selected from
two runs. Its [released adapter metadata](../model_metadata.json) gives the
checksum. The matching raw clean-evaluation JSONs for this row are absent
here. The auxiliary files lack paired inputs, per-sample error counts and
checkpoint hashes. They cannot establish that row or a confidence interval.

## Clean Main Benchmarks (paper report)

| Model | FLEURS WER | VoxPopuli WER |
| --- | ---: | ---: |
| Frozen Qwen3-ASR baseline | 4.900 | 9.038 |
| LatentASR, N=4, theta=0 | 4.776 | 8.995 |

The paper reports the following relative WER changes.

- FLEURS: `-2.54%`
- VoxPopuli: `-0.47%`

## Robustness Diagnostics

At SNR `0` dB:

| Dataset | Baseline WER | LatentASR WER | Relative delta |
| --- | ---: | ---: | ---: |
| FLEURS | 29.81 | 29.42 | -1.32% |
| VoxPopuli | 19.71 | 19.51 | -1.02% |

Stress broad suite weighted aggregate:

- Baseline WER: `36.843`
- LatentASR WER: `36.265`
- Delta: `-0.578` pp (`-1.57%` relative)

## ASCEND Diagnostic

ASCEND CER:

- Baseline: `57.81`
- LatentASR: `48.55`
- Relative CER delta: `-16.02%`

This is explicitly treated as an overlap-confounded in-domain diagnostic.
ASCEND contributes 5/500 activation utterances and speaker-disjointness was not
enforced.

## Included Result Folders

- `results/paper500_main_eval_20260518/`
- `results/paper500_english_clean_noise_20260518/`
- `results/paper500_multilingual_streaming_20260518/`
- `results/paper500_threshold_20260518/`
- `results/paper500_more_testing_stress_20260525/`
- `results/paper500_ascend_20260518/`

