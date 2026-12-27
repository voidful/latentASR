"""Recalculate run-level deltas without loading a model or downloading data."""

import argparse
import random
import re
import json
import math
from pathlib import Path

from evaluation_evidence import checkpoint_hash

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / "results" / "paper500_main_eval_20260518"
RELEASE = json.loads((ROOT / "model_metadata.json").read_text(encoding="utf-8"))


def number(value, label):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Missing or invalid {label}. Use a run with both base and latent scores.")
    return value


def verify_close(value, expected, label):
    if not math.isclose(number(value, label), expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"Inconsistent {label}: {value} vs {expected}")


def check_evidence(row, metric):
    pair = row.get("evidence")
    if pair is None:
        return False
    if not isinstance(pair, dict):
        raise ValueError("Malformed pairing evidence")
    digests = set()
    by_sample = {}
    for model in ("base_model", "latent_reasoning"):
        data = pair.get(model)
        if not isinstance(data, dict) or data.get("samples") != row["samples_used"]:
            raise ValueError(f"Unmatched {model} sample count")
        digest = data.get("input_sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Missing {model} input digest")
        digests.add(digest)
        counts = data.get(metric)
        if not isinstance(counts, dict):
            raise ValueError(f"Missing {metric} error counts")
        values = [counts.get(k) for k in ("substitutions", "deletions", "insertions", "reference_units")]
        if not all(type(x) is int and x >= 0 for x in values) or not values[-1]:
            raise ValueError(f"Invalid {metric} counts")
        pairs = counts.get("units_errors_by_sample")
        if not isinstance(pairs, list) or len(pairs) != row["samples_used"]:
            raise ValueError(f"Missing {model} per-sample {metric} counts")
        if not all(isinstance(pair, list) and len(pair) == 2
                   and all(type(v) is int and v >= 0 for v in pair) and pair[0] > 0
                   for pair in pairs):
            raise ValueError("Invalid per-sample reference or error totals")
        if sum(pair[0] for pair in pairs) != values[-1] or sum(pair[1] for pair in pairs) != sum(values[:3]):
            raise ValueError(f"Per-sample {metric} counts do not sum to reported totals")
        by_sample[model] = pairs
        if sum(values[:2]) > values[-1]:
            raise ValueError(f"More substitutions and deletions than reference units for {metric}")
        verify_close(row[f"{model}_{metric}"], sum(values[:3]) / values[-1], f"{model} {metric} counts")
    if len(digests) != 1:
        raise ValueError("Input or reference order differs between the two runs")
    changes = []
    for (base_units, base_errors), (latent_units, latent_errors) in zip(
            by_sample["base_model"], by_sample["latent_reasoning"]):
        if base_units != latent_units:
            raise ValueError("Mismatched references within a pair")
        changes.append(latent_errors - base_errors)
    return changes


def error_counts(row, metric):
    """Summarize a validated pair without pooling differently weighted configurations."""
    def totals(mode):
        return row["evidence"][mode][metric]

    def errors(mode):
        parts = totals(mode)
        return sum(parts[name] for name in ("substitutions", "deletions", "insertions"))

    base, latent = errors("base_model"), errors("latent_reasoning")
    return {"config": row["config"], "reference_units": totals("base_model")["reference_units"],
            "baseline_errors": base, "latent_errors": latent, "delta_errors": latent - base}


def compare(data, metric="wer", require_release=False):
    if not isinstance(data, dict) or metric not in ("wer", "cer"):
        raise ValueError("Expected an eval.py JSON object and either wer or cer")
    rows, summary = data.get("rows"), data.get("summary")
    if not isinstance(rows, list) or not rows or not isinstance(summary, dict):
        raise ValueError("Expected nonempty rows and a summary")
    checkpoint = data.get("latent_checkpoint") or data.get("latent_reasoning_checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint:
        raise ValueError("Missing latent checkpoint identity")
    if data.get("latent_reasoning_checkpoint", checkpoint) != checkpoint:
        raise ValueError("Conflicting latent checkpoint paths")
    sha = data.get("latent_checkpoint_sha256")
    if data.get("evidence_version") is not None and data.get("evidence_version") != 1:
        raise ValueError("Unsupported evidence version")
    if sha is not None or data.get("evidence_version"):
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
            raise ValueError("Missing or invalid latent checkpoint SHA-256")
    released = sha == RELEASE["checkpoint_sha256"]
    if require_release and not released:
        raise ValueError("Run does not record the released adapter SHA-256")
    keys = [f"{mode}_{metric}" for mode in ("base_model", "latent_reasoning")]
    totals = [0.0, 0.0]
    configs = set()
    examples = 0
    verified = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("config"), str):
            raise ValueError("Invalid row configuration")
        if row["config"] in configs:
            raise ValueError(f"Duplicate configuration {row['config']}")
        configs.add(row["config"])
        n = row.get("samples_used")
        if type(n) is not int or n <= 0:
            raise ValueError(f"Invalid sample count for {row['config']}")
        for i, key in enumerate(keys):
            rate = number(row.get(key), key)
            if rate < 0:
                raise ValueError(f"Negative {key}")
            totals[i] += n * rate
        examples += n
        verified.append(check_evidence(row, metric))
    if sorted(configs) != sorted(data.get("configs") or []):
        raise ValueError("Configurations and result rows do not match")
    if any(verified) != all(verified) or (data.get("evidence_version") and not all(verified)):
        raise ValueError("Pairing evidence missing for one or more configurations")
    changes = [x for group in verified for x in group] if all(verified) else []
    base, latent = [value / examples for value in totals]
    for mode, score in (("base_model", base), ("latent_reasoning", latent)):
        key = f"{mode}_weighted_{metric}"
        verify_close(summary.get(key), score, key)
    delta_name = f"latent_reasoning_vs_base_model_weighted_{metric}"
    if summary.get(delta_name) is not None:
        verify_close(summary[delta_name], base - latent, delta_name)
    return {
        "dataset": data.get("dataset_name"), "split": data.get("split"),
        "configs": sorted(configs), "metric": metric, "samples": examples,
        "checkpoint": Path(checkpoint).name, "checkpoint_sha256": sha,
        "release_hash_matches": released if sha else None,
        "evidence": "counts and input hashes" if all(verified) else "aggregate rates only",
        "snr_db": data.get("snr_db"),
        "error_counts": [error_counts(row, metric) for row in rows] if all(verified) else None,
        "paired_edit_totals": {
            "decreases": -sum(x for x in changes if x < 0),
            "increases": sum(x for x in changes if x > 0),
        } if changes else None,
        "paired_errors": {
            "fewer": sum(x < 0 for x in changes),
            "same": changes.count(0),
            "more": sum(x > 0 for x in changes),
        } if changes else None,
        "baseline_pct": base * 100, "latent_pct": latent * 100,
        "delta_pp": (latent - base) * 100,
        "relative_pct": (latent - base) / base * 100 if base else None,
    }


def paired_interval(data, metric="wer", draws=10000, seed=42):
    """Resample paired groups from one configuration and recompute the pooled rate."""
    compare(data, metric)
    if len(data["rows"]) != 1:
        raise ValueError("Bootstrap expects a single configuration")
    row = data["rows"][0]
    meta = row.get("resampling")
    if not row.get("evidence") or not isinstance(meta, dict):
        raise ValueError("Bootstrap needs per-sample counts and a resampling group for each sample")
    groups, field = meta.get("groups"), meta.get("group_by")
    if (not isinstance(groups, list) or len(groups) != row["samples_used"]
            or not all(type(k) is int and k >= 0 for k in groups)
            or not isinstance(field, str) or not field):
        raise ValueError("Invalid resampling groups")
    base, latent = (row["evidence"][mode][metric]["units_errors_by_sample"]
                    for mode in ("base_model", "latent_reasoning"))
    totals = {}
    for group, (units, old), (_, new) in zip(groups, base, latent):
        count, change = totals.get(group, (0, 0))
        totals[group] = (count + units, change + new - old)
    population = list(totals.values())
    n = len(population)
    if n < 2 or draws < 100:
        raise ValueError("Use at least two groups and 100 draws")
    random_index = random.Random(seed).randrange
    deltas = []
    for _ in range(draws):
        units = errors = 0
        for _ in range(n):
            size, change = population[random_index(n)]
            units += size
            errors += change
        deltas.append(100 * errors / units)
    deltas.sort()

    def percentile(q):
        index = q * (draws - 1)
        lo, hi = math.floor(index), math.ceil(index)
        return deltas[lo] + (index - lo) * (deltas[hi] - deltas[lo])

    return {"group_by": field, "groups": n, "draws": draws, "seed": seed,
            "percentile_95_pp": [percentile(.025), percentile(.975)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path, help="eval.py JSON files (default: two auxiliary main_*.json files)")
    parser.add_argument("--check-adapter", type=Path, help="Verify a local checkpoint against model_metadata.json and exit")
    parser.add_argument("--metric", choices=("wer", "cer"), default="wer")
    parser.add_argument("--require-release", action="store_true", help="Require recorded SHA-256 of the released adapter")
    parser.add_argument("--json", action="store_true", help="Return an array of independent comparisons")
    parser.add_argument("--bootstrap", action="store_true",
                        help="Paired group bootstrap interval for a single configuration with resampling labels")
    args = parser.parse_args()
    if args.check_adapter:
        if args.files or args.json or args.require_release or args.bootstrap:
            parser.error("Use --check-adapter on its own")
        try:
            value = checkpoint_hash(args.check_adapter)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if value != RELEASE["checkpoint_sha256"]:
            parser.error(f"Checkpoint differs from released adapter: {value}")
        print(f"Released checkpoint SHA-256 matches: {value}")
        return
    results = []
    for path in args.files or [MAIN / "main_fleurs_en_us.json", MAIN / "main_voxpopuli_en.json"]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            result = compare(data, args.metric, args.require_release)
            if args.bootstrap:
                result["bootstrap"] = paired_interval(data, args.metric)
            results.append(result)
        except (ValueError, TypeError, KeyError, OSError) as exc:
            parser.error(f"{path.name}: {exc}")
    if args.json:
        print(json.dumps(results, indent=2, allow_nan=False))
        return
    print("Delta = latent minus base. Negative values mean lower error.")
    for row in results:
        relative = row["relative_pct"]
        change = f"{relative:+.4f}%" if relative is not None else "undefined (zero baseline)"
        print(f"{row['dataset']} {row['split']} {','.join(row['configs'])} ({row['samples']} samples)")
        print(f"  {row['checkpoint']} | {row['evidence']}")
        if row["snr_db"] is not None:
            print(f"  SNR {row['snr_db']:g} dB")
        unit = "words" if row["metric"] == "wer" else "characters"
        for item in row["error_counts"] or []:
            print(f"  {item['config']} errors: {item['baseline_errors']} -> {item['latent_errors']} "
                  f"({item['delta_errors']:+d}) over {item['reference_units']} reference {unit}")
        if row["paired_errors"]:
            counts = row["paired_errors"]
            print(f"  Samples with fewer/same/more errors: {counts['fewer']}/{counts['same']}/{counts['more']}")
            totals = row["paired_edit_totals"]
            print(f"  Edits across those samples: {totals['decreases']} fewer, {totals['increases']} more")
        if "bootstrap" in row:
            block = row["bootstrap"]
            low, high = block["percentile_95_pp"]
            print(f"  95% paired bootstrap interval ({block['groups']} groups by {block['group_by']}): "
                  f"[{low:+.6f}, {high:+.6f}] pp")
        if row["release_hash_matches"] is not True:
            print("  Released adapter not verified for this run. Do not substitute it for the paper row.")
        print(f"  {row['metric'].upper()}: {row['baseline_pct']:.6f}% -> {row['latent_pct']:.6f}%"
              f"  ({row['delta_pp']:+.6f} pp, {change} relative)")


if __name__ == "__main__":
    main()
