"""Check a bundled clean CPU result against the exact source test parquet."""
import argparse
import hashlib
import json
from pathlib import Path

from audit_results import compare
from evaluation_evidence import checkpoint_hash, update_inputs


def verify(data, parquet):
    for metric in ("wer", "cer"):
        compare(data, metric, require_release=True)
    if len(data["rows"]) != 1 or data.get("snr_db") is not None:
        raise ValueError("Expected one clean test configuration")
    if data.get("parquet_sha256") != checkpoint_hash(parquet):
        raise ValueError("Wrong parquet file or revision")
    # No model is loaded. Use the same audio and text transformations as eval.py.
    import pyarrow.parquet as pq
    from audio_input import read_clip
    from eval import configure_text_normalizer, normalize_text

    row = data["rows"][0]
    field = row["resampling"]["group_by"]
    column = row["text_column"]
    configure_text_normalizer(data["text_normalizer"])
    digest = hashlib.sha256()
    groups = []
    mapping = {}
    sizes = []
    for batch in pq.ParquetFile(parquet).iter_batches(
            batch_size=8, columns=[field, column, "audio"], use_threads=False):
        for sample in batch.to_pylist():
            if sample[field] is None:
                raise ValueError("Missing group label")
            text = normalize_text(sample[column])
            update_inputs(digest, len(groups), read_clip(sample["audio"], 16000), 16000, text)
            groups.append(mapping.setdefault(sample[field], len(mapping)))
            sizes.append(len(text.split()))
    if not groups or groups != row["resampling"]["groups"]:
        raise ValueError("Group labels do not match the source order")
    for name in ("base_model", "latent_reasoning"):
        evidence = row["evidence"][name]
        if evidence["input_sha256"] != digest.hexdigest():
            raise ValueError(f"{name}: different waveform, row order or normalized reference")
        if sizes != [item[0] for item in evidence["wer"]["units_errors_by_sample"]]:
            raise ValueError(f"{name}: different reference word counts")
    return len(groups), len(mapping), sum(sizes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("parquet", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.result.read_text(encoding="utf-8"))
        samples, groups, words = verify(data, args.parquet)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.error(str(error))
    print(f"Inputs match: {samples} samples, {groups} groups, {words} reference words")


if __name__ == "__main__":
    main()
