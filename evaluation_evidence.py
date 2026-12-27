"""Small run provenance helpers. Only scoring requires jiwer."""

import hashlib
from pathlib import Path


def checkpoint_hash(path):
    """Read the bytes without deserializing the checkpoint."""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        header = stream.read(1024)
        if header.startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"{path} is a Git LFS pointer. Fetch its contents with git lfs pull.")
        if not header:
            raise ValueError(f"Empty checkpoint {path}")
        result.update(header)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def update_inputs(digest, index, audio, rate, reference):
    """Include row order, post-noise waveform and normalized reference."""
    for part in (str(index).encode(), str(rate).encode(),
                 audio.astype("<f8", copy=False).tobytes(), reference.encode("utf-8")):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)


def score_pairs(references, predictions, digest):
    from jiwer import process_characters, process_words

    if not references or len(references) != len(predictions):
        raise ValueError("Expected nonempty, paired references and predictions")
    evidence = {"samples": len(references), "input_sha256": digest.hexdigest()}
    scores = {"evidence": evidence}
    for name, process in (("wer", process_words), ("cer", process_characters)):
        result = process(references, predictions)
        scores[name] = float(getattr(result, name))
        by_sample = []
        for reference, chunks in zip(result.references, result.alignments):
            errors = sum(
                (chunk.hyp_end_idx - chunk.hyp_start_idx if chunk.type == "insert"
                 else chunk.ref_end_idx - chunk.ref_start_idx)
                for chunk in chunks if chunk.type != "equal"
            )
            by_sample.append([len(reference), errors])
        evidence[name] = {
            "units_errors_by_sample": by_sample,
            "reference_units": result.hits + result.substitutions + result.deletions,
            "substitutions": result.substitutions,
            "deletions": result.deletions,
            "insertions": result.insertions,
        }
    return scores


def paired_evidence(config, **modes):
    evidence = {mode: row["evidence"] for mode, row in modes.items() if row}
    if len({(item["samples"], item["input_sha256"]) for item in evidence.values()}) != 1:
        raise ValueError(f"Cannot compare {config}: evidence of matched inputs required for all modes")
    return evidence
