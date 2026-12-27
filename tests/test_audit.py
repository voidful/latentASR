import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from audit_results import MAIN, RELEASE, compare, paired_interval
from evaluation_evidence import checkpoint_hash, paired_evidence


def paired():
    def observation(errors):
        return {
            "samples": 2, "input_sha256": "a" * 64,
            "wer": {
                "substitutions": errors, "deletions": 0, "insertions": 0,
                "reference_units": 4, "units_errors_by_sample": [[3, errors], [1, 0]],
            },
        }

    return {
        "evidence_version": 1, "latent_checkpoint": "test.pth",
        "latent_checkpoint_sha256": RELEASE["checkpoint_sha256"],
        "configs": ["aa"],
        "rows": [{
            "config": "aa", "samples_used": 2,
            "base_model_wer": 0.25, "latent_reasoning_wer": 0.0,
            "evidence": {"base_model": observation(1), "latent_reasoning": observation(0)},
        }],
        "summary": {
            "base_model_weighted_wer": 0.25, "latent_reasoning_weighted_wer": 0.0,
            "latent_reasoning_vs_base_model_weighted_wer": 0.25,
        },
    }


class AuditTests(unittest.TestCase):
    def test_bundled_runs_are_auxiliary(self):
        for filename, count, expected in [
            ("main_fleurs_en_us.json", 647, -0.041408),
            ("main_voxpopuli_en.json", 1842, -0.063011),
        ]:
            record = json.loads((MAIN / filename).read_text(encoding="utf-8"))
            result = compare(record)
            self.assertEqual(result["checkpoint"], "n4_epoch10.pth")
            self.assertEqual(result["samples"], count)
            self.assertAlmostEqual(result["delta_pp"], expected, places=6)
            self.assertIsNone(result["paired_errors"])
            with self.assertRaises(ValueError):
                compare(record, require_release=True)

    def test_paired_result_and_direction(self):
        result = compare(paired(), require_release=True)
        self.assertEqual(result["delta_pp"], -25)
        self.assertEqual(result["relative_pct"], -100)
        self.assertEqual(result["paired_errors"], {"fewer": 1, "same": 1, "more": 0})

    def test_paired_resampling(self):
        data = paired()
        row = data["rows"][0]
        with self.assertRaisesRegex(ValueError, "resampling group"):
            paired_interval(data)
        row["resampling"] = {"group_by": "prompt", "groups": [1, 1]}
        with self.assertRaisesRegex(ValueError, "two groups"):
            paired_interval(data)
        row["resampling"]["groups"] = [1, 2]
        interval = paired_interval(data, draws=500)
        self.assertEqual(interval, paired_interval(data, draws=500))
        self.assertEqual(interval["percentile_95_pp"], [-100 / 3, 0])
        row["resampling"]["groups"] = [1]
        with self.assertRaisesRegex(ValueError, "Invalid resampling"):
            paired_interval(data)

    def test_weighting_and_zero_baseline(self):
        record = {
            "latent_checkpoint": "other.pth", "configs": ["a", "b"],
            "rows": [
                {"config": "a", "samples_used": 1, "base_model_wer": 0, "latent_reasoning_wer": 1.2},
                {"config": "b", "samples_used": 3, "base_model_wer": 0, "latent_reasoning_wer": 0},
            ],
            "summary": {"base_model_weighted_wer": 0, "latent_reasoning_weighted_wer": 0.3},
        }
        self.assertIsNone(compare(record)["relative_pct"])
        self.assertAlmostEqual(compare(record)["delta_pp"], 30)

    def test_invalid_pairing(self):
        for key, value in (("input_sha256", "b" * 64), ("samples", 1), ("wer", {})):
            record = paired()
            data = record["rows"][0]["evidence"]
            data["latent_reasoning"][key] = value
            with self.assertRaises(ValueError):
                compare(record)
            if key != "wer":
                with self.assertRaises(ValueError):
                    paired_evidence("aa", **{k: {"evidence": v} for k, v in data.items()})

    def test_inconsistent_aggregates(self):
        for path, replacement in [
            (("rows", 0, "evidence", "latent_reasoning", "wer", "units_errors_by_sample"), [[2, 0], [2, 0]]),
            (("rows", 0, "evidence", "base_model", "wer", "insertions"), 1),
            (("rows", 0, "samples_used"), 0),
            (("rows", 0, "base_model_wer"), float("nan")),
            (("summary", "latent_reasoning_vs_base_model_weighted_wer"), -0.25),
            (("configs",), ["aa", "aa"]),
            (("rows",), []),
        ]:
            record = paired()
            data = record
            for key in path[:-1]:
                data = data[key]
            data[path[-1]] = replacement
            with self.subTest(path=path), self.assertRaises(ValueError):
                compare(record)

    def test_checkpoint_or_pointer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pth"
            for data in (b"", b"version https://git-lfs.github.com/spec/v1\n"):
                path.write_bytes(data)
                with self.assertRaises(ValueError):
                    checkpoint_hash(path)
            path.write_bytes(b"test bytes")
            self.assertEqual(checkpoint_hash(path), hashlib.sha256(b"test bytes").hexdigest())
