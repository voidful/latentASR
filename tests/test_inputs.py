import hashlib
import io
import unittest

try:
    import jiwer
    import numpy as np
    import soundfile as sf
    from audio_input import read_clip
except ImportError as exc:
    raise unittest.SkipTest(f"Install requirements for audio tests: {exc}") from exc

from evaluation_evidence import score_pairs, update_inputs


class InputTests(unittest.TestCase):
    def test_stereo_or_bytes(self):
        x = np.ones(800, dtype=np.float64) * 0.25
        x = np.stack([x, x * 2])
        f = io.BytesIO()
        sf.write(f, x.T, 8000, format="WAV")
        audio = read_clip({"bytes": f.getvalue(), "path": None}, 16000)
        self.assertEqual(len(audio), 1600)
        np.testing.assert_allclose(audio, read_clip({"array": x, "sampling_rate": 8000}, 16000))

    def test_invalid_audio(self):
        for value in ([], [float("nan")]):
            with self.assertRaises(ValueError):
                read_clip({"array": value, "sampling_rate": 16000}, 16000)

    def test_pair_digest_and_edits(self):
        def digest(index, value, text="two"):
            h = hashlib.sha256()
            update_inputs(h, index, np.array([value]), 16000, text)
            return h
        variants = [digest(0, 1), digest(1, 1), digest(0, 2), digest(0, 1, "too")]
        self.assertEqual(len({v.hexdigest() for v in variants}), 4)
        result = score_pairs(["one two", "three", "four"], ["one", "five", "four more"], variants[0])
        self.assertEqual(result["wer"], 0.75)
        self.assertEqual(result["evidence"]["wer"]["units_errors_by_sample"], [[2, 1], [1, 1], [1, 1]])
        with self.assertRaises(ValueError):
            score_pairs([], [], variants[0])
