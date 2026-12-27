"""Read a dataset audio record or a local clip into a mono waveform."""

import io

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf


def read_clip(audio, rate):
    if isinstance(audio, dict) and "array" in audio:
        samples = np.asarray(audio["array"], dtype=np.float64)
        source_rate = audio["sampling_rate"]
        if samples.ndim == 2:  # datasets.Audio uses channels first
            samples = samples.mean(axis=0)
    elif hasattr(audio, "get_all_samples"):
        decoded = audio.get_all_samples()
        samples = decoded.data.cpu().numpy().mean(axis=0)
        source_rate = decoded.sample_rate
    else:
        if isinstance(audio, dict):
            if audio.get("bytes") is not None:
                audio = io.BytesIO(audio["bytes"])
            else:
                audio = audio.get("path")
        if not audio:
            raise ValueError("Missing audio input")
        samples, source_rate = sf.read(audio, always_2d=True)
        samples = samples.mean(axis=1)
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected a finite nonempty audio signal")
    if source_rate != rate:
        samples = resample_poly(samples, rate, source_rate)
    return np.asarray(samples, dtype=np.float64)
