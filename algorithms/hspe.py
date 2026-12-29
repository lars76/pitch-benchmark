import os

from hspe import HSPE
from hspe.predictor import SAMPLE_RATE

from .base import ContinuousPitchAlgorithm, resample_audio


class _BaseHSPEPitchAlgorithm(ContinuousPitchAlgorithm):
    variant = "offline"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        threads = 1 if os.environ.get("OMP_NUM_THREADS") == "1" else None
        self.detector = HSPE.from_pretrained(self.variant, device="cpu", threads=threads)

    def _extract_raw_pitch_and_periodicity(self, audio):
        audio = resample_audio(audio, self.sample_rate, SAMPLE_RATE)
        result = self.detector.detect(audio, SAMPLE_RATE, self.fmin, self.fmax)
        return result.timestamps, result.pitch_hz, result.confidence


class HSPEPitchAlgorithm(_BaseHSPEPitchAlgorithm):
    variant = "offline"


class HSPEFastPitchAlgorithm(_BaseHSPEPitchAlgorithm):
    variant = "fast"
