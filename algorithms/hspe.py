import os

from hspe import HSPE
from hspe.predictor import SAMPLE_RATE
from huggingface_hub import hf_hub_download

from .base import ContinuousPitchAlgorithm, resample_audio

MODEL_REVISION = "dd47a73d8737576200d44e0f4722c4bdfda07606"


class _BaseHSPEPitchAlgorithm(ContinuousPitchAlgorithm):
    variant = "offline"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        threads = 1 if os.environ.get("OMP_NUM_THREADS") == "1" else None
        weights = hf_hub_download("IAHispano/HSPE", f"v1.1.0/hspe_{self.variant}.onnx", revision=MODEL_REVISION)
        self.detector = HSPE(weights, device="cpu", threads=threads)

    def _extract_raw_pitch_and_periodicity(self, audio):
        audio = resample_audio(audio, self.sample_rate, SAMPLE_RATE)
        result = self.detector.detect(audio, SAMPLE_RATE, self.fmin, self.fmax)
        return result.timestamps, result.pitch_hz, result.confidence


class HSPEPitchAlgorithm(_BaseHSPEPitchAlgorithm):
    variant = "offline"


class HSPEFastPitchAlgorithm(_BaseHSPEPitchAlgorithm):
    variant = "fast"
