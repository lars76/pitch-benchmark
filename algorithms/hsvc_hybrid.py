"""HSVC Hybrid pitch tracker combining RMVPE and SwiftF0.

Combines RMVPE (fine low/mid-register accuracy) with SwiftF0 (high-register
coverage up to 2093 Hz and noise resilience) using a single-constant fusion
rule:

- Resamples RMVPE onto SwiftF0's native time grid.
- Above ``HIGH_HZ`` (650 Hz), trusts SwiftF0's pitch and periodicity.
- Below ``HIGH_HZ``, selects the higher-confidence tracker's pitch and averages
  their periodicities ``0.5 * (r_conf + s_conf)``.
"""

import numpy as np

from resampling import resample_to_grid

from .base import ContinuousPitchAlgorithm
from .rmvpe import RMVPEPitchAlgorithm
from .swiftf0 import SwiftF0PitchAlgorithm


class HSVCHybridPitchAlgorithm(ContinuousPitchAlgorithm):
    """Single-constant RMVPE + SwiftF0 hybrid pitch tracker from HSVC."""

    HIGH_HZ = 650.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rmvpe = RMVPEPitchAlgorithm(**kwargs)
        self.swift = SwiftF0PitchAlgorithm(**kwargs)

    def _extract_raw_pitch_and_periodicity(self, audio):
        r_times, r_f0, r_conf = self.rmvpe._extract_raw_pitch_and_periodicity(audio)
        times, s_f0, s_conf = self.swift._extract_raw_pitch_and_periodicity(audio)
        r_f0, r_conf = self._sanity_check(r_f0, r_conf)
        s_f0, s_conf = self._sanity_check(s_f0, s_conf)
        r_f0, r_conf = resample_to_grid(r_f0, r_conf, r_times, times, voicing_kind="linear")
        high = s_f0 >= self.HIGH_HZ
        pitch = np.where(high | (s_conf > r_conf), s_f0, r_f0)
        confidence = np.where(high, s_conf, 0.5 * (r_conf + s_conf))
        return times, pitch, confidence
