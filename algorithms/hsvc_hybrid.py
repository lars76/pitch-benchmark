"""HSVC Hybrid Soft-Consensus pitch tracker (RMVPE + SwiftF0).

Combines RMVPE (fine frame-level pitch accuracy and low-register robustness) with
SwiftF0 (2093 Hz upper ceiling, instrument/singing range, and noise resilience)
via soft-consensus log-frequency fusion:

- Agreement (|Δf| <= 100 cents): confidence-weighted geometric mean of f0 with
  consensus periodicity 0.5 * (c_rmvpe + c_swift).
- High-register extension (f_swift >= 950 Hz, c_swift >= 0.42): trusts SwiftF0
  above RMVPE's upper ceiling where RMVPE saturates or octave-folds.
- Clean single-tracker rescue: when one tracker is strongly voiced while the
  other reports unvoiced (SwiftF0 >= 0.88 & RMVPE < 0.30, or RMVPE >= 0.65 &
  SwiftF0 < 0.70), preserves the confident tracker with mild attenuation.
- Active conflict / weak frames: attenuates periodicity via 0.55 * min(c_r, c_s),
  suppressing octave conflicts and single-model noise blips cleanly.
"""

import math

import numpy as np

from resampling import resample_to_grid

from .base import ContinuousPitchAlgorithm
from .rmvpe import RMVPEPitchAlgorithm
from .swiftf0 import SwiftF0PitchAlgorithm


class HSVCHybridPitchAlgorithm(ContinuousPitchAlgorithm):
    """Soft-consensus RMVPE + SwiftF0 hybrid pitch tracker from HSVC."""

    AGREE_CENTS = 100.0
    HIGH_REGISTER_HZ = 950.0
    HIGH_REGISTER_CONF = 0.42
    DISAGREE_SCALE = 0.55
    RMVPE_GAMMA = math.log(0.5) / math.log(0.425)
    SWIFT_GAMMA = math.log(0.5) / math.log(0.900)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.rmvpe = RMVPEPitchAlgorithm(**kwargs)
        self.swift = SwiftF0PitchAlgorithm(**kwargs)

    def _extract_raw_pitch_and_periodicity(self, audio):
        r_times, r_f0, r_conf = self.rmvpe._extract_raw_pitch_and_periodicity(audio)
        s_times, s_f0, s_conf = self.swift._extract_raw_pitch_and_periodicity(audio)

        r_f0 = np.asarray(r_f0, dtype=np.float64)
        r_conf = np.clip(np.asarray(r_conf, dtype=np.float64), 0.0, 1.0)
        s_f0_aligned, s_conf_aligned = resample_to_grid(
            np.asarray(s_f0, dtype=np.float64),
            np.clip(np.asarray(s_conf, dtype=np.float64), 0.0, 1.0),
            np.asarray(s_times, dtype=np.float64),
            np.asarray(r_times, dtype=np.float64),
            voicing_kind="linear",
        )
        s_conf_aligned = np.clip(s_conf_aligned, 0.0, 1.0)

        r_pos = r_f0 > 0.0
        s_pos = s_f0_aligned > 0.0
        both_pos = r_pos & s_pos

        cents = np.full_like(r_f0, np.inf)
        cents[both_pos] = np.abs(1200.0 * np.log2(r_f0[both_pos] / s_f0_aligned[both_pos]))
        agree = both_pos & (cents <= self.AGREE_CENTS)

        # High-register (>950 Hz) where RMVPE saturates or octave-folds
        high_swift = (
            s_pos
            & (~agree)
            & (s_f0_aligned >= self.HIGH_REGISTER_HZ)
            & (s_conf_aligned >= self.HIGH_REGISTER_CONF)
        )

        # Confidence-weighted geometric mean on agreeing frames
        w_r = np.maximum(r_conf, 1e-4)
        w_s = np.maximum(s_conf_aligned, 1e-4)
        log_r = np.log2(np.maximum(r_f0, 1.0))
        log_s = np.log2(np.maximum(s_f0_aligned, 1.0))
        fused_agree_f0 = np.power(2.0, (w_r * log_r + w_s * log_s) / (w_r + w_s))
        agree_conf = 0.5 * (r_conf + s_conf_aligned)

        # Clean single-tracker rescue (one strongly voiced, other unvoiced)
        swift_only = (~agree) & (~high_swift) & s_pos & (s_conf_aligned >= 0.88) & (r_conf < 0.30)
        rmvpe_only = (~agree) & (~high_swift) & (~swift_only) & r_pos & (r_conf >= 0.65) & (s_conf_aligned < 0.70)

        # Active conflict / weak frames: suppress via attenuated min confidence
        r_cal = np.power(r_conf, self.RMVPE_GAMMA)
        s_cal = np.power(s_conf_aligned, self.SWIFT_GAMMA)
        pick_rmvpe = r_pos & ((~s_pos) | (r_cal >= s_cal))
        conflict_f0 = np.where(pick_rmvpe, r_f0, np.where(s_pos, s_f0_aligned, 0.0))
        conflict_conf = self.DISAGREE_SCALE * np.minimum(r_conf, s_conf_aligned)

        f0 = np.where(
            agree,
            fused_agree_f0,
            np.where(
                high_swift | swift_only,
                s_f0_aligned,
                np.where(rmvpe_only, r_f0, conflict_f0),
            ),
        )
        conf = np.where(
            agree,
            agree_conf,
            np.where(
                high_swift,
                s_conf_aligned,
                np.where(
                    swift_only,
                    0.68 * s_conf_aligned,
                    np.where(rmvpe_only, 0.78 * r_conf, conflict_conf),
                ),
            ),
        )
        return r_times, f0, np.clip(conf, 0.0, 1.0)

    def _get_default_threshold(self):
        return 0.55
