"""Generate a small identity-only split for checking a tracker with run.py."""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from music.core.synths.frequency_path import bandlimited_frequency_path

RATE = 16000
HOP = 256


def signals():
    t = np.arange(2 * RATE) / RATE
    # The same instantaneous frequency drives synthesis and the frame labels.
    yield 180 * 2 ** (t / 2 + np.sin(2 * np.pi * 5 * t) / 24)
    yield np.repeat([200., 300., 150., 250.], RATE // 2)


def generate(root):
    root.mkdir(parents=True)
    split = {
        "sample_rate": RATE,
        "hop_size": HOP,
        "corpora": {"Smoke": {"fmin": 65, "fmax": 400}},
        "design": {"identity": "identity", "panels": {"identity": []},
                   "factors": [], "carrier": []},
    }
    (root / "dataset.json").write_text(json.dumps(split, indent=2) + "\n")
    test = root / "Smoke" / "test"
    audio = test / "audio" / "identity"
    labels = test / "labels"
    audio.mkdir(parents=True)
    labels.mkdir()

    # Start and end halfway between frame centres so the 8 ms fades do
    # not put a zero-amplitude sample at a voiced reference timestamp.
    pad = 16 * HOP
    fade = np.linspace(0, 1, HOP // 2)
    for index, hz in enumerate(signals()):
        tone = bandlimited_frequency_path(hz, sample_rate=RATE, waveform="sawtooth")
        tone[:len(fade)] *= fade
        tone[-len(fade):] *= fade[::-1]
        edges = (pad - HOP // 2, pad + HOP // 2)
        samples = np.pad(0.5 * tone, edges)
        pitch = np.pad(hz, edges)[::HOP].astype(np.float32)
        sf.write(audio / f"{index:07d}.flac", samples, RATE, subtype="PCM_16")
        np.savez_compressed(labels / f"{index:07d}.npz", pitch=pitch,
                            trusted=np.ones(pitch.shape, dtype=bool))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the split")
    generate(parser.parse_args().output)
