"""Measurements that catch what a meter reading of the whole mix hides.

`python -m soundkit.check track.ogg 1.6` reports on a finished loop with 1.6 s bars.
`python -m soundkit.check build/choir.npy` lists the clicks in one stem.
`audibility(part, rest)` tells you whether a part can be heard under the others.
"""
import sys

import numpy as np
import pyloudnorm
import soundfile as sf
from scipy.signal import butter, sosfiltfilt

from .core import SR

BANDS = [(20, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000),
         (4000, 8000), (8000, 16000)]
# Octave bands that carry a voice or a melody, and roughly how much each one matters
_VOICE = [(200, 350, .08), (350, 700, .17), (700, 1400, .25), (1400, 2800, .30), (2800, 5600, .20)]


def _power(x, size=4096):
    """Power in every frame (rows) and frequency bin (columns)."""
    x = x.mean(1) if x.ndim == 2 else x
    n = len(x) // size
    return np.abs(np.fft.rfft(x[:n * size].reshape(n, size) * np.hanning(size))) ** 2


def audibility(part, rest):
    """How well `part` cuts through `rest`, from 0 (buried) to 1 (on its own).

    Works like the speech intelligibility index: in each band that matters to the ear,
    15 dB above the rest counts fully and 15 dB below counts for nothing. Only
    moments when the part is sounding are counted.
    """
    a, b = _power(part), _power(rest)
    active = a.sum(1) > a.sum(1).max() * 1e-3
    hz = np.fft.rfftfreq(4096, 1 / SR)
    score = 0
    for lo, hi, weight in _VOICE:
        k = (hz >= lo) & (hz < hi)
        gap = 10 * np.log10((a[active][:, k].sum(1) + 1e-12) / (b[active][:, k].sum(1) + 1e-12))
        score += weight * np.clip((gap + 15) / 30, 0, 1).mean()
    return score


def spikes(x):
    """Times, in seconds, of sharp clicks in a stem of voices or other sustained sound.

    A click is a 2 ms stretch whose treble is three times the usual, and big enough to
    hear. Drums and plucked strings are meant to have sharp starts, so do not use it on
    them. Look at the waveform of what it finds: a bright vowel can set it off.
    """
    x = x.mean(1) if x.ndim == 2 else x
    size = SR // 500
    n = len(x) // size
    high = sosfiltfilt(butter(4, 4000, "hp", fs=SR, output="sos"), x)
    treble = np.abs(high[:n * size]).reshape(n, size).max(1)
    full = np.abs(x[:n * size]).reshape(n, size).max(1)
    sounding = full > full.max() * 1e-3
    if not sounding.any():
        return []
    hit = (treble > 3 * np.quantile(treble[sounding], 0.9)) & (treble > 0.1 * np.quantile(full[sounding], 0.9))
    return list((np.flatnonzero(np.diff(hit.astype(int), prepend=0) == 1) * size) / SR)


def balance(groups):
    """Print the audibility of each named bus against all of the others."""
    total = sum(groups.values())
    for name, x in groups.items():
        print(f"  {name:10s} level {10 * np.log10((x ** 2).mean() + 1e-12):6.1f} dB"
              f"   audibility {audibility(x, total - x):.2f}")


def report(path, bar=None):
    """Loudness, dynamics and tone of a file, and the quality of its loop join."""
    x, rate = sf.read(path, always_2d=True)
    meter = pyloudnorm.Meter(rate)
    print(f"{path}: {len(x) / rate:.3f}s, {meter.integrated_loudness(x):.1f} LUFS, "
          f"peak {20 * np.log10(np.abs(x).max()):.1f} dB")
    mono = x.mean(1)
    usual = np.quantile(np.abs(np.diff(mono)), 0.999)
    print(f"  join: step {abs(mono[0] - mono[-1]):.3f}, ordinary steps reach {usual:.3f}")
    if bar:
        print(f"  {len(x) / rate / bar:.4f} bars of {bar:g} s")
    chunk = int((bar * 8 if bar else 12) * rate)
    print("  from      LUFS  swing  | share of energy in dB: "
          + " ".join(f"{lo:>5}" for lo, _ in BANDS) + " Hz up")
    hz = np.fft.rfftfreq(4096, 1 / rate)
    for i in range(0, len(x) - chunk // 2, chunk):
        y = x[i:i + chunk]
        step = rate // 5
        level = [20 * np.log10(y[j:j + step].std() + 1e-9) for j in range(0, len(y) - step, step // 2)]
        p = _power(y).sum(0)
        tone = " ".join(f"{10 * np.log10(p[(hz >= lo) & (hz < hi)].sum() / p.sum() + 1e-9):5.0f}"
                        for lo, hi in BANDS)
        print(f"  {i / rate:5.1f}s  {meter.integrated_loudness(y):6.1f}  "
              f"{np.percentile(level, 95) - np.percentile(level, 5):4.1f} dB | {'':22}{tone}")


if __name__ == "__main__":
    if sys.argv[1].endswith(".npy"):
        found = spikes(np.load(sys.argv[1]).astype(float))
        print(f"{len(found)} clicks", " ".join(f"{t:.3f}s" for t in found[:40]))
    else:
        report(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
