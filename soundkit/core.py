"""Shared pieces: sample loading, note names, the tempo map and stereo placement."""
import re
from fractions import Fraction
from functools import lru_cache

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .fetch import ROOT

SR = 44100
_STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(name):
    """'A4' -> 69, 'C#5' -> 73, 'Bb3' -> 58."""
    letter, accidental, octave = re.fullmatch(r"([A-G])([#b]?)(-?\d)", name).groups()
    return _STEPS[letter] + {"#": 1, "b": -1, "": 0}[accidental] + 12 * (int(octave) + 1)


def db(x):
    return 10 ** (x / 20)


@lru_cache(maxsize=None)
def load(path, trim=True):
    """Mono float sample at SR, starting on its attack and peaking at 1."""
    x, rate = sf.read(ROOT / path, always_2d=True)
    x = x.mean(1)
    if rate != SR:
        ratio = Fraction(SR, rate)
        x = resample_poly(x, ratio.numerator, ratio.denominator)
    peak = np.abs(x).max()
    if trim:
        x = x[max(0, np.argmax(np.abs(x) > peak * 0.06) - 40):].copy()
        x[:20] *= np.linspace(0, 1, 20)
    return x / peak


@lru_cache(maxsize=4096)
def pitched(path, semitones):
    """The sample played back faster or slower."""
    x = load(path)
    if abs(semitones) < 0.01:
        return x
    ratio = Fraction(2 ** (-semitones / 12)).limit_denominator(120)
    return resample_poly(x, ratio.numerator, ratio.denominator)


class Timeline:
    """Sections of 4/4 bars, each with its own tempo, tempo ramp and key.

    `Timeline(lead_in, [(name, bars, bpm_start, bpm_end, key), ...])`; `time(name, beat)`
    gives seconds, and beats may run past either end of the section.
    """

    def __init__(self, lead_in, sections):
        self.names, self.key, self.bars, self.beat0 = [], {}, {}, {}
        beats, times, beat, now = [-64.0], [lead_in - 64 * 60 / sections[0][2]], 0.0, lead_in
        for name, bars, bpm0, bpm1, key in sections:
            self.names.append(name)
            self.key[name], self.bars[name], self.beat0[name] = key, bars, beat
            grid = np.arange(0, bars * 4, 0.125)
            step = 60 / np.interp(grid + 0.0625, [0, bars * 4], [bpm0, bpm1]) * 0.125
            beats.extend(beat + grid)
            times.extend(now + np.concatenate([[0], np.cumsum(step)[:-1]]))
            now += step.sum()
            beat += bars * 4
        self.end, self.last_bpm = now, sections[-1][3]
        beats += [beat, beat + 64]
        times += [now, now + 64 * 60 / self.last_bpm]
        self._beats, self._times = np.array(beats), np.array(times)

    def time(self, section, beat=0.0):
        return np.interp(self.beat0[section] + beat, self._beats, self._times)


def place(buffer, x, start, gain=1.0, pan=0.0):
    """Add mono or stereo `x` into the stereo buffer; constant-power pan, -1 to 1."""
    i = int(round(start * SR))
    if i < 0:
        x, i = x[-i:], 0
    n = min(len(x), len(buffer) - i)
    if n <= 0:
        return
    angle = (pan + 1) * np.pi / 4
    sides = np.array([np.cos(angle), np.sin(angle)]) * gain * (1 if x.ndim == 2 else 2 ** 0.5)
    buffer[i:i + n] += (x[:n] if x.ndim == 2 else x[:n, None]) * sides


def fade(x, attack=0.002, release=0.03):
    x = x.copy()
    a, r = min(int(attack * SR), len(x)), min(int(release * SR), len(x))
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if r:
        x[-r:] *= np.linspace(1, 0, r) ** 2
    return x


def parse_melody(text):
    """'A4:.5 D5:1.5~ F5:2' -> [(beat, pitch, length, flags)], with r for a rest.

    Flags after the length: ~ slide in from the previous note without re-plucking,
    ' scoop up from below, , fall away at the end, ^ accent.
    """
    notes, beat = [], 0.0
    for token in text.split():
        if token == "|":
            continue
        name, length, flags = re.fullmatch(r"([^:]+):([\d.]+)(.*)", token).groups()
        length = float(length)
        if name != "r":
            notes.append((beat, midi(name), length, flags))
        beat += length
    return notes, beat
