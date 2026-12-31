"""Plucked strings: a gliding lap steel, a strummed ukulele and a picked guitar."""
import numpy as np
from scipy.ndimage import map_coordinates, uniform_filter1d
from scipy.signal import butter, sosfilt

from .core import ROOT, SR, fade, load, midi, pitched, place

BRIDGE = "eguitar/samples/bridge/"
STEEL_NOTES = {
    52: "E3_s3", 55: "G3_s4", 59: "B3_s5", 61: "C#4_s5", 64: "E4_s6", 67: "G4_s6",
    71: "B4_s6", 72: "C5_s6", 74: "D5_s6", 77: "F5_s6", 80: "G#5_s6", 82: "A#5_s6", 85: "C#6_s6",
}


def _smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def lap_steel(notes, seconds, transpose=0, vibrato=0.30, rate=5.6, sustain=0.6, slide=0.10,
              seed=0):
    """Render one line of parsed notes as a lap steel; `seconds(beat)` gives the time.

    Real electric guitar notes are read back at a continuously varying speed, so the
    bar really slides between pitches. Returns (start time, mono signal).
    """
    rng = np.random.default_rng(seed)
    groups = []
    for note in notes:
        if "~" in note[3] and groups:
            groups[-1].append(note)
        else:
            groups.append([note])
    start = seconds(notes[0][0]) - 0.05
    out = np.zeros(int((seconds(notes[-1][0] + notes[-1][2]) - start + 1.5) * SR))
    for g, group in enumerate(groups):
        t0 = seconds(group[0][0])
        t1 = seconds(group[-1][0] + group[-1][2])
        following = seconds(groups[g + 1][0][0]) if g + 1 < len(groups) else t1 + 1
        release = 0.07 if following - t1 < 0.05 else 0.35
        n = int((t1 - t0 + release) * SR)
        t = np.arange(n) / SR
        pitch = np.full(n, float(group[0][1] + transpose))
        depth = np.zeros(n)
        for k, (beat, p, length, flags) in enumerate(group):
            a, b = seconds(beat) - t0, seconds(beat + length) - t0
            if k:
                pitch += (p - group[k - 1][1]) * _smooth((t - a + slide * 0.6) / slide)
            if b - a > 0.3:
                depth = np.maximum(depth, _smooth((t - a - 0.16) / 0.3) * _smooth((b - t) / 0.06))
            if "," in flags:
                pitch -= 5 * _smooth((t - b + 0.28) / 0.5)
        first, flags = group[0], group[0][3]
        scoop = 2.2 if "'" in flags else 0.7 if first[2] >= 1 else 0.25
        pitch -= scoop * (1 - _smooth(t / (0.15 if "'" in flags else 0.07)))
        speed = rate * (1 + 0.04 * np.sin(2 * np.pi * 0.7 * t + rng.uniform(0, 6)))
        pitch += vibrato * depth * np.sin(2 * np.pi * np.cumsum(speed) / SR)
        pitch += rng.normal(0, 0.03)

        top = np.median(pitch)
        base = max((m for m in STEEL_NOTES if m <= top + 1), default=52)
        x = load(f"{BRIDGE}{STEEL_NOTES[base]}_0{rng.integers(1, 3)}.flac")
        where = np.cumsum(2 ** ((pitch - base) / 12))
        y = map_coordinates(x, [where], order=3, mode="constant")
        # Even out the decay, as the player's volume pedal does.
        level = np.sqrt(uniform_filter1d(y ** 2, int(0.05 * SR))) + 1e-4
        y *= (level.max() / np.maximum(level, level.max() * 0.03)) ** sustain
        y = fade(y, 0.003, release) / (np.abs(y).max() + 1e-9)
        y *= 1.0 if "^" in flags else 0.85
        i = int((t0 - start) * SR)
        out[i:i + n] += y[:len(out) - i]
    return start, out


def amp(x, drive=2.0, tone=4800, presence=0.5):
    """A small valve amp and its speaker."""
    x = sosfilt(butter(1, 180, "hp", fs=SR, output="sos"), x)
    y = np.tanh(drive * x + 0.12) - np.tanh(0.12)
    y += presence * sosfilt(butter(1, [1500, 3200], "bp", fs=SR, output="sos"), y)
    y = sosfilt(butter(3, tone, "lp", fs=SR, output="sos"), y)
    y = sosfilt(butter(2, 130, "hp", fs=SR, output="sos"), y)
    return y / np.tanh(drive)


CHORDS = {"": (0, 4, 7), "m": (0, 3, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
          "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "6/9": (0, 4, 7, 9, 14),
          "7b9": (0, 4, 7, 10, 13)}


def chord(name):
    """'Dm6' -> pitch classes, root first."""
    cut = 2 if name[1:2] in ("#", "b") else 1
    root = midi(name[:cut] + "4") % 12
    return [(root + i) % 12 for i in CHORDS[name[cut:]]]


def below(pitch, classes, distance=3):
    """The nearest chord tone at least `distance` semitones under a melody note."""
    p = pitch - distance
    while p % 12 not in classes:
        p -= 1
    return p


UKE = {60: "C4", 62: "D4", 64: "E4", 66: "F#4", 67: "G4", 69: "A4", 71: "B4", 73: "C#5",
       75: "D#5", 77: "F5", 79: "G5", 81: "A5", 84: "C6"}


def _nearest(table, pitch):
    base = min(table, key=lambda m: (abs(m - pitch), m))
    return table[base], pitch - base


def strum(buffer, when, name, transpose=0, velocity=0.8, up=False, length=0.4, pan=0.0,
          gain=1.0, rng=None):
    """One ukulele strum of a chord on GCEA strings, lowest frets first."""
    rng = rng or np.random.default_rng()
    classes = [(c + transpose) % 12 for c in chord(name)]
    voicing = [next(s + f for f in range(12) if (s + f) % 12 in classes) for s in (67, 60, 64, 69)]
    for k, p in enumerate(reversed(voicing) if up else voicing):
        file, shift = _nearest(UKE, p)
        x = pitched(f"ukulele/samples/{file}.flac", shift)[:int(length * SR)]
        place(buffer, fade(x, 0.001, length * 0.6), when + k * 0.009 + rng.normal(0, 0.0015),
              gain * velocity * rng.uniform(0.75, 1.0) * 0.5, pan)


def chuck(buffer, when, velocity=0.8, pan=0.0, gain=1.0):
    place(buffer, load("ukulele/samples/chuck.wav"), when, gain * velocity, pan)


def pick(buffer, when, pitch, length=1.0, velocity=0.8, pan=0.0, gain=1.0):
    """One note on the steel-string acoustic guitar."""
    layer = {int(f.stem[3:]): f for f in ROOT.glob("steel/*/samples/HV_*.wav")}
    if velocity < 0.6:
        layer |= {int(f.stem[3:]): f for f in ROOT.glob("steel/*/samples/MV_*.wav")}
    file, shift = _nearest(layer, pitch)
    x = pitched(str(file.relative_to(ROOT)), shift)[:int(length * SR)]
    place(buffer, fade(x, 0.001, min(0.25, length * 0.5)), when, gain * velocity, pan)


BASS = {36: "C2_s1", 40: "E2_s1", 41: "F2_s1", 45: "A2_s2", 48: "C3_s2"}


def bass(buffer, when, pitch, length=0.4, velocity=0.8, gain=1.0):
    """A short, dull bass note from the low guitar strings."""
    file, shift = _nearest(BASS, pitch)
    x = pitched(f"{BRIDGE}{file}_01.flac", shift)[:int(length * SR)]
    x = sosfilt(butter(2, 700, "lp", fs=SR, output="sos"), x)
    place(buffer, fade(x, 0.004, length * 0.5), when, gain * velocity)
