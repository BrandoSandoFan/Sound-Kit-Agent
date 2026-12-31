"""A chanting choir played from recordings of real singers.

The recordings are not resynthesised. Each sung note is cut into single vocal cycles,
which are laid back down closer together or further apart to set the new pitch
(TD-PSOLA), so a voice keeps its own tone, roughness, wobble and breath. The p, t, k
and h sounds are cut from recorded speech, and a choir sounds each of them once.

Lines are written as syllables, e.g. "pa:7:4 pa:5:2 'i:3:2 nui:0:6 .:2", meaning
syllable:semitones above the root:length in sixteenths, with capitals stressed and "."
for a rest. A syllable is an optional consonant (h k l m n p t w, or ' for a glottal
stop) and one or two of the vowels a e i o u. That covers Hawaiian, and much of
Japanese, Maori and Latin.

Use each singer only once at a time. The same recording stacked a few milliseconds
apart sounds metallic.

For words to be understood, every voice must sing the same syllables at the same
moment: keep `loose` small and do not overlap different words.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pyworld
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from .core import ROOT, SR, load

VOWELS = "aeiou"
CACHE = ROOT.parent / "build" / "voices"
TAKES = ("scales_belt", "long_forte")


def _filter(x, kind, hz, order=2):
    return sosfilt(butter(order, hz, kind, fs=SR, output="sos"), x)


def _marks(x, f0, hop):
    """One mark per vocal cycle: sample position and period, through every voiced stretch."""
    smooth = sosfiltfilt(butter(4, 900, "lp", fs=SR, output="sos"), x)
    at, period = [], []
    voiced = np.flatnonzero(f0 > 0)
    for run in np.split(voiced, np.flatnonzero(np.diff(voiced) > 1) + 1):
        if len(run) < 20:
            continue
        pos, end = run[0] * hop, min(run[-1] * hop, len(x) - 1)
        first = True
        while True:
            exact = SR / f0[min(pos // hop, run[-1])]
            p = int(exact)
            lo, hi = (pos, pos + p) if first else (pos + int(0.8 * p), pos + int(1.2 * p))
            if hi >= end:
                break
            pos = lo + int(np.argmax(smooth[lo:hi]))
            first = False
            at.append(pos)
            period.append(exact)
    return np.array(at), np.array(period)


def _analyse(path):
    """Cut a take into steady notes. Returns audio, marks, periods and a note table."""
    x = sosfilt(butter(2, 60, "hp", fs=SR, output="sos"), load(path, trim=False))
    f0, t = pyworld.harvest(x, SR, f0_floor=70, f0_ceil=500, frame_period=5.0)
    hop = int(SR * 0.005)
    at, period = _marks(x, f0, hop)
    midi = np.where(f0 > 0, 69 + 12 * np.log2(np.maximum(f0, 1) / 440), 0)
    centre = median_filter(midi, 41)  # ignores vibrato, keeps the steps of a scale
    notes, a = [], None
    for i in range(len(f0) + 1):
        steady = i < len(f0) and f0[i] > 0 and abs(midi[i] - centre[i]) < 1.3 \
            and (a is None or abs(centre[i] - centre[a]) < 0.6)
        if steady and a is None:
            a = i
        elif not steady and a is not None:
            if i - a >= 40:  # 0.2 s
                first, last = np.searchsorted(at, [(a + 4) * hop, (i - 4) * hop])
                if last - first > 12:
                    notes.append((first, last - 1, np.median(midi[a:i])))
            a = None
    treble = np.abs(sosfiltfilt(butter(4, 4000, "hp", fs=SR, output="sos"), x))

    def cracked(first, last):
        """Whether a note has a crack or mouth click in it, which every loop would replay."""
        seg = treble[at[first]:at[last]]
        peaks = seg[:len(seg) // 88 * 88].reshape(-1, 88).max(1)
        return peaks.max() > 2.5 * np.quantile(peaks, 0.9)

    notes = [n for n in notes if not cracked(*n[:2])] or notes
    # Each note carries the gain that evens out its loudness. The audio itself is left
    # alone: scaling one stretch of it would put a click at both ends.
    notes = [(first, last, midi_, 0.1 / (np.sqrt(np.mean(x[at[first]:at[last]] ** 2)) + 1e-9))
             for first, last, midi_ in notes]
    return x, at, period, np.array(notes).reshape(-1, 4)


@lru_cache(maxsize=None)
def voice(man):
    """Every vowel of singer `man` (1 to 11), analysed once and cached.

    Also makes the muffled copies that the voiced consonants are played from.
    """
    file = CACHE / f"u{man}.npz"
    if not file.exists():
        out = {}
        for v in VOWELS:
            for take in TAKES:
                path = f"vocalset/m{man}_{take}_{v}.wav"
                for name, a in zip(("x", "at", "period", "notes"), _analyse(path)):
                    out[f"{v}_{take}_{name}"] = a
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(file, **out)
    data = np.load(file)
    bank = {v: {take: [data[f"{v}_{take}_{n}"] for n in ("x", "at", "period", "notes")] for take in TAKES}
            for v in VOWELS}
    muffle = {"m": ("u", lambda x: _filter(x, "lp", 320, 3)),
              "n": ("i", lambda x: _filter(x, "lp", 360, 3) + 0.12 * _filter(x, "bp", (1300, 1800))),
              "l": ("e", lambda x: _filter(x, "lp", 480) + 0.35 * _filter(x, "bp", (1000, 1400))
                    + 0.15 * _filter(x, "bp", (2500, 3000)))}
    for name, (vowel, f) in muffle.items():
        bank[name] = {take: [f(src[0]), *src[1:]] for take, src in bank[vowel].items()}
    bank["w"] = bank["u"]
    return bank


def complete_voices():
    return [m for m in range(1, 12)
            if all((ROOT / "vocalset" / f"m{m}_{take}_{v}.wav").exists() for v in VOWELS for take in TAKES)]


class _Note:
    """A recorded note, from which single cycles can be taken at any moment."""

    def __init__(self, bank, sound, midi, seconds, rng):
        found = [(abs(n[2] - midi), take, n) for take in TAKES for n in bank[sound][take][3]]
        if seconds > 0.55:  # a long held take, if one is near enough
            found = [f for f in found if f[1] == "long_forte" and f[0] < 2] or found
        nearest = min(f[0] for f in found)
        close = [f for f in found if f[0] <= nearest + 0.5]
        # Looping a very short note back and forth flutters, so take a longer one if it is near
        at = {t: bank[sound][t][1] for t in TAKES}
        close = [f for f in found if f[0] <= nearest + 1.0
                 and at[f[1]][int(f[2][1])] - at[f[1]][int(f[2][0])] >= seconds * SR] or close
        _, take, (first, last, self.midi, self.gain) = close[rng.integers(len(close))]
        self.x, self.at, self.period = bank[sound][take][:3]
        self.first, self.last = int(first), int(last)
        self.begin, self.span = self.at[self.first], self.at[self.last] - self.at[self.first]
        self.offset = int(rng.uniform(0, 0.3) * self.span)

    def cycle(self, samples_in):
        """The cycle playing `samples_in` after the note began, looping back and forth.

        Returns it with its length and how far, in semitones, the singer had strayed
        from the note at that moment.
        """
        pos = (self.offset + samples_in) % (2 * self.span)
        pos = self.begin + (pos if pos < self.span else 2 * self.span - pos)
        k = min(max(int(np.searchsorted(self.at, pos)), self.first), self.last)
        m, p = self.at[k], self.period[k]
        stray = np.clip(12 * np.log2(SR / p / 440) + 69 - self.midi, -0.5, 0.5)
        return self.x[m - int(p):m + int(p)] * self.gain, p, stray


# The vowel to borrow a consonant from, nearest first, when a speaker lacks one
NEAR = {"a": "aoeui", "e": "eiaou", "i": "ieauo", "o": "ouaei", "u": "uoaie"}


def _voiced(clip):
    """Whether any of a cut still has the speaker's voice in it."""
    n = min(len(clip), int(0.02 * SR))
    for i in range(0, len(clip) - n + 1, int(0.005 * SR)):
        s = clip[i:i + n] - clip[i:i + n].mean()
        power = (s ** 2).sum()
        if power > 1e-4:
            f = np.abs(np.fft.rfft(s, 2 * n)) ** 2
            if np.fft.irfft(f)[SR // 350:min(SR // 75, n)].max() > 0.5 * power:
                return True
    return False


@lru_cache(maxsize=None)
def consonants():
    """Recorded p, t, k and h of each speaker, by (consonant, following vowel).

    Only the smoother half of each speaker's cuts is kept: the rest have mouth clicks
    or sharp spikes that stand out as glitches under singing.
    """
    speakers = []
    for path in sorted((ROOT / "arctic").glob("*.npz")):
        data = np.load(path)
        up, down = SR // 100, int(data["rate"]) // 100
        found = {}
        for name in data.files:
            if name == "rate":
                continue
            sound, vowel, _ = name.split("_")
            clip = resample_poly(data[name].astype(float), up, down)
            clip = clip[:int((0.08 if sound == "h" else 0.035) * SR)]
            if len(clip) < 0.012 * SR or _voiced(clip):  # voice would blip at the wrong pitch
                continue
            clip = sosfiltfilt(butter(2, 200, "hp", fs=SR, output="sos"), clip)  # no thumps
            rise, fall = (0.02, 0.025) if sound == "h" else (0.003, 0.012)
            ramp = np.arange(len(clip))
            clip *= np.sin(np.pi / 2 * np.clip(ramp / (rise * SR), 0, 1)) ** 2
            clip *= np.sin(np.pi / 2 * np.clip(ramp[::-1] / (fall * SR), 0, 1)) ** 2
            spiky = np.abs(clip).max() / (clip.std() + 1e-9)
            if sound == "h":
                clip *= 0.025 / (clip.std() + 1e-9)
            else:  # well under the singing: a burst as loud as a vowel is heard as a click
                clip *= 0.065 / (np.abs(clip).max() + 1e-9)
            found.setdefault((sound, vowel), []).append((spiky, clip))
        speakers.append({key: [c for _, c in sorted(cuts, key=lambda c: c[0])[:(len(cuts) + 1) // 2]]
                         for key, cuts in found.items()})
    if not speakers:
        raise FileNotFoundError("no consonants: run `python -m soundkit.fetch`")
    return speakers


def _consonant(sound, vowel, speaker, rng):
    speakers = consonants()
    for v in NEAR[vowel]:
        for k in range(len(speakers)):
            clips = speakers[(speaker + k) % len(speakers)].get((sound, v))
            if clips:
                return clips[rng.integers(len(clips))]
    raise KeyError(f"no recording of {sound}{vowel}")


# How long each voiced consonant lasts and how long it takes to open into the vowel
VOICED = {"m": (0.075, 0.025), "n": (0.07, 0.025), "l": (0.055, 0.03), "w": (0.05, 0.08)}
CLOSED = {"p": 0.055, "k": 0.055, "t": 0.05, "'": 0.06}


def _syllable(bank, rng, out, on, off, syllable, midi, warp):
    """Add one syllable to `out`; `on` is when its vowel starts and `off` when it stops."""
    stressed = syllable.isupper()
    s = syllable.lower()
    consonant = "" if s[0] in VOWELS else s[0]
    vowels = s[len(consonant):]
    length = off - on
    lead, opening = VOICED.get(consonant, (0, 0))
    begin = on - lead
    main = _Note(bank, vowels[0], midi, length, rng)
    second = _Note(bank, vowels[1], midi, length, rng) if len(vowels) > 1 else None
    voiced = _Note(bank, consonant, midi, length, rng) if consonant in VOICED else None

    n = int((off - begin) * SR)
    pad = int(0.05 * SR)
    y = np.zeros(n + 2 * pad)
    pos = 0.0
    vibrato = rng.uniform(4.8, 5.6), rng.uniform(0, 6)
    while pos < n:
        sec = pos / SR - lead  # time since the vowel began
        u = np.clip(sec / length, 0, 1)
        grain, p, stray = main.cycle(int(pos))
        layers = [(1.0, grain, p)]
        if second is not None:
            a = np.clip((u - 0.35) / 0.35, 0, 1)
            layers = [(1 - a, grain, p), (a, *second.cycle(int(pos))[:2])]
        if voiced is not None:
            a = np.clip(sec / opening + 0.5, 0, 1)
            if a < 1:
                layers = [(w * a, g, q) for w, g, q in layers]
                layers.append(((1 - a) * 0.9, *voiced.cycle(int(pos))[:2]))
        bend = (-0.8 if stressed else -0.4) * np.exp(-max(sec, 0) / 0.05) - 0.35 * u ** 3
        if length > 0.55:
            bend += 0.2 * np.clip((sec - 0.3) / 0.4, 0, 1) * np.sin(2 * np.pi * vibrato[0] * sec + vibrato[1])
        period = SR / (440 * 2 ** ((midi + bend + stray - 69) / 12))
        for weight, g, q in layers:
            if weight <= 0:
                continue
            g = g * np.hanning(len(g))
            if warp != 1:  # stretching each cycle makes the singer sound bigger
                size = int(len(g) / warp)
                g = np.interp(np.linspace(0, len(g) - 1, size), np.arange(len(g)), g)
            start = pad + pos - len(g) / 2
            i = int(np.floor(start))  # place the cycle between samples, not just on them
            g = np.interp(np.arange(len(g) + 1) - (start - i), np.arange(len(g)), g, left=0, right=0)
            if i >= 0 and i + len(g) <= len(y):
                y[i:i + len(g)] += g * weight * np.sqrt(period / q)
        pos += period

    t = (np.arange(len(y)) - pad) / SR
    # Curved ramps, starting a moment early: a straight cut into the first cycle clicks
    attack = 0.016 if consonant in CLOSED else 0.03
    env = (np.sin(np.pi / 2 * np.clip((t + 0.006) / attack, 0, 1))
           * np.sin(np.pi / 2 * np.clip((off - begin - t) / 0.07, 0, 1))) ** 2
    env *= 1 - (0.3 if stressed else 0.2) * np.clip((t - lead) / max(length, 0.1), 0, 1)
    y *= env * (1.25 if stressed else 0.95)
    out_at = int(begin * SR) - pad
    _add(out, y, out_at)


def _add(out, y, at):
    i, j = max(0, at), min(len(out), at + len(y))
    if j > i:
        out[i:j] += y[i - at:j - at]


def _sing(job):
    man, seed, warp, pan, events, length, loose, legato = job
    bank, rng = voice(man), np.random.default_rng(seed)
    out = np.zeros(length)
    # Nobody is late or sharp by the same amount twice, so draw both for every syllable
    lags = rng.normal(0, loose / 3) + rng.normal(0, loose, len(events))
    tunes = rng.normal(0, 0.11, len(events))
    for k, (start, end, syllable, pitch, gain) in enumerate(events):
        on = start + lags[k]
        off = end + lags[k] - (0.01 if legato else 0.03)
        if k + 1 < len(events):  # make room for the next consonant
            following = events[k + 1][2].lower()[0]
            room = CLOSED.get(following, VOICED.get(following, (0.07 if following == "h" else 0.01, 0))[0])
            off = min(off, events[k + 1][0] + lags[k + 1] - room)
        if off - on < 0.05 or on < 0.1:
            continue
        part = np.zeros(int((off - on + 0.5) * SR))
        start_at = int((on - 0.2) * SR)
        _syllable(bank, rng, part, 0.2, 0.2 + off - on, syllable, pitch + tunes[k], warp)
        _add(out, part * gain, start_at)
    return pan, out.astype(np.float32)


def fit(line, root, tones):
    """Move every syllable of a line to the nearest chord tone (pitch classes in `tones`)."""
    out = []
    for token in line.split():
        if token[0] != ".":
            syllable, offset, length = token.split(":")
            want = root + int(offset)
            note = min((want + d for d in range(-6, 7) if (want + d) % 12 in tones),
                       key=lambda n: (abs(n - want), -n))
            token = f"{syllable}:{note - root}:{length}"
        out.append(token)
    return " ".join(out)


class Choir:
    """A group of singers spread across the stereo field, singing in unison.

    `men` lists who sings (1 to 11). `size` defaults to one voice each.
    `warp` below 1 gives bigger, deeper men. `loose` is how far apart they drift in
    seconds. With `legato` syllables run into each other. With `stops` off the choir
    sings no p, t, k or h, leaving them to another choir with the same words: every
    extra copy of a consonant, a few milliseconds apart, is heard as a stutter.
    """

    def __init__(self, timeline, size=None, seed=0, spread=0.8, warp=1.0, men=None,
                 loose=0.009, legato=False, stops=True):
        self.loose, self.legato, self.stops = loose, legato, stops
        self.t, self.size, self.seed, self.spread, self.warp = timeline, size, seed, spread, warp
        self.men, self.events = men, []

    def sing(self, section, beat, line, root, gain=1.0):
        """Add a line; returns the beat it ends on."""
        for token in line.split():
            if token == "|":
                continue
            syllable, offset, sixteenths = (token.split(":") + ["0", "0"])[:3]
            if syllable == ".":
                beat += float(offset) / 4
                continue
            length = float(sixteenths) / 4
            self.events.append((float(self.t.time(section, beat)),
                                float(self.t.time(section, beat + length)),
                                syllable, root + float(offset), gain))
            beat += length
        return beat

    def render(self, length, workers=None):
        """Stereo stem of `length` samples."""
        rng = np.random.default_rng(self.seed)
        men = self.men or complete_voices()
        size = self.size or len(men)
        for man in men:
            voice(man)  # analyse once, before the workers start
        events = sorted(self.events)
        pans = np.linspace(-self.spread, self.spread, size) if size > 1 else [0.0]
        jobs = [(men[i % len(men)], [self.seed, i], self.warp * rng.uniform(0.97, 1.03), pan, events,
                 length, self.loose, self.legato) for i, pan in enumerate(rng.permutation(pans))]
        out = np.zeros((length, 2))
        with ProcessPoolExecutor(workers or os.cpu_count()) as pool:
            for pan, y in pool.map(_sing, jobs):
                angle = (pan + 1) * np.pi / 4
                out += y[:, None] * np.array([np.cos(angle), np.sin(angle)])
        if self.stops:
            sounds = np.zeros(length)
            for start, _, syllable, _, gain in events:
                s = syllable.lower()
                if s[0] in "ptkh":
                    clip = _consonant(s[0], s[1], int(rng.integers(3)), rng)
                    # ending just as the vowel arrives, so that the two are heard as one
                    _add(sounds, clip * gain * np.sqrt(size), int((start + 0.02) * SR) - len(clip))
            out += sounds[:, None] * 0.7
        out = sosfilt(butter(2, 50, "hp", fs=SR, output="sos"), out, axis=0)
        return out / (np.abs(out).max() + 1e-9)
