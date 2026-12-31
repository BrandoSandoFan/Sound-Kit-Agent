"""Hand percussion: step patterns played on round-robin samples."""
from functools import lru_cache

import numpy as np

from .core import SR, fade, pitched, place, ROOT

M = "vcsl/Membranophones/Struck Membranophones/"
I = "vcsl/Idiophones/Struck Idiophones/"

# voice -> (glob for loud hits, glob for soft hits, semitones, pan, seconds, gain)
KIT = {
    # Low skins
    "tom_lo": (M + "Tom ?/**/TomL_HitM_v4*", M + "Tom ?/**/TomL_HitM_v3*", 0, 0, 0.7, 1.0),
    "tom_hi": (M + "Tom ?/**/TomH_HitS_v4*", M + "Tom ?/**/TomH_HitS_v3*", 3, 0.25, 0.5, 0.9),
    "frame": (M + "Frame Drum/HDrumL_Hit_v3*", M + "Frame Drum/HDrumL_Hit_v2*", 3, -0.2, 0.5, 0.8),
    # Slit logs, tuned up into a bright, cutting range
    "log_hi": (I + "Slit Drum/LogDrumHi*v3*", I + "Slit Drum/LogDrumHi*v2*", 19, -0.45, 0.16, 0.9),
    "log_lo": (I + "Slit Drum/LogDrumLo*v3*", I + "Slit Drum/LogDrumLo*v2*", 21, 0.45, 0.16, 0.9),
    "click": (I + "Woodblock/wood_click_f*", I + "Woodblock/wood_click_mp*", -5, 0.1, 0.12, 0.6),
    # Small sharp skins
    "bongo_hi": (M + "Bongos/BongoH_Hit1_v3*", M + "Bongos/BongoH_Hit1_v2*", 2, 0.35, 0.3, 0.8),
    "bongo_lo": (M + "Bongos/BongoL_Hit1_v3*", M + "Bongos/BongoL_Hit1_v2*", 1, 0.2, 0.35, 0.85),
    "slap": (M + "Darbuka/Darbuka_2_hit_vl2*", M + "Darbuka/Darbuka_3_hit_vl2*", 0, 0.3, 0.2, 0.7),
    "quinto": (M + "Conga/Quinto_HitN_v3*", M + "Conga/Quinto_HitN_v2*", 2, -0.3, 0.35, 0.85),
    "conga": (M + "Conga/Conga_HitN_v3*", M + "Conga/Conga_HitN_v2*", 0, -0.15, 0.4, 0.85),
    "clap": (I + "Claps/Clap_rr*", I + "Claps/Clap_rr*", 0, 0, 0.3, 0.6),
    "claves": (I + "Claves/Claves1_Hit_v3*", I + "Claves/Claves1_Hit_v2*", 0, 0.15, 0.2, 0.5),
    "shaker": (I + "Shaker, Large/LShaker_Hit*", I + "Shaker - Legacy/shake*", 0, -0.55, 0.16, 0.45),
    "rattle": (I + "Shaker - Legacy/shake*", I + "Shaker - Legacy/shake*", 3, 0.55, 0.12, 0.45),
}


@lru_cache(maxsize=None)
def _files(pattern):
    files = sorted(ROOT.glob(pattern))
    if not files:
        raise FileNotFoundError(pattern)
    return files


class Kit:
    def __init__(self, timeline, buffer, seed=1, kit=KIT):
        self.t, self.out, self.rng = timeline, buffer, np.random.default_rng(seed)
        self.kit, self.last = kit, {}

    def hit(self, voice, when, velocity=1.0, semitones=0.0, gain=1.0, pan=None):
        """One stroke at `when` seconds; velocity 0 to 1 picks the layer and the level."""
        loud, soft, tune, where, length, level = self.kit[voice]
        files = _files(loud if velocity > 0.55 else soft)
        choices = [f for f in files if f != self.last.get(voice)] or files
        path = self.last[voice] = choices[self.rng.integers(len(choices))]
        drift = self.rng.integers(-2, 3) * 0.12
        x = pitched(str(path.relative_to(ROOT)), tune + semitones + drift)
        x = fade(x[:int(length * SR)], 0, length * 0.5)
        place(self.out, x, when + self.rng.normal(0, 0.0025),
              level * gain * velocity ** 1.4 * self.rng.uniform(0.9, 1.08),
              where if pan is None else pan)

    def pattern(self, section, bar, voice, steps, gain=1.0, semitones=0.0):
        """Play a bar of digits: '9..5' is a loud stroke and a medium one.

        The bar is divided by however many digits there are, so 16 are sixteenths
        and 24 are triplets.
        """
        steps = steps.replace(" ", "")
        for i, digit in enumerate(steps):
            if digit != ".":
                beat = bar * 4 + i * 4 / len(steps)
                self.hit(voice, self.t.time(section, beat), int(digit) / 9, semitones, gain)

    def roll(self, voice, start, end, rate0, rate1, vel0, vel1, gain=1.0, climb=0.0):
        """A roll in seconds that changes speed, level and optionally pitch."""
        now = start
        while now < end:
            f = (now - start) / (end - start)
            self.hit(voice, now, vel0 + (vel1 - vel0) * f, climb * f, gain)
            now += 1 / (rate0 + (rate1 - rate0) * f)
