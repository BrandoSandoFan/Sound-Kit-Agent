"""Eight bars using every instrument: `python -m examples.demo` writes out/demo.mp3 and .ogg."""
from pathlib import Path

from soundkit import mix
from soundkit.chant import Choir
from soundkit.core import SR, Timeline, parse_melody, place
from soundkit.drums import Kit
from soundkit.strings import amp, bass, lap_steel, pick, strum

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "out"
CHORDS = ["Dm", "Dm", "Bb", "A7"] * 2
ROOTS = {"Dm": 38, "Bb": 46, "A7": 45}


def main():
    t = Timeline(0.5, [("a", 8, 120, 120, 0)])  # section, bars, start bpm, end bpm, key
    n = int((t.end + 2) * SR)
    drums, lead, guitar, low = (np.zeros((n, 2)) for _ in range(4))
    kit, rng = Kit(t, drums), np.random.default_rng(1)

    for bar, name in enumerate(CHORDS):
        kit.pattern("a", bar, "tom_lo", "9.....7.....7...")
        kit.pattern("a", bar, "bongo_hi", "....7..5....7.5.")
        kit.pattern("a", bar, "shaker", "6.4.7.4.6.4.7.4.")
        for beat in (0, 2):
            when = t.time("a", bar * 4 + beat)
            bass(low, when, ROOTS[name])
            pick(guitar, when, ROOTS[name] + 12, pan=-0.3)
            strum(guitar, t.time("a", bar * 4 + beat + 1), name, pan=0.4, rng=rng)

    notes, _ = parse_melody("A4:1 D5:1~ F5:2' | E5:1~ D5:1~ A4:2' | Bb4:1 D5:1~ F5:2' | E5:3' r:1 " * 2)
    start, x = lap_steel(notes, lambda beat: float(t.time("a", beat)))
    place(lead, amp(x), start)

    choir = Choir(t, seed=1)
    for bar in (2, 3, 6, 7):
        choir.sing("a", bar * 4, "ha:0:4 ma:3:4 LU:7:8", root=50)

    total = (mix.level(drums, -18) + mix.level(lead, -20) + mix.level(guitar, -25)
             + mix.level(low, -22) + mix.level(choir.render(n), -21))
    OUT.mkdir(exist_ok=True)
    for kind in ("mp3", "ogg"):
        mix.export(mix.master(total), OUT / f"demo.{kind}", "Demo")


if __name__ == "__main__":
    main()
