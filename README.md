# Sound Kit

A small Python toolkit for composing and mixing music from real recordings. You write
melodies, drum patterns and sung syllables as text; the kit re-pitches, layers, mixes
and masters them. The samples are included.

## Quick start

Needs Python 3.11+ and `ffmpeg`.

```sh
pip install -r requirements.txt
python -m examples.demo     # writes out/demo.mp3 and out/demo.ogg
```

The first render that uses voices analyses the recordings and caches the result in
`build/voices/`, so it is slower than later ones.

## Layout

| Path | What it holds |
| --- | --- |
| `soundkit/` | The toolkit |
| `samples/` | Every recording the instruments play (about 215 MB) |
| `examples/demo.py` | A short piece that uses every instrument |
| [`GUIDE.md`](GUIDE.md) | How to get a good result, and how to fix a bad one |
| [`CREDITS.md`](CREDITS.md) | Sample sources and licences |

| Module | What it does |
| --- | --- |
| `core` | `Timeline` (sections with their own bars, tempo ramp and key), `parse_melody`, sample loading and re-pitching, stereo placement |
| `strings` | `lap_steel` (slides, scoops, vibrato), `amp`, `strum` (ukulele), `pick` (acoustic guitar), `bass`, chord spelling and harmony lines |
| `drums` | `Kit` plays step patterns with round robins and velocity layers; add voices to `KIT` |
| `chant` | `Choir` sings the syllables, pitches and rhythms you type, with consonants and long held notes |
| `mix` | EQ, compression, reverb, echo, ducking, seamless loops (`wrap`, `around`), loudness mastering, MP3 and Ogg export |
| `check` | Reports loudness, dynamics, tone and the loop join, finds clicks, and scores how audible a part is |
| `fetch` | Downloads the samples; add a library to its table |

## Writing

**Melody.** `"A4:.5 D5:1.5~ F5:2' r:1"` is note and length in beats, with `r` for a rest.
Flags: `~` slide from the previous note, `'` scoop up, `,` fall away, `^` accent.

**Drums.** `kit.pattern(section, bar, voice, "9..5..7.")`: digits are stroke weight and
dots are rests. The bar is divided by the number of characters. Voices are the keys of
`KIT` in [`drums.py`](soundkit/drums.py).

**Voices.** `choir.sing(section, beat, "ha:0:2 ka:3:2 .:4", root=52)` is
syllable:semitones above the root:length in sixteenths. A syllable is an optional
consonant (`h k l m n p t w`, or `'` for a glottal stop) and one or two of `a e i o u`.
Capitals are stressed.

## Checking a render

```sh
python -m soundkit.check out/demo.ogg 2     # loudness, dynamics, tone, loop join; 2 s bars
python -m soundkit.check build/choir.npy    # clicks in a stem saved with numpy.save
```
