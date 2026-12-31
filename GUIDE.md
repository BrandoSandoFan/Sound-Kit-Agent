# Guide

Lessons from producing with this kit. The [README](README.md) covers the tools.

## Working order

1. Pick one instrument to carry the identity of the piece, and list what makes it sound
   like its style. For steel guitar that is slides, vibrato and parallel harmony.
   Protect those and treat everything else as replaceable.
2. Write the theme as text with `parse_melody` and render only the lead stem. If the
   tune is dull alone, no arrangement will rescue it.
3. Add drums and bass, then the backing, then voices.
4. Get a person to listen as soon as one section exists. Measurements catch wrong notes
   and a crushed mix. They miss sped-up voices, cartoonish strings and flatness, which
   one listen finds.
5. Only then write the other sections.

To save time:

- Check the score before rendering: melody lengths match the chord chart, drum bars have
  the intended number of steps, backing notes belong to the chord.
- Save each stem with `numpy.save` and re-render only the one you changed. Choirs take
  minutes and everything else takes seconds, so change the balance in the mix where you can.
- Keep the form (parts, their order, tempo and key) in data tables, apart from the code
  that renders it.

## Melody and rhythm

- Use long notes, and rest between phrases. If the lead, the backing and the drums all
  play fast notes, nothing stands out and the track sounds flat.
- Save quick runs for pickups into a new phrase.
- Let one layer be busy at a time. If the drums play sixteenths, the guitars hold.
- Fast plucked strings that step up and down in semitones sound like a cartoon chase.
  So do strums on every sixteenth.
- Sixth chords with a II7-V7 turnaround sound sunny and old-fashioned. Plain minor chords
  carry more weight.
- When a line has fixed intervals and the chord changes, some notes turn wrong. Use `fit`
  for voices and `below` for harmony lines.

## Voices

- Play the recordings. Taking a fraction of a second of each vowel apart and rebuilding
  it sounds tinny and synthetic. `Choir` re-pitches whole sung notes, so each singer
  keeps their own tone.
- Use each singer once. The same recording stacked milliseconds apart, a fixed delay and
  tuning per voice, and smoothing away the singers' own wobble all make a choir sound
  metallic. Redraw each voice's delay and tuning for every syllable.
- Stay close to the pitches that were recorded. Moves of 6 to 8 semitones sound thin.
- Use `mix.room` on voices. `mix.reverb` can add a metallic ring.
- Cut p, t, k and h from real speech. Generated noise bursts are a poor substitute.
- Keep every syllable at 0.18 s or longer. Shorter ones sound like a sped-up recording,
  however good the samples are.
- `warp` of 0.9 to 0.95 makes the singers a little larger. Far from 1, they sound processed.
- If words should be heard, use real ones and have every voice sing the same syllables at
  the same moment. Nonsense syllables in overlapping groups are indistinct.
- Read a translation as a lyric before rendering it. Write whole sentences with concrete
  images, and let each line say something new.
- Do not repeat one phrase for a whole section. Let a small group start a sentence and the
  choir finish it, and leave some bars empty.
- Pick a language the voices can pronounce. They are built from five pure vowels, which
  suits Hawaiian, Japanese, Maori or Latin much better than English.
- Do not quote a traditional chant without knowing its status, since many are sacred. Keep
  the grammar plain in any language you are less sure of.
- Do not rely on a speech recogniser to judge whether sung words are clear.

## Clicks and glitches

These have several unrelated causes, so fixing one can leave others.

The causes:

- **Every singer making their own consonant.** Six "k" sounds a few milliseconds apart are
  a rattle. Sound each p, t, k and h once per choir, and pass `stops=False` to any extra
  choir that sings the same words.
- **Consonants as loud as the vowel**, with a small hole before them, are heard as a click.
  Keep them well under the singing and run them straight into it.
- **Bad cuts.** A scrap of the speaker's voice blips at the wrong pitch, and a mouth click
  or low thump is just as obvious. Throw those away, and reject sung notes with a crack in
  them, since a loop replays it.
- **Scaling part of a recording in place** leaves a step at both ends. Keep the gain beside
  the note and apply it to each faded piece.
- **Straight ramps cutting into a vocal cycle.** Use curved ones that start a few
  milliseconds before the first cycle.
- **Sudden gain changes** from ducking tick. Ease them in over about 40 ms.

The method:

- Test what the listener hears. A test that holds one vowel on one voice never sees a
  consonant, the start of a syllable or two voices together.
- Run `python -m soundkit.check` on every saved choir stem and aim for zero. Account for
  each hit by looking at its waveform.
- Calibrate the detector. A naive one counts ordinary vocal-cord pulses, or residue that
  is inaudible once the treble is filtered off.
- Compare old and new with the same detector, or the numbers mean nothing.
- A lower count does not prove it is fixed. Say what was tested and what is left, and have
  a person listen.
- Ask where the listener hears it, for example before or after particular sounds.

## Mixing

- Level does not tell you whether a part can be heard. Use `soundkit.check.audibility`,
  which compares a part with everything else in the bands that matter. Reference points,
  from one listener on one track, so treat them as a starting point:

  | Score | What the listener heard |
  | --- | --- |
  | 0.2 to 0.3 | Nothing |
  | 0.31 | "Very very faintly" |
  | 0.4 | The lead, clearly |

- Give each layer its own frequency range. Adding bass to a voice does not make it easier
  to hear: the drums and bass are already there, and the ear follows a voice between
  roughly 500 Hz and 4 kHz.
- Watch the `swing` column of `python -m soundkit.check`. Around 2.5 dB sounds flat. From
  3.5 to 5 dB sounds alive.
- Change the overall level between sections too. A quiet passage 4 to 6 dB down makes the
  next loud one land.
- Avoid heavy compression on the master. `pedalboard.Limiter` adds hidden gain, which is
  why `mix.limit` exists.

## Loops and adaptive music

For music that repeats or switches with events, such as in games or installations.

- Give each state its own loop. Never write music that assumes how long a state lasts or
  what happens during it.
- Aim for 80 to 100 seconds a loop. Much shorter becomes grating, and much longer means
  most listeners never hear the end.
- Start on a full downbeat, so the loop can cut in at any time. No fade-ins.
- End by leaning forward, on the V chord or a drum fill. A final-sounding ending makes
  every repeat obvious.
- Choose tempos where a bar is a whole number of the host's clock steps, so that tracks
  can switch exactly on a bar line.
- Build loops with `mix.wrap` so ringing notes carry over the join, and run effects over
  `mix.around`.
- Raise intensity with more than speed: change the drum pattern, harmony and register, and
  add 1 or 2 dB. A tempo rise of 5 to 10 bpm is plenty.
- Share a melody between states that belong together, and give each its own character.
- Leave sound effects out. They repeat at the same point in every loop.
- Avoid isolated hits, sudden silences and swells that could be mistaken for an event.
- Ship Ogg Vorbis. MP3 can leave a gap when it repeats.

## Before asking for a verdict

- [ ] `python -m soundkit.check` shows a clean join, whole bars and a peak below -0.5 dB
- [ ] It finds no clicks in the choir stems that you cannot account for
- [ ] Every part you want noticed scores 0.4 or more against the rest
- [ ] There is at least one quieter section
- [ ] A loop has been heard twice through, across the join
- [ ] An early switch between loops has been heard
- [ ] Every sample is in the credits, with its licence
