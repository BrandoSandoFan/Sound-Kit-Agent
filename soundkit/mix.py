"""Buses, mastering and export."""
import subprocess
from pathlib import Path

import numpy as np
import pedalboard as pb
import pyloudnorm
import soundfile as sf
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, sosfilt

from .core import SR, db


def fx(x, *plugins):
    """Run a (samples, 2) or mono array through pedalboard plugins."""
    x = np.repeat(x[:, None], 2, 1) if x.ndim == 1 else x
    return pb.Pedalboard(list(plugins))(x.T.astype(np.float32), SR).T.astype(float)


def eq(low=0, low_hz=200, mid=0, mid_hz=1000, q=0.8, high=0, high_hz=5000, cut=None):
    chain = [pb.HighpassFilter(cut)] if cut else []
    if low:
        chain.append(pb.LowShelfFilter(low_hz, low))
    if mid:
        chain.append(pb.PeakFilter(mid_hz, mid, q))
    if high:
        chain.append(pb.HighShelfFilter(high_hz, high))
    return chain


def darken(x, corner):
    """Tilt a sound down by 6 dB an octave above `corner`, for weight."""
    return sosfilt(butter(1, corner, "lp", fs=SR, output="sos"), x, axis=0)


def squash(threshold=-18, ratio=3, attack=5, release=90):
    return pb.Compressor(threshold, ratio, attack, release)


def reverb(x, size=0.5, damping=0.5, predelay=0.02, low_cut=250):
    """Wet signal only."""
    wet = fx(x, pb.HighpassFilter(low_cut),
             pb.Reverb(room_size=size, damping=damping, wet_level=1, dry_level=0, width=1))
    lag = int(predelay * SR)
    return np.concatenate([np.zeros((lag, 2)), wet[:len(wet) - lag]])


def room(x, seconds=0.9, predelay=0.02, low_cut=180, high_cut=5500, seed=0):
    """Wet signal only, from a room made of dying noise. It has none of the metallic
    ringing that `reverb` can put on voices."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    decay = np.exp(-6.9 * np.arange(n) / n)[:, None]
    tail = sosfilt(butter(1, high_cut, "lp", fs=SR, output="sos"), rng.normal(0, 1, (n, 2)), axis=0)
    tail *= decay * np.clip(np.arange(n) / (0.01 * SR), 0, 1)[:, None]
    tail /= np.sqrt((tail ** 2).sum(0))
    x = sosfilt(butter(2, low_cut, "hp", fs=SR, output="sos"), x, axis=0)
    lag = int(predelay * SR)
    wet = np.stack([fftconvolve(x[:, c], tail[:, c])[:len(x)] for c in (0, 1)], 1)
    return np.concatenate([np.zeros((lag, 2)), wet[:len(wet) - lag]])


def echo(x, seconds, feedback=0.3, tone=3000):
    """Ping-pong echoes, wet only."""
    x = sosfilt(butter(1, tone, "lp", fs=SR, output="sos"),
                x if x.ndim == 1 else x.mean(1), axis=0)
    out, gain, side = np.zeros((len(x), 2)), 1.0, 0
    for i in range(1, 7):
        lag = int(i * seconds * SR)
        if lag >= len(x) or gain < 0.02:
            break
        out[lag:, side] += gain * x[:len(x) - lag]
        gain, side = gain * feedback, 1 - side
    return out


def duck(x, key, amount=0.4, release=0.12):
    """Turn `x` down while `key` is loud."""
    block = 256
    m = len(key) // block
    level = np.abs(key[:m * block]).max(-1).reshape(m, block).max(1)
    level = level / (np.percentile(level, 99.5) + 1e-9)
    keep, held = np.exp(-block / SR / release), np.empty(m)
    now = 0.0
    for i, v in enumerate(np.minimum(level, 1)):
        now = max(v, now * keep)
        held[i] = now
    held = uniform_filter1d(held, 7)  # ease in over 40 ms: a sudden change of gain ticks
    gain = np.interp(np.arange(len(x)), np.arange(m) * block, 1 - amount * held)
    return x * gain[:, None]


def rms_db(x):
    """Loudness of the parts that actually sound."""
    block = SR // 10
    m = len(x) // block
    e = (x[:m * block] ** 2).mean(-1).reshape(m, block).mean(1)
    e = e[e > e.max() * 1e-3]
    return 10 * np.log10(e.mean() + 1e-12)


def level(x, target):
    """Set the active RMS of a bus in dB, so balances survive edits to a part."""
    return x * db(target - rms_db(x))


def limit(x, ceiling=-1.2, window=0.006):
    """Lookahead peak limiter with no make-up gain (pedalboard's adds some)."""
    size = int(window * SR) | 1
    need = np.minimum(1, db(ceiling) / np.maximum(np.abs(x).max(1), 1e-9))
    gain = uniform_filter1d(minimum_filter1d(need, 2 * size + 1), size)
    # Recover over about 60 ms so that a peak does not pump the next note
    slow = uniform_filter1d(minimum_filter1d(gain, int(0.06 * SR) | 1), int(0.06 * SR) | 1)
    return x * np.minimum(gain, 0.5 * gain + 0.5 * slow)[:, None]


def master(x, lufs=-13.5, ceiling=-1.2, air=2.0):
    x = fx(x, pb.HighpassFilter(32), pb.HighShelfFilter(7000, air))
    meter = pyloudnorm.Meter(SR)
    for _ in range(3):
        x = limit(x * db(lufs - meter.integrated_loudness(x)), ceiling)
    return x


def wrap(x, start, length):
    """Fold a rendered pass into a loop of `length` samples beginning at sample `start`.

    Notes that ring past the end carry over into the beginning, and pickups before
    the start are heard at the end.
    """
    loop = x[start:start + length].copy()
    before, after = x[:start], x[start + length:]
    loop[length - len(before):] += before
    loop[:len(after)] += after
    return loop


def around(loop, before, after):
    """The loop with its own end in front and its own start behind.

    Run effects over this, then cut the middle back out with `x[before:before + length]`,
    and echoes, compression and limiting are continuous across the join.
    """
    return np.concatenate([loop[len(loop) - before:], loop, loop[:after]])


def export(x, path, title, album="Sound Kit"):
    """Write an MP3 or an Ogg Vorbis file. Ogg loops without a gap."""
    path = Path(path)
    wav = path.with_suffix(".tmp" + path.suffix + ".wav")
    sf.write(wav, x, SR, subtype="PCM_24")
    codec = {".mp3": ["libmp3lame", "-q:a", "0"], ".ogg": ["libvorbis", "-q:a", "6"]}[path.suffix]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", *codec, "-metadata", f"title={title}",
                    "-metadata", f"album={album}", str(path)], check=True)
    wav.unlink()
