"""Download the samples the instruments play: `python -m soundkit.fetch`.

The repository already includes them, so this is only needed to restore or extend
samples/. Anything already there is kept, so an interrupted run can simply be repeated.
"""
import io
import json
import os
import struct
import subprocess
import tarfile
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(os.environ.get("SOUNDKIT_SAMPLES", Path(__file__).resolve().parent.parent / "samples"))

VOCALSET = "https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content"
VOCALSET_SIZE = 2_077_243_579
ARCTIC = "http://festvox.org/cmu_arctic/cmu_arctic/packed/cmu_us_{}_arctic-0.95-release.tar.bz2"
SPEAKERS = ("bdl", "rms", "jmk")  # three men
# Which of the five sung vowels each spoken vowel is closest to
VOWEL_LIKE = {"aa": "a", "ah": "a", "ae": "a", "ay": "a", "aw": "a", "eh": "e", "ey": "e",
              "ih": "i", "iy": "i", "ao": "o", "ow": "o", "uh": "u", "uw": "u"}
STEEL = ("https://freepats.zenvoid.org/Guitar/FSS-SteelStringGuitar/"
         "FSS-SteelStringGuitar-SFZ-20200521.tar.xz")

# repo -> sparse-checkout patterns
GIT = {
    "vcsl": ("https://github.com/sgossner/VCSL", [
        "/LICENSE",
        *(f"/Membranophones/Struck Membranophones/{d}/" for d in
          ("Bongos", "Conga", "Darbuka", "Frame Drum", "Tom 1", "Tom 2")),
        *(f"/Idiophones/Struck Idiophones/{d}/" for d in
          ("Slit Drum", "Shaker, Large", "Shaker - Legacy", "Claves", "Woodblock", "Claps",
           "Suspended Cymbal 1", "Glockenspiel")),
    ]),
    "eguitar": ("https://github.com/freepats/electric-guitar-FSBS-clean",
                ["/LICENSE.txt", "/samples/bridge/*_s[2-6]_01.flac",
                 "/samples/bridge/*_s[2-6]_02.flac", "/samples/bridge/*_s1_01.flac"]),
    "ukulele": ("https://github.com/freepats/ukulele1", ["/*"]),
}


def curl(url, *args, timeout=90):
    return subprocess.run(["curl", "-sSL", "--speed-limit", "10000", "--speed-time", "10",
                           "-m", str(timeout), *args, url], capture_output=True).stdout


def git_part(name):
    url, patterns = GIT[name]
    dest = ROOT / name
    done = dest / ".complete"
    if done.exists() and done.read_text() == "\n".join(patterns):
        return
    git = ["git", "-C", str(dest), "-c", "gc.auto=0"]
    if not (dest / ".git").exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none",
                        "--no-checkout", url, str(dest)], check=True)
    subprocess.run([*git, "sparse-checkout", "set", "--no-cone", *patterns], check=True)
    subprocess.run([*git, "checkout", "-q", "HEAD"], check=True)
    done.write_text("\n".join(patterns))


def steel():
    dest = ROOT / "steel"
    if list(dest.glob("*/samples/*.wav")):
        return
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "steel.tar.xz"
    archive.write_bytes(curl(STEEL, timeout=240))
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    archive.unlink()


def byte_range(url, a, b):
    for attempt in range(8):
        data = curl(url, "-r", f"{a}-{b}", timeout=60)
        if len(data) == b - a + 1:
            return data
        time.sleep(2 + 3 * attempt)  # Zenodo allows about 130 requests a minute
    raise IOError(f"{url} bytes {a}-{b}")


def vocalset_index():
    """Read the central directory from the end of the 2 GB zip, without the rest."""
    cache = ROOT / "vocalset" / "index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    cache.parent.mkdir(parents=True, exist_ok=True)
    start = VOCALSET_SIZE - 2_500_000
    tail = byte_range(VOCALSET, start, VOCALSET_SIZE - 1)
    end = tail.rfind(b"PK\5\6")
    pos = struct.unpack("<I", tail[end + 16:end + 20])[0] - start
    index = {}
    while tail[pos:pos + 4] == b"PK\1\2":
        method = struct.unpack("<H", tail[pos + 10:pos + 12])[0]
        packed = struct.unpack("<I", tail[pos + 20:pos + 24])[0]
        n, x, c = struct.unpack("<HHH", tail[pos + 28:pos + 34])
        offset = struct.unpack("<I", tail[pos + 42:pos + 46])[0]
        index[tail[pos + 46:pos + 46 + n].decode()] = (offset, packed, method)
        pos += 46 + n + x + c
    cache.write_text(json.dumps(index))
    return index


def vocalset():
    """Belted scales and loud long tones on a, e, i, o and u from the eleven men."""
    index = vocalset_index()
    wanted = []
    for man in range(1, 12):
        for vowel in "aeiou":
            for take in ("scales/belt", "long_tones/forte"):
                wanted += sorted(n for n in index if n.startswith(f"FULL/male{man}/{take}/")
                                 and n.endswith(f"_{vowel}.wav"))[:1]

    def one(name):
        dest = ROOT / "vocalset" / Path(name).name
        if dest.exists():
            return
        offset, packed, method = index[name]
        data = byte_range(VOCALSET, offset, offset + packed + 600)
        n, x = struct.unpack("<HH", data[26:30])
        body = data[30 + n + x:30 + n + x + packed]
        dest.write_bytes(zlib.decompress(body, -15) if method == 8 else body)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, wanted))


def _cut(wav, labels):
    """p, t, k and h from one sentence, filed by the vowel that follows each."""
    x, rate = sf.read(io.BytesIO(wav))
    assert rate == 16000 or rate == 32000, rate
    rows = [line.split() for line in labels.decode().split("#", 1)[1].split("\n") if line.strip()]
    ends, phones = [float(r[0]) for r in rows], [r[2] for r in rows]
    for i in range(1, len(phones) - 1):
        sound, vowel = phones[i], VOWEL_LIKE.get(phones[i + 1])
        if sound not in ("p", "t", "k", "hh") or vowel is None:
            continue
        a, b = int(ends[i - 1] * rate), int(ends[i] * rate)
        if sound == "hh":
            clip = x[a:b]
        else:
            if phones[i - 1] != "s":  # after s, English stops have no puff, as in Hawaiian
                continue
            step = rate // 500
            power = [np.sum(x[j:j + step] ** 2) for j in range(a, b - step, step)]
            if len(power) < 3:
                continue
            burst = a + step * int(np.argmax(np.diff(power)) + 1)  # where the mouth opens
            clip = x[max(a, burst - step):b]
        if rate * 0.012 < len(clip) < rate * 0.15:
            yield f"{sound[0]}_{vowel}", clip, rate


def arctic():
    """Real consonants, cut from labelled speech (CMU ARCTIC, free to use with notice)."""
    for speaker in SPEAKERS:
        dest = ROOT / "arctic" / f"{speaker}.npz"
        if dest.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive = dest.with_suffix(".tar.bz2")
        curl(ARCTIC.format(speaker), "-o", str(archive), timeout=900)
        files = {}
        with tarfile.open(archive, "r|bz2") as tar:  # read into memory, nothing is unpacked
            for member in tar:
                name = member.name.split("/", 1)[-1]
                if member.isfile() and (name.startswith(("wav/", "lab/")) or name == "COPYING"):
                    files[name] = tar.extractfile(member).read()
        clips, counts = {}, defaultdict(int)
        for name, data in sorted(files.items()):
            labels = files.get(name.replace("wav", "lab"))
            if name.startswith("wav/") and labels:
                for key, clip, rate in _cut(data, labels):
                    if counts[key] < 12:
                        clips[f"{key}_{counts[key]}"] = clip.astype(np.float32)
                        counts[key] += 1
        np.savez(dest, rate=rate, **clips)
        (ROOT / "arctic" / f"COPYING_{speaker}.txt").write_bytes(files.get("COPYING", b""))
        archive.unlink()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    jobs = [arctic, steel, vocalset, *(lambda n=n: git_part(n) for n in GIT)]
    with ThreadPoolExecutor(6) as pool:
        for done in [pool.submit(j) for j in jobs]:
            done.result()
    print("samples ready in", ROOT)


if __name__ == "__main__":
    main()
