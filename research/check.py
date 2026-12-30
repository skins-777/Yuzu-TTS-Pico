# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the Yuzu-TTS Pico release. Run against a trusted archive."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import platform
import re
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

HERE = Path(__file__).resolve().parent
SEED, RATE = 106, 24_000


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import numpy
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    path = path.resolve(strict=True)
    print(path.name, path.stat().st_size, "bytes", hashlib.sha256(path.read_bytes()).hexdigest())
    sys.path.insert(0, str(path))
    import yuzu_tts

    require(Path(yuzu_tts.__loader__.archive).resolve() == path, "Unexpected import")
    require(yuzu_tts.RATE == RATE, "Unexpected sample rate")
    print(platform.system(), platform.machine(), "Python", platform.python_version(),
          "NumPy", numpy.__version__, "PyTorch", torch.__version__, "CPU, one thread")
    return yuzu_tts


def count(voice):
    """Count live scalars, including any zeros in retained parameter arrays."""
    import numpy as np

    sizes, seen = {}, set()
    edges = factors = layers = branches = index_bytes = dense = 0
    for name in ("reader", "vocoder", "adjust"):
        module = getattr(voice, name)
        sizes[name] = 0
        for p in module.parameters():
            require(p.device.type == "cpu" and p.element_size() == 4, "Expected CPU float32")
            if id(p) not in seen:
                sizes[name] += p.numel()
                seen.add(id(p))
        for layer in module.modules():
            if not hasattr(layer, "crow"):
                continue
            layers += 1
            rows, cols = layer.shape
            ptr = layer.crow.numpy().astype(np.int64)
            col = layer.cols.numpy().astype(np.int64)
            n = layer.values.numel()
            require(ptr.shape == (rows + 1,) and ptr[0] == 0 and ptr[-1] == n
                    and (np.diff(ptr) >= 0).all(), "Invalid row pointers")
            require(col.shape == (n,) and (col >= 0).all() and (col < cols).all()
                    and layer.values.count_nonzero().item() == n, "Invalid sparse entries")
            row = np.repeat(np.arange(rows), np.diff(ptr))
            require((np.diff(row * cols + col) > 0).all(), "Duplicate or unordered entries")
            edges += n
            index_bytes += layer.crow.nbytes + layer.cols.nbytes
            dense += rows * cols
            if hasattr(layer, "up"):
                branches += 1
                factors += layer.up.numel() + layer.down.numel()

    total = sum(sizes.values())
    other = total - edges - factors
    lex = voice.lex
    arrays = [lex.emb, *lex.head, *(x for pair in lex.layers for x in pair)]
    pronunciation = sum(a.size for a in arrays)
    controls = sum(v.numel() for v in voice.stats.values())
    controls += sum(getattr(voice.adjust, k).numel() for k in ("amount", "blend", "knee"))
    print("Voice", total, sizes)
    print(layers, "sparse layers,", edges, "edges,", branches, "branches,", factors,
          "factor entries,", other, "other parameters")
    print("Excluded sparse index bytes", index_bytes, "and fixed statistics/controls", controls)
    print("Pronunciation", pronunciation, "total", total + pronunciation)
    print("Equivalent dense total with corrections folded in", dense + other + pronunciation)
    require(sizes == dict(reader=691526, vocoder=155566, adjust=33420)
            and total == voice.params and pronunciation == 90356, "Unexpected parameter count")
    require((layers, edges, branches, factors, index_bytes, controls, dense + other)
            == (42, 728811, 14, 18810, 867083, 164, 1532223), "Unexpected layout")


def tokens(text):
    small = ("zero one two three four five six seven eight nine ten eleven twelve "
             "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
    tens = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

    def number(match):
        n = int(match.group())
        if n < 20:
            return small[n]
        return tens[n // 10] + (" " + small[n % 10] if n % 10 else "")

    text = text.lower().replace("'", "").replace("’", "")
    return re.findall("[a-z]+", re.sub(r"\b[0-9]{1,2}\b", number, text))


def edits(ref, heard):
    row = list(range(len(heard) + 1))
    for i, word in enumerate(ref, 1):
        prev, row = row, [i]
        for j, other in enumerate(heard, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (word != other)))
    return row[-1]


def stats(rows):
    for r in rows:
        ref = tokens(r["text"])
        require(len(ref) == int(r["words"]), r["id"])
        for mode in ("exact", "sparse"):
            n = edits(ref, tokens(r[mode + "_heard"]))
            require(n == int(r[mode + "_edits"]), r["id"])
    for panel in ("fresh", "legacy", "all"):
        group = [r for r in rows if panel == "all" or r["id"].startswith(panel)]
        words = sum(int(r["words"]) for r in group)
        seconds = sum(int(r["samples"]) for r in group) / RATE
        signal = sum(float(r["float_reference_energy"]) for r in group)
        error = sum(float(r["float_error_energy"]) for r in group)
        print(f"{panel}  {len(group)} clips  {seconds:.2f} s  {words} words  "
              f"{10 * math.log10(signal / error):.2f} dB")
        for mode in ("exact", "sparse"):
            mos = mean(float(r[mode + "_utmos"]) for r in group)
            errors = sum(int(r[mode + "_edits"]) for r in group)
            print(f"  {mode:6}  UTMOS {mos:.5f}  {errors} edits  WER {100*errors/words:.3f}%")


def verify(engines, rows):
    """Exercise both the float API and the independent WAV writer."""
    import numpy as np

    def render(voice, text, seed):
        y = voice.say(text, seed=seed)
        require(y.dtype == np.float32 and y.ndim == 1 and np.isfinite(y).all(), "Invalid audio")
        return len(y), hashlib.sha256(y.astype("<f4", copy=False).tobytes()).hexdigest()

    failed, cache = [], {}
    for mode, voice in engines.items():
        floats = wavs = 0
        with TemporaryDirectory() as folder:
            for i, r in enumerate(rows):
                sig = render(voice, r["text"], SEED)
                if mode == "exact":
                    cache[r["text"], SEED] = sig
                wav = Path(folder) / f"{i}.wav"
                voice.save(r["text"], wav, seed=SEED)
                float_ok = sig == (int(r["samples"]), r[mode + "_float_sha256"])
                wav_ok = hashlib.sha256(wav.read_bytes()).hexdigest() == r[mode + "_wav_sha256"]
                floats += float_ok
                wavs += wav_ok
                if not (float_ok and wav_ok):
                    failed.append(mode + "/" + r["id"])
        print(mode, f"{floats}/{len(rows)} float hashes, {wavs}/{len(rows)} WAV hashes", flush=True)

    if "exact" in engines:
        old = read_csv("nano500.csv")
        require(len(old) == 130, "Incomplete Nano 500 hashes")
        matches = 0
        for i, r in enumerate(old, 1):
            key = (r["text"], int(r["seed"]))
            if key not in cache:
                cache[key] = render(engines["exact"], *key)
            if cache[key] == (int(r["samples"]), r["original_float32_sha256"]):
                matches += 1
            else:
                failed.append(f"nano500/{i}")
        print(f"Exact vs Nano 500  {matches}/{len(old)} float hashes, "
              f"{len(cache)} distinct exact renders across both tables")
        require(len(cache) == 166, "Unexpected prompt overlap")
    if failed:
        raise SystemExit(f"{len(failed)} mismatches. First IDs " + ", ".join(failed[:10]))


def benchmark(engines, rows, passes):
    prompts = [r["text"] for r in rows if r["id"].startswith("legacy_")
               and 17 <= int(r["id"].split("_")[1]) <= 88]
    require(len(prompts) == 72, "Expected 72 timing prompts")
    runs = {mode: [] for mode in engines}
    for voice in engines.values():
        for text in prompts[:4]:
            voice.say(text, seed=SEED)
    for i in range(passes):
        for mode in (reversed(engines) if i % 2 else engines):
            voice = engines[mode]
            elapsed = samples = 0
            for text in prompts:
                t0 = perf_counter()
                y = voice.say(text, seed=SEED)
                elapsed += perf_counter() - t0
                samples += len(y)
            speed = samples / RATE / elapsed
            runs[mode].append(speed)
            print(f"{mode:6}  pass {i + 1}  {samples/RATE:.2f} s in {elapsed:.4f} s  "
                  f"{speed:.2f}x", flush=True)
    for mode, speeds in runs.items():
        print(f"{mode:6}  median {median(speeds):.2f}x real time")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["count", "stats", "verify", "benchmark"])
    p.add_argument("--archive", type=Path, default=HERE.parent / "Yuzu-Pico.pyz")
    p.add_argument("--mode", choices=["sparse", "exact", "both"], default="both",
                   help="Select a mode for verify or benchmark")
    p.add_argument("--passes", type=int, default=5, help="Timing passes per mode")
    args = p.parse_args()
    if args.passes < 1:
        p.error("--passes must be positive")
    if args.action == "count":
        return count(load(args.archive).YuzuPico())
    rows = read_csv("pairs.csv")
    expected = [f"{panel}_{i:02d}" for panel, n in (("fresh", 36), ("legacy", 112))
                for i in range(1, n + 1)]
    require([r["id"] for r in rows] == expected, "Unexpected prompts or order")
    if args.action == "stats":
        return stats(rows)
    pico = load(args.archive)
    classes = {"sparse": pico.YuzuPico, "exact": pico.YuzuExact}
    engines = {k: cls() for k, cls in classes.items() if args.mode in (k, "both")}
    if args.action == "verify":
        verify(engines, rows)
    else:
        benchmark(engines, rows, args.passes)


if __name__ == "__main__":
    main()
