# SPDX-License-Identifier: Apache-2.0
"""Recreate Pico's video narration and measure warm CPU synthesis. Run from the repository root."""
from pathlib import Path
import hashlib, os, sys, time, wave
for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
app = Path("Yuzu-Pico.pyz").resolve(strict=True)
sys.path.insert(0, str(app))
from yuzu_tts import YuzuPico, RATE

# The source uses spelled-out numbers and letters for English pronunciation.
LINES = (
    "I generated this entire recording in less than a second.",
    "And I did it on a single CPU thread.",
    "I'm Yuzu Pico.",
    "The entire app fits in under five hundred kilobytes.",
    "I use fewer than a million parameters, including pronunciation.",
    "My voice comes from nearly nine hours of one person reading aloud.",
    "Training took just under two hours on a single R T X twenty seventy.",
    "You can turn off the internet. I'll keep talking.",
)
# Small pauses between complete, uncut renders. 30 frames per second.
BEFORE = (13, 2, 6, 2, 3, 5, 3, 7)
def main():
    print("Archive SHA-256", hashlib.sha256(app.read_bytes()).hexdigest())
    print("Python", sys.version.split()[0], "PyTorch", torch.__version__, "NumPy", np.__version__)
    print("One CPU thread, default sparse playback, seed 106, 24 kHz mono")
    voice = YuzuPico()
    for _ in range(3):
        voice.say("I'm Yuzu Pico.")
    runs = []
    for n in range(5):
        start = time.perf_counter()
        takes = [voice.say(text, seed=106) for text in LINES]
        elapsed = time.perf_counter() - start
        print(f"Warm run {n+1}  {elapsed:.6f} s")
        runs.append((elapsed, takes))
    seconds, takes = sorted(runs, key=lambda item: item[0])[2]
    print(f"Median  {seconds:.6f} s")
    print(f"Speech before presentation pauses  {sum(map(len, takes))/RATE:.3f} s")
    samples = []
    tick = RATE // 30
    for i, (take, lead) in enumerate(zip(takes, BEFORE)):
        samples.append(np.zeros(lead*tick, dtype="<i2"))
        t = sum(map(len, samples))/RATE
        # Match the CLI WAV's 16-bit quantization, then set one gain per take.
        x = np.floor(take * 32768).astype("f") / 32768
        gain = min(1.75, .915 / np.max(abs(x)))
        print(f"Take {i+1}  {t:.3f} s  {len(x)/RATE:.3f} s  {gain:.5f}x gain")
        samples.append(np.rint(x * gain * 32768).astype("<i2"))
        samples.append(np.zeros((-len(x)) % tick, dtype="<i2"))
    samples.append(np.zeros(28*tick, dtype="<i2"))
    audio = np.concatenate(samples)
    dest = Path(sys.argv[1]) if len(sys.argv)>1 else Path("pico-demo.wav")
    with dest.open("xb") as fp, wave.open(fp, "wb") as w:
        w.setparams((1,2,RATE,0,"NONE",""))
        w.writeframes(audio.tobytes())
    print(f"Demo duration  {len(audio)/RATE:.3f} s")
    print("Demo SHA-256", hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__ == "__main__":
    main()
