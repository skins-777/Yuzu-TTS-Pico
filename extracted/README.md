# Yuzu-TTS Pico

Pico is a single English voice that runs offline on your CPU. It generates
24 kHz mono audio. The archive includes the voice, pronunciation model,
desktop player and command line. Python, PyTorch, NumPy and the memory
used to run the model are outside the archive size.

## Desktop player

Use Python 3.12 with Tk. Install the dependencies once, then open the player.

    python -m pip install "torch>=2.6" "numpy>=1.26"
    python Yuzu-Pico.pyz

Type an English sentence of up to 500 characters. Spell out numbers and
symbols. Press Ctrl+Enter to generate speech. On Windows, Speak also plays
it aloud. Select Save WAV to keep the recording.

## Command line

Use a fresh output filename each time. The command line works without Tk.

    python Yuzu-Pico.pyz "How are you?" hello.wav
    python Yuzu-Pico.pyz --exact "How are you?" exact.wav
    python Yuzu-Pico.pyz --help

The noise seed defaults to 106. Change it with `--seed`. Pico can miss
a name or put stress on the wrong syllable. If you have Mini's optional
dictionary, add `--dictionary path/to/english.json.gz`. For the player,
set `YUZU_MINI_DICT` to that file before launching and tick Mini dictionary.

## Python

Run Python from the extracted directory. Use `python .` to open the player
from that same directory.

    import torch
    from yuzu_tts import YuzuPico, YuzuExact

    torch.set_num_threads(1)
    voice = YuzuPico()
    voice.lex["pico"] = "P IY1 K OW0".split()
    voice.save("Hello from Pico.", "voice.wav")
    samples = voice.say("How are you?", seed=106)

## Two ways to run the voice

Pico has 880,512 voice parameters and 90,356 pronunciation parameters,
or 970,868 in total. Integer connection indices store positions. The default
mode applies sparse weights and low-rank paths separately. This changes
the order of some floating-point operations. Select Original rounding,
use `--exact` or call `YuzuExact()` to reconstruct temporary dense matrices
for those operations. Both modes use the same weights.

## License

The code and voice weights are licensed under Apache 2.0. The pronunciation
data is provided under CC BY 4.0. See LICENSE and NOTICE for details.
