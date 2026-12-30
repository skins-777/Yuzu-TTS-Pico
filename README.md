![Yuzu-TTS Pico. Offline text to speech under 500 KB.](assets/yuzu-pico.png)

# Yuzu-TTS Pico

**[Type a sentence and hear Pico ↗](https://huggingface.co/spaces/Sxlo777/Yuzu-TTS-Pico)** · Free browser demo on Hugging Face Spaces

**[Download Pico v1.0.0](https://github.com/skins-777/Yuzu-TTS-Pico/releases/download/v1.0.0/Yuzu-Pico.pyz)** · [Watch Pico introduce itself](https://github.com/skins-777/Yuzu-TTS-Pico/releases/download/v1.0.0/Yuzu-TTS-Pico.mp4) · [Listen on Hugging Face](https://huggingface.co/Sxlo777/Yuzu-TTS-Pico#hear-pico) · [Technical note](research/Yuzu-TTS-Pico.pdf)

Pico turns English text into 24 kHz speech on your CPU. The voice, pronunciation data, code and desktop player fit in **497,835 bytes**. They run offline once you install Python, PyTorch and NumPy.

> I generated this entire recording in less than a second. And I did it on a single CPU thread.

Pico narrated the [demo](samples/demo.wav) in **493 ms** on a Ryzen 7 5700X. That's the median synthesis time over five warm runs for 24.72 seconds of speech. The [script](research/demo.py) adds pauses and sets the playback level afterward. [Timing log](research/demo-timing.txt)

## Hear Pico

- [“I know, but I really wanted you to hear this.”](samples/conversation.wav)
- [“She put the book down, looked at me, and smiled.”](samples/narration.wav)
- [“I can say all of this without an internet connection.”](samples/offline.wav)

## Run locally

Save [Yuzu-Pico.pyz](https://github.com/skins-777/Yuzu-TTS-Pico/releases/download/v1.0.0/Yuzu-Pico.pyz) in a new folder. From that folder, use a Python 3.12 environment and run the following commands.

```sh
python -m pip install "torch>=2.6" "numpy>=1.26"
python Yuzu-Pico.pyz "I know, but I really wanted you to hear this." pico.wav
```

Open `pico.wav` to listen. Choose a fresh filename for each run. With Tk installed, run `python Yuzu-Pico.pyz` to open the player. Press **Ctrl+Enter** to generate speech and select **Save WAV** to keep it. Windows supports direct playback.

![Pico desktop player with an English greeting and controls for speech and WAV export.](assets/player.png)

### Python

Start Python in the folder containing `Yuzu-Pico.pyz`. The app is also an importable ZIP archive.

```python
import sys
import torch

sys.path.insert(0, "Yuzu-Pico.pyz")
from yuzu_tts import YuzuPico

torch.set_num_threads(1)
voice = YuzuPico()
audio = voice.say("You were right about the time.")
voice.save("What would you like to hear next?", "next.wav")
```

## What fits inside

The voice has 880,512 parameters. A spelling-to-phoneme network adds 90,356, bringing the total to **970,868**. Pico stores only the active connections in 42 projections. Fourteen of those also use small low-rank corrections. Both the connection weights and the correction factors count toward the total.

![Parameter breakdown for the voice, pronunciation and sparse projections.](assets/parameters.png)

| Inside the Python archive | Bytes |
|---|---:|
| Voice weights and layout | 417,937 |
| Pronunciation model and dictionary | 52,992 |
| Player, code, notices and packaging | 26,906 |
| **Total** | **497,835** |

The file size excludes dependencies and memory used at runtime. The voice parameters expand to about 3.52 MB in float32, plus 0.87 MB of sparse indices. Python, PyTorch, pronunciation and temporary buffers need additional memory.

## How we built it

The original [Yuzu-TTS Mini](https://github.com/skins-777/Yuzu-TTS-Mini) voice learned from 8 hours and 58 minutes of one person reading aloud. Its targets came from real recordings. On one 8 GB RTX 2070, training through the selected checkpoints took about 1 hour and 57 minutes. The three logged runs totaled about 4 hours and 21 minutes including other candidates. Both figures exclude data preparation and compression. [Stage times](research/mini-timing.json)

Pico grew out of a separate compression experiment on Mini. We pruned hidden units, quantized weights at different precisions and fitted corrections using Mini’s internal responses. We then replaced dense weight arrays with sparse connections and separate low-rank branches. The [method and limitations](research/Method.md) cover the intermediate builds and how the parameters are counted.

## Measurements

On 148 English prompts, standard sparse playback averaged **3.810 UTMOS**. Whisper tiny.en counted 15 word edits in 1,408 words (**1.07% WER**). The set includes 36 new sentences and 112 from earlier experiments. These are automatic estimates. [Per-sentence results](research/pairs.csv)

The default mode matched all 148 durations from an earlier internal Pico build. Floating-point rounding changed the waveforms slightly. The optional `--exact` mode uses temporary dense matrices to reproduce that build's calculation order. It matched all 148 reference WAVs byte for byte on the test PC. Results can vary by system.

The default mode reached **38.0× real time** on one Ryzen 7 5700X CPU thread in a separate 72-sentence benchmark. This is the median of five warm runs, excluding loading and file writes. The shorter narration above uses different sentences.

From the complete repository, run these checks to count parameters, summarize the stored scores, replay the hashes and measure your own CPU.

```sh
python research/check.py count
python research/check.py stats
python research/check.py verify
python research/check.py benchmark
python research/demo.py
```

[Build from source](BUILD.md) · [Archive contents](extracted/README.md) · [Checksums](SHA256SUMS)

## Limits and license

Pico reads one English sentence at a time, up to 500 characters. Spell out numbers and symbols. Names, ambiguous words and stress can sound wrong. Mini’s optional dictionary can be supplied with `--dictionary path/to/english.json.gz`.

The inference code and voice weights use [Apache 2.0](LICENSE). The pronunciation data is adapted from the Montreal Forced Aligner English US ARPA dictionary under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution and the original Hi-Fi TTS recording credits.

Built by [@Skins_Dev](https://x.com/Skins_Dev).
