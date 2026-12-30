# How Yuzu-TTS Pico fits below 500 kB

Pico has **970,868 learned parameters**. The [Python app](../Yuzu-Pico.pyz) occupies **497,835 bytes**. These two numbers answer different questions. Quantization and entropy coding shrink the download. Representing sparse connections explicitly reduces the number of model parameters loaded at runtime.

## From words to a waveform

1. [Pronunciation rules](../extracted/pronunciation.py) and a short exception dictionary handle common words and context. For unknown words, a [five-layer spelling model](../extracted/g2p.py) predicts phonemes and stress with greedy CTC decoding.
2. The [reader](../extracted/model.py) combines phoneme, stress and punctuation cues. Four convolutional blocks, a bidirectional GRU and three passes of shared attention predict how long each sound lasts. The frame network predicts 80 spectral features every 10 ms, using its own pitch, voicing and energy estimates as feedback.
3. The vocoder shapes a pitch-driven pulse train and seeded noise separately. Overlapping Fourier windows combine them into [24 kHz mono speech](../extracted/yuzu_tts.py). Small networks adjust pitch and vowel detail.

## What changed during compression

[Yuzu-TTS Mini](https://github.com/skins-777/Yuzu-TTS-Mini) learned from 8 hours and 58 minutes of one speaker reading aloud. The original training targets were human recordings. Later compression used Mini's intermediate activations as targets.

**Nano 500** was an internal experiment. It pruned feed-forward units, quantized weights and refitted the output projections. Calibration used 318 text prompts. A further 1,300 updates fitted low-rank corrections to the frame network. The spelling model was fine-tuned on Mini's dictionary with simulated low precision. See [NOTICE](../NOTICE) for credits.

That first reduction had a cost. On 24 sentences held back during selection, mean UTMOS fell from 3.948 for Nano v1 to 3.834 for Nano 500. Those prompts now appear as `legacy_89` through `legacy_112` in the replay tests.

**Pico Exact**, the earlier internal reference, removed redundant speaker inputs, unused rows and outputs, and 1,358 inactive feed-forward units. This took the voice from 1,994,189 to 1,532,223 dense parameter slots. The public Nano release is a separate branch.

**Pico** keeps the remaining widths. Its [decoder](../extracted/decode.py) reconstructs 42 projections in compressed sparse row format from entropy-coded values and position gaps. Fourteen projections also have a rank-three or rank-four correction. This conversion preserved the existing coefficients without another round of training or quantization.

For a column vector `x`, the default `YuzuPico()` computes `Sx + U(Dx) + b` where applicable. `YuzuExact()` temporarily forms `S + UD` and restores padding and the earlier GRU calculation to reproduce the reference rounding. Floating-point addition order can change the waveform.

## Counting the model

| Component | Earlier dense Pico | Released Pico |
|---|---:|---:|
| Reader and frame network | 1,111,421 | 691,526 |
| Vocoder | 383,030 | 155,566 |
| Voice adjustments | 37,772 | 33,420 |
| Pronunciation | 90,356 | 90,356 |
| **Total** | **1,622,579** | **970,868** |

The voice has 728,811 sparse values, 18,810 entries in the low-rank factors and 132,891 other parameters. The count includes zeros in retained tensors. It counts each factor once and excludes its temporary matrix product. Pronunciation includes the letter embeddings, five layers and output head. Dictionary entries, fixed indices, generated windows and 164 statistics and control constants are outside the count.

On disk, `pico.bin` uses 417,937 bytes and `english.bin` uses 52,992. The remaining 26,906 bytes cover code, metadata, notices and ZIP overhead. In memory, the voice parameters alone occupy 3,522,048 bytes in float32 plus 867,083 bytes for sparse indices. The pronunciation model, temporary arrays, Python and dependencies require additional memory.

## What the 148 pairs test

[The paired results](pairs.csv) compare the two execution modes using the bundled dictionary and seed 106. The 36 new prompts cover conversation, stress contrasts and longer phrases. The other 112 had been used in earlier experiments. The new texts were checked against earlier evaluation and calibration lists. Overlap with the original training speech is unknown.

| Prompts | Words | Exact UTMOS | Sparse UTMOS | Exact word edits | Sparse word edits | Signal to error |
|---|---:|---:|---:|---:|---:|---:|
| 36 new | 357 | 3.85446 | 3.85453 | 7 | 7 | 73.04 dB |
| 112 earlier | 1,051 | 3.79556 | 3.79554 | 9 | 8 | 74.17 dB |
| **148 combined** | **1,408** | **3.80989** | **3.80989** | **16** | **15** | **73.84 dB** |

Exact matched the internal Pico Exact reference on all 148 raw float32 arrays and PCM16 WAV files. Sparse produced the same sample counts but changed every waveform. The pooled ratio is `10 log10(sum(reference²) / sum((reference − sparse)²))` across all float samples. Each mode produced 399.54 seconds of audio.

Scoring used the WAV files resampled to 16 kHz. UTMOS22 strong estimates quality per clip. Whisper tiny.en ran greedy English decoding on CPU in int8. Corpus word error rates were 1.136% and 1.065%. The one-edit difference came from `legacy_60`, where Whisper transcribed “from” in one take and “for” in the other. These proxies cannot establish what a listener would prefer.

## Reproduce the checks offline

Run from the repository root with Python, NumPy and PyTorch installed. Only use a trusted archive.

```sh
python research/check.py count
python research/check.py stats
python research/check.py verify
python research/check.py benchmark
```

- `count` inspects the loaded voice and spelling network and validates sparse row and column indices.
- `stats` uses only the Python standard library. It recomputes edits from saved transcripts, averages saved quality scores and pools error energies. It does not run the external scoring models.
- `verify` replays both modes against SHA-256 hashes of little-endian float32 samples and complete WAV files. It also checks [130 archived Nano 500 float hashes](nano500.csv) in exact mode. The sets overlap, giving 166 distinct text and seed combinations. The original builds are unnecessary for replay.
- `benchmark` warms each mode on four prompts, then alternates order across five passes over `legacy_17` through `legacy_88`. Each pass divides generated audio seconds by total time in `say()`. Report the median. Use `--mode sparse` or `--mode exact` to time one mode.

Earlier measurements on a shared AMD Ryzen 7 5700X reached **38.0×** real time in sparse mode and **38.6×** in exact mode. Each mode ran separately against the earlier dense reference. These are warm, single-thread CPU measurements for whole sentences. They exclude startup and WAV writes. Reference runs used Windows, Python 3.12.14, NumPy 2.3.5 and PyTorch 2.8.0. Hardware and library changes can affect speed and exact hashes.
