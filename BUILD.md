# Build Yuzu-TTS Pico

Run this command from the directory containing `pack.py`. Choose a fresh
output name. The script refuses to overwrite an existing file.

    python pack.py --source extracted --output check.pyz

The packer uses only the Python standard library. It puts 13 files in a
fixed order, sets the ZIP timestamps and permissions, and stores `pico.bin`
and `english.bin` unchanged. It compresses the other files with DEFLATE at
level 9. The build fails if the archive reaches 500,000 bytes.

## Check the release

The released archive is **497,835 bytes**. Its SHA-256 digest is
`29bb20c04b58c190497a3ac1b3d78d1144b15b1a4473e1d662609310e1c7358b`.

    python -c "import hashlib, pathlib; b = pathlib.Path('check.pyz').read_bytes(); print(len(b), hashlib.sha256(b).hexdigest())"

For a byte-for-byte match, use CPython 3.12.14 with zlib 1.3.2 and preserve
all input bytes. The included `.gitattributes` keeps Git from changing line
endings in `extracted/`. Other compression libraries can produce different
ZIP bytes from the same inputs.

## Test the voice

Install the runtime dependencies once, then try the archive and the
extracted source. Each command generates a new 24 kHz mono WAV.

    python -m pip install -r extracted/requirements.txt
    python check.pyz "How are you?" example.wav
    python extracted "How are you?" second.wav
    python check.pyz --exact "How are you?" original-rounding.wav

The first two commands that generate speech use the default sparse mode.
The third uses temporary dense matrices to reproduce the original order
of floating-point operations. Small differences between modes are expected.

Run `python check.pyz` or `python extracted` without arguments to open the
Tk player. See [the archive guide](extracted/README.md) for the Python API,
pronunciation options and licenses.
