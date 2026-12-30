# SPDX-License-Identifier: Apache-2.0
"""Build Yuzu-Pico.pyz from its public source with only the Python standard library."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
FILES = (
    "LICENSE", "NOTICE", "README.md", "__main__.py", "decode.py", "english.bin",
    "g2p.py", "model.py", "phones.json", "pronunciation.py", "requirements.txt",
    "pico.bin", "yuzu_tts.py",
)


def build(source):
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name in FILES:
            data = (source / name).read_bytes()
            item = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            method = ZIP_STORED if name.endswith(".bin") else ZIP_DEFLATED
            archive.writestr(item, data, compress_type=method, compresslevel=9)
    result = stream.getvalue()
    if len(result) >= 500_000:
        raise ValueError(f"Archive is over budget at {len(result):,} bytes")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "extracted")
    parser.add_argument("--output", type=Path, default=ROOT / "Yuzu-Pico.pyz")
    args = parser.parse_args()
    app = build(args.source)
    try:
        with args.output.open("xb") as out:
            out.write(app)
    except FileExistsError:
        parser.error("Choose a new output filename to keep the existing archive intact.")
    print(f"{args.output.name}  {len(app):,} bytes")
    print(f"SHA-256  {hashlib.sha256(app).hexdigest()}")
