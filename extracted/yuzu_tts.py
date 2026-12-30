# SPDX-License-Identifier: Apache-2.0
"""CPU inference for Yuzu-TTS Pico, adapted from Mini v1. All files resolve relative to this module."""
import argparse
import gzip
import hashlib
from decode import unpack
from g2p import Lexicon
import json
from pathlib import Path
import re
import wave

import numpy as np
import torch
import torch.nn.functional as F

from model import Adjustment, Detail, Reader, flags, position
from pronunciation import coordinated, encode7, linked, LEX, route11

import zipfile
ROOT = zipfile.Path(__loader__.archive) if hasattr(__loader__,'archive') else Path(__file__).resolve().parent
RATE = 24000
EXTRA = {
    "nano": "N AE1 N OW0",
    "gio": "JH IY1 OW0",
    "cpu": "S IY1 P IY1 Y UW1",
    "megabyte": "M EH1 G AH0 B AY2 T",
    "kilobyte": "K IH1 L AH0 B AY2 T",
    "kilobytes": "K IH1 L AH0 B AY2 T S",
    "quantization": "K W AA2 N T AH0 Z EY1 SH AH0 N",
    "megabytes": "M EH1 G AH0 B AY2 T S",
    "yuzu": "Y UW1 Z UW0",
    "mini": "M IH1 N IY0",
    "tts": "T IY1 T IY1 EH1 S",
    "internet": "IH1 N T ER0 N EH2 T",
    "graphics": "G R AE1 F IH0 K S",
    "parameters": "P ER0 AE1 M AH0 T ER0 Z",
    "bytes": "B AY1 T S",
    "unplug": "AH0 N P L AH1 G",
}


DIGESTS = {'english.bin': '9b3918e5528a80cb814b389bd166508ead1ec7cce0942e3322a44bd5cca343b5', 'phones.json': '11d9e1740333ef29447b20805ec7241a86f9274816f1a22ab2e06ad09f55ad15', 'pico.bin': '2c354e869391edbe3babf33f44f3fd5b62f97a07a2b00a52dd0016dcbf924181'}

class YuzuPico:
    def __init__(self, dictionary=None):
        self.symbols = json.loads((ROOT / 'phones.json').read_bytes())
        for name, digest in DIGESTS.items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Damaged file: {name}")
        self.lex = Lexicon(ROOT / 'english.bin', self.symbols)
        if dictionary:
            with gzip.open(dictionary) as stream:
                self.lex.update(json.load(stream))
        self.lex.update({k:v.split() for k,v in EXTRA.items()})
        self.lex.update(LEX)
        self.reader = Reader('F', self.symbols).eval()
        self.vocoder = Detail().eval()
        self.vocoder.soft = True
        self.adjust = Adjustment('C').eval()
        self.lookup = flags(self.symbols)
        self.stats = {}
        modules = dict(reader=self.reader, vocoder=self.vocoder, adjust=self.adjust)
        data = unpack(ROOT / 'pico.bin')
        for name, module in modules.items():
            prefix = name + '.'
            state = {k[len(prefix):]:torch.from_numpy(data[k])
                     for k in data if k.startswith(prefix)}
            # Rebuild fixed windows, lookup tables and interpolation from model.py.
            for k,v in module.named_buffers():
                if k in ('stress','win','small','interp','tilt','lifter'):
                    state.setdefault(k,v)
            module.load_state_dict(state, strict=True)
        self.params = sum(p.numel() for m in modules.values() for p in m.parameters())
        for k in ('mean','std','pitch'):
            self.stats[k] = torch.from_numpy(data['stats.' + k])

    def _features(self, text, seed):
        if len(text) > 500:
            raise ValueError("Split long text into sentences of 500 characters or fewer.")
        if re.search(r"[^A-Za-z\s.,'’!?;:—–\-“”\"()]", text):
            raise ValueError("Use English words, spell out numbers and expand symbols.")
        text = route11(coordinated(text.replace('–', '—')))
        try:
            ids, tags = encode7(text, self.lex, self.symbols)
            ids, tags = linked(text, self.symbols, ids, tags)
        except KeyError as exc:
            raise ValueError(f"Missing pronunciation for {exc}. Add it to YuzuPico.lex.") from exc
        tok, tag, sp = torch.tensor([ids]), torch.tensor([tags]), torch.tensor([0])
        h, ld, _ = self.reader.plan(tok, tag, sp)
        durations = ld[0].clamp(0, 4.25).expm1().round()
        d = torch.where(tok[0] == 1, durations.clamp(0,55), durations.clamp(2,38)).long()
        d[0], d[-1] = d[0].clamp(5,25), d[-1].clamp(12,40)
        ix = torch.arange(len(ids)).repeat_interleave(d)
        local = torch.arange(len(ix)) - (d.cumsum(0) - d)[ix]
        pos = position(local.float(), d[ix].float())
        z, pitch, voice, _ = self.reader.render(h, ix[None], pos[None], sp)
        m = z * self.stats['std'] + self.stats['mean']
        f = (.22 * pitch + self.stats['pitch'][0]).exp().clamp(65,460)
        ph = self.lookup[tok[0].repeat_interleave(d)][None]
        noise = torch.randn(1, m.shape[1] * 240, generator=torch.Generator().manual_seed(seed))
        return self.adjust.prepare((m, f, voice.sigmoid(), sp, noise, ph))

    @torch.inference_mode()
    def say(self, text, seed=106):
        """Return mono floating-point audio sampled at 24 kHz."""
        m, f, v, sp, noise, ph = self._features(text, seed)
        smooth = F.avg_pool1d(F.pad(m,(3,3),mode='replicate'),7,1)
        m = m + .2 * (m - smooth).clamp(-1.3,1.3)
        delta = m - m.mean(-1, keepdim=True)
        m = m + .1 * (delta - delta.mean(1, keepdim=True)).clamp(-2,2)
        h, b, _ = self.vocoder(m, f, v, sp, noise, ph, self.adjust.patch, 1., report=True)
        active = F.avg_pool1d((v * ph[:,:,0])[:,None], 5, 1, 2, count_include_pad=False)
        mix = F.interpolate(active, size=b.shape[-1], mode='linear', align_corners=False)[0]
        y = (h + b * 10**(-4 * mix / 20.))[0].numpy()
        if not np.isfinite(y).all() or y.std() < 1e-8:
            raise ValueError("No usable speech generated.")
        return y * min(.075/y.std(), .92/abs(y).max())

    def save(self, text, path, seed=106):
        audio = self.say(text, seed)
        with Path(path).open('xb') as file, wave.open(file, 'wb') as sink:
            sink.setparams((1, 2, RATE, 0, 'NONE', ''))
            sink.writeframes(np.floor(audio*32768).clip(-32768,32767).astype('<i2').tobytes())


class YuzuExact(YuzuPico):
    def __init__(self,dictionary=None):
        super().__init__(dictionary)
        for m in (self.reader,self.vocoder,self.adjust):
            for layer in m.modules():
                if hasattr(layer,'exact'):layer.exact=True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("output", type=Path, help="Choose a new .wav path")
    parser.add_argument("--seed", type=int, default=106)
    parser.add_argument("--dictionary", type=Path, help="Optional Mini english.json.gz")
    parser.add_argument('--exact',action='store_true',help='Use original CPU rounding with temporary matrices')
    args = parser.parse_args()
    torch.set_num_threads(1)
    engine = (YuzuExact if args.exact else YuzuPico)(args.dictionary)
    try:
        engine.save(args.text, args.output, args.seed)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"{args.output}  /  {RATE} Hz mono  /  {engine.params:,} voice parameters  /  970,868 including pronunciation")
