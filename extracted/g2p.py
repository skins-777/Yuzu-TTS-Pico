# SPDX-License-Identifier: Apache-2.0
"""Yuzu Pico letter-to-phone network. See NOTICE for dictionary attribution."""
import lzma
import numpy as np

ABC = "_abcdefghijklmnopqrstuvwxyz'"

def forms(word, phones):
    """Possible endings. The saved mask keeps only checked pronunciations."""
    f = phones[-1]
    plural = (['IH0','Z'] if f in ('CH','SH','S','ZH','Z','JH') else
              ['S'] if f in ('F','K','P','T','TH') else ['Z'])
    past = (['AH0','D'] if f in ('D','T') else
            ['T'] if f in ('CH','F','K','P','S','SH','TH') else ['D'])
    root = word[:-1] if word.endswith('e') else word
    return ((word+'s', plural), (word+"'s", plural), (word+'es', plural),
            (root+'ed', past), (root+'ing', ['IH0','NG']),
            (word+'ly', ['L','IY0']), (root+'er', ['ER0']), (word+'ness', ['N','AH0','S']))


class Lexicon(dict):
    """Dictionary overrides and a greedy CTC fallback for spelled English words."""
    def __init__(self, path, symbols):
        super().__init__()
        self.phones = {i-1:p for p,i in symbols.items()}
        data = lzma.decompress(path.read_bytes())
        width, n = data[:2]
        self.stress = bool(n & 128)
        derived = bool(n & 64)
        n &= 63
        self.vowels = np.array([self.phones.get(j,'?')[-1].isdigit() for j in range(70)])
        self.primary = np.array([self.phones.get(j,'?')[-1]=='1' for j in range(70)])
        i = 2

        def take(shape, dtype='<f2'):
            nonlocal i
            v = np.frombuffer(data, dtype, int(np.prod(shape)), i)
            i += v.nbytes
            return v.reshape(shape).astype('f')

        def matrix(h, w):
            scale = take((1,w))
            return take((h,w), 'b') * scale

        self.emb = matrix(len(ABC), width)
        self.layers = [(matrix(3*width, width), take(width)) for _ in range(n)]
        self.head = matrix(width, 140), take(140)
        if derived:
            size = int.from_bytes(data[i:i+2], 'little')
            mask = data[i+2:i+2+size]
            i += 2+size
        for pair in data[i:].split(b'\0'):
            if pair:
                word, ids = pair.split(b':', 1)
                self[word.decode('ascii')] = [self.phones[j] for j in ids]

        if derived:
            for (word, phones), bits in zip(list(self.items()), mask, strict=True):
                if bits:
                    for j,(key, suffix) in enumerate(forms(word, phones)):
                        if bits & (1 << j):
                            self[key] = phones + suffix

    def predict(self, words):
        """Vectorize a batch of words of equal length."""
        x = self.emb[[[ABC.index(c) for c in w] for w in words]]
        for i, (weight, bias) in enumerate(self.layers):
            zero = np.zeros_like(x[:,:1])
            z = np.concatenate((zero,x,zero), axis=1)
            z = np.concatenate((z[:,:-2], x, z[:,2:]), axis=-1) @ weight + bias
            x = z / (1 + np.exp(np.clip(-z,-60,60))) + (0.6*x if i else 0)
        logits = (x @ self.head[0] + self.head[1]).reshape(len(words),-1,70)
        for row, scores in zip(logits.argmax(-1).tolist(), logits):
            keep = [k for k,j in enumerate(row) if j and (not k or row[k-1]!=j)]
            ids = np.array([row[k] for k in keep], dtype=int)
            # English dictionary words usually have one main stress. If the
            # greedy result has zero or several, pick the least costly change.
            if self.stress and self.primary[ids].sum()!=1:
                idx = np.flatnonzero(self.vowels[ids])
                if len(idx):
                    v = scores[np.array(keep)[idx]]
                    strong = (v - 1000*~self.primary).argmax(-1)
                    weak = (v - 1000*~(self.vowels & ~self.primary)).argmax(-1)
                    rows = np.arange(len(v))
                    best = (v[rows,strong] - v[rows,weak]).argmax()
                    ids[idx] = weak
                    ids[idx[best]] = strong[best]
            yield [self.phones[j] for j in ids]

    def __missing__(self, word):
        if not word or any(c not in ABC[1:] for c in word):
            raise KeyError(word)
        out = next(self.predict([word]))
        if not out:
            out = [p for c in word if c != "'" for p in self.get(c, ['AH1'])]
        if not out:
            raise KeyError(word)
        self[word] = out
        return out
