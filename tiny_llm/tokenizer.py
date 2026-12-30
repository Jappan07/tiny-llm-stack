"""Byte-level BPE tokeniser.

Text is cut into chunks (words, numbers, punctuation, indentation), each chunk
becomes bytes, and the most common adjacent pair is merged again and again.
Starting from bytes means any text can be encoded: there is no unknown token.
"""

import json
import re
from collections import Counter, defaultdict

# Every character matches exactly one branch, so joining the chunks gives the
# original text back. "\n *" keeps a newline together with its indentation.
CHUNK = re.compile(r"\n *| ?[A-Za-z_]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9_]+|\s")
END_OF_TEXT = "<|endoftext|>"


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class Tokenizer:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {pair: 256 + i for i, pair in enumerate(self.merges)}
        self.bytes_of = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.bytes_of.append(self.bytes_of[a] + self.bytes_of[b])
        self.eot = len(self.bytes_of)
        self.vocab_size = self.eot + 1
        self._cache = {}

    @classmethod
    def train(cls, texts, vocab_size):
        if vocab_size < 257:
            raise ValueError("vocab_size must be at least 257 (256 bytes + end of text)")
        counts = Counter()
        for text in texts:
            counts.update(CHUNK.findall(text))
        words = [tuple(chunk.encode("utf-8")) for chunk in counts]
        freq = list(counts.values())

        # Keep a count per pair and the words it occurs in, so that a merge
        # only touches the words that contain it.
        pair_count, pair_words = Counter(), defaultdict(set)
        for w, ids in enumerate(words):
            for pair in zip(ids, ids[1:]):
                pair_count[pair] += freq[w]
                pair_words[pair].add(w)

        merges = []
        for new_id in range(256, vocab_size - 1):
            if not pair_count:
                break
            # Ties break on the pair itself, so training is repeatable.
            best = max(pair_count, key=lambda p: (pair_count[p], p))
            if pair_count[best] < 2:
                break
            merges.append(best)
            for w in list(pair_words[best]):
                old = words[w]
                for pair in zip(old, old[1:]):
                    pair_count[pair] -= freq[w]
                    if pair_count[pair] <= 0:
                        del pair_count[pair]
                    pair_words[pair].discard(w)
                new = words[w] = _merge(old, best, new_id)
                for pair in zip(new, new[1:]):
                    pair_count[pair] += freq[w]
                    pair_words[pair].add(w)
        return cls(merges)

    def _encode_chunk(self, chunk):
        ids = self._cache.get(chunk)
        if ids is None:
            ids = tuple(chunk.encode("utf-8"))
            while len(ids) > 1:
                # Apply the earliest-learned merge first, as in training.
                pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, 1 << 30))
                if pair not in self.rank:
                    break
                ids = _merge(ids, pair, self.rank[pair])
            if len(self._cache) < 200_000:
                self._cache[chunk] = ids
        return ids

    def encode(self, text):
        return [i for chunk in CHUNK.findall(text) for i in self._encode_chunk(chunk)]

    def decode_bytes(self, ids):
        return b"".join(self.bytes_of[i] for i in ids if i != self.eot)

    def decode(self, ids):
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    def to_json(self):
        return json.dumps({"merges": self.merges})

    @classmethod
    def from_json(cls, text):
        return cls(json.loads(text)["merges"])
