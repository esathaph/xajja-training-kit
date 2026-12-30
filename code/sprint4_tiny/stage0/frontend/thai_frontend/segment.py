"""Word segmentation: the split with the highest product of word frequencies (unigram Viterbi).

Why not newmm: it returns a split with the fewest words and ignores frequency, so 'ไปแล้วจะ' becomes ไป|แล้|วจะ (both are
rare dictionary words), which puts wrong tones on some of the most common words of Thai. Frequencies: tnc_freq.txt from
the Thai National Corpus, shipped inside pythainlp (CC0 per its corpus_license.md)."""
from __future__ import annotations

import math

from pythainlp.corpus.tnc import unigram_word_freqs
from pythainlp.tokenize.tcc import tcc_pos

MAX_LEN = 30            # characters; longer dictionary entries are phrases
UNSEEN_LONG = 1.0       # pseudo-count of a dictionary word of 5+ characters that the corpus does not hold
UNSEEN_SHORT = 0.5      # ... of a shorter one: mostly archaic words that eat parts of common ones
BOOST = 1000
# An unknown run costs more than any known word, so names stay in one piece (อลิส, not อ|ลิ|ส). Known side effect: two
# unknown names joined by a short word can fuse (คอลินและนาธาน); the rule fallback still reads every syllable.
UNKNOWN_BASE, UNKNOWN_PER_CHAR = 25.0, 3.0
LONE_LETTER = 10.0      # a single letter is no word (หน่า, not ห|น่า); possible, but only when nothing else fits


class Segmenter:
    def __init__(self, vocab, boost=()):
        """`boost`: override words the dictionary lacks; counted at least BOOST times, so that a new entry is actually found.
        Words the dictionary has keep their corpus frequency: correcting a rare word must not make it win more often."""
        freq = dict(unigram_word_freqs())
        total = self.total = math.log(sum(freq.values()))
        self.cost = {w: total - math.log(max(freq.get(w, 0), UNSEEN_LONG if len(w) > 4 else UNSEEN_SHORT))
                     for w in vocab if 1 < len(w) <= MAX_LEN}
        self.cost.update({w: total - math.log(max(freq.get(w, 0), BOOST)) for w in boost})
        self.max_len = max(map(len, self.cost))

    def raise_to_boost(self, words):
        for w in words:
            self.cost[w] = min(self.cost[w], self.total - math.log(BOOST))

    def __call__(self, text: str) -> list[tuple[str, bool]]:
        """[(word, known)]. The words joined give back the text."""
        n = len(text)
        ends = set(tcc_pos(text)) | {n}                      # never cut inside a character cluster
        best = [math.inf] * (n + 1)
        back: list = [None] * (n + 1)
        best[0] = 0.0
        for i in [0] + sorted(ends):
            if best[i] == math.inf or i == n:
                continue
            for j in ends:
                if j <= i:
                    continue
                w = text[i:j]
                known = j - i <= self.max_len and w in self.cost
                c = best[i] + (self.cost[w] if known else UNKNOWN_BASE + UNKNOWN_PER_CHAR * (j - i)
                               + LONE_LETTER * (j - i == 1))
                if c < best[j]:
                    best[j], back[j] = c, (i, known)
        out = []
        while n:
            i, known = back[n]
            out.append((text[i:n], known))
            n = i
        return out[::-1]
