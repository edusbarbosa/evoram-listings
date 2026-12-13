"""Lexical binarization and the RAM (weightless) network.

A RAM node observes `inputs_per_ram` binary features (word presence), forms an
address from them and reads/writes a lookup table. The *wiring* (which words
each node observes) is the genome optimized by the GA (see ga.py).
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from .config import RAMGA, Text
from .stopwords import STOPWORDS_PT


def fit_text_vectorizer(texts, idx_train, cfg: Text, idx_test=None):
    """Fit the vocabulary on the training rows; return binary matrices."""
    vec = CountVectorizer(
        token_pattern=cfg.token_pattern,
        ngram_range=(int(cfg.ngram_min), int(cfg.ngram_max)),
        stop_words=list(STOPWORDS_PT),
        binary=True,
        dtype=np.uint8,
        min_df=float(cfg.min_df_vocab),
        max_df=float(cfg.max_df_vocab),
    )
    x_tr_sparse = vec.fit_transform(texts[idx_train]).tocsc()
    vocab = vec.get_feature_names_out()
    cols = np.flatnonzero(
        [
            t.replace(" ", "").isalpha()
            and not any(c.isdigit() or c.isnumeric() for c in t)
            for t in vocab
        ]
    )
    x_tr = x_tr_sparse[:, cols].toarray()
    x_te = (
        None if idx_test is None else vec.transform(texts[idx_test])[:, cols].toarray()
    )
    return x_tr, x_te, vocab[cols]


class RAMNetwork:
    """`n_ram` nodes, each looking at `inputs_per_ram` distinct words."""

    def __init__(self, vocabulary: np.ndarray, n_train: int, cfg: RAMGA):
        self.cfg = cfg
        self.inputs_per_ram = int(cfg.inputs_per_ram)
        self.bits_per_ram = cfg.bits_per_ram
        self.input_weights = 1 << np.arange(self.inputs_per_ram)
        n = len(vocabulary)
        if n < self.inputs_per_ram:
            raise ValueError(
                f"Vocabulary ({n}) < inputs per RAM ({self.inputs_per_ram})."
            )
        self.vocabulary = vocabulary

        vocab_limit = n // (int(cfg.vocab_divisor_ram) * self.inputs_per_ram)
        sample_limit = n_train // (int(cfg.sample_divisor_ram) * self.bits_per_ram)
        self.n_ram = max(1, int(min(vocab_limit, sample_limit)))

        self.index_bits = int(np.ceil(np.log2(n))) + int(cfg.extra_index_bits)
        self.index_weights = 1 << np.arange(self.index_bits)
        self.n_bits = self.n_ram * self.inputs_per_ram * self.index_bits

        # Two terms conflict if they share a word or one contains the other
        # (avoids redundant inputs such as "creme" and "creme hidratante").
        words = [set(str(t).split()) for t in vocabulary]
        self.conflicts = np.zeros((n, n), dtype=bool)
        for i in range(n):
            ti = str(vocabulary[i])
            for j in range(i, n):
                tj = str(vocabulary[j])
                if i == j or (words[i] & words[j]) or ti in tj or tj in ti:
                    self.conflicts[i, j] = self.conflicts[j, i] = True

    def decode(self, bits: np.ndarray) -> np.ndarray:
        """Genome (bit string) -> vocabulary indices, shape (n_ram, inputs)."""
        n = len(self.vocabulary)
        genes = np.asarray(bits, dtype=np.int64).reshape(
            self.n_ram, self.inputs_per_ram, self.index_bits
        )
        integer = (genes * self.index_weights).sum(axis=2)
        indices = (integer * n) >> self.index_bits

        chosen_network: List[int] = []
        for line in indices:
            chosen_node: List[int] = []
            for j, idx0 in enumerate(line):
                i, attempts = int(idx0), 0
                while attempts < n and any(
                    self.conflicts[i, u] for u in chosen_network
                ):
                    i = (i + 1) % n
                    attempts += 1
                if attempts == n:
                    i, tries = int(idx0), 0
                    while tries < n and (
                        i in chosen_network
                        or any(self.conflicts[i, u] for u in chosen_node)
                    ):
                        i = (i + 1) % n
                        tries += 1
                line[j] = i
                chosen_node.append(i)
                chosen_network.append(i)
        return indices

    def addresses(self, bits: np.ndarray, x: np.ndarray) -> np.ndarray:
        idx = self.decode(bits)
        return (x[:, idx] * self.input_weights).sum(axis=2)


def learn_tables(
    addresses, target, bits_per_ram: int, shrinkage_k: float
) -> np.ndarray:
    """Each table cell = shrunk mean of the target among rows hitting it."""
    n_ram = addresses.shape[1]
    plan = (addresses + bits_per_ram * np.arange(n_ram)).ravel()
    size = n_ram * bits_per_ram
    sums = np.bincount(plan, weights=np.repeat(target, n_ram), minlength=size)
    counts = np.bincount(plan, minlength=size)
    return ((sums + shrinkage_k * target.mean()) / (counts + shrinkage_k)).reshape(
        n_ram, bits_per_ram
    )


def table_output(tables: np.ndarray, addresses: np.ndarray) -> np.ndarray:
    n_ram, bits_per_ram = tables.shape
    return tables.ravel()[addresses + bits_per_ram * np.arange(n_ram)].mean(axis=1)


def fit_standardization(s: np.ndarray):
    mean_val, sd = s.mean(axis=0), s.std(axis=0)
    const = sd <= 1e-8
    return mean_val, np.where(const, 1.0, sd), const


def apply_standardization(s, mean_val, safe_sd, const):
    z = (s - mean_val) / safe_sd
    z[:, const] = 0.0
    return z
