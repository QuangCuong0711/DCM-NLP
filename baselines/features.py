"""Feature extractors: n-gram, TF-IDF, GloVe (external or PyTorch), and Word2Vec (SGNS/CBOW)."""

from __future__ import annotations

import gzip
import math
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocess import tokenize


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class NgramFeatureExtractor:
    """Bag-of-N-grams count vectorizer fitted strictly on train texts."""

    name = "ngram"
    is_sparse = True

    def __init__(
        self,
        ngram_min: int = 1,
        ngram_max: int = 2,
        min_df: int = 2,
        max_features: Optional[int] = 50000,
    ) -> None:
        self.vectorizer = CountVectorizer(
            ngram_range=(ngram_min, ngram_max),
            min_df=min_df,
            max_features=max_features,
            token_pattern=r"(?u)\b\w+\b",
        )

    def fit(self, train_texts: Sequence[str]) -> "NgramFeatureExtractor":
        self.vectorizer.fit(train_texts)
        return self

    def transform(self, texts: Sequence[str]):
        return self.vectorizer.transform(texts)


class TfidfFeatureExtractor:
    """Sublinear TF-IDF n-gram vectorizer fitted strictly on train texts."""

    name = "tfidf"
    is_sparse = True

    def __init__(
        self,
        ngram_min: int = 1,
        ngram_max: int = 2,
        min_df: int = 2,
        max_features: Optional[int] = 50000,
        sublinear_tf: bool = True,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=(ngram_min, ngram_max),
            min_df=min_df,
            max_features=max_features,
            sublinear_tf=sublinear_tf,
            token_pattern=r"(?u)\b\w+\b",
        )

    def fit(self, train_texts: Sequence[str]) -> "TfidfFeatureExtractor":
        self.vectorizer.fit(train_texts)
        return self

    def transform(self, texts: Sequence[str]):
        return self.vectorizer.transform(texts)


def _iter_text_embedding_lines(path: str) -> Iterable[str]:
    """Stream lines from a plain .txt, .gz, or .zip word-vector file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Embedding file not found: {path}")

    suffix = p.suffix.lower()
    if suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as f:
            yield from f
    elif suffix == ".zip":
        with zipfile.ZipFile(p, "r") as zf:
            members = [m for m in zf.namelist() if not m.endswith("/")]
            if not members:
                raise ValueError(f"Zip archive contains no files: {path}")
            with zf.open(members[0], "r") as raw:
                for line in raw:
                    yield line.decode("utf-8", errors="ignore")
    else:
        with open(p, "r", encoding="utf-8", errors="ignore") as f:
            yield from f


def _load_text_vectors(
    path: str,
    target_vocab: Optional[set] = None,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Load word vectors from GloVe or Word2Vec text format (skips optional header line)."""
    vectors: Dict[str, np.ndarray] = {}
    dim: Optional[int] = None

    for idx, line in enumerate(_iter_text_embedding_lines(path)):
        parts = line.rstrip().split()
        if not parts:
            continue
        # Skip Word2Vec text header line: "<vocab_size> <dim>"
        if idx == 0 and len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            dim = int(parts[1])
            continue
        word = parts[0]
        if target_vocab is not None and word not in target_vocab:
            continue
        try:
            vec = np.asarray(parts[1:], dtype=np.float32)
        except ValueError:
            continue
        if dim is None:
            dim = int(vec.shape[0])
        elif vec.shape[0] != dim:
            continue
        vectors[word] = vec

    if dim is None:
        raise ValueError(f"No valid word vectors could be parsed from: {path}")
    return vectors, dim


def _load_word2vec_binary(
    path: str,
    target_vocab: Optional[set] = None,
) -> Tuple[Dict[str, np.ndarray], int]:
    """Load GoogleNews-style C binary Word2Vec file without requiring gensim."""
    try:
        from gensim.models import KeyedVectors  # type: ignore

        kv = KeyedVectors.load_word2vec_format(path, binary=True)
        dim = int(kv.vector_size)
        vectors: Dict[str, np.ndarray] = {}
        words = target_vocab if target_vocab is not None else kv.index_to_key
        for w in words:
            if w in kv:
                vectors[w] = np.asarray(kv[w], dtype=np.float32)
        return vectors, dim
    except ImportError:
        pass

    vectors = {}
    with open(path, "rb") as f:
        header = f.readline().decode("utf-8", errors="ignore").strip().split()
        if len(header) != 2:
            raise ValueError(f"Invalid binary Word2Vec header in {path}")
        vocab_size, dim = int(header[0]), int(header[1])
        binary_len = np.dtype(np.float32).itemsize * dim
        for _ in range(vocab_size):
            word_bytes = bytearray()
            while True:
                ch = f.read(1)
                if not ch or ch == b" ":
                    break
                if ch != b"\n":
                    word_bytes.extend(ch)
            word = word_bytes.decode("utf-8", errors="ignore")
            raw_vec = f.read(binary_len)
            if len(raw_vec) != binary_len:
                break
            if target_vocab is None or word in target_vocab:
                vectors[word] = np.frombuffer(raw_vec, dtype=np.float32).copy()
    return vectors, dim


class _BaseEmbeddingExtractor:
    """Shared document-pooling logic (mean or TF-IDF-weighted) for static word vectors."""

    is_sparse = False

    def __init__(
        self,
        embed_dim: int = 200,
        pooling: str = "mean",
        min_count: int = 2,
        max_vocab: int = 30000,
        l2_normalize: bool = False,
        seed: int = 42,
    ) -> None:
        if pooling not in ("mean", "tfidf"):
            raise ValueError(f"pooling must be 'mean' or 'tfidf', got '{pooling}'")
        self.embed_dim = embed_dim
        self.pooling = pooling
        self.min_count = min_count
        self.max_vocab = max_vocab
        self.l2_normalize = l2_normalize
        self.seed = seed

        self.word_vectors: Dict[str, np.ndarray] = {}
        self.idf_weights: Dict[str, float] = {}
        self.oov_rate_last: float = 0.0

    def _fit_idf(self, tokenized_docs: Sequence[Sequence[str]]) -> None:
        if self.pooling != "tfidf":
            return
        n_docs = max(len(tokenized_docs), 1)
        df_counter: Counter = Counter()
        for tokens in tokenized_docs:
            for tok in set(tokens):
                df_counter[tok] += 1
        self.idf_weights = {
            tok: math.log((1.0 + n_docs) / (1.0 + df)) + 1.0
            for tok, df in df_counter.items()
        }

    def _build_vocab(
        self, tokenized_docs: Sequence[Sequence[str]]
    ) -> Tuple[Dict[str, int], List[str], np.ndarray]:
        counts: Counter = Counter()
        for tokens in tokenized_docs:
            counts.update(tokens)
        filtered = [
            (w, c) for w, c in counts.most_common() if c >= self.min_count
        ][: self.max_vocab]
        # Fallback if tiny dataset leaves empty vocab with min_count > 1
        if not filtered:
            filtered = counts.most_common(self.max_vocab)
        idx_to_word = [w for w, _ in filtered]
        word_to_idx = {w: i for i, w in enumerate(idx_to_word)}
        freqs = np.array([c for _, c in filtered], dtype=np.float64)
        return word_to_idx, idx_to_word, freqs

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        n = len(texts)
        mat = np.zeros((n, self.embed_dim), dtype=np.float32)
        total_tokens = 0
        oov_tokens = 0

        for row_idx, text in enumerate(texts):
            tokens = tokenize(text)
            if not tokens:
                continue
            total_tokens += len(tokens)
            vec_sum = np.zeros(self.embed_dim, dtype=np.float32)
            weight_sum = 0.0
            for tok in tokens:
                vec = self.word_vectors.get(tok)
                if vec is None:
                    oov_tokens += 1
                    continue
                w = self.idf_weights.get(tok, 1.0) if self.pooling == "tfidf" else 1.0
                vec_sum += w * vec
                weight_sum += w
            if weight_sum > 0.0:
                pooled = vec_sum / weight_sum
                if self.l2_normalize:
                    norm = float(np.linalg.norm(pooled))
                    if norm > 0.0:
                        pooled = pooled / norm
                mat[row_idx] = pooled

        self.oov_rate_last = (oov_tokens / total_tokens) if total_tokens > 0 else 0.0
        return mat


class GloveFeatureExtractor(_BaseEmbeddingExtractor):
    """GloVe document representation (external file OR PyTorch GloVe trained on train split)."""

    name = "glove"

    def __init__(
        self,
        embed_dim: int = 200,
        glove_path: Optional[str] = None,
        pooling: str = "mean",
        window_size: int = 5,
        min_count: int = 2,
        max_vocab: int = 30000,
        epochs: int = 15,
        batch_size: int = 4096,
        lr: float = 0.05,
        x_max: float = 100.0,
        alpha: float = 0.75,
        l2_normalize: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            pooling=pooling,
            min_count=min_count,
            max_vocab=max_vocab,
            l2_normalize=l2_normalize,
            seed=seed,
        )
        self.glove_path = glove_path
        self.window_size = window_size
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.x_max = x_max
        self.alpha = alpha

    def fit(
        self,
        train_texts: Sequence[str],
        vocab_texts: Optional[Sequence[str]] = None,
    ) -> "GloveFeatureExtractor":
        """Fit on train. `vocab_texts` (dev/test) is only used to decide which words to
        look up in a PRE-TRAINED embedding file (no labels, no leakage); self-trained
        embeddings still use the train split only."""
        _set_seed(self.seed)
        tokenized_docs = [tokenize(t) for t in train_texts]
        self._fit_idf(tokenized_docs)

        if self.glove_path:
            vocab_words = {tok for doc in tokenized_docs for tok in doc}
            if vocab_texts is not None:
                vocab_words |= {tok for t in vocab_texts for tok in tokenize(t)}
            vectors, dim = _load_text_vectors(self.glove_path, target_vocab=vocab_words)
            self.word_vectors = vectors
            self.embed_dim = dim
            return self

        word_to_idx, idx_to_word, _ = self._build_vocab(tokenized_docs)
        vocab_size = len(idx_to_word)
        if vocab_size == 0:
            self.word_vectors = {}
            return self

        # Build weighted symmetric co-occurrence counts X_ij += 1 / dist
        cooccur: Dict[Tuple[int, int], float] = {}
        win = self.window_size
        for doc in tokenized_docs:
            ids = [word_to_idx[t] for t in doc if t in word_to_idx]
            length = len(ids)
            for i in range(length):
                wi = ids[i]
                end = min(length, i + win + 1)
                for j in range(i + 1, end):
                    wj = ids[j]
                    w = 1.0 / (j - i)
                    key1 = (wi, wj)
                    key2 = (wj, wi)
                    cooccur[key1] = cooccur.get(key1, 0.0) + w
                    cooccur[key2] = cooccur.get(key2, 0.0) + w

        if not cooccur:
            rng = np.random.default_rng(self.seed)
            self.word_vectors = {
                w: rng.normal(0.0, 0.05, size=self.embed_dim).astype(np.float32)
                for w in idx_to_word
            }
            return self

        pairs = list(cooccur.keys())
        vals = np.fromiter(cooccur.values(), dtype=np.float32, count=len(cooccur))
        i_idx = torch.tensor([p[0] for p in pairs], dtype=torch.long)
        j_idx = torch.tensor([p[1] for p in pairs], dtype=torch.long)
        weights = torch.tensor(
            np.minimum(1.0, (vals / self.x_max) ** self.alpha), dtype=torch.float32
        )
        log_x = torch.tensor(np.log(vals), dtype=torch.float32)

        w_main = nn.Embedding(vocab_size, self.embed_dim)
        w_ctx = nn.Embedding(vocab_size, self.embed_dim)
        b_main = nn.Embedding(vocab_size, 1)
        b_ctx = nn.Embedding(vocab_size, 1)
        scale = 0.5 / math.sqrt(self.embed_dim)
        nn.init.uniform_(w_main.weight, -scale, scale)
        nn.init.uniform_(w_ctx.weight, -scale, scale)
        nn.init.zeros_(b_main.weight)
        nn.init.zeros_(b_ctx.weight)

        optimizer = torch.optim.Adam(
            list(w_main.parameters())
            + list(w_ctx.parameters())
            + list(b_main.parameters())
            + list(b_ctx.parameters()),
            lr=self.lr,
        )

        n_pairs = i_idx.shape[0]
        bs = self.batch_size
        for _ in range(self.epochs):
            perm = torch.randperm(n_pairs)
            for start in range(0, n_pairs, bs):
                idx = perm[start : start + bs]
                bi = i_idx[idx]
                bj = j_idx[idx]
                bw = weights[idx]
                blog = log_x[idx]

                dot = (w_main(bi) * w_ctx(bj)).sum(dim=1)
                pred = dot + b_main(bi).squeeze(1) + b_ctx(bj).squeeze(1)
                loss = (bw * (pred - blog) ** 2).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            combined = (w_main.weight + w_ctx.weight).cpu().numpy().astype(np.float32)
        self.word_vectors = {w: combined[i] for i, w in enumerate(idx_to_word)}
        return self


class Word2VecFeatureExtractor(_BaseEmbeddingExtractor):
    """Word2Vec (SGNS or CBOW) document representation (external file OR PyTorch on train)."""

    name = "word2vec"

    def __init__(
        self,
        embed_dim: int = 200,
        w2v_path: Optional[str] = None,
        arch: str = "sgns",
        pooling: str = "mean",
        window_size: int = 5,
        min_count: int = 2,
        max_vocab: int = 30000,
        neg_samples: int = 5,
        epochs: int = 8,
        batch_size: int = 4096,
        lr: float = 0.003,
        subsample_t: float = 1e-4,
        l2_normalize: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(
            embed_dim=embed_dim,
            pooling=pooling,
            min_count=min_count,
            max_vocab=max_vocab,
            l2_normalize=l2_normalize,
            seed=seed,
        )
        if arch not in ("sgns", "cbow"):
            raise ValueError(f"w2v_arch must be 'sgns' or 'cbow', got '{arch}'")
        self.w2v_path = w2v_path
        self.arch = arch
        self.window_size = window_size
        self.neg_samples = neg_samples
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.subsample_t = subsample_t

    def _subsample_docs(
        self,
        tokenized_docs: Sequence[Sequence[str]],
        word_to_idx: Dict[str, int],
        freqs: np.ndarray,
    ) -> List[np.ndarray]:
        total = float(freqs.sum())
        rel = freqs / max(total, 1.0)
        keep_prob = np.minimum(
            1.0, (np.sqrt(rel / self.subsample_t) + 1.0) * (self.subsample_t / np.maximum(rel, 1e-12))
        )
        rng = np.random.default_rng(self.seed)
        encoded_docs: List[np.ndarray] = []
        for doc in tokenized_docs:
            ids = [word_to_idx[t] for t in doc if t in word_to_idx]
            if len(ids) < 2:
                continue
            arr = np.asarray(ids, dtype=np.int64)
            if total > 5000:
                mask = rng.random(arr.shape[0]) < keep_prob[arr]
                arr = arr[mask]
            if arr.shape[0] >= 2:
                encoded_docs.append(arr)
        return encoded_docs

    def _fit_sgns(
        self,
        encoded_docs: Sequence[np.ndarray],
        vocab_size: int,
        neg_dist: torch.Tensor,
    ) -> np.ndarray:
        centers_list: List[np.ndarray] = []
        contexts_list: List[np.ndarray] = []
        win = self.window_size
        for arr in encoded_docs:
            length = arr.shape[0]
            for offset in range(1, min(win, length - 1) + 1):
                left = arr[:-offset]
                right = arr[offset:]
                centers_list.append(left)
                contexts_list.append(right)
                centers_list.append(right)
                contexts_list.append(left)

        if not centers_list:
            rng = np.random.default_rng(self.seed)
            return rng.normal(0.0, 0.05, size=(vocab_size, self.embed_dim)).astype(np.float32)

        centers = torch.from_numpy(np.concatenate(centers_list))
        contexts = torch.from_numpy(np.concatenate(contexts_list))

        in_emb = nn.Embedding(vocab_size, self.embed_dim)
        out_emb = nn.Embedding(vocab_size, self.embed_dim)
        scale = 0.5 / self.embed_dim
        nn.init.uniform_(in_emb.weight, -scale, scale)
        nn.init.zeros_(out_emb.weight)

        optimizer = torch.optim.Adam(
            list(in_emb.parameters()) + list(out_emb.parameters()), lr=self.lr
        )

        n_pairs = centers.shape[0]
        bs = self.batch_size
        k = self.neg_samples
        for _ in range(self.epochs):
            perm = torch.randperm(n_pairs)
            for start in range(0, n_pairs, bs):
                idx = perm[start : start + bs]
                bc = centers[idx]
                bp = contexts[idx]
                cur_bs = bc.shape[0]

                u = in_emb(bc)  # (B, D)
                v_pos = out_emb(bp)  # (B, D)
                pos_loss = -F.logsigmoid((u * v_pos).sum(dim=1))

                neg_idx = torch.multinomial(
                    neg_dist, num_samples=cur_bs * k, replacement=True
                ).view(cur_bs, k)
                v_neg = out_emb(neg_idx)  # (B, K, D)
                neg_scores = torch.bmm(v_neg, u.unsqueeze(2)).squeeze(2)  # (B, K)
                neg_loss = -F.logsigmoid(-neg_scores).sum(dim=1)

                loss = (pos_loss + neg_loss).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            return in_emb.weight.cpu().numpy().astype(np.float32)

    def _fit_cbow(
        self,
        encoded_docs: Sequence[np.ndarray],
        vocab_size: int,
        neg_dist: torch.Tensor,
    ) -> np.ndarray:
        pad_id = vocab_size
        win = self.window_size
        ctx_width = 2 * win
        ctx_rows: List[List[int]] = []
        target_rows: List[int] = []

        for arr in encoded_docs:
            ids = arr.tolist()
            length = len(ids)
            for i, tgt in enumerate(ids):
                ctx = [
                    ids[j]
                    for j in range(max(0, i - win), min(length, i + win + 1))
                    if j != i
                ]
                if not ctx:
                    continue
                if len(ctx) < ctx_width:
                    ctx.extend([pad_id] * (ctx_width - len(ctx)))
                ctx_rows.append(ctx)
                target_rows.append(tgt)

        if not ctx_rows:
            rng = np.random.default_rng(self.seed)
            return rng.normal(0.0, 0.05, size=(vocab_size, self.embed_dim)).astype(np.float32)

        ctx_tensor = torch.tensor(ctx_rows, dtype=torch.long)
        tgt_tensor = torch.tensor(target_rows, dtype=torch.long)

        in_emb = nn.Embedding(vocab_size + 1, self.embed_dim, padding_idx=pad_id)
        out_emb = nn.Embedding(vocab_size, self.embed_dim)
        scale = 0.5 / self.embed_dim
        nn.init.uniform_(in_emb.weight[:vocab_size], -scale, scale)
        with torch.no_grad():
            in_emb.weight[pad_id].zero_()
        nn.init.zeros_(out_emb.weight)

        optimizer = torch.optim.Adam(
            list(in_emb.parameters()) + list(out_emb.parameters()), lr=self.lr
        )

        n_rows = tgt_tensor.shape[0]
        bs = self.batch_size
        k = self.neg_samples
        for _ in range(self.epochs):
            perm = torch.randperm(n_rows)
            for start in range(0, n_rows, bs):
                idx = perm[start : start + bs]
                b_ctx = ctx_tensor[idx]  # (B, 2W)
                b_tgt = tgt_tensor[idx]  # (B,)
                cur_bs = b_tgt.shape[0]

                mask = (b_ctx != pad_id).unsqueeze(2).float()
                denom = mask.sum(dim=1).clamp(min=1.0)
                h = (in_emb(b_ctx) * mask).sum(dim=1) / denom  # (B, D)

                v_pos = out_emb(b_tgt)
                pos_loss = -F.logsigmoid((h * v_pos).sum(dim=1))

                neg_idx = torch.multinomial(
                    neg_dist, num_samples=cur_bs * k, replacement=True
                ).view(cur_bs, k)
                v_neg = out_emb(neg_idx)
                neg_scores = torch.bmm(v_neg, h.unsqueeze(2)).squeeze(2)
                neg_loss = -F.logsigmoid(-neg_scores).sum(dim=1)

                loss = (pos_loss + neg_loss).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        with torch.no_grad():
            return in_emb.weight[:vocab_size].cpu().numpy().astype(np.float32)

    def fit(
        self,
        train_texts: Sequence[str],
        vocab_texts: Optional[Sequence[str]] = None,
    ) -> "Word2VecFeatureExtractor":
        _set_seed(self.seed)
        tokenized_docs = [tokenize(t) for t in train_texts]
        self._fit_idf(tokenized_docs)

        if self.w2v_path:
            vocab_words = {tok for doc in tokenized_docs for tok in doc}
            if vocab_texts is not None:
                vocab_words |= {tok for t in vocab_texts for tok in tokenize(t)}
            if Path(self.w2v_path).suffix.lower() == ".bin":
                vectors, dim = _load_word2vec_binary(self.w2v_path, target_vocab=vocab_words)
            else:
                vectors, dim = _load_text_vectors(self.w2v_path, target_vocab=vocab_words)
            self.word_vectors = vectors
            self.embed_dim = dim
            return self

        word_to_idx, idx_to_word, freqs = self._build_vocab(tokenized_docs)
        vocab_size = len(idx_to_word)
        if vocab_size == 0:
            self.word_vectors = {}
            return self

        encoded_docs = self._subsample_docs(tokenized_docs, word_to_idx, freqs)
        unigram = np.power(freqs, 0.75)
        unigram = unigram / unigram.sum()
        neg_dist = torch.tensor(unigram, dtype=torch.float32)

        if self.arch == "sgns":
            weights = self._fit_sgns(encoded_docs, vocab_size, neg_dist)
        else:
            weights = self._fit_cbow(encoded_docs, vocab_size, neg_dist)

        self.word_vectors = {w: weights[i] for i, w in enumerate(idx_to_word)}
        return self


def canonicalize_method_name(method_name: str) -> str:
    """Normalize feature method names (maps CLI alias 'vec2vec' -> 'word2vec')."""
    key = method_name.strip().lower().replace("-", "").replace("_", "")
    mapping = {
        "ngram": "ngram",
        "ngrams": "ngram",
        "tfidf": "tfidf",
        "glove": "glove",
        "word2vec": "word2vec",
        "w2v": "word2vec",
        "vec2vec": "word2vec",
    }
    if key not in mapping:
        raise ValueError(
            f"Unknown feature method '{method_name}'. "
            "Supported: ngram, tfidf, glove, word2vec (alias: vec2vec)."
        )
    return mapping[key]


def build_feature_extractor(method_name: str, **kwargs):
    """Factory creating one of the 4 baseline feature extractors."""
    canonical = canonicalize_method_name(method_name)
    if canonical == "ngram":
        return NgramFeatureExtractor(
            ngram_min=kwargs.get("ngram_min", 1),
            ngram_max=kwargs.get("ngram_max", 2),
            min_df=kwargs.get("min_df", 2),
            max_features=kwargs.get("max_features", 50000),
        )
    if canonical == "tfidf":
        return TfidfFeatureExtractor(
            ngram_min=kwargs.get("ngram_min", 1),
            ngram_max=kwargs.get("ngram_max", 2),
            min_df=kwargs.get("min_df", 2),
            max_features=kwargs.get("max_features", 50000),
        )
    if canonical == "glove":
        return GloveFeatureExtractor(
            embed_dim=kwargs.get("embed_dim", 200),
            glove_path=kwargs.get("glove_path"),
            pooling=kwargs.get("pooling", "mean"),
            window_size=kwargs.get("window_size", 5),
            min_count=kwargs.get("min_count", 2),
            max_vocab=kwargs.get("max_vocab", 30000),
            epochs=kwargs.get("embed_epochs", 15),
            batch_size=kwargs.get("embed_batch_size", 4096),
            seed=kwargs.get("seed", 42),
        )
    if canonical == "word2vec":
        return Word2VecFeatureExtractor(
            embed_dim=kwargs.get("embed_dim", 200),
            w2v_path=kwargs.get("w2v_path"),
            arch=kwargs.get("w2v_arch", "sgns"),
            pooling=kwargs.get("pooling", "mean"),
            window_size=kwargs.get("window_size", 5),
            min_count=kwargs.get("min_count", 2),
            max_vocab=kwargs.get("max_vocab", 30000),
            epochs=kwargs.get("embed_epochs", 8),
            batch_size=kwargs.get("embed_batch_size", 4096),
            seed=kwargs.get("seed", 42),
        )
    raise ValueError(f"Unhandled method: {canonical}")
