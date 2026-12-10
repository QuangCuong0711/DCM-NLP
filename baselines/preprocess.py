"""Text cleaning, tokenization, and dataset-aware CSV loading for IHC and SBIC."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@\w+")
CONTROL_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\xa0]+")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"[a-zA-Z0-9_#'’]+")

TEXT_COL_CANDIDATES = ("post", "text", "tweet", "sentence", "content")
IHC_STG1_LABEL_CANDIDATES = ("class", "label", "hate_class")
IHC_STG2_LABEL_CANDIDATES = ("implicit_class", "class", "label")
SBIC_KNOWN_TASKS = (
    "offensiveYN",
    "intentYN",
    "sexYN",
    "whoTarget",
    "speakerMinorityYN",
    "hasBiasedImplication",
)
IHC_STG2_SIX_CLASSES = {
    "white_grievance",
    "incitement",
    "inferiority",
    "irony",
    "stereotypical",
    "threatening",
}
IHC_STG1_HATE_LABELS = {
    "im_hate",
    "ex_hate",
    "implicit_hate",
    "explicit_hate",
}


@dataclass
class DatasetBundle:
    """Container for prepared train/dev/test splits and label metadata."""

    dataset: str
    task: str
    text_col: str
    label_col: str
    train_texts: List[str]
    dev_texts: List[str]
    test_texts: List[str]
    y_train: np.ndarray
    y_dev: np.ndarray
    y_test: np.ndarray
    label_names: List[str]
    positive_label_idx: Optional[int]
    stats: Dict[str, object] = field(default_factory=dict)


def clean_text(
    text: object,
    lowercase: bool = True,
    strip_urls: bool = True,
    strip_mentions: bool = False,
) -> str:
    """Normalize raw IHC/SBIC social media post text."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = CONTROL_RE.sub(" ", s)
    if strip_urls:
        s = URL_RE.sub(" ", s)
    if strip_mentions:
        s = MENTION_RE.sub(" ", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    # Strip stray outer quotes/colons common in IHC tweets (e.g., '" : ... " " "')
    s = re.sub(r'^[\s"\']+:\s*', "", s)
    s = re.sub(r'^(["\']\s*)+', "", s)
    s = re.sub(r'(\s*["\'])+$', "", s)
    s = WHITESPACE_RE.sub(" ", s).strip()
    if lowercase:
        s = s.lower()
    return s


def tokenize(text: str) -> List[str]:
    """Simple regex tokenizer preserving words, hashtags, and contractions."""
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


def _resolve_sep(path: str, sep: str) -> str:
    if sep != "auto":
        return "\t" if sep in ("\\t", "tab", "\t") else sep
    ext = Path(path).suffix.lower()
    if ext == ".tsv":
        return "\t"
    return ","


def _read_split_df(path: str, sep: str = "auto") -> pd.DataFrame:
    actual_sep = _resolve_sep(path, sep)
    try:
        return pd.read_csv(path, sep=actual_sep, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=actual_sep, encoding="utf-8-sig", errors="replace")


def resolve_split_paths(
    data_dir: Optional[str] = None,
    train_csv: Optional[str] = None,
    dev_csv: Optional[str] = None,
    test_csv: Optional[str] = None,
) -> Tuple[str, str, str]:
    """Resolve train, dev, and test file paths from explicit args or a directory."""
    if train_csv and dev_csv and test_csv:
        return train_csv, dev_csv, test_csv
    if not data_dir:
        raise ValueError(
            "Provide either (--train_csv, --dev_csv, --test_csv) or --data_dir."
        )

    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    patterns = [
        ("train.csv", "dev.csv", "test.csv"),
        ("train.csv", "val.csv", "test.csv"),
        ("trn.csv", "dev.csv", "tst.csv"),
        ("SBIC.v2.agg.trn.csv", "SBIC.v2.agg.dev.csv", "SBIC.v2.agg.tst.csv"),
        ("SBIC.v2.trn.csv", "SBIC.v2.dev.csv", "SBIC.v2.tst.csv"),
    ]
    for trn_name, dev_name, tst_name in patterns:
        p_trn = base / trn_name
        p_dev = base / dev_name
        p_tst = base / tst_name
        if p_trn.is_file() and p_dev.is_file() and p_tst.is_file():
            return (
                train_csv or str(p_trn),
                dev_csv or str(p_dev),
                test_csv or str(p_tst),
            )

    raise FileNotFoundError(
        f"Could not auto-detect train/dev/test CSV files inside {data_dir}. "
        "Expected train.csv + dev.csv (or val.csv) + test.csv, or pass "
        "--train_csv, --dev_csv, --test_csv explicitly."
    )


def _detect_dataset(columns: Sequence[str], requested: str) -> str:
    if requested != "auto":
        return requested.lower()
    col_set = set(columns)
    if col_set.intersection(SBIC_KNOWN_TASKS):
        return "sbic"
    if "implicit_class" in col_set or "class" in col_set:
        return "ihc"
    return "ihc"


def _resolve_text_col(columns: Sequence[str], text_col: Optional[str]) -> str:
    if text_col:
        if text_col not in columns:
            raise KeyError(
                f"Specified text column '{text_col}' not found. Available: {list(columns)}"
            )
        return text_col
    for cand in TEXT_COL_CANDIDATES:
        if cand in columns:
            return cand
    raise KeyError(
        f"Could not auto-detect text column among {TEXT_COL_CANDIDATES}. "
        f"Available: {list(columns)}. Pass --text_col explicitly."
    )


def _resolve_task_and_label_col(
    columns: Sequence[str],
    dataset: str,
    task: Optional[str],
    label_col: Optional[str],
) -> Tuple[str, str]:
    col_set = set(columns)

    if dataset == "ihc":
        if task is None:
            if "implicit_class" in col_set:
                task = "stg2"
            else:
                task = "stg1_binary"
        if label_col:
            if label_col not in col_set:
                raise KeyError(
                    f"Specified label column '{label_col}' not found. Available: {list(columns)}"
                )
            return task, label_col
        cands = (
            IHC_STG2_LABEL_CANDIDATES
            if task == "stg2"
            else IHC_STG1_LABEL_CANDIDATES
        )
        for cand in cands:
            if cand in col_set:
                return task, cand
        raise KeyError(
            f"Could not find IHC label column for task '{task}' among {cands}. "
            f"Available: {list(columns)}. Pass --label_col explicitly."
        )

    if dataset == "sbic":
        if task is None:
            if label_col and label_col in col_set:
                task = label_col
            else:
                task = "offensiveYN"
        resolved_col = label_col or task
        if resolved_col not in col_set:
            if "label" in col_set:
                resolved_col = "label"
            else:
                raise KeyError(
                    f"SBIC label column '{resolved_col}' not found. "
                    f"Available: {list(columns)}. Pass --label_col explicitly."
                )
        return task, resolved_col

    # Fallback generic dataset
    resolved_task = task or (label_col or "classification")
    resolved_col = label_col or ("label" if "label" in col_set else "")
    if not resolved_col or resolved_col not in col_set:
        raise KeyError(
            f"Could not resolve label column. Available: {list(columns)}. Pass --label_col."
        )
    return resolved_task, resolved_col


def _maybe_aggregate_sbic(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    aggregate_posts: str,
) -> Tuple[pd.DataFrame, bool]:
    """Aggregate multi-annotator SBIC rows by post (mean of numeric label)."""
    if aggregate_posts == "false":
        return df, False

    has_annotator_cols = any(c in df.columns for c in ("WorkerId", "HITId"))
    has_dup_posts = df[text_col].duplicated().any()
    should_agg = (aggregate_posts == "true") or (
        aggregate_posts == "auto" and (has_annotator_cols or has_dup_posts)
    )
    if not should_agg:
        return df, False

    sub = df[[text_col, label_col]].dropna(subset=[text_col]).copy()
    if pd.api.types.is_numeric_dtype(sub[label_col]):
        agg_df = sub.groupby(text_col, as_index=False, sort=False)[label_col].mean()
    else:
        agg_df = (
            sub.groupby(text_col, as_index=False, sort=False)[label_col]
            .agg(lambda s: s.dropna().mode().iloc[0] if not s.dropna().empty else np.nan)
        )
    return agg_df, True


def _prepare_single_split(
    df: pd.DataFrame,
    dataset: str,
    task: str,
    text_col: str,
    label_col: str,
    binarize_threshold: float,
    keep_other: bool,
    aggregate_posts: str,
    clean: bool,
    lowercase: bool,
    strip_urls: bool,
    strip_mentions: bool,
) -> Tuple[List[str], List[object], Dict[str, int]]:
    raw_rows = len(df)
    work = df.copy()
    aggregated = False

    if dataset == "sbic":
        work, aggregated = _maybe_aggregate_sbic(
            work, text_col=text_col, label_col=label_col, aggregate_posts=aggregate_posts
        )

    # Drop missing text or label rows
    work = work.dropna(subset=[text_col, label_col]).copy()

    # Dataset/task-specific label filtering & normalization
    if dataset == "ihc":
        if pd.api.types.is_numeric_dtype(work[label_col]):
            labels_series = work[label_col].astype(int)
        else:
            labels_series = work[label_col].astype(str).str.strip().str.lower()
            if task == "stg1_binary":
                labels_series = labels_series.replace(
                    {label: "hate" for label in IHC_STG1_HATE_LABELS}
                )
            elif task == "stg2" and not keep_other:
                mask = labels_series != "other"
                work = work.loc[mask].copy()
                labels_series = labels_series.loc[mask]
    elif dataset == "sbic":
        if pd.api.types.is_numeric_dtype(work[label_col]):
            numeric_vals = pd.to_numeric(work[label_col], errors="coerce")
            valid_mask = numeric_vals.notna()
            work = work.loc[valid_mask].copy()
            numeric_vals = numeric_vals.loc[valid_mask]
            unique_vals = set(numeric_vals.unique().tolist())
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                labels_series = numeric_vals.astype(int)
            else:
                labels_series = (numeric_vals >= binarize_threshold).astype(int)
        else:
            labels_series = work[label_col].astype(str).str.strip()
    else:
        if pd.api.types.is_numeric_dtype(work[label_col]):
            labels_series = work[label_col]
        else:
            labels_series = work[label_col].astype(str).str.strip()

    raw_texts = work[text_col].tolist()
    raw_labels = labels_series.tolist()

    texts_out: List[str] = []
    labels_out: List[object] = []
    dropped_empty = 0
    for txt, lbl in zip(raw_texts, raw_labels):
        cleaned = (
            clean_text(
                txt,
                lowercase=lowercase,
                strip_urls=strip_urls,
                strip_mentions=strip_mentions,
            )
            if clean
            else ("" if txt is None else str(txt).strip())
        )
        if not cleaned:
            dropped_empty += 1
            continue
        texts_out.append(cleaned)
        labels_out.append(lbl)

    info = {
        "raw_rows": raw_rows,
        "after_prep_rows": len(texts_out),
        "dropped_empty_text": dropped_empty,
        "aggregated_by_post": int(aggregated),
    }
    return texts_out, labels_out, info


def _build_label_mapping(
    train_labels: Sequence[object],
    dataset: str,
    task: str,
) -> Tuple[Dict[object, int], List[str], Optional[int]]:
    unique_vals = sorted(set(train_labels), key=lambda v: str(v))

    # Ensure deterministic binary ordering with positive class at index 1
    if len(unique_vals) == 2:
        str_map = {str(v).lower(): v for v in unique_vals}
        if "not_hate" in str_map and "hate" in str_map:
            ordered = [str_map["not_hate"], str_map["hate"]]
        elif "not_hate" in str_map and "implicit_hate" in str_map:
            ordered = [str_map["not_hate"], str_map["implicit_hate"]]
        elif 0 in unique_vals and 1 in unique_vals:
            ordered = [0, 1]
        elif "0" in str_map and "1" in str_map:
            ordered = [str_map["0"], str_map["1"]]
        else:
            ordered = unique_vals
        label_to_idx = {lbl: idx for idx, lbl in enumerate(ordered)}
        label_names = [str(lbl) for lbl in ordered]
        return label_to_idx, label_names, 1

    label_to_idx = {lbl: idx for idx, lbl in enumerate(unique_vals)}
    label_names = [str(lbl) for lbl in unique_vals]
    return label_to_idx, label_names, None


def _encode_labels(
    labels: Sequence[object],
    label_to_idx: Dict[object, int],
    split_name: str,
) -> np.ndarray:
    unknown = set(labels) - set(label_to_idx.keys())
    if unknown:
        raise ValueError(
            f"Split '{split_name}' contains labels not seen in train: {sorted(map(str, unknown))}. "
            f"Train labels: {sorted(map(str, label_to_idx.keys()))}"
        )
    return np.array([label_to_idx[lbl] for lbl in labels], dtype=np.int64)


def load_and_prepare_splits(
    train_csv: str,
    dev_csv: str,
    test_csv: str,
    dataset: str = "auto",
    task: Optional[str] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    sep: str = "auto",
    binarize_threshold: float = 0.5,
    keep_other: bool = False,
    aggregate_posts: str = "auto",
    clean: bool = True,
    lowercase: bool = True,
    strip_urls: bool = True,
    strip_mentions: bool = False,
) -> DatasetBundle:
    """Load train/dev/test CSV files and adapt them to IHC or SBIC classification tasks."""
    df_train = _read_split_df(train_csv, sep=sep)
    df_dev = _read_split_df(dev_csv, sep=sep)
    df_test = _read_split_df(test_csv, sep=sep)

    resolved_dataset = _detect_dataset(df_train.columns, dataset)
    resolved_text_col = _resolve_text_col(df_train.columns, text_col)
    resolved_task, resolved_label_col = _resolve_task_and_label_col(
        df_train.columns, resolved_dataset, task, label_col
    )

    train_texts, train_raw_y, trn_stats = _prepare_single_split(
        df_train,
        dataset=resolved_dataset,
        task=resolved_task,
        text_col=resolved_text_col,
        label_col=resolved_label_col,
        binarize_threshold=binarize_threshold,
        keep_other=keep_other,
        aggregate_posts=aggregate_posts,
        clean=clean,
        lowercase=lowercase,
        strip_urls=strip_urls,
        strip_mentions=strip_mentions,
    )
    dev_texts, dev_raw_y, dev_stats = _prepare_single_split(
        df_dev,
        dataset=resolved_dataset,
        task=resolved_task,
        text_col=resolved_text_col,
        label_col=resolved_label_col,
        binarize_threshold=binarize_threshold,
        keep_other=keep_other,
        aggregate_posts=aggregate_posts,
        clean=clean,
        lowercase=lowercase,
        strip_urls=strip_urls,
        strip_mentions=strip_mentions,
    )
    test_texts, test_raw_y, tst_stats = _prepare_single_split(
        df_test,
        dataset=resolved_dataset,
        task=resolved_task,
        text_col=resolved_text_col,
        label_col=resolved_label_col,
        binarize_threshold=binarize_threshold,
        keep_other=keep_other,
        aggregate_posts=aggregate_posts,
        clean=clean,
        lowercase=lowercase,
        strip_urls=strip_urls,
        strip_mentions=strip_mentions,
    )

    label_to_idx, label_names, pos_idx = _build_label_mapping(
        train_raw_y, resolved_dataset, resolved_task
    )
    y_train = _encode_labels(train_raw_y, label_to_idx, "train")
    y_dev = _encode_labels(dev_raw_y, label_to_idx, "dev")
    y_test = _encode_labels(test_raw_y, label_to_idx, "test")

    stats = {
        "train": trn_stats,
        "dev": dev_stats,
        "test": tst_stats,
        "label_distribution_train": {
            label_names[i]: int((y_train == i).sum()) for i in range(len(label_names))
        },
        "label_distribution_dev": {
            label_names[i]: int((y_dev == i).sum()) for i in range(len(label_names))
        },
        "label_distribution_test": {
            label_names[i]: int((y_test == i).sum()) for i in range(len(label_names))
        },
        "files": {
            "train": os.path.abspath(train_csv),
            "dev": os.path.abspath(dev_csv),
            "test": os.path.abspath(test_csv),
        },
    }

    return DatasetBundle(
        dataset=resolved_dataset,
        task=resolved_task,
        text_col=resolved_text_col,
        label_col=resolved_label_col,
        train_texts=train_texts,
        dev_texts=dev_texts,
        test_texts=test_texts,
        y_train=y_train,
        y_dev=y_dev,
        y_test=y_test,
        label_names=label_names,
        positive_label_idx=pos_idx,
        stats=stats,
    )
