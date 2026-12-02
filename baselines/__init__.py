"""Classical and static embedding baselines for IHC and SBIC datasets."""

from .preprocess import DatasetBundle, clean_text, load_and_prepare_splits, tokenize
from .features import (
    GloveFeatureExtractor,
    NgramFeatureExtractor,
    TfidfFeatureExtractor,
    Word2VecFeatureExtractor,
    build_feature_extractor,
)
from .classifiers import ClassifierResult, tune_and_train_classifier
from .evaluate import compute_metrics

__all__ = [
    "DatasetBundle",
    "clean_text",
    "tokenize",
    "load_and_prepare_splits",
    "NgramFeatureExtractor",
    "TfidfFeatureExtractor",
    "GloveFeatureExtractor",
    "Word2VecFeatureExtractor",
    "build_feature_extractor",
    "ClassifierResult",
    "tune_and_train_classifier",
    "compute_metrics",
]
