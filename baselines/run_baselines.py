"""CLI entry point to run n-gram, TF-IDF, GloVe, and Word2Vec baselines on train/dev/test CSVs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import pandas as pd

# Allow running directly via `python baselines/run_baselines.py` or `python -m baselines.run_baselines`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines.classifiers import tune_and_train_classifier
from baselines.evaluate import compute_metrics
from baselines.features import build_feature_extractor, canonicalize_method_name
from baselines.preprocess import load_and_prepare_splits, resolve_split_paths


ALL_METHODS = ["ngram", "tfidf", "glove", "word2vec"]
ALL_CLASSIFIERS = ["svm", "nb", "logreg"]


def _configure_stdio() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass
    if hasattr(sys.stderr, "reconfigure"):
        try:
            sys.stderr.reconfigure(encoding="utf-8")
        except Exception:
            pass


def _parse_methods(raw_methods: List[str]) -> List[str]:
    if not raw_methods or "all" in [m.lower() for m in raw_methods]:
        return list(ALL_METHODS)
    out: List[str] = []
    for m in raw_methods:
        canon = canonicalize_method_name(m)
        if canon not in out:
            out.append(canon)
    return out


def _parse_classifiers(raw_clfs: List[str]) -> List[str]:
    lowered = [c.lower() for c in raw_clfs]
    if not lowered or "all" in lowered:
        return list(ALL_CLASSIFIERS)
    out: List[str] = []
    for c in lowered:
        if c not in ALL_CLASSIFIERS:
            raise ValueError(
                f"Unknown classifier '{c}'. Supported: {ALL_CLASSIFIERS} or 'all'."
            )
        if c not in out:
            out.append(c)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run n-gram, TF-IDF, GloVe, and Word2Vec (alias: vec2vec) baselines "
            "on train/dev/test CSV files for IHC and SBIC datasets."
        )
    )

    # Data paths
    data_grp = parser.add_argument_group("Input Data")
    data_grp.add_argument("--data_dir", type=str, default=None, help="Directory containing train.csv, dev.csv/val.csv, test.csv")
    data_grp.add_argument("--train_csv", type=str, default=None, help="Path to train .csv/.tsv file")
    data_grp.add_argument("--dev_csv", type=str, default=None, help="Path to dev/val .csv/.tsv file")
    data_grp.add_argument("--test_csv", type=str, default=None, help="Path to test .csv/.tsv file")
    data_grp.add_argument("--sep", type=str, default="auto", help="Delimiter: 'auto', ',', or '\\t'")

    # Dataset & task adaptation
    task_grp = parser.add_argument_group("Dataset & Task Adaptation")
    task_grp.add_argument("--dataset", type=str, default="auto", choices=["auto", "ihc", "sbic"], help="Dataset adapter")
    task_grp.add_argument(
        "--task",
        type=str,
        default=None,
        help=(
            "Task name. IHC: stg1_binary, stg1_multiclass, stg2. "
            "SBIC: offensiveYN, intentYN, sexYN, whoTarget, speakerMinorityYN, hasBiasedImplication."
        ),
    )
    task_grp.add_argument("--text_col", type=str, default=None, help="Override text column name (default: auto-detect 'post')")
    task_grp.add_argument("--label_col", type=str, default=None, help="Override label column name")
    task_grp.add_argument("--binarize_threshold", type=float, default=0.5, help="Threshold for binarizing SBIC continuous scores")
    task_grp.add_argument("--keep_other", action="store_true", help="Keep 'other' class in IHC Stage-2 (filtered out by default per paper)")
    task_grp.add_argument(
        "--aggregate_posts",
        type=str,
        default="auto",
        choices=["auto", "true", "false"],
        help="Aggregate multi-annotator SBIC rows by post mean",
    )
    task_grp.add_argument("--no_clean", action="store_true", help="Disable default text cleaning")
    task_grp.add_argument("--strip_mentions", action="store_true", help="Remove @username mentions during cleaning")

    # Methods & classifiers
    model_grp = parser.add_argument_group("Methods & Classifiers")
    model_grp.add_argument(
        "--methods",
        nargs="+",
        default=["ngram", "tfidf", "glove"],
        help="Feature methods: ngram tfidf glove word2vec (alias: vec2vec) or 'all'",
    )
    model_grp.add_argument(
        "--classifiers",
        nargs="+",
        default=["svm"],
        help="Classifiers: svm nb logreg or 'all'",
    )
    model_grp.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["none", "balanced"],
        help="Class weighting for SVM / LogisticRegression (NB: balanced = uniform prior)",
    )
    model_grp.add_argument(
        "--tune_metric",
        type=str,
        default="binary_f1",
        choices=["auto", "macro_f1", "binary_f1", "accuracy"],
        help="Dev metric for hyper-parameter selection. 'auto' = binary_f1 for 2-class "
        "tasks (paper reports positive-class F1), macro_f1 otherwise",
    )

    # Feature hyperparameters
    feat_grp = parser.add_argument_group("Feature Hyperparameters")
    feat_grp.add_argument("--ngram_min", type=int, default=1, help="Minimum n-gram length")
    feat_grp.add_argument("--ngram_max", type=int, default=1, help="Maximum n-gram length")
    feat_grp.add_argument("--max_features", type=int, default=50000, help="Max vocabulary size for n-gram / TF-IDF")
    feat_grp.add_argument("--min_df", type=int, default=1, help="Min document frequency for n-gram / TF-IDF")
    feat_grp.add_argument("--embed_dim", type=int, default=300, help="Embedding dimension for self-trained GloVe / Word2Vec")
    feat_grp.add_argument("--pooling", type=str, default="mean", choices=["mean", "tfidf"], help="Word-to-post pooling for GloVe / Word2Vec")
    feat_grp.add_argument("--glove_path", type=str, default="", help="Optional path to pre-trained GloVe (.txt/.gz/.zip)")
    feat_grp.add_argument("--w2v_path", type=str, default=None, help="Optional path to pre-trained Word2Vec (.txt/.bin)")
    feat_grp.add_argument("--w2v_arch", type=str, default="sgns", choices=["sgns", "cbow"], help="Word2Vec architecture when training on train.csv")
    feat_grp.add_argument("--window_size", type=int, default=10, help="Context window size for GloVe / Word2Vec")
    feat_grp.add_argument("--min_count", type=int, default=1, help="Min word frequency for GloVe / Word2Vec")
    feat_grp.add_argument("--embed_epochs", type=int, default=10, help="Training epochs for self-trained GloVe / Word2Vec")
    feat_grp.add_argument("--seed", type=int, default=42, help="Random seed")

    # Output
    out_grp = parser.add_argument_group("Output")
    out_grp.add_argument("--output_dir", type=str, default=None, help="Directory to save metrics and predictions")
    out_grp.add_argument("--save_predictions", action="store_true", help="Save per-model test predictions to CSV")

    return parser


def _format_pct(val) -> str:
    if val is None:
        return "   -  "
    return f"{val * 100:6.2f}"


def main() -> None:
    _configure_stdio()
    parser = build_arg_parser()
    args = parser.parse_args()

    train_csv, dev_csv, test_csv = resolve_split_paths(
        data_dir=args.data_dir,
        train_csv=args.train_csv,
        dev_csv=args.dev_csv,
        test_csv=args.test_csv,
    )
    methods = _parse_methods(args.methods)
    classifiers = _parse_classifiers(args.classifiers)

    print(f"[Data] Loading splits:\n  train: {train_csv}\n  dev:   {dev_csv}\n  test:  {test_csv}")
    bundle = load_and_prepare_splits(
        train_csv=train_csv,
        dev_csv=dev_csv,
        test_csv=test_csv,
        dataset=args.dataset,
        task=args.task,
        text_col=args.text_col,
        label_col=args.label_col,
        sep=args.sep,
        binarize_threshold=args.binarize_threshold,
        keep_other=args.keep_other,
        aggregate_posts=args.aggregate_posts,
        clean=not args.no_clean,
        strip_mentions=args.strip_mentions,
    )

    out_dir = Path(
        args.output_dir
        or os.path.join("baselines", "outputs", f"{bundle.dataset}_{bundle.task}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[Dataset] dataset={bundle.dataset} | task={bundle.task} | "
        f"text_col='{bundle.text_col}' | label_col='{bundle.label_col}'"
    )
    print(
        f"[Splits]  train={len(bundle.train_texts)} | dev={len(bundle.dev_texts)} | "
        f"test={len(bundle.test_texts)} | classes={bundle.label_names}"
    )

    summary_rows: List[Dict[str, object]] = []
    detailed_runs: List[Dict[str, object]] = []

    for method in methods:
        print(f"\n=== Feature Method: {method.upper()} ===")
        t_feat0 = time.perf_counter()
        extractor = build_feature_extractor(
            method,
            ngram_min=args.ngram_min,
            ngram_max=args.ngram_max,
            min_df=args.min_df,
            max_features=args.max_features,
            embed_dim=args.embed_dim,
            pooling=args.pooling,
            glove_path=args.glove_path,
            w2v_path=args.w2v_path,
            w2v_arch=args.w2v_arch,
            window_size=args.window_size,
            min_count=args.min_count,
            embed_epochs=args.embed_epochs,
            seed=args.seed,
        )
        if method in ("glove", "word2vec"):
            pretrained = args.glove_path if method == "glove" else args.w2v_path
            if not pretrained:
                print(
                    f"  [WARN] {method}: no pre-trained file given -> embeddings are trained "
                    f"from scratch on train.csv only. The paper uses PRE-TRAINED GloVe, so "
                    f"results will be much lower. Use --glove_path / --w2v_path."
                )
            # dev/test words are only used to pick which pre-trained vectors to load
            extractor.fit(
                bundle.train_texts,
                vocab_texts=list(bundle.dev_texts) + list(bundle.test_texts),
            )
        else:
            extractor.fit(bundle.train_texts)
        X_train = extractor.transform(bundle.train_texts)
        X_dev = extractor.transform(bundle.dev_texts)
        X_test = extractor.transform(bundle.test_texts)
        feat_time = time.perf_counter() - t_feat0
        if hasattr(extractor, "oov_rate_last"):
            print(f"  [Features] OOV rate (test) = {extractor.oov_rate_last * 100:.1f}%")
        print(f"  [Features] shape={X_train.shape} | feat_time={feat_time:.2f}s")

        for clf_name in classifiers:
            clf_res = tune_and_train_classifier(
                classifier_name=clf_name,
                feature_method=method,
                X_train=X_train,
                y_train=bundle.y_train,
                X_dev=X_dev,
                y_dev=bundle.y_dev,
                class_weight=args.class_weight,
                tune_metric=args.tune_metric,
                pos_label_idx=bundle.positive_label_idx,
                seed=args.seed,
            )

            dev_pred = clf_res.model.predict(X_dev)
            test_pred = clf_res.model.predict(X_test)

            dev_metrics = compute_metrics(
                bundle.y_dev, dev_pred, bundle.label_names, bundle.positive_label_idx
            )
            test_metrics = compute_metrics(
                bundle.y_test, test_pred, bundle.label_names, bundle.positive_label_idx
            )

            print(
                f"  [{clf_res.estimator_variant:18s}] best={clf_res.best_params} | "
                f"Dev Macro-F1={_format_pct(dev_metrics['macro_f1'])}% | "
                f"Test Acc={_format_pct(test_metrics['accuracy'])}% | "
                f"Test Macro-F1={_format_pct(test_metrics['macro_f1'])}% | "
                f"Test Bin-F1={_format_pct(test_metrics['binary_f1'])}%"
            )

            summary_rows.append(
                {
                    "dataset": bundle.dataset,
                    "task": bundle.task,
                    "method": method,
                    "classifier": clf_res.classifier_name,
                    "estimator_variant": clf_res.estimator_variant,
                    "best_params": json.dumps(clf_res.best_params),
                    "dev_accuracy": dev_metrics["accuracy"],
                    "dev_macro_p": dev_metrics["macro_precision"],
                    "dev_macro_r": dev_metrics["macro_recall"],
                    "dev_macro_f1": dev_metrics["macro_f1"],
                    "dev_binary_f1": dev_metrics["binary_f1"],
                    "test_accuracy": test_metrics["accuracy"],
                    "test_macro_p": test_metrics["macro_precision"],
                    "test_macro_r": test_metrics["macro_recall"],
                    "test_macro_f1": test_metrics["macro_f1"],
                    "test_weighted_f1": test_metrics["weighted_f1"],
                    "test_binary_p": test_metrics["binary_precision"],
                    "test_binary_r": test_metrics["binary_recall"],
                    "test_binary_f1": test_metrics["binary_f1"],
                    "feat_time_sec": round(feat_time, 3),
                    "train_time_sec": round(clf_res.train_time_sec, 3),
                }
            )

            detailed_runs.append(
                {
                    "method": method,
                    "classifier": clf_res.classifier_name,
                    "estimator_variant": clf_res.estimator_variant,
                    "best_params": clf_res.best_params,
                    "tune_metric": clf_res.tune_metric,
                    "tuning_history": clf_res.tuning_history,
                    "feat_time_sec": round(feat_time, 3),
                    "train_time_sec": round(clf_res.train_time_sec, 3),
                    "dev_metrics": dev_metrics,
                    "test_metrics": test_metrics,
                }
            )

            if args.save_predictions:
                pred_df = pd.DataFrame(
                    {
                        bundle.text_col: bundle.test_texts,
                        "y_true": [bundle.label_names[i] for i in bundle.y_test],
                        "y_pred": [bundle.label_names[i] for i in test_pred],
                    }
                )
                pred_path = out_dir / f"predictions_{method}_{clf_name}_test.csv"
                pred_df.to_csv(pred_path, index=False, encoding="utf-8")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")

    detailed_payload = {
        "dataset": bundle.dataset,
        "task": bundle.task,
        "text_col": bundle.text_col,
        "label_col": bundle.label_col,
        "label_names": bundle.label_names,
        "positive_label_idx": bundle.positive_label_idx,
        "stats": bundle.stats,
        "args": vars(args),
        "runs": detailed_runs,
    }
    detailed_path = out_dir / "detailed_results.json"
    with open(detailed_path, "w", encoding="utf-8") as f:
        json.dump(detailed_payload, f, indent=2, ensure_ascii=False)

    print("\n=== Summary Table (Test %) ===")
    header = (
        f"{'Method':<10} {'Estimator':<18} {'Acc':>7} {'Mac-P':>7} {'Mac-R':>7} "
        f"{'Mac-F1':>7} {'Bin-P':>7} {'Bin-R':>7} {'Bin-F1':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in summary_rows:
        print(
            f"{row['method']:<10} {row['estimator_variant']:<18} "
            f"{_format_pct(row['test_accuracy']):>7} "
            f"{_format_pct(row['test_macro_p']):>7} "
            f"{_format_pct(row['test_macro_r']):>7} "
            f"{_format_pct(row['test_macro_f1']):>7} "
            f"{_format_pct(row['test_binary_p']):>7} "
            f"{_format_pct(row['test_binary_r']):>7} "
            f"{_format_pct(row['test_binary_f1']):>7}"
        )
    print(f"\n[Saved] {summary_path}")
    print(f"[Saved] {detailed_path}")


if __name__ == "__main__":
    main()