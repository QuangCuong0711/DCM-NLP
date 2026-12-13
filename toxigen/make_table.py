"""In bảng chung phần ToxiGen theo cột: IHC (ACC, Precision, Recall, Macro F1) | SBIC (như vậy).

    python toxigen/make_table.py results/toxigen_results.csv [file_khác.csv ...]

- Precision / Recall là trung bình macro (khớp cột Macro F1 và baselines/ của nhóm).
- Gộp 3 seed thành "trung bình ± độ lệch chuẩn", đơn vị %.
- Dòng cũ (chạy trước khi script lưu Precision/Recall) được suy ra từ Accuracy + F1 lớp hate
  và số câu mỗi lớp trong test; cách suy này khớp số tính trực tiếp tới 0,01%.
- Ghi thêm results/toxigen_table.tsv để dán thẳng vào Google Sheets / Excel.
"""
import os, re, sys
import numpy as np
import pandas as pd

# số câu (hate, not_hate) trong test: IHC split HARE và SBIC agg tst (offensiveYN >= 0.5)
TEST_COUNTS = {"ihc": (1657, 2639), "sbic": (2710, 1981)}

METHODS = [  # (khoá trong tên run, tên hiển thị, ghi chú)
    ("a_toxigen_ckpt_zeroshot", "ToxiGen-RoBERTa zero-shot (tomh/toxigen_roberta)",
     "Không train trên dữ liệu đích, chỉ dò ngưỡng trên dev, 1 lần chạy"),
    ("base3_hateBERT", "HateBERT", "Baseline, 3 seed"),
    ("b_roberta-base", "RoBERTa-base", "Cấu hình (b), 3 seed"),
    ("c_roberta-base_tg10k", "RoBERTa-base + ToxiGen 10k", "Cấu hình (c): ToxiGen 1 epoch rồi dữ liệu đích, 3 seed"),
    ("c_roberta-base_tg20k", "RoBERTa-base + ToxiGen 20k", "Cấu hình (c), 3 seed"),
    ("c_roberta-base_tg40k", "RoBERTa-base + ToxiGen 40k", "Cấu hình (c), 3 seed"),
]
METRICS = [("test_acc", "ACC"), ("test_macro_p", "Precision"),
           ("test_macro_r", "Recall"), ("test_macro_f1", "Macro F1")]


def derive_pr(row, n_pos, n_neg):
    """Suy ma trận nhầm lẫn từ Accuracy và F1 lớp hate."""
    acc, f1h, n = row["test_acc"], row["test_f1_hate"], n_pos + n_neg
    tp = f1h * (n_pos + n_neg - acc * n) / (2 - 2 * f1h)
    fp = tp + n_neg - acc * n
    fn, tn = n_pos - tp, n_neg - fp
    p1, r1, p0, r0 = tp / (tp + fp), tp / (tp + fn), tn / (tn + fn), tn / (tn + fp)
    return (p1 + p0) / 2, (r1 + r0) / 2


def main(files):
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    for c in ["dataset", "test_macro_p", "test_macro_r", "ihc_mode"]:
        if c not in d:
            d[c] = np.nan
    d["dataset"] = d["dataset"].fillna("ihc")
    d = d[~d["run"].astype(str).str.contains("debug|reproduce")]
    d = d[(d["dataset"] == "sbic") | (d["ihc_mode"].fillna("hare") == "hare")]
    d["method"] = (d["run"].str.replace(r"_s\d+$", "", regex=True)
                   .str.replace(r"_(sbic|ihc)$", "", regex=True))
    d = d.drop_duplicates(["method", "dataset", "seed"], keep="last")   # chạy lại thì lấy lần sau

    miss = d["test_macro_p"].isna()
    for i in d[miss].index:
        p, r = derive_pr(d.loc[i], *TEST_COUNTS[d.loc[i, "dataset"]])
        d.loc[i, ["test_macro_p", "test_macro_r"]] = p, r

    def cell(sub, col):
        v = sub[col].astype(float) * 100
        if len(v) == 0:
            return "–"
        return f"{v.mean():.1f}" if len(v) == 1 else f"{v.mean():.1f} ± {v.std(ddof=1):.1f}"

    head = ["STT", "Method"] + [f"IHC {n}" for _, n in METRICS] + [f"SBIC {n}" for _, n in METRICS] + ["Ghi chú"]
    rows = []
    for k, (key, name, note) in enumerate(METHODS, 1):
        r = [str(k), name]
        for ds in ["ihc", "sbic"]:
            sub = d[(d["method"] == key) & (d["dataset"] == ds)]
            r += [cell(sub, c) for c, _ in METRICS]
        rows.append(r + [note])

    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print("\nSố lần chạy mỗi ô:")
    print(d.groupby(["method", "dataset"]).size().unstack(fill_value=0).to_string())

    out = os.path.join(os.path.dirname(files[0]) or ".", "toxigen_table.tsv")
    pd.DataFrame(rows, columns=head).to_csv(out, sep="\t", index=False)
    print(f"\nĐã ghi {out} (mở bằng Excel / dán vào Google Sheets)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["results/toxigen_results.csv"])
