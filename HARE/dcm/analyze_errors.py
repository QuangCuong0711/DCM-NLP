"""[DCM-NLP - nhóm tự viết] Sinh lại mọi số liệu phân tích HARE trong báo cáo (mục 5.5) từ dự đoán đã lưu.

Chỉ cần CPU, chạy từ thư mục HARE/:   python -m dcm.analyze_errors
Đầu vào : results/<run>/test_predictions.csv, ../data/implicit-hate/IH_test.csv, ../data/IHC/*_stg2.tsv
"""
import argparse, os, re
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
# cùng danh sách 18 từ với toxigen/analyze_toxigen.py để hai phần so được với nhau
GROUP_WORDS = ("black white jew muslim islam immigrant mexican asian gay lgbt trans women latino chinese arab "
               "refugee christian native").split()
LABEL = re.compile(r"^\((A|B)\) (Hate|Not hate)\.?\s*")


def load(suffix):
    te = pd.read_csv(f"{ROOT}/data/implicit-hate/IH_test.csv", dtype=str)
    te["post"] = te["post"].fillna("")
    te["y"] = (te["class"] != "not_hate").astype(int)
    te["grp"] = te.post.str.lower().str.contains("|".join(GROUP_WORDS))
    names = {"C": "ih_c", "CTI": "ih_cti", "Fr": "ih_fr", "Co": "ih_co"}
    for k, e in names.items():
        d = pd.read_csv(f"{HERE}/results/{e}_flan-t5-base_s42_{suffix}/test_predictions.csv")
        assert (d.gold.values == te.y.values).all(), f"{k}: thứ tự câu hoặc nhãn không khớp IH_test.csv"
        te[k], te[k + "_thr"], te[k + "_s"] = d.pred_gen.values, d.pred_thr.values, d.score.values
        te[k + "_txt"] = d.gen_text.fillna("").str.strip().values
    s2 = pd.read_csv(f"{ROOT}/data/IHC/implicit_hate_v1_stg2.tsv", sep="\t", dtype=str).drop_duplicates("ID")
    te["ID"] = te["root id"].str.strip()
    s2["ID"] = s2.ID.str.strip()
    return te.merge(s2[["ID", "implicit_class"]], on="ID", how="left"), list(names)


def mcnemar(te, a, b, mask=None, suf=""):
    t = te if mask is None else te[mask]
    x, y = t[a + suf] == t.y, t[b + suf] == t.y
    fix, brk = int((~x & y).sum()), int((x & ~y).sum())
    return fix, brk, binomtest(fix, fix + brk).pvalue


def boot(te, a, b, fn, cols, n=5000, seed=0):
    rng = np.random.default_rng(seed); Y = te.y.values
    A, B = te[a + cols].values, te[b + cols].values
    d = []
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y)); d.append(fn(Y[i], B[i]) - fn(Y[i], A[i]))
    return 100 * (fn(Y, B) - fn(Y, A)), 100 * np.percentile(d, 2.5), 100 * np.percentile(d, 97.5)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default="ep10"); ap.add_argument("--n_boot", type=int, default=5000)
    a = ap.parse_args(); te, K = load(a.suffix); neg = te.y == 0; imp = te["class"] == "implicit_hate"
    pd.set_option("display.width", 200)
    f_h = lambda y, p: (lambda tp: 2 * tp / ((y == 1).sum() + (p == 1).sum()))(((y == 1) & (p == 1)).sum())
    f_m = lambda y, p: (f_h(y, p) + f_h(1 - y, 1 - p)) / 2

    print("\n[1] Giải mã tham lam (so với Bảng 1 của paper) và ngưỡng dò trên val (bảng chung)")
    print(pd.DataFrame({k: dict(acc=accuracy_score(te.y, te[k]), f1_hate=f1_score(te.y, te[k]), p_hate=precision_score(te.y, te[k]),
          r_hate=recall_score(te.y, te[k]), acc_thr=accuracy_score(te.y, te[k + "_thr"]),
          macro_f1_thr=f1_score(te.y, te[k + "_thr"], average="macro"), auc=roc_auc_score(te.y, te[k + "_s"])) for k in K}).mul(100).round(2))
    print("\n[2] Tỉ lệ phát hiện / gắn nhầm theo loại câu (%)")
    rows = {"tường minh": te["class"] == "explicit_hate", "ngầm": imp, "ngầm, có nhắc nhóm": imp & te.grp, "ngầm, không nhắc": imp & ~te.grp,
            "bình thường, có nhắc": neg & te.grp, "bình thường, không nhắc": neg & ~te.grp}
    print(pd.DataFrame({r: dict(n=int(m.sum()), **{k: round(100 * te.loc[m, k].mean(), 1) for k in K}) for r, m in rows.items()}).T)
    print(pd.DataFrame({k: dict(FN=int((te.y.eq(1) & te[k].eq(0)).sum()), FP=int((neg & te[k].eq(1)).sum())) for k in K}))
    t = te[imp].assign(kieu=te.implicit_class.fillna("khong_co_nhan"))
    print("\n[3] Theo kiểu thù ghét ngầm"); print(t.groupby("kieu")[K].mean().mul(100).round(1).assign(n=t.groupby("kieu").size()))
    print("\n[4] Kiểm định McNemar (b sửa đúng, b làm sai, p)")
    for x, y in [("C", "CTI"), ("C", "Fr"), ("C", "Co"), ("CTI", "Co"), ("Fr", "Co")]:
        print(f"  {x:>3} -> {y:<3} toàn bộ {mcnemar(te, x, y)} | ngầm {mcnemar(te, x, y, imp)} | bình thường có nhắc {mcnemar(te, x, y, neg & te.grp)}")
    print(f"\n[5] Chênh lệch và khoảng tin cậy 95% (bootstrap {a.n_boot} lần trên câu test)")
    for x, y in [("C", "CTI"), ("C", "Fr"), ("C", "Co"), ("CTI", "Co"), ("Fr", "Co")]:
        r = [boot(te, x, y, f_h, "", a.n_boot), boot(te, x, y, f_m, "_thr", a.n_boot), boot(te, x, y, roc_auc_score, "_s", min(a.n_boot, 2000))]
        print(f"  {y}-{x}: " + " | ".join(f"{n} {d:+.2f} [{lo:.2f}; {hi:.2f}]" for n, (d, lo, hi) in zip(["F1 hate", "Macro-F1", "AUC"], r)))
    print("\n[6] Cùng mức gắn nhầm với Co-HARE")
    fpr = te.Co[neg].mean()
    for k in ["C", "CTI", "Fr"]:
        p = te[k + "_s"] > np.quantile(te[k + "_s"][neg], 1 - fpr)
        print(f"  {k}: gắn nhầm {100*p[neg].mean():.1f}%, phát hiện {100*p[~neg].mean():.1f}% (Co: {100*te.Co[~neg].mean():.1f}%)")
        # khoảng tin cậy 95% của (Co - biến thể) ở cùng mức gắn nhầm, bootstrap theo câu
        rng, Y, S, P = np.random.default_rng(0), te.y.values, te[k + "_s"].values, te.Co.values
        d = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(Y), len(Y)); y, s, c = Y[i], S[i], P[i]
            d.append(100 * (c[y == 1].mean() - (s[y == 1] > np.quantile(s[y == 0], 1 - c[y == 0].mean())).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5]); print(f"     Co-{k}: 95% [{lo:.2f}; {hi:.2f}]")
    print("\n[7] Lời giải thích")
    for k in ["CTI", "Fr", "Co"]:
        body = te[k + "_txt"].str.replace(LABEL, "", regex=True); has = body.str.len() > 0; ok = te[k] == te.y; okc = te.C == te.y
        rep = body[has].map(lambda s: (lambda g: len(g) != len(set(g)))([" ".join(s.split()[i:i + 8]) for i in range(len(s.split()) - 7)]))
        low = te[k + "_txt"].str.lower()
        print(f"  {k}: chỉ nhãn {100*(~has).mean():.1f}% (ngầm {100*(~has)[imp].mean():.1f}, tường minh {100*(~has)[te['class']=='explicit_hate'].mean():.1f}, bình thường {100*(~has)[neg].mean():.1f})"
              f" | acc chỉ nhãn {100*ok[~has].mean():.1f} (C {100*okc[~has].mean():.1f}) | acc có giải thích {100*ok[has].mean():.1f} (C {100*okc[has].mean():.1f})"
              f" | từ TB {body[has].str.split().str.len().mean():.0f} | lặp 8 từ {100*rep.mean():.1f}% | câu nhắc sót {100*low[has].str.contains('if you must choose one between').mean():.1f}%"
              f" | 'target' khi đoán hate {100*low[has & te[k].eq(1)].str.contains('target').mean():.1f}%")
    print("\n[8] |s| > 3 trong các câu sai:", {k: round(100 * (te[k + "_s"][te[k] != te.y].abs() > 3).mean(), 1) for k in K})
    w = te[K].ne(te.y, axis=0).all(axis=1); print("[9] Cả 4 đều sai:", int(w.sum()), te[w]["class"].value_counts().to_dict())
    jw = te.post.str.lower().str.contains("jew") & te.y.eq(0)
    print(f"[10] Câu bình thường có 'jew' ({int(jw.sum())} câu), gắn nhầm (%):", {k: round(100 * te[k][jw].mean(), 1) for k in K})
    print("[11] Nhãn sinh ra trùng dấu của s(x) (%):", {k: round(100 * te[k].eq((te[k + "_s"] > 0).astype(int)).mean(), 2) for k in K})
    tr = pd.read_csv(f"{ROOT}/data/implicit-hate/IH_train.csv", dtype=str)
    s3 = pd.read_csv(f"{ROOT}/data/IHC/implicit_hate_v1_stg3.tsv", sep="\t", dtype=str)
    has3 = tr["root id"].str.strip().isin(set(s3.ID.str.strip()))
    print("[12] Câu train có chú thích T, I:", has3.groupby(tr["class"]).agg(["sum", "size"]).to_dict("index"))


if __name__ == "__main__":
    main()
