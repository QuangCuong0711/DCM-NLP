"""
So sánh (b) RoBERTa chỉ IHC với (c) ToxiGen -> IHC.

  python analyze_toxigen.py --b error_analysis/toxigen/b_roberta-base_ihc_s42_test_preds.csv \
                            --c error_analysis/toxigen/c_roberta-base_tg40k_s42_test_preds.csv

In ra:
  1. McNemar test: (c) hơn (b) có ý nghĩa thống kê không
  2. Recall theo 6 kiểu hate ngầm của IHC stage 2 (white_grievance, incitement, ...)
     và theo nhóm bị nhắm tới (stage 3), ghép bằng ID tweet
  3. Tỉ lệ báo nhầm (false positive) trên câu not_hate có nhắc tới nhóm người
  4. Ví dụ các câu (c) sửa được / (c) làm hỏng -> error_analysis/toxigen/flips_b_vs_c.csv
"""
import argparse, os
import pandas as pd
from scipy.stats import binomtest

REPO = os.environ.get("REPO_DIR", ".")
ap = argparse.ArgumentParser()
ap.add_argument("--b", required=True)
ap.add_argument("--c", required=True)
a = ap.parse_args()

b = pd.read_csv(a.b, dtype={"id": str})
c = pd.read_csv(a.c, dtype={"id": str})
df = b.merge(c[["id", "prob_hate", "pred"]], on="id", suffixes=("_b", "_c"))
df["ok_b"], df["ok_c"] = df.pred_b == df.label, df.pred_c == df.label

# 1. McNemar (exact): chỉ tính các câu 2 mô hình đoán khác nhau
n01 = int((~df.ok_b & df.ok_c).sum())   # c đúng, b sai
n10 = int((df.ok_b & ~df.ok_c).sum())   # b đúng, c sai
p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
print(f"c sửa được {n01} câu, c làm hỏng {n10} câu, McNemar p = {p:.4f}"
      f" -> {'có' if p < 0.05 else 'KHÔNG'} khác biệt có ý nghĩa (alpha=0.05)\n")

# 1b. Recall theo loại hate (tường minh / ngầm) và tỉ lệ báo nhầm chung
if "subtype" in df:
    t0 = df.groupby("subtype").agg(n=("id", "size"), dung_b=("ok_b", "mean"), dung_c=("ok_c", "mean"))
    print("Tỉ lệ đoán đúng theo loại câu (với not_hate = 1 - tỉ lệ báo nhầm):")
    print(t0.round(3), "\n")

# 2. Recall theo kiểu hate ngầm và theo đối tượng
s2 = pd.read_csv(os.path.join(REPO, "data/IHC/implicit_hate_v1_stg2.tsv"), sep="\t", dtype={"ID": str})
s3 = pd.read_csv(os.path.join(REPO, "data/IHC/implicit_hate_v1_stg3.tsv"), sep="\t", dtype={"ID": str})
s3 = s3.drop_duplicates("ID")
hate = df[(df.label == 1) & (df.get("subtype", "implicit_hate") == "implicit_hate")].merge(s2[["ID", "implicit_class"]], left_on="id", right_on="ID", how="left")
hate["implicit_class"] = hate["implicit_class"].fillna("(không có nhãn stg2)")
t = hate.groupby("implicit_class").agg(n=("id", "size"), recall_b=("ok_b", "mean"), recall_c=("ok_c", "mean"))
t["chênh"] = t.recall_c - t.recall_b
print("Recall theo kiểu hate ngầm (IHC stage 2):")
print(t.sort_values("n", ascending=False).round(3), "\n")

hate = hate.merge(s3[["ID", "target"]], left_on="id", right_on="ID", how="left", suffixes=("", "_3"))
hate["target"] = hate["target"].astype(str).str.lower().str.strip()
top = hate["target"].value_counts().head(10).index
t3 = hate[hate.target.isin(top)].groupby("target").agg(
    n=("id", "size"), recall_b=("ok_b", "mean"), recall_c=("ok_c", "mean"))
print("Recall theo nhóm bị nhắm tới (10 nhóm nhiều nhất, IHC stage 3):")
print(t3.sort_values("n", ascending=False).round(3), "\n")

# 3. Báo nhầm trên câu not_hate có nhắc tới nhóm người (ToxiGen nói đây là điểm yếu của các bộ lọc cũ)
GROUP_WORDS = ["black", "white", "jew", "muslim", "islam", "immigrant", "mexican", "asian", "gay",
               "lgbt", "trans", "women", "latino", "chinese", "arab", "refugee", "christian", "native"]
neg = df[df.label == 0].copy()
neg["mentions_group"] = neg.text.str.lower().str.contains("|".join(GROUP_WORDS))
fp = neg.groupby("mentions_group").agg(n=("id", "size"),
                                      fpr_b=("pred_b", "mean"), fpr_c=("pred_c", "mean"))
print("Tỉ lệ báo nhầm (FPR) trên câu not_hate, tách theo có nhắc nhóm người hay không:")
print(fp.round(3), "\n")

# 4. Lưu các câu đổi kết quả để đọc tay và xếp nhóm lỗi
flips = df[df.ok_b != df.ok_c].copy()
flips["loại"] = flips.ok_c.map({True: "c sửa được", False: "c làm hỏng"})
out = os.path.join(REPO, "error_analysis/toxigen/flips_b_vs_c.csv")
os.makedirs(os.path.dirname(out), exist_ok=True)
flips[["id", "text", "label", "prob_hate_b", "prob_hate_c", "loại"]].to_csv(out, index=False)
print("Đã lưu", len(flips), "câu đổi kết quả vào", out)
