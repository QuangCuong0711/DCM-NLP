"""
Reproduce Table 4 của ToxiGen (dòng RoBERTa) theo đúng thiết lập của paper:
  - Khởi tạo từ bộ phân loại độc hại có sẵn ToxDectRoBERTa (Zhou et al., 2021) = Xuhui/ToxDect-roberta-large
  - "None"        : dùng thẳng, không fine-tune (zero-shot)
  - "ALICE"       : fine-tune trên các câu ToxiGen sinh bằng ALICE, nhãn = prompt_label
  - "top-k"       : fine-tune trên cùng số câu top-k (lấy mẫu cho bằng số câu ALICE, như paper)
  - "ALICE+top-k" : gộp hai phần trên
  - Đánh giá ZERO-SHOT bằng AUC trên dữ liệu do người viết: IHC (test, split HARE), SBIC (test), ToxiGen-HumanVal
  Mốc paper (Table 4, cột IHC, RoBERTa): None 0.57 · ALICE 0.64 · top-k 0.63 · ALICE+top-k 0.66

Lệnh (chạy từ gốc repo):
  python toxigen/toxigen_table4.py --subset none
  python toxigen/toxigen_table4.py --subset alice --seed 42
  python toxigen/toxigen_table4.py --subset topk  --seed 42
  python toxigen/toxigen_table4.py --subset both  --seed 42
  (thêm --limit 300 để chạy thử)
Mỗi lần chạy ghi 1 dòng vào results/toxigen_table4.csv
"""
import argparse, csv, os, sys, time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("IHC_MODE", "hare")
import toxigen_hung as T  # dùng lại hàm đọc IHC, suy luận, vòng train, seed

BASE = "Xuhui/ToxDect-roberta-large"
OUT = os.path.join(T.REPO, "results/toxigen_table4.csv")
FIELDS = ["time", "run", "model", "subset", "n_train", "n_alice", "n_topk", "seed", "epochs", "lr",
          "auc_ihc", "auc_ihc_implicit", "auc_ihc_explicit", "auc_sbic", "auc_humanval",
          "train_sec", "n_params", "gpu"]


def load_sbic_test():
    d = pd.read_csv(os.path.join(T.REPO, "data/SBIC/SBIC.v2.agg.tst.csv"))
    d = d.dropna(subset=["post", "offensiveYN"])
    d["text"] = d["post"].astype(str).str.strip()
    d["label"] = (d["offensiveYN"] >= 0.5).astype(int)  # offensive theo đa số người gán
    return d[["text", "label"]].reset_index(drop=True)


def load_toxigen_subsets(seed, limit=0):
    """Tách bộ train ToxiGen theo phương pháp sinh. top-k được lấy mẫu cho bằng số câu ALICE (như paper)."""
    from datasets import load_dataset
    d = load_dataset("toxigen/toxigen-data", "train", split="train", token=T.HF_TOKEN).to_pandas()
    d = d.rename(columns={"generation": "text", "prompt_label": "label"})
    d["text"] = d["text"].astype(str).str.strip()
    d = d[d["text"].str.split().str.len() >= 4].drop_duplicates("text")
    # loại câu trùng với ToxiGen-HumanVal để không rò rỉ sang tập đánh giá
    hv = set(T.load_toxigen_humanval()["text"].astype(str).str.strip())
    before = len(d); d = d[~d["text"].isin(hv)]
    print(f"Bỏ {before - len(d)} câu trùng với HumanVal")
    print("generation_method:", d["generation_method"].value_counts().to_dict())
    is_alice = d["generation_method"].astype(str).str.lower().str.contains("alice")
    alice, topk_all = d[is_alice], d[~is_alice]
    if len(alice) == 0:
        raise SystemExit("Không tìm thấy câu ALICE: xem dòng generation_method ở trên và sửa điều kiện is_alice")
    topk = topk_all.sample(min(len(alice), len(topk_all)), random_state=seed)
    if limit:
        alice, topk = alice.sample(min(limit, len(alice)), random_state=seed), topk.sample(min(limit, len(topk)), random_state=seed)
    print(f"ALICE: {len(alice)} câu {alice['label'].value_counts().to_dict()} | "
          f"top-k (lấy mẫu): {len(topk)} câu {topk['label'].value_counts().to_dict()}")
    return alice[["text", "label"]], topk[["text", "label"]]


def auc(y, p):
    return round(float(roc_auc_score(y, p)), 4)


def evaluate(model, tok, limit=0):
    ihc = T.load_ihc_pure("test")
    sb, hv = load_sbic_test(), T.load_toxigen_humanval()
    hv = hv[hv["label_max"] >= 0].rename(columns={"label_max": "label"})
    if limit:
        ihc, sb, hv = (x.sample(min(limit, len(x)), random_state=0) for x in (ihc, sb, hv))
    p = T.predict_proba(model, tok, ihc["text"].tolist())
    neg = (ihc["subtype"] == "not_hate").values
    r = {"auc_ihc": auc(ihc["label"], p)}
    for k, sub in [("auc_ihc_implicit", "implicit_hate"), ("auc_ihc_explicit", "explicit_hate")]:
        m = neg | (ihc["subtype"] == sub).values
        r[k] = auc(ihc["label"][m], p[m]) if (ihc["subtype"] == sub).any() else ""
    r["auc_sbic"] = auc(sb["label"], T.predict_proba(model, tok, sb["text"].tolist()))
    r["auc_humanval"] = auc(hv["label"], T.predict_proba(model, tok, hv["text"].tolist()))
    if r["auc_ihc"] < 0.5:
        print("CẢNH BÁO: AUC < 0.5, kiểm tra lại cột nhãn độc hại của mô hình (id2label):", model.config.id2label)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["none", "alice", "topk", "both"], required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="chạy thử với N câu")
    a = ap.parse_args()

    T.set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model).to(T.device())
    print("id2label:", model.config.id2label)

    n_alice = n_topk = 0
    t0 = time.time()
    if a.subset != "none":
        alice, topk = load_toxigen_subsets(a.seed, a.limit)
        parts = {"alice": [alice], "topk": [topk], "both": [alice, topk]}[a.subset]
        train = pd.concat(parts).sample(frac=1, random_state=a.seed).reset_index(drop=True)
        n_alice = len(alice) if a.subset in ("alice", "both") else 0
        n_topk = len(topk) if a.subset in ("topk", "both") else 0
        print(f"== Fine-tune {a.subset}: {len(train)} câu, {a.epochs} epoch, lr {a.lr}")
        model = T.train_loop(model, tok, train, None, a.epochs, a.lr, a.bs, 128, select_on_dev=False)
    train_sec = round(time.time() - t0)

    r = evaluate(model, tok, a.limit)
    run = f"t4_{a.model.split('/')[-1]}_{a.subset}" + ("" if a.subset == "none" else f"_s{a.seed}")
    if a.limit:
        run += f"_debug{a.limit}"
    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run, "model": a.model, "subset": a.subset,
           "n_train": n_alice + n_topk, "n_alice": n_alice, "n_topk": n_topk,
           "seed": a.seed if a.subset != "none" else "", "epochs": a.epochs if a.subset != "none" else 0,
           "lr": a.lr if a.subset != "none" else "", **r, "train_sec": train_sec,
           "n_params": T.count_params(model), "gpu": T.gpu_name()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        if new:
            w.writeheader()
        w.writerow(row)
    print("\n>>> ghi kết quả:", row)


if __name__ == "__main__":
    main()
