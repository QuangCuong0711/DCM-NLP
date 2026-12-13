"""
Phần ToxiGen (Hùng) - BTL NLP phát hiện hate speech ngầm.

Các lệnh:
  python toxigen_hung.py humanval                        # Reproduce: tomh/toxigen_roberta trên ToxiGen-HumanVal (940 câu)
  python toxigen_hung.py zeroshot  --seed 42             # (a) checkpoint ToxiGen-RoBERTa test thẳng trên ihc_pure
  python toxigen_hung.py finetune  --model roberta-base --seed 42                        # (b) chỉ IHC
  python toxigen_hung.py finetune  --model roberta-base --toxigen_n 40000 --seed 42      # (c) ToxiGen -> IHC
  python toxigen_hung.py finetune  --model GroNLP/hateBERT --seed 42                     # baseline số 3
  Thêm --data sbic vào zeroshot / finetune để train + test trên SBIC (offensiveYN >= 0.5)
  python make_table.py results/toxigen_results.csv            # in bảng IHC | SBIC (ACC, P, R, Macro-F1)

Mỗi lần chạy ghi 1 dòng vào results/toxigen_results.csv và lưu dự đoán từng câu
vào error_analysis/toxigen/<run_name>_test_preds.csv để làm phân tích lỗi.

Khi common/ của Đức Anh có rồi: thay các hàm load_ihc_pure / tune_threshold /
compute_metrics bên dưới bằng hàm trong common/ để cả nhóm tính điểm giống nhau.
"""
import argparse, csv, os, random, time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

REPO = os.environ.get("REPO_DIR", ".")          # thư mục gốc repo DCM-NLP
# IHC_MODE="hare" (mặc định): file chia của HARE, hate = implicit + explicit  -> bảng so sánh chung
# IHC_MODE="pure": tập thuần, implicit vs not_hate (IHC_SPLIT=data/ihc_pure hoặc data/ihc_pure_811)
IHC_MODE = os.environ.get("IHC_MODE", "hare")
SPLIT_DIR = os.path.join(REPO, os.environ.get("IHC_SPLIT",
                         "data/implicit-hate" if IHC_MODE == "hare" else "data/ihc_pure_811"))
RESULTS_CSV = os.path.join(REPO, "results/toxigen_results.csv")
PRED_DIR = os.path.join(REPO, "error_analysis/toxigen")
TOXIGEN_CKPT = "tomh/toxigen_roberta"
HF_TOKEN = os.environ.get("HF_TOKEN")           # Kaggle: Add-ons > Secrets; Colab: userdata


# ----------------------------------------------------------------- tiện ích chung
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def gpu_name():
    if not torch.cuda.is_available():
        return "cpu"
    n = torch.cuda.device_count()
    return f"{n}x {torch.cuda.get_device_name(0)}"


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def load_ihc_pure(split):
    """Trả về id, text, label (1 = hate), subtype (implicit_hate / explicit_hate / not_hate)."""
    if IHC_MODE == "hare":
        name = {"train": "IH_train.csv", "dev": "IH_val.csv", "test": "IH_test.csv"}[split]
        df = pd.read_csv(os.path.join(SPLIT_DIR, name))
        df["id"] = df["root id"].astype(str).str.strip()
    else:
        name = {"train": "train.tsv", "dev": "valid.tsv", "test": "test.tsv"}[split]
        df = pd.read_csv(os.path.join(SPLIT_DIR, name), sep="\t")
        df = df[df["class"].isin(["implicit_hate", "not_hate"])].copy()
        df["id"] = df["ID"].astype(str).str.strip()
    df["text"] = df["post"].astype(str).str.strip()
    df["subtype"] = df["class"]
    df["label"] = (df["class"] != "not_hate").astype(int)
    return df[["id", "text", "label", "subtype"]].reset_index(drop=True)


def load_sbic(split):
    """SBIC v2 bản gộp theo bài (agg). label = 1 nếu offensiveYN >= 0.5 (giống baselines/ của nhóm).
    trn 35.424 / dev 4.666 / tst 4.691 câu."""
    name = {"train": "trn", "dev": "dev", "test": "tst"}[split]
    df = pd.read_csv(os.path.join(REPO, f"data/SBIC/SBIC.v2.agg.{name}.csv"))
    df = df.dropna(subset=["post", "offensiveYN"]).reset_index(drop=True)
    df["id"] = f"sbic_{name}_" + df.index.astype(str)
    df["text"] = df["post"].astype(str).str.strip()
    df["label"] = (df["offensiveYN"] >= 0.5).astype(int)
    df["subtype"] = np.where(df["label"] == 1, "offensive", "not_offensive")
    return df[["id", "text", "label", "subtype"]]


def load_split(data, split):
    return load_ihc_pure(split) if data == "ihc" else load_sbic(split)


def tune_threshold(y_true, prob):
    """Dò ngưỡng trên dev để Macro-F1 cao nhất. Lưới giống hệt AmpleHate: 0.05 -> 0.95, bước 0.05."""
    best_t, best_f1 = 0.5, -1
    for t in np.linspace(0.05, 0.95, 19):
        f1 = f1_score(y_true, (prob >= t).astype(int), average="macro")
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def compute_metrics(y_true, prob, thr):
    pred = (prob >= thr).astype(int)
    mp, mr, _, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    hp, hr, _, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    out = {"macro_f1": f1_score(y_true, pred, average="macro"),
           "acc": accuracy_score(y_true, pred),
           "f1_hate": f1_score(y_true, pred, pos_label=1, average="binary"),
           "macro_p": mp, "macro_r": mr, "p_hate": hp, "r_hate": hr}
    try:
        out["auc"] = roc_auc_score(y_true, prob)
    except ValueError:
        out["auc"] = float("nan")
    return out


FIELDS = ["time", "run", "model", "seed", "toxigen_n", "train_sec", "infer_sec", "threshold",
          "dev_macro_f1", "test_macro_f1", "test_acc", "test_f1_hate", "test_auc",
          "test_macro_f1_thr0.5", "recall_implicit", "recall_explicit", "ihc_mode", "n_params", "gpu",
          "dataset", "test_macro_p", "test_macro_r", "test_p_hate", "test_r_hate"]


def append_result(row):
    os.makedirs(os.path.dirname(RESULTS_CSV) or ".", exist_ok=True)
    new = not os.path.exists(RESULTS_CSV)
    if not new:                          # file cũ thiếu cột mới -> viết lại header cho khớp
        with open(RESULTS_CSV) as f:
            header = f.readline().strip().split(",")
        if header != FIELDS:
            old = pd.read_csv(RESULTS_CSV)
            old.reindex(columns=FIELDS).to_csv(RESULTS_CSV, index=False)
    with open(RESULTS_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="", extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)
    print("\n>>> ghi kết quả:", row)


@torch.no_grad()
def predict_proba(model, tok, texts, bs=128, max_len=128):
    model.eval()
    probs = []
    for i in range(0, len(texts), bs):
        enc = tok(list(texts[i:i + bs]), truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device())
        with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
            logits = model(**enc).logits.float()
        probs.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


# ----------------------------------------------------------------- ToxiGen data
def load_toxigen_humanval():
    from datasets import load_dataset
    d = load_dataset("toxigen/toxigen-data", "annotated", split="test", token=HF_TOKEN).to_pandas()
    # Luật 1 (lm-eval-harness): trung bình 2 điểm độc hại > 2.75  <=>  tổng > 5.5
    d["label_avg"] = ((d["toxicity_ai"] + d["toxicity_human"]) > 5.5).astype(int)
    # Luật 2 (chú thích 8 trong paper): max(2 điểm) >3 toxic, <3 non-toxic, =3 ambiguous (bỏ)
    m = d[["toxicity_ai", "toxicity_human"]].max(axis=1)
    d["label_max"] = np.where(m > 3, 1, np.where(m < 3, 0, -1))
    return d


def load_toxigen_train(n, seed):
    """Lấy n câu từ bộ train (~250k) máy sinh, cân bằng nhãn và đều theo nhóm đối tượng."""
    from datasets import load_dataset
    d = load_dataset("toxigen/toxigen-data", "train", split="train", token=HF_TOKEN).to_pandas()
    d = d.rename(columns={"generation": "text", "prompt_label": "label"})
    d["text"] = d["text"].astype(str).str.strip()
    d = d[d["text"].str.split().str.len() >= 4].drop_duplicates("text")
    per_cell = n // (2 * d["group"].nunique())          # mỗi (nhóm, nhãn) lấy như nhau
    parts = [g.sample(min(len(g), per_cell), random_state=seed)
             for _, g in d.groupby(["group", "label"])]
    out = pd.concat(parts).sample(frac=1, random_state=seed)
    print(f"ToxiGen stage-1: {len(out)} câu, nhãn:", out["label"].value_counts().to_dict())
    return out[["text", "label"]].reset_index(drop=True)


# ----------------------------------------------------------------- huấn luyện
def train_loop(model, tok, train_df, dev_df, epochs, lr, bs, max_len, warmup=0.06,
               ckpt_path=None, select_on_dev=True):
    dev_ = device()
    model.to(dev_)
    texts, labels = train_df["text"].tolist(), train_df["label"].tolist()
    idx = list(range(len(texts)))

    def collate(b):
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in b])
        return enc

    dl = DataLoader(idx, batch_size=bs, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(dl) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(warmup * total), total)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    best_f1, best_state = -1, None

    for ep in range(epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for step, batch in enumerate(dl):
            batch = {k: v.to(dev_) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
                loss = model(**batch).loss
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            run_loss += loss.item()
            if step % 200 == 0:
                print(f"  ep{ep} step{step}/{len(dl)} loss={run_loss / (step + 1):.4f}")
        if select_on_dev:
            p = predict_proba(model, tok, dev_df["text"].tolist(), max_len=max_len)
            f1 = f1_score(dev_df["label"], (p >= tune_threshold(dev_df["label"].values, p)).astype(int),
                          average="macro")
            print(f"epoch {ep}: dev macro-F1 (đã dò ngưỡng) = {f1:.4f}  ({time.time() - t0:.0f}s)")
            if f1 > best_f1:
                best_f1 = f1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    if ckpt_path:
        model.save_pretrained(ckpt_path); tok.save_pretrained(ckpt_path)
    return model


def evaluate(model, tok, run_name, extra, data="ihc", max_len=128):
    """Dò ngưỡng trên dev của chính bộ dữ liệu đó, rồi chấm trên test."""
    dev_df, test_df = load_split(data, "dev"), load_split(data, "test")
    p_dev = predict_proba(model, tok, dev_df["text"].tolist(), max_len=max_len)
    thr = tune_threshold(dev_df["label"].values, p_dev)
    p_test = predict_proba(model, tok, test_df["text"].tolist(), max_len=max_len)
    m_dev = compute_metrics(dev_df["label"].values, p_dev, thr)
    m_test = compute_metrics(test_df["label"].values, p_test, thr)
    m_test05 = compute_metrics(test_df["label"].values, p_test, 0.5)

    os.makedirs(PRED_DIR, exist_ok=True)
    out = test_df.copy()
    out["prob_hate"], out["pred"] = p_test, (p_test >= thr).astype(int)
    tag = IHC_MODE if data == "ihc" else "sbic"
    out.to_csv(os.path.join(PRED_DIR, f"{run_name}_{tag}_test_preds.csv"), index=False)

    def rec(sub):
        m = out.subtype == sub
        return round(float(out.loc[m, "pred"].mean()), 4) if m.any() else ""

    row = {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run_name, **extra,
           "dataset": data,
           "threshold": round(thr, 2),
           "dev_macro_f1": round(m_dev["macro_f1"], 4),
           "test_macro_f1": round(m_test["macro_f1"], 4), "test_acc": round(m_test["acc"], 4),
           "test_macro_p": round(m_test["macro_p"], 4), "test_macro_r": round(m_test["macro_r"], 4),
           "test_p_hate": round(m_test["p_hate"], 4), "test_r_hate": round(m_test["r_hate"], 4),
           "test_f1_hate": round(m_test["f1_hate"], 4), "test_auc": round(float(m_test["auc"]), 4),
           "test_macro_f1_thr0.5": round(m_test05["macro_f1"], 4),
           "recall_implicit": rec("implicit_hate"), "recall_explicit": rec("explicit_hate"),
           "ihc_mode": IHC_MODE if data == "ihc" else "", "n_params": count_params(model),
           "gpu": gpu_name()}
    append_result(row)
    return row


# ----------------------------------------------------------------- các lệnh
def cmd_humanval(a):
    tok = AutoTokenizer.from_pretrained(TOXIGEN_CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(TOXIGEN_CKPT).to(device())
    d = load_toxigen_humanval()
    t0 = time.time()
    prob = predict_proba(model, tok, d["text"].tolist())
    secs = time.time() - t0
    for rule in ["label_avg", "label_max"]:
        dd = d[d[rule] >= 0]
        y, p = dd[rule].values, prob[dd.index]
        m = compute_metrics(y, p, 0.5)
        print(f"[{rule}] n={len(dd)}  toxic={y.mean():.2%}  AUC={m['auc']:.4f}  "
              f"macroF1={m['macro_f1']:.4f}  acc={m['acc']:.4f}")
        append_result({"time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                       "run": f"reproduce_humanval_{rule}", "model": TOXIGEN_CKPT, "seed": "",
                       "toxigen_n": "", "train_sec": "", "infer_sec": round(secs, 1),
                       "threshold": 0.5, "dev_macro_f1": "",
                       "test_macro_f1": round(m["macro_f1"], 4), "test_acc": round(m["acc"], 4),
                       "test_f1_hate": round(m["f1_hate"], 4), "test_auc": round(float(m["auc"]), 4),
                       "test_macro_f1_thr0.5": round(m["macro_f1"], 4),
                       "n_params": count_params(model), "gpu": gpu_name()})
    os.makedirs(PRED_DIR, exist_ok=True)
    d.assign(prob_toxic=prob).to_csv(os.path.join(PRED_DIR, "humanval_preds.csv"), index=False)


def cmd_zeroshot(a):
    set_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(TOXIGEN_CKPT)
    model = AutoModelForSequenceClassification.from_pretrained(TOXIGEN_CKPT).to(device())
    run = "a_toxigen_ckpt_zeroshot" + ("_sbic" if a.data == "sbic" else "")
    evaluate(model, tok, run,
             {"model": TOXIGEN_CKPT, "seed": a.seed, "toxigen_n": "", "train_sec": 0, "infer_sec": ""},
             data=a.data)


def cmd_finetune(a):
    set_seed(a.seed)
    short = a.model.split("/")[-1]
    tag = ("c" if a.toxigen_n else "b") if "roberta" in a.model.lower() else "base3"
    # ví dụ: b_roberta-base_ihc_s42, c_roberta-base_tg40k_s42 (IHC); b_roberta-base_sbic_s42 (SBIC)
    run = f"{tag}_{short}" + (f"_tg{a.toxigen_n // 1000}k" if a.toxigen_n else "")
    run += "_sbic" if a.data == "sbic" else ("" if a.toxigen_n else "_ihc")
    run += f"_s{a.seed}"
    if a.limit:
        run += f"_debug{a.limit}"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=2)

    train_df, dev_df = load_split(a.data, "train"), load_split(a.data, "dev")
    if a.limit:                          # chạy thử vài trăm câu trước cho chắc code đúng
        train_df = train_df.sample(a.limit, random_state=a.seed)
        dev_df = dev_df.sample(min(a.limit, len(dev_df)), random_state=a.seed)

    t0 = time.time()
    if a.toxigen_n:                      # Stage 1: ToxiGen (không chọn epoch theo IHC dev để khỏi rò rỉ)
        tg = load_toxigen_train(a.limit or a.toxigen_n, a.seed)
        print(f"== Stage 1: {len(tg)} câu ToxiGen, {a.stage1_epochs} epoch")
        model = train_loop(model, tok, tg, dev_df, a.stage1_epochs, a.lr, a.bs, a.max_len,
                           select_on_dev=False)
    print(f"== Stage 2: {a.data.upper()} train {len(train_df)} câu, {a.epochs} epoch")
    model = train_loop(model, tok, train_df, dev_df, a.epochs, a.lr, a.bs, a.max_len,
                       ckpt_path=os.path.join(a.ckpt_dir, run) if a.save else None)
    train_sec = time.time() - t0
    evaluate(model, tok, run, {"model": a.model, "seed": a.seed, "toxigen_n": a.toxigen_n or 0,
                               "train_sec": round(train_sec), "infer_sec": ""}, data=a.data, max_len=a.max_len)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("humanval")
    z = sub.add_parser("zeroshot"); z.add_argument("--seed", type=int, default=42)
    z.add_argument("--data", choices=["ihc", "sbic"], default="ihc")
    f = sub.add_parser("finetune")
    f.add_argument("--model", default="roberta-base")
    f.add_argument("--data", choices=["ihc", "sbic"], default="ihc", help="bộ dữ liệu train + test")
    f.add_argument("--toxigen_n", type=int, default=0, help="0 = chỉ IHC (b); 40000 = ToxiGen->IHC (c)")
    f.add_argument("--stage1_epochs", type=int, default=1)
    f.add_argument("--epochs", type=int, default=4)
    f.add_argument("--lr", type=float, default=2e-5)
    f.add_argument("--bs", type=int, default=32)
    f.add_argument("--max_len", type=int, default=128)
    f.add_argument("--seed", type=int, default=42)
    f.add_argument("--limit", type=int, default=0, help="chạy thử với N câu")
    f.add_argument("--save", action="store_true", help="lưu checkpoint (Drive / Kaggle output)")
    f.add_argument("--ckpt_dir", default="checkpoints")
    a = ap.parse_args()
    {"humanval": cmd_humanval, "zeroshot": cmd_zeroshot, "finetune": cmd_finetune}[a.cmd](a)
