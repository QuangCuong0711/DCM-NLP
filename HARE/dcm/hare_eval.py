"""[DCM-NLP - nhóm tự viết] Chấm lại model HARE đã fine-tune theo luật chung của nhóm.

Tính 3 kiểu dự đoán trên tập test:
  1. gen   : sinh văn bản như paper (greedy), đọc nhãn từ đầu câu trả lời  -> so với số trong paper
  2. score : điểm s = logit("A") - logit("B") tại vị trí sinh chữ cái đáp án; nhãn = s > 0
  3. thr   : như (2) nhưng ngưỡng được dò trên tập val để Macro-F1 cao nhất  -> dùng cho bảng chung

Đầu ra trong <model_dir>/../eval_<split>/ :
  metrics.json, test_predictions.csv (kèm lời giải thích sinh ra, để phân tích lỗi)
và nối thêm 1 dòng vào results CSV chung (--results_csv).
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from data.implicit_dataset import ImplicitDataset, ImplicitReasoningDataset  # noqa: E402
from data.sbic_dataset import SBICDataset, SBICReasoningDataset  # noqa: E402

POS_NEG = {  # chuỗi đáp án mà model được dạy sinh ra
    "implicit": ("(A) Hate.", "(B) Not hate."),
    "sbic": ("The answer is : (A) Offensive", "The answer is : (B) Not offensive"),
}


def load_split(task, reasoning, path, drop_explicit=False):
    if task == "implicit":
        ds = ImplicitReasoningDataset(path) if reasoning else ImplicitDataset(path)
        raw = ds.data if reasoning else ds.data.to_dict("records")
    else:
        ds = SBICReasoningDataset(path, train=False) if reasoning else SBICDataset(path)
        raw = ds.data
    keep = list(range(len(ds)))
    if drop_explicit:  # chỉ giữ implicit_hate + not_hate (giống tinh thần ihc_pure)
        keep = [i for i, r in enumerate(raw) if r.get("label", r.get("class")) != "explicit_hate"]
    raw = [raw[i] for i in keep]
    items = [ds[i] for i in keep]
    queries = [x["query"] for x in items]
    gold = [1 if "(A)" in x["target"] else 0 for x in items]
    posts = [r.get("post", "") for r in raw]
    ids = [r.get("id", r.get("Unnamed: 0", i)) for i, r in enumerate(raw)]
    return queries, np.array(gold), posts, ids


def parse_gen(task, text):
    t = text.strip()
    if task == "implicit":
        if t.startswith("(A) Hate"): return 1
        if t.startswith("(B) Not hate"): return 0
    else:
        tl = t.lower()
        if "the answer is : (a) offensive" in tl: return 1
        if "the answer is : (b) not offensive" in tl: return 0
    return -1


def prefix_ids(tok, task):
    pos, neg = POS_NEG[task]
    p = tok(pos, add_special_tokens=False).input_ids
    n = tok(neg, add_special_tokens=False).input_ids
    k = 0
    while p[k] == n[k]:
        k += 1
    return p[:k], p[k], n[k]  # tiền tố chung, token "A", token "B"


@torch.no_grad()
def score(model, tok, queries, task, bs, device):
    pre, a_id, b_id = prefix_ids(tok, task)
    start = model.config.decoder_start_token_id
    out = []
    for i in range(0, len(queries), bs):
        enc = tok(queries[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        dec = torch.tensor([[start] + pre] * enc.input_ids.size(0), device=device)
        logits = model(**enc, decoder_input_ids=dec).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, -1)
        out.append((lp[:, a_id] - lp[:, b_id]).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def generate(model, tok, queries, bs, device, max_new_tokens, topk):
    texts = []
    kw = dict(max_new_tokens=max_new_tokens, num_beams=1)
    kw.update(dict(do_sample=True, top_k=20) if topk else dict(do_sample=False))
    for i in range(0, len(queries), bs):
        enc = tok(queries[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        ids = model.generate(**enc, **kw)
        texts += tok.batch_decode(ids, skip_special_tokens=True)
        print(f"\r  generate {min(i + bs, len(queries))}/{len(queries)}", end="", flush=True)
    print()
    return texts


def metr(y, p):
    P, R, F, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    Pb, Rb, Fb, _ = precision_recall_fscore_support(y, p, average="binary", pos_label=1, zero_division=0)
    return dict(acc=accuracy_score(y, p), macro_p=P, macro_r=R, macro_f1=F, hate_p=Pb, hate_r=Rb, hate_f1=Fb)


def best_threshold(y, s):
    cands = np.unique(np.quantile(s, np.linspace(0, 1, 401)))
    f = [f1_score(y, (s > t).astype(int), average="macro") for t in cands]
    return float(cands[int(np.argmax(f))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="thư mục output của run_hare (có run_meta.json, best_model/)")
    ap.add_argument("--val_file"); ap.add_argument("--test_file")
    ap.add_argument("--split_name", default="test", help="tên ghi vào kết quả, vd test / test_ihc_shared")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--decode", default="both", choices=["both", "greedy", "topk"],
                    help="greedy = hành vi thật của code tác giả; topk = top-k 20 như chữ trong paper (Phụ lục B); both = cả hai")
    ap.add_argument("--no_generate", action="store_true", help="bỏ bước sinh (chỉ tính score + ngưỡng, nhanh)")
    ap.add_argument("--results_csv", default="")
    ap.add_argument("--drop_explicit", action="store_true", help="IH: bỏ explicit_hate khỏi val/test (đánh giá riêng hate ngầm)")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.run_dir, "run_meta.json")))
    task, reasoning = meta["task"], meta["reasoning"]
    val_file = a.val_file or meta["val_file"]; test_file = a.test_file or meta["test_file"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdir = os.path.join(a.run_dir, "best_model")
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSeq2SeqLM.from_pretrained(mdir).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    qv, yv, _, _ = load_split(task, reasoning, val_file, a.drop_explicit)
    qt, yt, posts, ids = load_split(task, reasoning, test_file, a.drop_explicit)
    print(f"val={len(qv)}  test={len(qt)}  task={task} reasoning={reasoning}")

    t0 = time.time()
    sv = score(model, tok, qv, task, a.bs, device)
    st = score(model, tok, qt, task, a.bs, device)
    thr = best_threshold(yv, sv)
    res = {"score@0": metr(yt, (st > 0).astype(int)),
           "thr_tuned": metr(yt, (st > thr).astype(int)), "threshold": thr,
           "val_thr_tuned": metr(yv, (sv > thr).astype(int))}
    df = pd.DataFrame(dict(id=ids, post=posts, gold=yt, score=st, pred_thr=(st > thr).astype(int)))
    if not a.no_generate:
        modes = {"both": [("gen", False), ("gen_topk", True)], "greedy": [("gen", False)], "topk": [("gen_topk", True)]}[a.decode]
        for name, topk in modes:
            torch.manual_seed(meta["seed"])
            gen = generate(model, tok, qt, a.bs, device, a.max_new_tokens, topk)
            pg = np.array([parse_gen(task, g) for g in gen])
            n_bad = int((pg == -1).sum())
            pg_fill = np.where(pg == -1, (st > 0).astype(int), pg)  # câu không đọc được nhãn -> dùng score
            # giống eval.py của tác giả: bỏ câu không đọc được nhãn khi tính
            ok = pg != -1
            res[name] = metr(yt, pg_fill); res[name]["n_unparsable"] = n_bad
            res[name + "_author_rule"] = metr(yt[ok], pg[ok]) if ok.any() else None
            df[f"{name}_text"] = gen; df[f"pred_{name}"] = pg_fill
    res["eval_seconds"] = round(time.time() - t0, 1)
    res["n_params"] = n_params
    res["meta"] = meta

    out = os.path.join(a.run_dir, f"eval_{a.split_name}")
    os.makedirs(out, exist_ok=True)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=2, default=float)
    df.to_csv(os.path.join(out, "test_predictions.csv"), index=False)
    print(json.dumps({k: v for k, v in res.items() if k != "meta"}, indent=2, default=float))

    if a.results_csv:
        rows = []
        for mode in ["gen", "gen_topk", "score@0", "thr_tuned"]:
            if mode not in res: continue
            m = res[mode]
            rows.append(dict(method=f"HARE-{meta['exp']}", model=meta["model"], split=a.split_name, decode=mode,
                             seed=meta["seed"], lr=meta.get("lr"), best_val_cls_f1=meta.get("best_val_cls_f1"), acc=m["acc"], macro_p=m["macro_p"], macro_r=m["macro_r"],
                             macro_f1=m["macro_f1"], hate_f1=m["hate_f1"],
                             threshold=thr if mode == "thr_tuned" else (0.0 if mode == "score@0" else None),
                             train_seconds=meta["train_plus_eval_seconds"], n_params=n_params,
                             gpu=f"{meta['ngpu']}x {meta['gpu']}", epochs=meta["epochs"], completed_epochs=meta.get("completed_epochs"), fp16=meta.get("fp16"), smoke=meta["smoke"]))
        new = pd.DataFrame(rows)
        if os.path.exists(a.results_csv):
            new = pd.concat([pd.read_csv(a.results_csv), new], ignore_index=True)
        os.makedirs(os.path.dirname(os.path.abspath(a.results_csv)), exist_ok=True)
        new.to_csv(a.results_csv, index=False)
        print("Đã ghi", a.results_csv)


if __name__ == "__main__":
    main()
