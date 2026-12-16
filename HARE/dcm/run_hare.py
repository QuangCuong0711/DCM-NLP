"""[DCM-NLP - nhóm tự viết] Chạy 1 thí nghiệm HARE với đúng siêu tham số trong scripts/*.sh của tác giả.

Ví dụ:
    python -m dcm.run_hare --exp ih_co --model google/flan-t5-base --data_root data --out_root outputs
    python -m dcm.run_hare --exp ih_c  --smoke 300          # chạy thử 300 câu, 1 epoch

Các thí nghiệm (khớp Bảng 1 của paper):
    ih_c, ih_cti, ih_fr, ih_co        Implicit Hate (hate = implicit + explicit)
    sbic_c, sbic_fr, sbic_co          SBIC
"""
import argparse, json, os, subprocess, sys, time, shutil
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # thư mục HARE/

# (task, reasoning, cti, train, val, test, per-device-batch gốc, grad-accum gốc, eval-batch)
# Batch hiệu dụng của tác giả: C, C+T+I = 32x1 ; HARE = 8x4 = 32.
# [DCM-NLP] HARE dùng 4x8 (2 GPU: 4x2x4) vì 8/GPU bị hết bộ nhớ T4 16GB ở batch có rationale dài; batch danh nghĩa vẫn 32
# Batch thực khi chạy 2 GPU là 16, vì gradient hai GPU không đồng bộ (xem chú thích trong trainer.py và CHANGES.md).
EXPS = {
    "ih_c":   ("implicit", False, False, "implicit-hate/IH_train.csv",         "implicit-hate/IH_val.csv",      "implicit-hate/IH_test.csv",      32, 1, 64),
    # Lưu ý: scripts/ih_baseline_cti.sh của tác giả trỏ vào IH_train.csv nên thực chất chạy lại C.
    # Nhánh 'implicit' không đọc cờ --cti; C+T+I đúng phải đọc IH_exp_cti.json bằng ImplicitReasoningDataset.
    "ih_cti": ("implicit", True,  False, "implicit-hate/IH_exp_cti.json",      "implicit-hate/IH_exp_val.json", "implicit-hate/IH_exp_test.json", 32, 1, 64),
    "ih_fr":  ("implicit", True,  False, "implicit-hate/IH_exp_fr_hare.json",  "implicit-hate/IH_exp_val.json", "implicit-hate/IH_exp_test.json",  4, 8, 32),
    "ih_co":  ("implicit", True,  False, "implicit-hate/IH_exp_co_hare.json",  "implicit-hate/IH_exp_val.json", "implicit-hate/IH_exp_test.json",  4, 8, 32),
    "sbic_c": ("sbic",     False, False, "sbic/sbic_train.json",               "sbic/sbic_valid.json",          "sbic/sbic_test.json",            32, 1, 128),
    "sbic_fr":("sbic",     True,  False, "sbic/sbic_train_fr_hare.json",       "sbic/sbic_valid.json",          "sbic/sbic_test.json",  4, 8, 32),
    "sbic_co":("sbic",     True,  False, "sbic/sbic_train_co_hare.json",       "sbic/sbic_valid.json",          "sbic/sbic_test.json",  4, 8, 32),
}


def make_subset(src, dst, n):
    """Lấy n mẫu đầu của file csv/json (để chạy thử)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if src.endswith(".csv"):
        pd.read_csv(src).head(n).to_csv(dst, index=False)
    else:
        d = json.load(open(src))
        keys = list(d.keys())[:n]
        json.dump({k: d[k] for k in keys}, open(dst, "w"))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=EXPS.keys())
    ap.add_argument("--model", default="google/flan-t5-base")
    ap.add_argument("--data_root", default=os.path.join(HERE, "data"))
    ap.add_argument("--out_root", default=os.path.join(HERE, "outputs"))
    ap.add_argument("--epochs", type=float, default=10)       # paper: 10
    ap.add_argument("--lr", default="5e-4")                    # scripts gốc: 5e-4
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ngpu", type=int, default=None, help="mặc định = số GPU thấy được")
    ap.add_argument("--smoke", type=int, default=0, help=">0: chỉ dùng N mẫu train và N mẫu val/test, 1 epoch")
    ap.add_argument("--resume", default="", help="đường dẫn checkpoint-XXXX để train tiếp")
    ap.add_argument("--per_device_bs", type=int, default=0, help="ghi đè số câu/GPU khi train (0 = mặc định); grad-accum tự chỉnh để batch hiệu dụng vẫn 32")
    ap.add_argument("--fp16", action="store_true", help="mixed precision fp16 (nhanh hơn ~2-3x trên T4; paper không nói dùng)")
    args = ap.parse_args()

    import torch
    ngpu = args.ngpu if args.ngpu is not None else max(torch.cuda.device_count(), 1)
    task, reasoning, cti, tr, va, te, bs, ga, ebs = EXPS[args.exp]
    tr, va, te = [os.path.join(args.data_root, p) for p in (tr, va, te)]
    for p in (tr, va, te):
        assert os.path.exists(p), f"Không thấy file {p}"

    run_name = f"{args.exp}_{args.model.split('/')[-1]}_s{args.seed}" + ("" if args.lr == "5e-4" else f"_lr{args.lr}")
    if not args.smoke:
        run_name += f"_ep{int(args.epochs)}"  # [DCM-NLP] tách run 2 epoch và 10 epoch
    epochs = args.epochs
    if args.smoke:
        run_name += f"_smoke{args.smoke}"
        sd = os.path.join(args.out_root, "_smoke_data", args.exp)
        tr = make_subset(tr, os.path.join(sd, "train" + os.path.splitext(tr)[1]), args.smoke)
        va = make_subset(va, os.path.join(sd, "val" + os.path.splitext(va)[1]), max(args.smoke // 3, 32))
        te = make_subset(te, os.path.join(sd, "test" + os.path.splitext(te)[1]), max(args.smoke // 3, 32))
        epochs = 1
    out_dir = os.path.join(args.out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)

    if args.per_device_bs:
        total = bs * ga
        bs = args.per_device_bs
        ga = max(total // (bs * ngpu), 1)
        assert bs * ngpu * ga == total, f"per_device_bs={bs} không chia hết batch hiệu dụng {total}"
    # Giữ batch danh nghĩa = 32 như tác giả khi chạy trên 2 GPU (Kaggle 2xT4)
    total = bs * ga
    if not args.per_device_bs and bs * ngpu * ga != total:
        ga = max(total // (bs * ngpu), 1)
        if bs * ngpu * ga != total:
            bs = total // (ngpu * ga)
    print(f"[run_hare] {args.exp}: ngpu={ngpu}, per_device_bs={bs}, grad_accum={ga}, eff_bs={bs*ngpu*ga}")

    cmd = [
        "-m", "finetune_t5",
        "--output_dir", out_dir,
        "--report_to", "none",
        "--do_train", "--do_eval",
        "--evaluation_strategy", "epoch",
        "--logging_strategy", "epoch",
        "--save_strategy", "epoch",
        "--load_best_model_at_end", "True",
        "--metric_for_best_model", "cls_f1",
        "--logging_steps", "1", "--save_steps", "1",
        "--num_train_epochs", str(epochs),
        "--learning_rate", args.lr,
        "--lr_scheduler_type", "constant",
        "--optim", "adafactor",
        "--save_total_limit", "1",
        "--model_name_or_path", args.model,
        "--per_device_train_batch_size", str(bs),
        "--per_device_eval_batch_size", str(ebs),
        "--gradient_accumulation_steps", str(ga),
        "--train_data_file", tr, "--eval_data_file", va, "--test_data_file", te,
        "--remove_unused_columns=False",
        "--generation_config", os.path.join(HERE, "config/generation_config.json"),
        "--task", task,
        "--reasoning", str(reasoning),
        "--seed", str(args.seed),
        "--dataloader_num_workers", "2",
        "--overwrite_cache",
    ]
    if cti:
        cmd += ["--cti", "True"]
    if args.fp16:
        cmd += ["--fp16"]
    if ngpu > 1:
        cmd = ["torchrun", "--standalone", f"--nproc_per_node={ngpu}"] + cmd + ["--ddp_find_unused_parameters", "False"]
    else:
        cmd = [sys.executable] + cmd

    env = dict(os.environ, TOKENIZERS_PARALLELISM="false", WANDB_DISABLED="true", USE_TF="0", TRANSFORMERS_NO_TF="1",
               # torch>=2.6 mặc định weights_only=True nên không đọc được rng_state.pth khi chạy tiếp từ checkpoint
               # (checkpoint do chính mình tạo ra nên tin cậy được)
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")  # giảm phân mảnh bộ nhớ GPU
    if args.resume:
        env["RESUME_FROM_CHECKPOINT"] = args.resume
    print(" ".join(cmd), flush=True)
    t0 = time.time()
    ret = subprocess.run(cmd, cwd=HERE, env=env).returncode
    train_sec = time.time() - t0
    if ret != 0:
        sys.exit(f"[run_hare] train lỗi, exit code {ret}")

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    # Đo tốc độ để ước tính thời gian chạy đầy đủ (dùng khi --smoke)
    def n_items(p):
        return len(pd.read_csv(p)) if p.endswith(".csv") else len(json.load(open(p)))
    full_tr, full_va, _, _ = [os.path.join(args.data_root, x) for x in EXPS[args.exp][3:5]] + [None, None]
    st = json.load(open(os.path.join(out_dir, "trainer_state.json"))) if os.path.exists(os.path.join(out_dir, "trainer_state.json")) else {}
    hist = st.get("log_history", [])
    train_sps = next((h["train_samples_per_second"] for h in hist if "train_samples_per_second" in h), None)
    evals = [h for h in hist if "eval_runtime" in h]
    eval_sec = evals[-1]["eval_runtime"] if evals else None
    n_tr_run, n_va_run = n_items(tr), n_items(va)
    best_val_f1 = st.get("best_metric")
    meta = dict(exp=args.exp, model=args.model, seed=args.seed, epochs=epochs, lr=args.lr,
                ngpu=ngpu, gpu=gpu, per_device_bs=bs, grad_accum=ga, eff_bs=bs * ngpu * ga,
                train_file=tr, val_file=va, test_file=te, task=task, reasoning=reasoning,
                train_plus_eval_seconds=round(train_sec, 1), smoke=args.smoke, fp16=args.fp16,
                best_val_cls_f1=best_val_f1, train_samples_per_second=train_sps,
                val_eval_seconds_per_sample=(eval_sec / n_va_run) if eval_sec else None,
                completed_epochs=round(st.get("epoch", 0)) if st else None)
    if train_sps and eval_sec:
        n_tr_full, n_va_full = n_items(full_tr), n_items(full_va)
        h_ep = n_tr_full / train_sps / 3600 + eval_sec / n_va_run * n_va_full / 3600
        meta["projected_hours_per_full_epoch"] = round(h_ep, 2)
        meta["projected_hours_10_epochs"] = round(10 * h_ep, 1)
        meta["epochs_fit_in_11h_session"] = int(11 // h_ep) if h_ep > 0 else None
    json.dump(meta, open(os.path.join(out_dir, "run_meta.json"), "w"), indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
