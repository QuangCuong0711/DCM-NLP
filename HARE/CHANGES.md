# HARE – những gì nhóm sửa / tự viết

Code gốc: https://github.com/joonkeekim/hare-hate-speech, commit `d5fc676` (25/01/2024), copy nguyên folder.
Dữ liệu + rationale GPT-3.5 của tác giả: thư mục Dropbox trong README gốc (còn sống ngày 08/12/2026):
`implicit-hate.tar.gz`, `sbic.tar.gz`, `cross_eval.tar.gz`. Không commit dữ liệu này vào repo (notebook tự tải).

## Sửa trong code tác giả (đánh dấu `[DCM-NLP]` trong file)

| File | Sửa | Lý do |
|---|---|---|
| `finetune_t5.py` | `wandb.init(...)` chỉ gọi khi `--report_to wandb`; `data_args.entity` → `data_args.wandb_entity` | bản gốc lỗi `AttributeError` (không có field `entity`), và nhóm không dùng wandb |
| `finetune_t5.py` | `Metrics(..., training_args.zero_shot_test)` → `Metrics(..., False)` | `zero_shot_test` không có trong `options.py` → `AttributeError` |
| `finetune_t5.py` | `trainer.train(resume_from_checkpoint=$RESUME_FROM_CHECKPOINT)`; lưu `best_model/`; `save_state()`; `save_metrics("test")` | chạy tiếp khi Kaggle hết 12 giờ; giữ model tốt nhất để chấm lại / demo |
| `finetune_t5.py` | thêm `TimeLimitCallback` (bật bằng biến môi trường `MAX_TRAIN_HOURS`): dừng sau khi lưu checkpoint epoch nếu epoch kế tiếp sẽ vượt giờ | Kaggle giới hạn 12 giờ/lượt; Fr/Co-HARE cần ~36 giờ |
| `trainer.py` | `compute_loss(..., **kwargs)` | transformers ≥ 4.46 truyền thêm `num_items_in_batch` |
| `eval.py` | bỏ `import evaluate`; trả 0 thay vì crash khi không câu nào đọc được nhãn | `evaluate` không dùng tới; sklearn báo lỗi mảng rỗng ở epoch đầu |
| `transfer.py` | bỏ wandb, `zero_shot_test` | như trên |
| `config/generation_config.json` | bỏ `"top_k": 20` | file gốc có `top_k` nhưng không có `do_sample` → thực tế là **greedy**; transformers mới coi đây là config lỗi và dừng. Giữ greedy để đúng hành vi code gốc. Chấm cuối cùng bằng `hare_eval.py` ra cả greedy và top-k 20 (như chữ trong paper) |

Không đổi gì về mô hình, prompt, loss, siêu tham số.

## Lỗi của script gốc mà nhóm phát hiện (không sửa file .sh, chạy đúng qua `dcm/run_hare.py`)
- `scripts/ih_baseline_cti.sh` trỏ `IH_train.csv` + `--cti True`, nhưng nhánh `implicit` không đọc cờ `cti` → thực chất chạy lại baseline C.
  C+T+I đúng phải đọc `IH_exp_cti.json` bằng `ImplicitReasoningDataset` (`dcm/run_hare.py --exp ih_cti`).
- SBIC C+T+I: `sbic_train.json` trên Dropbox không có cột `target`/`implied_statement` → `SBICgiven` chỉ sinh "(A) Offensive." → không reproduce được từ dữ liệu công bố (bỏ qua).
- Không có script Fr-HARE cho IH/SBIC: giống Co-HARE, chỉ đổi file train (`*_fr_hare.json`).

## Nhóm tự viết (thư mục `dcm/`)
- `dcm/run_hare.py`: chạy 1 thí nghiệm với đúng siêu tham số trong `scripts/*.sh` (Adafactor, lr 5e-4 constant, 10 epoch, batch hiệu dụng 32, chọn theo `cls_f1` trên val), tự dùng `torchrun` khi có 2 GPU và chia lại grad-accum để batch hiệu dụng vẫn 32; `--smoke N` để chạy thử; `--fp16` tuỳ chọn; ghi thời gian, GPU vào `run_meta.json`.
- `dcm/hare_eval.py`: chấm lại `best_model` theo luật chung: Acc, Macro-P/R/F1 (+ F1 lớp hate để so paper); 3 cách đoán (`gen` như paper, `score@0`, `thr_tuned` = dò ngưỡng trên val cho Macro-F1); `--drop_explicit` để có số riêng cho hate ngầm; ghi `test_predictions.csv` kèm lời giải thích để phân tích lỗi; nối 1 dòng vào `results/hare_results.csv`.
- `../notebooks/hare_kaggle.ipynb`: notebook Kaggle chạy toàn bộ.

## Khác với paper (ghi vào báo cáo)
- HARE (Fr/Co): 4 câu/GPU × 2 GPU × tích luỹ 4 = 32 (tác giả 8 × tích luỹ 4 trên 1 GPU). Lý do: 8 câu/GPU bị hết bộ nhớ T4 16 GB ở batch có rationale dài. Batch hiệu dụng vẫn 32 nên về mặt tối ưu là như nhau.
- GPU: 2×T4 (Kaggle) thay vì 1×A6000; batch hiệu dụng giữ 32 (DDP 2 GPU × grad-accum).
- Nếu bật `FP16=True` hoặc giảm `EPOCHS` cho ih_fr/ih_co vì giới hạn 30 giờ GPU/tuần: ghi rõ.
- lr: paper dò {5e-3, 5e-4, 5e-5}. C và C+T+I chạy đủ 3 lr, chọn theo F1 val (Ô 13b notebook). Fr/Co-HARE chỉ 5e-4 (giá trị trong script tác giả) vì giới hạn GPU.
- Split IH: dùng file chia của tác giả (6:2:2 ngẫu nhiên, hate = implicit + explicit). Đã kiểm tra: **trùng 100%** với `data/implicit-hate/IH_*.csv` của nhóm (cùng chỉ số dòng, cùng nhãn) → số reproduce cũng chính là số cho bảng so sánh chung.
