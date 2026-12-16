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
| `finetune_t5.py` | thêm `TimeLimitCallback` (bật bằng biến môi trường `MAX_TRAIN_HOURS`): dừng sau khi lưu checkpoint epoch nếu epoch kế tiếp sẽ vượt giờ | Kaggle giới hạn 12 giờ/lượt; Fr/Co-HARE cần ~14–17 giờ |
| `trainer.py` | `compute_loss(..., **kwargs)` | transformers ≥ 4.46 truyền thêm `num_items_in_batch` |
| `eval.py` | bỏ `import evaluate`; trả 0 thay vì crash khi không câu nào đọc được nhãn | `evaluate` không dùng tới; sklearn báo lỗi mảng rỗng ở epoch đầu |
| `transfer.py` | bỏ wandb, `zero_shot_test` | như trên |
| `config/generation_config.json` | bỏ `"top_k": 20` | file gốc có `top_k` nhưng không có `do_sample` → thực tế là **greedy**; transformers mới coi đây là config lỗi và dừng. Giữ greedy để đúng hành vi code gốc. Chấm cuối cùng bằng `hare_eval.py` ra cả greedy và top-k 20 (như chữ trong paper) |

Không đổi công thức loss, prompt, target, siêu tham số.

## Lưu ý: gradient không đồng bộ khi chạy 2 GPU (phát hiện sau khi đã chạy xong)
- `compute_loss` của tác giả gọi `self.model(...)`, là mô hình chưa được bọc DDP. Tác giả chạy 1 GPU nên không ảnh hưởng. Nhóm chạy 2 GPU bằng
  `torchrun`, nên mỗi GPU train một mô hình riêng; mô hình được lưu và chấm test là của GPU 0.
- Thiết lập thực của **mọi** kết quả trong `results/`: **batch 16** (không phải 32), mỗi epoch chỉ thấy một nửa số mẫu (chia lại ngẫu nhiên mỗi epoch).
  Điểm val mỗi epoch, dùng để chọn checkpoint, gộp từ hai mô hình. Trường `eff_bs: 32` trong `run_meta.json` là batch danh nghĩa.
- Cả 4 biến thể chạy cùng điều kiện nên so sánh nội bộ vẫn công bằng; khi so với paper, đây là một khác biệt thiết lập (đã ghi trong báo cáo, mục 5.5).
- Nhóm không còn thời gian GPU để chạy lại, nên **giữ nguyên dòng này** để mã trong repo đúng là mã đã sinh ra kết quả.
  Ai muốn chạy với batch 32 thật: đổi `self.model(` thành `model(` trong `compute_loss`.
- Cách kiểm chứng: `torchrun --nproc_per_node=2` trên T5 nhỏ rồi so trọng số hai tiến trình: bản gốc lệch ~1e-2, bản đổi thành `model(` lệch 0.

## Lỗi của script gốc mà nhóm phát hiện (không sửa file .sh, chạy đúng qua `dcm/run_hare.py`)
- `scripts/ih_baseline_cti.sh` trỏ `IH_train.csv` + `--cti True`, nhưng nhánh `implicit` không đọc cờ `cti` → thực chất chạy lại baseline C.
  C+T+I đúng phải đọc `IH_exp_cti.json` bằng `ImplicitReasoningDataset` (`dcm/run_hare.py --exp ih_cti`).
- SBIC C+T+I: `sbic_train.json` trên Dropbox không có cột `target`/`implied_statement` → `SBICgiven` chỉ sinh "(A) Offensive." → không reproduce được từ dữ liệu công bố (bỏ qua).
- Không có script Fr-HARE cho IH/SBIC: giống Co-HARE, chỉ đổi file train (`*_fr_hare.json`).

## Nhóm tự viết (thư mục `dcm/`)
- `dcm/run_hare.py`: chạy 1 thí nghiệm với đúng siêu tham số trong `scripts/*.sh` (Adafactor, lr 5e-4 constant, 10 epoch, batch danh nghĩa 32, chọn theo `cls_f1` trên val), tự dùng `torchrun` khi có 2 GPU (batch thực 16, xem trên); `--smoke N` để chạy thử; `--fp16` tuỳ chọn; ghi thời gian, GPU vào `run_meta.json`.
- `dcm/hare_eval.py`: chấm lại `best_model` theo luật chung: Acc, Macro-P/R/F1 (+ F1 lớp hate để so paper); 3 cách đoán (`gen` như paper, kèm `gen_topk`; `score@0`; `thr_tuned` = dò 401 phân vị của điểm trên val); `--drop_explicit` để có số riêng cho hate ngầm; ghi `test_predictions.csv` kèm lời giải thích để phân tích lỗi; nối 1 dòng vào `results/hare_results.csv`.
- `dcm/analyze_errors.py`: sinh lại mọi số liệu phân tích trong báo cáo từ `results/*_ep10/test_predictions.csv` (CPU, ~1 phút).
- `../notebooks/hare_kaggle.ipynb`: notebook Kaggle chạy toàn bộ. `hare_ih_*_run.ipynb`: các lần chạy thật (giữ output).

## Khác với paper (ghi vào báo cáo)
- HARE (Fr/Co): 4 câu/GPU × 2 GPU × tích luỹ 4 (tác giả 8 × tích luỹ 4 trên 1 GPU). Lý do: 8 câu/GPU bị hết bộ nhớ T4 16 GB ở batch có rationale dài. Batch danh nghĩa 32, batch thực 16.
- GPU: 2×T4 (Kaggle) thay vì 1×A6000.
- Chỉ 1 seed (42), chỉ Flan-T5-base, chỉ IHC (không chạy SBIC, không kiểm thử chéo trên HateXplain/DynaHate) vì giới hạn GPU.
- fp32, transformers 4.46.3, 2 GPU (các phương pháp khác trong nhóm dùng thiết lập chung ở mục 5.1 của báo cáo).
- lr: paper dò {5e-3, 5e-4, 5e-5}. Nhóm chỉ chạy 5e-4 (giá trị trong script tác giả) cho cả 4 biến thể.
- Split IH: dùng file chia của tác giả (6:2:2 ngẫu nhiên, hate = implicit + explicit). Đã kiểm tra: **trùng 100%** với `data/implicit-hate/IH_*.csv` của nhóm (cùng chỉ số dòng, cùng nhãn) → số reproduce cũng chính là số cho bảng so sánh chung.

## Điểm trong code gốc ảnh hưởng kết quả mà nhóm giữ nguyên (để tái lập đúng code tác giả)
- `ImplicitCollator` đệm target bằng `pad_token_id = 0` và không đổi thành -100; T5 chỉ bỏ qua -100 nên loss tính cả phần đệm.
- `Metrics.compute_implicit_metrics` trả F1 = 0 nếu có dù 1 câu không đọc được nhãn (đã gặp: Fr-HARE epoch 2).
- Câu hỏi của biến thể C (`ImplicitDataset`) có thêm câu "You have to choose one of the options."; C+T+I, Fr-HARE, Co-HARE (`ft_query`) không có.

## Đặt tên kết quả
`results/ih_<biến thể>_flan-t5-base_s42_ep10` = bản chính thức, 10 epoch. `_ep2` = bản chạy thử 2 epoch, không dùng trong bảng.
Với Fr/Co `_ep10`, `train_plus_eval_seconds` và `train_seconds` chỉ là lượt 2 (epoch 7–10); log lượt 1 (epoch 1–6) không còn.
Hai biến thể C và C+T+I chạy với bản `run_hare.py` cũ hơn một chút; khác biệt duy nhất nằm ở batch/GPU của Fr/Co, tên thư mục và một biến môi trường bộ nhớ, không ảnh hưởng C và C+T+I.
