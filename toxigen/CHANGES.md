# ToxiGen - phần nhóm tự viết
- toxigen_hung.py, analyze_toxigen.py: nhóm tự viết.
- Checkpoint tomh/toxigen_roberta và dữ liệu toxigen/toxigen-data lấy nguyên từ tác giả (microsoft/TOXIGEN).

## 13/12/2026: thêm SBIC + Precision/Recall
- `toxigen_hung.py`: thêm `--data sbic` cho `zeroshot` và `finetune` (train/dev/test = SBIC.v2.agg.{trn,dev,tst}, nhãn offensiveYN >= 0.5, giống baselines/). Ngưỡng dò trên dev SBIC.
- Ghi thêm cột `dataset`, `test_macro_p`, `test_macro_r`, `test_p_hate`, `test_r_hate`. File kết quả cũ tự được thêm cột khi ghi dòng mới.
- `make_table.py`: in bảng IHC | SBIC (ACC, Precision, Recall, Macro F1), trung bình ± độ lệch chuẩn 3 seed, ghi `results/toxigen_table.tsv`.
- `results_ihc_hare.csv`: kết quả IHC đã chạy ngày 07/12 (không cần chạy lại IHC).
