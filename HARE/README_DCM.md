# HARE – hướng dẫn chạy (phần TV4)

1. Mở `notebooks/hare_kaggle.ipynb` trên Kaggle (File → Import Notebook), bật GPU T4 x2 + Internet.
2. Ô 1: đặt `EXP`, chạy thử với `SMOKE = 300`, rồi `SMOKE = 0` để chạy thật.
3. Thứ tự: `ih_c` → `ih_cti` → `ih_fr` → `ih_co` (→ `sbic_*` nếu kịp).
4. Lượt dài: Save Version → Save & Run All. Hết 12 giờ: Add Input = output version cũ, chạy lại, ô 7 tự train tiếp.
5. Tải `results/hare_results.csv`, `outputs/<run>/eval_*/`, `error_analysis/` về repo.

Chạy tay (không dùng notebook):
```bash
python -m dcm.run_hare  --exp ih_co --model google/flan-t5-base --data_root /path/to/data --out_root outputs
python -m dcm.hare_eval --run_dir outputs/ih_co_flan-t5-base_s42_ep10 --results_csv ../results/hare_results.csv
```
Số liệu phân tích trong báo cáo:
```bash
pip install -r requirements_dcm.txt
python -m dcm.analyze_errors        # chạy từ thư mục HARE/, không cần GPU
```
Chi tiết sửa đổi và thiết lập thực của các kết quả hiện có: `CHANGES.md`.
