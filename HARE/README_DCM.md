# HARE – hướng dẫn chạy (phần TV4)

Mọi lệnh chạy từ thư mục `HARE/`. Nhóm đã chạy trên Kaggle, 2 GPU T4.

## 1. Cài thư viện
```bash
pip install -r requirements_dcm.txt
```

## 2. Sinh lại số liệu phân tích trong báo cáo (không cần GPU)
```bash
python -m dcm.analyze_errors
```
Đọc dự đoán đã lưu trong `results/*_ep10/`, in ra các số của mục 5.5.

## 3. Huấn luyện lại (cần GPU)
Tải dữ liệu và lời giải thích GPT-3.5 của tác giả (link trong `README.md` gốc):
```bash
for n in implicit-hate sbic cross_eval; do
  wget -O $n.tar.gz "https://www.dropbox.com/scl/fo/axfydiofwwrgg9yc2o3cr/h/$n.tar.gz?rlkey=swkz7awss3i8h3utnbibp336q&dl=1"
  tar -xzf $n.tar.gz -C data && rm $n.tar.gz
done
```
Huấn luyện và chấm điểm một biến thể (`ih_c`, `ih_cti`, `ih_fr` hoặc `ih_co`):
```bash
python -m dcm.run_hare  --exp ih_co --model google/flan-t5-base --data_root data --out_root outputs
python -m dcm.hare_eval --run_dir outputs/ih_co_flan-t5-base_s42_ep10
```
Thêm `--smoke 300` vào lệnh đầu để chạy thử. C và C+T+I mất khoảng 40–50 phút; Fr-HARE và Co-HARE khoảng 14–17 giờ.

Chi tiết sửa đổi và thiết lập thực của các kết quả hiện có: `CHANGES.md`.
