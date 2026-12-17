# LAHN — tái lập trên cách chia dữ liệu của nhóm

Code thực nghiệm cho Mục 5.2 (LAHN) của báo cáo.

- **Paper:** Kim et al., *Label-aware Hard Negative Sampling Strategies with Momentum Contrastive Learning for Implicit Hate Speech Detection*, Findings of ACL 2024.
- **Code gốc:** [Hanyang-HCC-Lab/LAHN](https://github.com/Hanyang-HCC-Lab/LAHN), commit `ea2f92f`.

## Các file

| File | Nội dung |
|---|---|
| `notebooks/lahn_kaggle.ipynb` | Notebook chạy toàn bộ thực nghiệm LAHN trong báo cáo, từ huấn luyện đến vẽ hình và tính các con số phân tích |
| `LAHN/results/lahn_results.csv` | Kết quả mọi lần chạy của nhóm, mỗi dòng là một lần chạy |

## Cách chạy

1. Trên Kaggle, chọn **Import notebook** và tải lên `notebooks/lahn_kaggle.ipynb`.
2. Bật GPU T4 và Internet, rồi chọn **Run all**. Notebook tự clone repo này để lấy dữ liệu trong `data/`.
3. Kết quả nằm ở `/kaggle/working/lahn_repro/`:
   - `results.csv`;
   - `pred_*.csv`: dự đoán trên tập test;
   - `emb/`: embedding dùng cho Hình 4;
   - `hinh4_tsne.png` và `hinh6_*.png`.
4. Chạy nối tiếp qua nhiều phiên: mỗi lần chạy xong, kết quả được ghi ngay vào file và những lần chạy đã có sẽ được bỏ qua. Khi sang phiên mới, gắn output của phiên trước vào notebook (Add Input). Notebook tự tìm file `*results*.csv` của LAHN trong `/kaggle/input`, kể cả khi file còn nằm trong file zip. Nếu muốn dùng lại kết quả đã có, chỉ cần thêm `LAHN/results/lahn_results.csv` làm input; khi đó notebook chỉ chạy những lần còn thiếu.

Ước tính thời gian trên T4:
- Train IHC: 3,4–5,5 phút mỗi lần chạy.
- Train SBIC: khoảng 14 phút mỗi lần chạy.
- Toàn bộ kế hoạch chạy: 74 lần train IHC và 22 lần train SBIC.

## Nội dung báo cáo và mục tương ứng trong notebook

| Nội dung trong báo cáo | Mục notebook | Số liệu của nhóm |
|---|---|---|
| Bảng Macro-F1 (Table 1): CE, SCL, LAHN × BERT, RoBERTa; train IHC, test IHC và SBIC | 9, 10 | LAHN BERT 77,64 ± 0,30; LAHN RoBERTa 79,33 ± 0,44; CE 77,93 / 79,81 |
| Bootstrap ghép cặp CE − LAHN | 14 (1) | BERT +0,29 [−0,36; 0,95]; RoBERTa +0,48 [−0,03; 1,07] |
| Macro-F1 khi chọn ngưỡng trên tập valid | 14 (2) | CE 78,06 / LAHN 77,80 (BERT); 79,72 / 79,44 (RoBERTa) |
| Hình 4: t-SNE và silhouette | 12, 14 (3) | Silhouette: CE 0,10; SCL 0,13; LAHN 0,16 |
| Hình 6: lưới q × k × τ, tương quan valid–test | 11, 14 (4) | Tương quan 0,20 (BERT), −0,15 (RoBERTa) |
| Recall theo loại câu | 13 | Ví dụ LAHN BERT: implicit 75,52; explicit 83,76; tỉ lệ dương tính giả 20,36 |
| Acc / P / R cho bảng so sánh tổng quan | 14 (5) | LAHN BERT 78,50 / 77,51 / 78,16 |
| Train SBIC | 9, 10 | Đang chạy (TODO trong báo cáo) |

Notebook có code ablation Table 2 (`moco_only`, `lahn_noweight`), nhưng phần này **không có trong báo cáo** và mặc định không chạy. Muốn chạy thì bỏ comment hai dòng tương ứng trong `RUN_PLAN`. Các dòng ablation đã có sẵn trong `results/lahn_results.csv`.

## Thiết lập

- **Siêu tham số** (theo code gốc):
  - λ = 0,1, momentum 0,999;
  - learning rate 2e-5, batch 16;
  - 3 epoch, 128 token.
- **Encoder:** BERT-base-uncased và RoBERTa-base.
- **Dò siêu tham số:**
  - LAHN train IHC: dò đủ 27 tổ hợp τ ∈ {0,05; 0,07; 0,1} × q ∈ {512; 1024; 2048} × k ∈ {16; 32; 64} với seed 0. Chọn tổ hợp tốt nhất theo Macro-F1 trên tập valid, rồi chạy với seed 0, 1, 2.
  - LAHN train SBIC: không dò lưới, dùng cấu hình cố định `LAHN_FIXED`:
    - BERT: (0,1; 512; 16), là tổ hợp tốt nhất theo valid trong 22 ô đã chạy.
    - RoBERTa: (0,07; 1024; 32), là cấu hình tốt nhất trên IHC.
  - SCL: dò τ ∈ {0,05; 0,07; 0,1}.
  - CE: không có siêu tham số cần dò.
- **Dữ liệu:**
  - IHC: dùng `data/implicit-hate/IH_{train,val,test}.csv`, gộp explicit hate vào lớp hate (12.888 / 4.296 / 4.296 câu).
  - SBIC: dùng `SBIC.v2.agg`, nhãn dương khi `offensiveYN ≥ 0,5`.
- **Độ đo chính:** Macro-F1 với argmax, như code gốc.

## Phần lấy từ tác giả và phần nhóm viết hoặc sửa

**Lấy từ code gốc**, chép vào notebook và giữ nguyên logic:
- Model `primary_encoder_v2_no_pooler_for_con` (mục 5).
- Cách tokenize (mục 4).
- Vòng train LAHN và SCL: momentum encoder, queue, chọn top-k hard negative theo nhãn, S-Weight, loss BCEWithLogits, BCE trong batch khi queue chưa đầy 1/4.
- Optimizer AdamW, scheduler tuyến tính, clip gradient 1,0.

**Nhóm sửa trong phần lấy từ code gốc:**
- Chạy 3 seed thay vì 1.
- Huấn luyện fp16 (AMP) thay vì fp32.
- Pad theo câu dài nhất trong batch thay vì pad cố định 128 token. Cách cắt câu giữ nguyên.
- Chọn hard negative bằng indexing thay cho vòng lặp; kết quả như nhau.
- Bỏ các lần forward không dùng tới; kết quả như nhau.
- Đổi `batch_encode_plus` thành `tok(texts)["input_ids"]` cho transformers 5.

**Nhóm tự viết:**
- Nạp dữ liệu theo cách chia của nhóm.
- Ghép nhóm bị nhắm tới cho Hình 4.
- Quản lý kế hoạch chạy và nối tiếp phiên.
- Chọn ngưỡng trên tập valid (cột `thr`, `*_macro_f1_thr`).
- Biến thể "chỉ MoCo" (`moco_only`), vì code gốc không có.
- Toàn bộ phần bảng, hình và phân tích ở mục 10–14: bootstrap, silhouette, tương quan, recall theo loại câu.

**Chỗ paper và code gốc khác nhau:** nhóm theo code gốc. Danh sách các điểm khác nhau nằm trong Bảng "Các điểm bài báo LAHN và mã nguồn chính thức khác nhau" ở Mục 5.2 của báo cáo và ở phần đầu notebook.

## `results/lahn_results.csv`

File có 102 dòng:
- 80 lần chạy train IHC:
  - 74 lần dùng trong báo cáo: lưới 27 ô × 2 encoder, các seed 1 và 2 của cấu hình tốt nhất, CE, SCL;
  - 6 lần ablation không có trong báo cáo.
- 22 ô lưới seed 0 của LAHN BERT train SBIC.

Một số cột chính:

| Cột | Ý nghĩa |
|---|---|
| `method`, `encoder`, `train_set`, `tau`, `queue`, `k`, `seed` | Định danh lần chạy (với CE và SCL, `queue` = `k` = 0) |
| `valid_macro_f1`, `best_epoch`, `thr` | Kết quả trên tập valid và ngưỡng chọn được |
| `test_{ihc_hate,sbic}_macro_f1`, `test_*_acc` | Kết quả trên tập test của từng bộ (argmax) |
| `test_*_macro_f1_thr` | Macro-F1 với ngưỡng chọn trên valid, chỉ cho bộ dùng để train |
| `train_min`, `n_params`, `gpu`, `history` | Thời gian, số tham số, GPU, lịch sử từng epoch |

Phần cứng: Kaggle, 1 × Tesla T4 cho mỗi lần chạy; torch 2.11, transformers 5.20, Python 3.13.
