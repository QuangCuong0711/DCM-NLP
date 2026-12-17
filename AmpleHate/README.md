# AmpleHate — tái lập trên cách chia dữ liệu của nhóm

Code thực nghiệm cho Mục 5.3 (AmpleHate) của báo cáo.

- **Paper:** Lee et al., *AmpleHate: Amplifying the Attention for Versatile Implicit Hate Detection*, EMNLP 2025.
- **Code gốc:** [leeyejin1231/AmpleHate](https://github.com/leeyejin1231/AmpleHate), được giữ nguyên trong thư mục này: `train.py`, `test.py`, `model/`, `utils/`, `config/`, `README.md`.

Code gốc có lỗi làm phương pháp không chạy đúng như paper mô tả (xem bảng ở dưới). Vì vậy nhóm **cài lại** AmpleHate theo mô tả của paper trong notebook. Các số trong báo cáo đều đến từ notebook này, không đến từ `train.py`.

## Các file

| File | Nội dung |
|---|---|
| `notebooks/amplehate_kaggle.ipynb` | Notebook chạy toàn bộ thực nghiệm AmpleHate trong báo cáo |
| `AmpleHate/results/amplehate_results.csv` | Kết quả 32 lần chạy với NER large dùng trong báo cáo |

## Cách chạy

1. Trên Kaggle, chọn **Import notebook** và tải lên `notebooks/amplehate_kaggle.ipynb`.
2. Bật GPU T4 và Internet, rồi chọn **Run all**. Notebook tự clone repo để lấy `data/` và tải model NER `dbmdz/bert-large-cased-finetuned-conll03-english`.
3. NER chỉ chạy một lần cho mỗi split, kết quả được cache trong `cache/`.
4. Kết quả nằm ở `/kaggle/working/amplehate_exp/`.
5. Chạy nối tiếp qua nhiều phiên: gắn output của phiên trước vào notebook và đặt `CFG["PREV_DIR"]` trỏ tới đó. Những lần chạy đã có sẽ được bỏ qua.

Ước tính thời gian trên T4:
- IHC: khoảng 8 phút mỗi lần chạy.
- SBIC: khoảng 23 phút mỗi lần chạy.
- Mỗi bộ dữ liệu có 16 lần chạy, tổng khoảng 2,2 giờ cho IHC và 6 giờ cho SBIC. Thời gian này chưa tính bước chạy NER.

## Nội dung báo cáo và mục tương ứng trong notebook

| Nội dung trong báo cáo | Mục notebook | Số liệu của nhóm |
|---|---|---|
| Bảng chính: BERT và AmpleHate, Acc/P/R/Macro-F1, khoảng tin cậy (KTC) 95% | 10, 15 (1) | IHC: 78,38 ± 0,27 so với 78,48 ± 0,22. SBIC: 84,53 ± 0,12 so với 84,27 ± 0,11 |
| Kiểm định t ghép cặp theo seed | 15 (2) | p = 0,074 (IHC); p = 0,081 (SBIC) |
| Ablation theo loại target (Table 3) | 11 | Chỉ ngầm 78,25; chỉ tường minh 78,20 (IHC) |
| Độ nhạy với λ (seed 0) | 15 (3) | IHC 76,54–78,36; SBIC 84,16–84,37; λ chọn được = 0,5 cho cả hai bộ |
| Epoch dừng, thời gian huấn luyện | 15 (4) | Epoch dừng luôn là 1–2 |
| Tỉ lệ câu có target tường minh trên tập train | 5 | IHC 10,7%; SBIC 23,7% |

Notebook có thêm code cho các phần **không có trong báo cáo** (tuỳ chọn):
- NER bert-base: bỏ comment trong `RUN_PLAN` để chạy.
- Hình 3 confusion matrix (mục 12).
- Table 4 / Hình 5 về attention (mục 13); báo cáo đang để TODO cho phần này.
- Mục 14.

## Thiết lập

- **Model:**
  - Nền: BERT-base-uncased.
  - NER: `dbmdz/bert-large-cased-finetuned-conll03-english`, chỉ giữ nhãn ORG và LOC.
- **Huấn luyện:** AdamW, learning rate 2e-5, batch 16, 512 token, 6 epoch.
- **Đánh giá:**
  - Đánh giá trên tập valid ở cuối mỗi epoch, giữ epoch có Macro-F1 cao nhất.
  - Ngưỡng chọn theo Macro-F1 trong lưới 0,05–0,95.
- **Chọn λ:**
  - Dò λ ∈ {0,5; 0,75; 1,0; 1,25; 1,5} với seed 0, chọn theo tập valid, rồi chạy với seed 0, 1, 2.
  - Ablation dùng lại λ của cấu hình chính.
  - Mốc so sánh BERT là cùng model nhưng tắt nhánh target (λ = 0), nên mọi điểm khác đều giống AmpleHate.
- **Dữ liệu:** giống phần LAHN.
  - IHC: gộp explicit hate vào lớp hate (12.888 / 4.296 / 4.296 câu).
  - SBIC: dùng `SBIC.v2.agg`, nhãn dương khi `offensiveYN ≥ 0,5`.

## So sánh paper, code gốc và notebook

| Thành phần | Paper | Code gốc | Notebook (nhóm) |
|---|---|---|---|
| Attention | Q = h₀, K = H_tgt, V = h₀, nên kết quả luôn bằng W_v·h₀ (target không có tác dụng) | Tính trên tensor [B, d], tạo ma trận B × B trộn các câu trong batch | Tính trong từng câu, **V = W_v·H_tgt** |
| Kết hợp target | Mục 3.2 ghi r_exp + r_imp; Hình 2 chọn một trong hai | Chọn một (if/else) | Chọn một (if/else) |
| Nhãn NER giữ lại | ORG, NORP, GPE, LOC, EVENT | Model CoNLL03 chỉ có PER/ORG/LOC/MISC, nên thực tế còn ORG, LOC | ORG, LOC |
| Ghép entity với token | Mọi token của entity | `tokens.index(word)`, gần như không ghép được | Ghép theo vị trí ký tự, lấy mọi sub-token |
| NER khi đánh giá | Bật | Tắt | Bật |
| Số epoch | 6 | 4 | 6 |
| Chọn ngưỡng | Macro-F1 | F1 lớp dương | Macro-F1 |
| Độ đo khi test | Macro-F1 | Weighted-F1 | Macro-F1 |

## Phần lấy từ tác giả và phần nhóm viết hoặc sửa

**Lấy từ tác giả:**
- Ý tưởng và công thức của paper.
- Tên model NER, tập giá trị λ, lưới ngưỡng.
- Code gốc trong thư mục này, dùng để đối chiếu, không dùng để chạy.

**Nhóm tự viết:**
- Toàn bộ notebook: nạp dữ liệu, chạy và cache NER, ghép entity theo vị trí ký tự, module AmpleHate theo từng câu, vòng train/valid/test, quản lý lần chạy.
- Các bảng và phân tích: KTC, kiểm định t, độ nhạy λ, epoch dừng.

**Các lỗi của code gốc mà notebook đã sửa:**
1. Attention theo từng câu.
2. Softmax lấy trên các target của câu.
3. Bật NER khi đánh giá.
4. Dùng Macro-F1 khi test.
5. Huấn luyện 6 epoch.

**Thay đổi kỹ thuật, không đổi phương pháp:**
- Huấn luyện fp16 (AMP).
- Pad theo câu dài nhất trong batch, vẫn cắt ở 512 token.
- Chạy NER một lần rồi cache.

## `results/amplehate_results.csv`

File có 32 dòng, gồm cấu hình chính, BERT và hai ablation trên IHC và SBIC, đều dùng NER large. Các lần chạy NER base cũ (trước khi sửa ánh xạ nhãn NER, khi 0% câu có target) đã bị loại khỏi file.

Một số cột chính:

| Cột | Ý nghĩa |
|---|---|
| `dataset`, `targets`, `ner`, `lambda`, `seed` | Định danh lần chạy. Giá trị `targets`: `ifelse` = AmpleHate, `none` = BERT, `implicit` / `explicit` = ablation |
| `best_epoch`, `stop_step`, `valid_macro_f1`, `threshold` | Kết quả trên tập valid |
| `test_macro_f1`, `test_macro_p`, `test_macro_r`, `test_acc`, `confusion` | Kết quả trên tập test (với ngưỡng chọn trên valid) |
| `train_time_min`, `n_params`, `gpu`, `history` | Thời gian (chưa tính NER), số tham số (không tính NER), GPU, lịch sử từng epoch |

Phần cứng: Kaggle, 1 × Tesla T4 cho mỗi lần chạy; torch 2.11, transformers 5.20, Python 3.13.
