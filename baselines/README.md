# Baselines: n-gram, TF-IDF, GloVe, Word2Vec (`vec2vec`) cho IHC & SBIC

Thư mục này chứa bộ mã nguồn baseline phân loại văn bản chạy trực tiếp trên các file `.csv` đã chia (`train`, `dev`, `test`), tương thích với hai bộ dữ liệu gốc trong `data/IHC` và `data/SBIC`.

## 1. Cấu trúc thư mục

```text
baselines/
├── __init__.py
├── preprocess.py      # Tiền xử lý văn bản & adapter đọc CSV cho IHC và SBIC
├── features.py        # 4 bộ trích xuất đặc trưng: ngram, tfidf, glove, word2vec
├── classifiers.py     # Linear SVM, Naive Bayes (MultinomialNB / GaussianNB), LogisticRegression + tuning trên dev
├── evaluate.py        # Tính Accuracy, Macro P/R/F1, Weighted F1, Binary P/R/F1, per-class & confusion matrix
├── run_baselines.py   # Điểm chạy CLI chính
├── requirements.txt   # Thư viện cần thiết
└── README.md
```

Cài đặt thư viện (nếu môi trường chưa có):

```bash
pip install -r baselines/requirements.txt
```

## 2. Bốn phương pháp biểu diễn & bộ phân loại hỗ trợ

### Đặc trưng (`--methods`)
- **`ngram`**: `CountVectorizer` (mặc định `ngram_range=(1, 2)`).
- **`tfidf`**: `TfidfVectorizer` với `sublinear_tf=True` (mặc định `ngram_range=(1, 2)`).
- **`glove`**:
  - Nếu truyền `--glove_path <file.txt|.gz|.zip>` (ví dụ `glove.6B.300d.txt`, `glove.twitter.27B.200d.txt`): nạp vector tiền huấn luyện theo đúng từ vựng tập `train`.
  - Nếu **không** truyền `--glove_path`: tự huấn luyện mô hình **GloVe** (hàm mục tiêu Pennington et al., 2014 trên ma trận đồng xuất hiện của tập `train`) bằng PyTorch.
- **`word2vec`** *(chấp nhận bí danh `--methods vec2vec`)*:
  - Nếu truyền `--w2v_path <file.txt|.bin>`: nạp vector Word2Vec tiền huấn luyện.
  - Nếu **không** truyền `--w2v_path`: tự huấn luyện **Word2Vec** (`--w2v_arch sgns` hoặc `cbow`) trực tiếp trên tập `train` bằng PyTorch (không phụ thuộc `gensim`).
- Cả `glove` và `word2vec` hỗ trợ gộp vector từ thành vector bài đăng theo trung bình (`--pooling mean`, mặc định) hoặc trọng số TF-IDF (`--pooling tfidf`). Toàn bộ bước `fit` chỉ chạy trên tập `train` để tránh rò rỉ dữ liệu.

### Bộ phân loại (`--classifiers`, tối ưu siêu tham số trên `dev.csv`)
- **`svm`**: `LinearSVC` với lưới $C \in \{0.1, 1, 10, 100, 1000\}$ (theo đúng thiết lập Mục 5.1 paper gốc IHC; tự động chuẩn hóa `StandardScaler` cho vector dày đặc `glove`/`word2vec`).
- **`nb`**:
  - Tự động dùng **`MultinomialNB`** ($\alpha \in \{0.01, 0.1, 0.5, 1.0, 2.0\}$) cho đặc trưng không âm (`ngram`, `tfidf`).
  - Tự động dùng **`GaussianNB`** (`var_smoothing` $\in \{10^{-9}, 10^{-7}, 10^{-5}, 10^{-3}, 10^{-1}\}$) cho đặc trưng số thực có giá trị âm (`glove`, `word2vec`).
- **`logreg`**: `LogisticRegression` với lưới $C \in \{0.1, 1, 10, 100\}$.

## 3. Định dạng file `.csv` kỳ vọng sau khi chia dữ liệu

Cộng sự chỉ cần lưu 3 file `train.csv`, `dev.csv` (hoặc `val.csv`), `test.csv` vào một thư mục (hoặc truyền đường dẫn rời bằng `--train_csv`, `--dev_csv`, `--test_csv`):

- **IHC Stage 1** (`--dataset ihc --task stg1_binary` hoặc `stg1_multiclass`):
  - Cột văn bản: `post` *(tự nhận hoặc ghi đè bằng `--text_col`)*.
  - Cột nhãn: `class` *(hoặc `label`)*. Với `stg1_binary`, các dòng `explicit_hate` (nếu còn) sẽ tự lọc bỏ để giữ lại `implicit_hate` vs `not_hate` đúng theo paper gốc; chấp nhận cả nhãn số `{0, 1}`.
- **IHC Stage 2** (`--dataset ihc --task stg2`):
  - Cột văn bản: `post`.
  - Cột nhãn: `implicit_class` *(tự fallback sang `class` hoặc `label`)*. Mặc định lọc bỏ nhãn `other` để phân loại 6 lớp chính theo Bảng 6 của paper gốc (thêm `--keep_other` nếu muốn giữ 7 lớp).
- **SBIC** (`--dataset sbic --task <tên_cột_nhãn>`):
  - Các tác vụ hỗ trợ: `offensiveYN`, `intentYN`, `sexYN`, `whoTarget`, `speakerMinorityYN`, `hasBiasedImplication`.
  - Hỗ trợ cả file đã gom theo bài đăng (`SBIC.v2.agg.*.csv`) lẫn file thô nhiều annotator (`SBIC.v2.*.csv` — tự động gom trung bình theo `post` bằng `--aggregate_posts auto`).
  - Các dòng có nhãn `NaN` (ví dụ `whoTarget` trên bài không xúc phạm) tự động được loại bỏ; điểm liên tục trong `[0, 1]` tự động nhị phân hóa theo ngưỡng `--binarize_threshold 0.5`.

## 4. Ví dụ câu lệnh chạy

### Chạy đầy đủ 4 phương pháp trên IHC Stage-1 (nhị phân)
```bash
python baselines/run_baselines.py \
  --data_dir path/to/ihc_stg1_splits \
  --dataset ihc \
  --task stg1_binary \
  --methods ngram tfidf glove word2vec \
  --classifiers svm nb \
  --output_dir baselines/outputs/ihc_stg1_binary
```

### Chạy trên IHC Stage-2 (6 lớp ẩn ý) với file GloVe tiền huấn luyện
```bash
python baselines/run_baselines.py \
  --train_csv path/to/ihc_stg2/train.csv \
  --dev_csv path/to/ihc_stg2/dev.csv \
  --test_csv path/to/ihc_stg2/test.csv \
  --dataset ihc \
  --task stg2 \
  --methods ngram tfidf glove word2vec \
  --classifiers svm nb logreg \
  --glove_path path/to/glove.6B.300d.txt \
  --save_predictions
```

### Chạy trên SBIC (ví dụ `offensiveYN` hoặc `whoTarget`)
```bash
python baselines/run_baselines.py \
  --data_dir path/to/sbic_splits \
  --dataset sbic \
  --task offensiveYN \
  --methods ngram tfidf glove vec2vec \
  --classifiers svm nb \
  --class_weight balanced \
  --output_dir baselines/outputs/sbic_offensiveYN
```

## 5. Kết quả đầu ra

Mỗi lần chạy lưu vào `--output_dir`:
- `summary_metrics.csv`: Bảng tổng hợp `dev` và `test` (`accuracy`, `macro_p`, `macro_r`, `macro_f1`, `weighted_f1`, `binary_p/r/f1`, thời gian trích xuất & huấn luyện).
- `detailed_results.json`: Toàn bộ báo cáo chi tiết từng lớp (`per_class`), ma trận nhầm lẫn (`confusion_matrix`), lịch sử tuning trên `dev`, và thống kê phân bố nhãn.
- `predictions_<method>_<classifier>_test.csv` *(khi bật `--save_predictions`)*: Dự đoán chi tiết trên tập `test` phục vụ phân tích lỗi.
