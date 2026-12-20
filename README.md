# DS300 · Gợi ý bài viết cho editor Wikipedia tiếng Việt

Đồ án so sánh năm phương pháp dự đoán những bài một editor sẽ sửa lần đầu trong kỳ tới. Mỗi phương pháp xếp hạng các bài mà editor chưa có [lượt sửa hợp lệ](dataset/README.md#pipeline) nào kể từ 01/01/2022.

[Dataset](dataset/README.md) đã có sẵn trong repo. [Pipeline](scripts/) ghép lịch sử chỉnh sửa từ MediaWiki History với nội dung từng phiên bản bài viết từ MediaWiki Content History.

**Cả năm model hiện chỉ có skeleton.** Bạn có thể nạp dữ liệu, [kiểm tra kế hoạch thực nghiệm](docs/architecture.md#kế-hoạch-thực-nghiệm) và chạy bộ kiểm thử. Gọi `fit` hoặc `score` sẽ gặp `NotImplementedError` kèm mã task.

## Cài đặt

Chạy từ thư mục gốc trên Linux x86_64 với Bash và Python 3.12.14 như [CI](.github/workflows/ci.yml). Cần g++ để kiểm thử bộ làm sạch văn bản. `requirements.txt` ghim bản PyTorch CPU cho BPR-MF và LightGCN; không cần CUDA.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
sha256sum -c SHA256SUMS
```

## Chạy thử

Các lệnh sau chạy offline trên CPU. Kích hoạt môi trường và đặt số luồng trong mỗi phiên terminal.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
from viwiki.data import load_train

data = load_train(k=3)
print(data.train.shape, data.train.nnz)
PY
```

Với tập train 3-core, kết quả `(6726, 47748) 264422` lần lượt cho biết số editor, số bài và số cặp editor–bài.

```bash
python -m viwiki.run --help
python -m pytest -q tests
```

## Triển khai model

Nhận [task](TASKS.md#triển-khai) trên [GitHub Issues](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues), đọc [đặc tả](docs/spec.md) và [interface chung](docs/architecture.md#interface).

| [Tên trong runner](viwiki/models/__init__.py) | Cách xếp hạng | Module dùng chung |
|---|---|---|
| [ItemKNN](viwiki/models/itemknn.py) | Độ tương tự giữa các bài có chung editor | [similarity](viwiki/shared/similarity.py) |
| [ContentKNN](viwiki/models/contentknn.py) | Cosine giữa văn bản lúc editor sửa và văn bản ứng viên cuối train | [TF-IDF](viwiki/shared/text.py), [similarity](viwiki/shared/similarity.py) |
| [BPR-MF](viwiki/models/bpr_mf.py) | Tích vô hướng giữa embedding editor và bài, học bằng BPR | [BPR trainer](viwiki/shared/bpr.py) |
| [LinearSVM](viwiki/models/linear_svm.py) | Điểm phân loại văn bản của SVM riêng cho từng editor | [TF-IDF](viwiki/shared/text.py), [sampling](viwiki/shared/sampling.py) |
| [LightGCN](viwiki/models/lightgcn.py) | Tích vô hướng sau khi lan truyền embedding trên đồ thị editor–bài | [BPR trainer](viwiki/shared/bpr.py) |

Trong [`viwiki/shared/`](viwiki/shared/), nhóm cần triển khai TF-IDF, similarity và BPR trainer (loss tự viết, gradient/Adam dùng PyTorch). Negative sampling đã có sẵn. Viết [test](tests/) theo tiêu chí của task và [gửi PR](CONTRIBUTING.md).

## Từ dữ liệu đến đánh giá

1. [Loader](viwiki/data.py) dựng [`TrainData`](viwiki/api.py) cho model. `fit` chỉ dùng dữ liệu train. `score` trả điểm cho toàn bộ danh mục.
2. [Runner](viwiki/run.py) nạp [nhãn và mask](viwiki/targets.py) sau `fit`. [Evaluator](viwiki/evaluation.py) loại bài đã sửa, xếp hạng và tính [NDCG và Recall](docs/spec.md#đánh-giá) ở top 10 và 20.
3. Chọn cấu hình cho từng model theo NDCG@10 trung bình trên các editor ở validation (k=3). Chốt cấu hình trước khi đánh giá trên tập test và [phân tích kết quả](TASKS.md#thực-nghiệm-và-phân-tích).

**Giới hạn nghiên cứu.** [Danh mục](dataset/README.md#giới-hạn-của-dataset) loại mọi bài từng bị xóa trong kỳ quan sát, kể cả sau khi kết thúc train. [Kỳ test](docs/spec.md#chia-tập) đã được khảo sát sơ bộ nên điểm số có thể cao hơn so với một kỳ hoàn toàn mới.
