# DS300 · Gợi ý bài viết cho editor Wikipedia tiếng Việt

Dựa vào lịch sử chỉnh sửa và nội dung bài viết, có thể dự đoán một editor sẽ sửa những bài nào trong kỳ tới?

Nhóm so sánh 5 model trên dữ liệu từ [MediaWiki History và MediaWiki Content History](dataset/README.md). Đầu mỗi kỳ, hệ thống xếp hạng các bài trong danh mục train cho từng editor. Các bài editor đã sửa kể từ đầu năm 2022 được loại khỏi danh sách. Một gợi ý được tính là trúng nếu editor có [lượt sửa hợp lệ](dataset/README.md#pipeline) trên bài đó trong kỳ.

| Model | Tín hiệu dùng để xếp hạng | Tên trong runner |
|---|---|---|
| ItemKNN | Các bài có chung editor | `ItemKNN` |
| ContentKNN | Cosine giữa văn bản lúc sửa và bài ở cuối train | `ContentKNN` |
| BPR-MF | Embedding của editor và bài viết, học qua so sánh từng cặp | `BPR-MF` |
| Linear SVM | Điểm phân loại văn bản của từng editor | `LinearSVM` |
| LightGCN | Embedding lan truyền trên đồ thị editor–bài viết | `LightGCN` |

Repo có sẵn dataset đã xử lý, pipeline, negative sampling, evaluator và runner. Nhóm triển khai [năm model](viwiki/models/) cùng TF-IDF, similarity và BPR trainer theo [backlog](TASKS.md). Hàm chưa triển khai báo `NotImplementedError` kèm [mã task](TASKS.md).

## Cài đặt

Dùng Linux x86_64, Bash, g++ để kiểm thử bộ làm sạch và Python 3.12.14 như [CI](.github/workflows/ci.yml). Chạy từ thư mục gốc của repo.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
sha256sum -c SHA256SUMS
```

## Chạy thử

Kích hoạt môi trường và đặt số luồng trong mỗi phiên terminal. Sau khi cài đặt, các lệnh dưới đây chạy offline trên CPU.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<'PY'
from viwiki.data import load_train

data = load_train(k=3)
print(data.train.shape, data.train.nnz)
PY
python -m viwiki.run --help
python -m pytest -q tests
```

Kết quả `(6726, 47748) 264422` tương ứng với 6.726 editor, 47.748 bài và 264.422 cặp trong train. Tên package `viwiki` là mã Wikimedia của Wikipedia tiếng Việt.

Danh mục chỉ gồm bài không ghi nhận sự kiện xóa trong toàn kỳ. Đây là [điều kiện chọn mẫu hồi cứu](dataset/README.md#giới-hạn-của-dataset), kể cả khi văn bản và tương tác train đều có trước cutoff.

## Quy trình nghiên cứu

1. Kiểm tra [dataset và giới hạn quan sát](dataset/README.md), đọc [phương pháp và giao thức đánh giá](docs/spec.md).
2. Chọn [task](TASKS.md), triển khai theo [interface](docs/architecture.md#interface) và [review qua PR](CONTRIBUTING.md).
3. Lập [kế hoạch thực nghiệm](docs/architecture.md#kế-hoạch-thực-nghiệm), so sánh các cấu hình trên validation. Chọn riêng cho từng model theo NDCG@10 trung bình trên các editor.
4. Chốt cấu hình trước khi đánh giá test. Phân tích kết quả và [giới hạn của kỳ test](docs/spec.md#chia-tập), hoàn thiện [báo cáo và demo](TASKS.md#báo-cáo-và-demo).
