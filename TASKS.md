# Backlog nghiên cứu

Mỗi task có một người phụ trách chính. Nhóm ghi tên người nhận và reviewer trên issue. Với nhóm 5 người, có thể chia theo 5 hướng model bên dưới. Người phụ trách module dùng chung phối hợp với các bên sử dụng trước khi đổi interface.

## Dữ liệu và phương pháp

| Task | Phụ thuộc | Đầu vào và tiêu chí nghiệm thu |
|---|---|---|
| D1. Kiểm tra dataset | — | Từ [dataset](dataset/README.md), kiểm tra checksum, mốc thời gian và số editor, bài, nhãn. Xác nhận mỗi cặp editor–bài chỉ thuộc một tập. Giải thích k-core, độ phủ và giới hạn của lookback. |
| P1. Thiết kế so sánh | D1 | Đọc [công trình gốc](docs/spec.md). Mỗi hướng nêu giả thuyết, yếu tố thay đổi và đối chứng. Ghi rõ cách kiểm chứng bằng NDCG@10, seed, ngân sách và phạm vi phân tích trước khi chạy. |

## Triển khai

Các task S và M bắt đầu sau P1. Cột phụ thuộc ghi thêm điều kiện để tích hợp. Có thể test S4 với bộ ba cố định và M5 với đồ thị nhỏ trong lúc chờ dependency.

### Module dùng chung

| Task | Phụ thuộc | Phạm vi và đầu ra | Unit test |
|---|---|---|---|
| S1 · [text.py](viwiki/shared/text.py) | — | `docs` → [TF-IDF](docs/spec.md#tf-idf) X | Tính tay TF, IDF, chuẩn L2. Kiểm tra hàng rỗng và thứ tự bài. |
| S2 · [similarity.py](viwiki/shared/similarity.py) | — | Vector, n → S. R, T, `days` → [trọng số H](docs/spec.md#itemknn-và-contentknn) | So cosine với ma trận đặc. Kiểm tra vector trùng, đường chéo, giới hạn n, chu kỳ bán rã và R không bị sửa. |
| S3 · [sampling.py](viwiki/shared/sampling.py) | — | R và RNG → chỉ số bài âm cho [SVM](docs/spec.md#linear-svm) và [BPR](docs/spec.md#batch-và-negative-sampling) | Không trúng train. SVM không lặp mẫu và độc lập với thứ tự editor. BPR xử lý editor lặp, hàng gần đầy và hết mẫu âm. |
| S4 · [bpr.py](viwiki/shared/bpr.py) | S3 | R, toán tử P và cấu hình → [loss, gradient](docs/spec.md#loss-và-gradient) và embedding Z cuối | So gradient với sai phân hữu hạn trên đồ thị nhỏ có nút lặp. Kiểm tra Adam qua ranh giới epoch, batch cuối và Z sau cập nhật. |

### Model

Mỗi model tuân theo [`fit` và `score`](docs/architecture.md#interface). Kiểm tra shape, thứ tự cột, điểm hữu hạn, tính lặp lại với cùng seed và tính nhất quán khi đổi thứ tự hoặc kích thước batch. Mỗi tham số trong kế hoạch phải được sử dụng đúng mục đích.

| Task | Phụ thuộc | Đầu vào và cách tính điểm | Nghiệm thu riêng |
|---|---|---|---|
| M1 · [ItemKNN](viwiki/models/itemknn.py) | S2 | R, T → [cosine theo editor](docs/spec.md#itemknn-và-contentknn) → HS | So với số editor chung. Kiểm tra chiều nhân bằng S bất đối xứng. |
| M2 · [ContentKNN](viwiki/models/contentknn.py) | S1, S2 | Văn bản, R, T → [cosine theo X](docs/spec.md#itemknn-và-contentknn) → HS | Tính tay điểm của hai bài có từ chung nhưng không chung editor. |
| M3 · [BPR-MF](viwiki/models/bpr_mf.py) | S4 | R → [P đồng nhất](docs/spec.md#bpr-mf-và-lightgcn) → tích vô hướng | Kiểm tra offset U và tính lại điểm từ Z. |
| M4 · [Linear SVM](viwiki/models/linear_svm.py) | S1, S3 | Văn bản, R → [classifier theo editor](docs/spec.md#linear-svm) → Xw | So với `LinearSVC` cùng mẫu. Kiểm tra trọng số lớp và thứ hạng khi bỏ intercept. |
| M5 · [LightGCN](viwiki/models/lightgcn.py) | S4 | R → [lan truyền trên đồ thị](docs/spec.md#bpr-mf-và-lightgcn) → tích vô hướng | Kiểm tra đối xứng, không có self-loop. So từng tầng với phép nhân ma trận đặc. |

## Thực nghiệm và phân tích

Thực hiện theo [quy trình của runner](docs/architecture.md#kế-hoạch-thực-nghiệm).

| Task | Phụ thuộc | Đầu ra và tiêu chí nghiệm thu |
|---|---|---|
| V1. Lập kế hoạch | P1, M1–M5 | Một commit tích hợp và một kế hoạch JSON qua `check`. Review phạm vi tìm kiếm, thứ tự ưu tiên khi hòa và chi phí của từng model. |
| V2. Validation | V1 | Chạy đủ danh sách trên k=3. Lưu từng lượt, xuất CSV, kiểm tra cùng tập editor và nhãn. Phân tích ảnh hưởng của tham số trên validation. |
| H. Chốt cấu hình | V2 | Chạy `select`. Reviewer kiểm tra lựa chọn của từng model từ bảng validation. Lưu `study.json`, `selection.json` và mã commit trước khi mở test. |
| T. Test | H | Đánh giá cấu hình đã chốt trên k=3. Nếu P1 có phân tích độ nhạy, chạy thêm k=5. Kiểm tra số nhãn, mask, thứ hạng và tính lại [metric](docs/spec.md#đánh-giá) trên mẫu nhỏ. |
| A. Phân tích | T | Ghép kết quả theo editor trong cùng tập. Báo cáo bốn metric, chênh lệch theo editor, độ phủ, chi phí và trường hợp thất bại. Tách nhận xét hậu nghiệm khỏi giả thuyết P1. |

## Báo cáo và demo

- **R · Báo cáo ACL**, sau A. Nộp LaTeX và PDF tiếng Việt, hai cột theo mẫu của lớp, tối đa 9 trang chính. Mỗi bảng truy được về lần chạy. Nêu giới hạn quan sát, chọn mẫu và việc kỳ test đã xuất hiện trong khảo sát khả thi.
- **D2 · Demo**, sau A. Dùng [`recommend`](viwiki/evaluation.py) với mask đúng kỳ và `item_ids=data.items`. Đối chiếu ID và hạng với evaluator. Hiển thị tiêu đề, URL và [ghi công](dataset/README.md#giấy-phép-và-ghi-công). Không hiển thị lịch sử cá nhân hoặc nhãn tương lai.
