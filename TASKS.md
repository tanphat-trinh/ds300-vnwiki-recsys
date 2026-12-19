# Backlog nghiên cứu

Nhóm có thể triển khai song song 5 model. Mỗi task có một người phụ trách chính và một reviewer, ghi trên issue theo [quy ước đóng góp](CONTRIBUTING.md). Các ký hiệu R, T, K, X, Y và H theo [đặc tả](docs/spec.md#ký-hiệu).

## Dữ liệu và phương pháp

| Task | Phụ thuộc | Đầu vào và tiêu chí nghiệm thu |
|---|---|---|
| D1. Kiểm tra dataset | — | Từ [dataset](dataset/README.md), kiểm tra checksum, mốc thời gian và số editor, bài, nhãn. Xác nhận mỗi cặp editor–bài chỉ thuộc một tập. Đối chiếu ID, timestamp, tiêu đề, hai k-core và mask. Phân tích thiên lệch do lọc xóa toàn kỳ và giới hạn lookback. |
| P1. Thiết kế so sánh | D1 | Đọc các paper trong [đặc tả](docs/spec.md). Với từng giả thuyết, xác định yếu tố cần thay đổi và các tham số giữ cố định. Ghi seed, ngân sách mỗi model và phạm vi phân tích trước khi chạy. |

## Triển khai

Các task S và M bắt đầu sau P1. Cột phụ thuộc ghi thêm điều kiện để tích hợp. Có thể test S4 với bộ ba cố định và M5 với đồ thị nhỏ trong lúc chờ dependency.

### Module dùng chung

| Task | Phụ thuộc | Phạm vi và đầu ra | Unit test |
|---|---|---|---|
| S1 · [text.py](viwiki/shared/text.py) | — | Candidate và historical → [TF-IDF](docs/spec.md#tf-idf) X, Y | Tạo 5 bài, trong đó 2 bài có chung một bigram. Kiểm tra lặp tiêu đề, bigram, hai ngưỡng DF, hàng rỗng và thứ tự bài. Tính tay TF, IDF và chuẩn L2. Thêm historical không đổi vocabulary hay X. Kiểm tra thứ tự cạnh của Y. |
| S2 · [similarity.py](viwiki/shared/similarity.py) | — | Vector nguồn, đích, cột tự loại và n → S hoặc C theo block. R, T, `days` → [trọng số H](docs/spec.md#itemknn-và-contentknn) | So cosine với ma trận đặc. Kiểm tra block cuối, nguồn và đích khác số hàng, cùng trang khác revision, vector trùng, giới hạn n, chu kỳ bán rã và R không bị sửa. |
| S3 · [sampling.py](viwiki/shared/sampling.py) | — | Kiểm chứng sampler có sẵn với R, K và RNG → chỉ số bài âm cho [SVM](docs/spec.md#linear-svm) và [BPR](docs/spec.md#batch-và-negative-sampling) | Mẫu âm nằm ngoài K, kể cả khi K có nhiều cặp hơn R. Với SVM, kiểm tra mức sàn, phần bù nhỏ, mẫu không lặp và tính độc lập với thứ tự editor. Với BPR, kiểm tra editor lặp và hàng gần đầy. Cả hai phải báo lỗi khi hết mẫu âm. |
| S4 · [bpr.py](viwiki/shared/bpr.py) | S3 | R, K, toán tử P và cấu hình → [loss, gradient](docs/spec.md#loss-và-gradient) và embedding Z cuối | So gradient với sai phân hữu hạn trên batch có nút lặp. Kiểm tra khởi tạo theo seed, thứ tự bộ ba, Adam qua hai epoch, batch cuối và Z sau cập nhật. |

### Model

Mỗi model tuân theo [`fit` và `score`](docs/architecture.md#interface). Kiểm tra shape, thứ tự cột, điểm hữu hạn và tính lặp lại với cùng cấu hình và seed. Sau một lần `fit`, điểm của mỗi editor phải nhất quán khi đổi thứ tự hay kích thước batch của `score`.

| Task | Phụ thuộc | Đầu vào và cách tính điểm | Nghiệm thu riêng |
|---|---|---|---|
| M1 · [ItemKNN](viwiki/models/itemknn.py) | S2 | R, T → [cosine theo editor](docs/spec.md#itemknn-và-contentknn) → HS | Tính tay cosine từ số editor chung và bậc của hai bài. Kiểm tra chiều nhân bằng S bất đối xứng. |
| M2 · [ContentKNN](viwiki/models/contentknn.py) | S1, S2 | Y, X → [cosine theo cạnh](docs/spec.md#itemknn-và-contentknn) → tổng hàng C theo trọng số H | Hai editor sửa cùng bài ở hai revision khác nhau phải dùng đúng hàng Y. So tổng có trọng số với phép tính tay. |
| M3 · [BPR-MF](viwiki/models/bpr_mf.py) | S4 | R → [P đồng nhất](docs/spec.md#bpr-mf-và-lightgcn) → tích vô hướng | Kiểm tra offset U và tính lại điểm từ Z. |
| M4 · [Linear SVM](viwiki/models/linear_svm.py) | S1, S3 | Y dương, X âm, R và K → [classifier theo editor](docs/spec.md#linear-svm) → Xw | So với `LinearSVC` trên cùng mẫu. Chấm trên X, không dùng candidate thay cho historical dương. Kiểm tra trọng số lớp, kiểu dữ liệu của w, thứ hạng khi bỏ intercept và cảnh báo hội tụ. |
| M5 · [LightGCN](viwiki/models/lightgcn.py) | S4 | R → [lan truyền trên đồ thị](docs/spec.md#bpr-mf-và-lightgcn) → tích vô hướng | Kiểm tra đối xứng, không có self-loop. So từng tầng với phép nhân ma trận đặc. |

## Thực nghiệm và phân tích

Thực hiện theo [quy trình của runner](docs/architecture.md#kế-hoạch-thực-nghiệm).

| Task | Phụ thuộc | Đầu ra và tiêu chí nghiệm thu |
|---|---|---|
| V1. Lập kế hoạch | P1, M1–M5 | Một commit tích hợp và một kế hoạch JSON qua `check`. Review phạm vi tìm kiếm, thứ tự ưu tiên khi hòa và chi phí của từng model. |
| V2. Validation | V1 | Chạy đủ danh sách trên k=3. Lưu từng lượt, xuất CSV, kiểm tra cùng tập editor và nhãn. Phân tích ảnh hưởng của tham số trên validation. |
| H. Chốt cấu hình | V2 | Chạy `select`. Reviewer kiểm tra lựa chọn của từng model từ bảng validation. Lưu `study.json`, `selection.json` và mã commit trước khi mở test. |
| T. Test | H | Đánh giá cấu hình đã chốt trên k=3. Nếu P1 có phân tích độ nhạy, chạy thêm k=5. Kiểm tra số nhãn, mask, thứ hạng và tính lại [metric](docs/spec.md#đánh-giá) trên mẫu nhỏ. |
| A. Phân tích | T | Ghép kết quả theo editor trong cùng tập. Báo cáo bốn metric, chênh lệch theo editor, độ phủ, chi phí và trường hợp thất bại. Phân biệt kết quả của từng cấu hình đã chọn với tác động của [riêng một yếu tố](docs/spec.md#batch-và-negative-sampling). |

## Báo cáo và demo

- **R · Báo cáo ACL**, sau A. Nộp LaTeX và PDF tiếng Việt, hai cột theo mẫu của lớp, tối đa 9 trang chính. Mỗi bảng truy được về lần chạy. Phân tích [giới hạn của dataset](dataset/README.md#giới-hạn-của-dataset) và [phạm vi diễn giải kết quả test](docs/spec.md#chia-tập).
- **D2 · Demo**, sau A. Dùng [`recommend`](viwiki/evaluation.py) với mask đúng kỳ và `item_ids=data.items`. Đối chiếu ID và hạng với evaluator. Hiển thị tiêu đề, URL và [ghi công](dataset/README.md#giấy-phép-và-ghi-công). Không hiển thị lịch sử cá nhân hoặc nhãn tương lai.
