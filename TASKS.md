# Phân công và tiến độ

Nhóm có 5 thành viên. Mỗi người phụ trách một model và phần việc liên quan trong suốt quá trình triển khai, thực nghiệm và phân tích. Trưởng nhóm thống nhất phân công trong nhóm chat và gán người phụ trách (assignee) trên [GitHub Issues](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues). Issue theo dõi tiến độ; tài liệu này quy định phạm vi và tiêu chí nghiệm thu, không cập nhật trạng thái theo từng PR.

## Nền tảng đã hoàn thành

- **Dataset (D1)** — [Dữ liệu](dataset/README.md), pipeline XML, loader, chia tập, k-core và mask đã được xây dựng.
- **Thiết kế (P1)** — [Đặc tả thuật toán](docs/spec.md), [kiến trúc và kế hoạch thực nghiệm](docs/architecture.md) đã chốt.
- **Đánh giá** — Runner, evaluator, kiểm tra cấu hình và CI đã có. Negative sampling (S3) đã triển khai và có test.

Thành viên đọc phần liên quan đến nhiệm vụ của mình và [chạy thử](README.md#chạy-thử) trước khi bắt đầu. Không cần dựng lại dataset hoặc nghiên cứu lại toàn bộ thiết kế.

## Triển khai

Cả 5 gói việc bắt đầu song song, mỗi gói có một Issue. Cột phụ thuộc chỉ xác định module cần có khi tích hợp. Trong thời gian chờ, dùng fixture hoặc mock đúng [interface](docs/architecture.md#interface).

| Gói việc | Model phụ trách | Module dùng chung và công việc bổ sung | Phụ thuộc khi tích hợp |
|---|---|---|---|
| [M1 + S2 (#7)](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues/7) | [ItemKNN](viwiki/models/itemknn.py) | [Similarity và trọng số thời gian](viwiki/shared/similarity.py) | S2 |
| [M2 + S1 (#8)](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues/8) | [ContentKNN](viwiki/models/contentknn.py) | [TF-IDF](viwiki/shared/text.py) | S1, S2 |
| [M3 + S4 (#9)](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues/9) | [BPR-MF](viwiki/models/bpr_mf.py) | [BPR trainer](viwiki/shared/bpr.py) dùng PyTorch autograd và Adam | S3, S4 |
| [M4 + S3 (#10)](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues/10) | [Linear SVM](viwiki/models/linear_svm.py) | Kiểm chứng [sampling](viwiki/shared/sampling.py) khi tích hợp. Hỗ trợ S4 chuẩn bị test loss và gradient autograd. | S1, S3 |
| [M5 (#11)](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues/11) | [LightGCN](viwiki/models/lightgcn.py) | Kiểm chứng phép lan truyền và đo chi phí thực tế | S4 |

Mỗi gói sở hữu các file model, module và test tương ứng. Người phụ trách S4 chịu trách nhiệm tích hợp test hỗ trợ từ M4. Mỗi module dùng chung chỉ có một người phụ trách chính. Nếu cần sửa module của gói khác, trao đổi với người phụ trách và trưởng nhóm.

### Module dùng chung

Ký hiệu R, T, K, X, Y và H dùng theo [đặc tả](docs/spec.md#ký-hiệu). Chữ ký hàm và kiểu dữ liệu theo [interface module dùng chung](docs/architecture.md#module-dùng-chung).

| Task | Đầu ra | Kiểm thử cần có |
|---|---|---|
| S1 | Candidate và historical → TF-IDF X, Y | Tính tay TF-IDF trên văn bản nhỏ. Kiểm tra lặp tiêu đề, unigram/bigram, ngưỡng DF, chuẩn L2, vocabulary rỗng, hàng rỗng và thứ tự cạnh. Thêm historical không được làm đổi IDF, vocabulary hay X. |
| S2 | Cosine top-n theo hàng nguồn và ma trận trọng số H | So với phép tính đặc trên mẫu nhỏ. Kiểm tra block cuối, vector hòa điểm, nguồn và đích khác số hàng, tự loại theo ID bài, giới hạn n, bán rã và cấu trúc CSR của H. R gốc không bị sửa. |
| S3 (đã có) | Mẫu âm ngoài K | Tận dụng [test hiện có](tests/test_data.py). Khi tích hợp, kiểm tra cả cặp chỉ nằm trong known, số mẫu thực lấy, tính lặp lại và trường hợp hết mẫu âm. Chỉ sửa nếu phát hiện lỗi hoặc thiếu kiểm thử. |
| S4 | Bộ ba, loss BPR và trainer dùng PyTorch autograd/Adam → embedding Z cuối | So loss và gradient tự động với phép tính tay hoặc sai phân hữu hạn trên batch có nút lặp. Kiểm tra khởi tạo theo seed, thứ tự bộ ba, L2 embedding gốc, Adam qua hai epoch, batch cuối và Z sau cập nhật; không tự viết backward hoặc Adam. |

### Model

Mọi model phải tuân theo `fit` và `score` trong [interface](docs/architecture.md#interface). Test shape, thứ tự cột, điểm hữu hạn, tính lặp lại với cùng seed và điểm nhất quán khi đổi thứ tự hoặc kích thước batch. Model chỉ nhận dữ liệu qua interface và trả điểm trước mask. Evaluator đảm nhiệm lọc, xếp hạng và tính metric.

| Task | Nghiệm thu riêng |
|---|---|
| M1 | So cosine từ số editor chung và bậc hai bài. Kiểm tra chiều nhân HS bằng ma trận láng giềng bất đối xứng, so xếp hạng khi bật/tắt bán rã. |
| M2 | Hai editor sửa cùng bài ở revision khác nhau phải dùng đúng hàng Y. So tổng cosine historical–candidate có trọng số với phép tính tay. |
| M3 | Kiểm tra lan truyền đồng nhất, offset U và điểm tính từ Z cuối. Kiểm tra model lưu embedding đúng kiểu, kích thước. |
| M4 | Dùng `LinearSVC` để học từng editor; đối chiếu kết quả với lời gọi trực tiếp trên cùng mẫu. Dùng Y cho mẫu dương, X cho mẫu âm và scoring. Kiểm tra số mẫu, trọng số lớp, kiểu vector w, thứ hạng khi bỏ intercept và cảnh báo hội tụ. |
| M5 | Đồ thị đối xứng, không self-loop. So từng tầng và trung bình các tầng với phép nhân đặc. Kiểm tra điểm cuối và gradient autograd qua phép lan truyền thưa. |

**Hoàn thành gói việc** khi code và test đạt tiêu chí tương ứng, module thật được tích hợp và PR được trưởng nhóm duyệt sau khi CI thành công. Có thể mở PR module và PR model riêng hoặc ghép cùng một PR nếu không gây cản trở người phụ thuộc. PR từng phần tham chiếu Issue; chỉ PR hoàn tất gói việc mới đóng Issue theo [quy trình](CONTRIBUTING.md#nội-dung-pr). Không đặt ngưỡng Recall/NDCG tối thiểu làm điều kiện nghiệm thu code.

## Thực nghiệm và phân tích

Theo [kế hoạch đã chốt](docs/architecture.md#kế-hoạch-thực-nghiệm). Mỗi người tiếp tục phụ trách thực nghiệm và phân tích model của mình sau khi Issue triển khai đóng. Trưởng nhóm mở Issue bổ sung cho đợt thực nghiệm hoặc phần việc chung khi phân công. Trưởng nhóm điều phối đợt chạy chính trên cùng phiên bản code, dataset và môi trường.

| Task | Đầu ra và tiêu chí nghiệm thu |
|---|---|
| V1 · Chuẩn bị | Tích hợp 5 model, tạo kế hoạch 45 cấu hình qua `check`. Đo chi phí LightGCN và kiểm tra đặc trưng văn bản trên train theo mục [trước khi chạy chung](docs/architecture.md#trước-khi-chạy-chung). Chốt ngân sách, phạm vi đối chứng và việc đánh giá thêm 5-core trước khi xem điểm. |
| V2 · Validation | Chạy đủ 9 cấu hình mỗi model trên 3-core, seed 7. Kiểm tra cùng editor, danh mục, nhãn và mask. Xuất bảng điểm, thời gian, thông tin chẩn đoán theo kế hoạch. Ghép bằng model và số cấu hình, không dựa vào vị trí trong bảng điểm. |
| H · Chốt cấu hình | Trưởng nhóm kiểm tra bảng validation, thực hiện hoặc giao chạy `select`. Lưu commit, `study.json`, `selection.json` và output gốc. |
| V3 · Đối chứng | Sau khi khóa cấu hình, chạy ba đối chứng ưu tiên và sáu lượt đổi seed nếu thuộc phạm vi đã duyệt. M2 và M4 đối chiếu phiên bản văn bản, M4 bổ sung mốc phổ biến. M3/M4/M5 phân tích độ nhạy seed. Sáu biến thể tùy chọn thực hiện khi đã duyệt ngân sách. Mã chạy biến thể được kiểm thử và lưu kết quả riêng, theo [đối chứng](docs/architecture.md#đối-chứng-trên-validation). |
| T · Test | Chỉ chạy cấu hình đã khóa, trên 3-core và thêm 5-core nếu đã đăng ký. Kiểm nhãn, mask và tính lại metric trên mẫu nhỏ. Không dùng test để điều chỉnh model, cách chọn, seed hay tham số. |
| A · Phân tích | Mỗi người giải thích ảnh hưởng của tham số, các trường hợp model làm tốt/kém, chi phí và giới hạn. Tổng hợp cả bốn metric, độ phủ và chênh lệch theo cùng editor. Phân biệt so sánh cấu hình đã chọn với đối chứng riêng một yếu tố. |

Kế hoạch chính gồm 45 lượt validation. Đợt mở rộng có 54 lượt, tối đa 60 nếu thực hiện đủ biến thể tùy chọn, chưa tính các lượt test. Runner hỗ trợ 45 lượt chính và đổi seed sau khi model được triển khai. Các đối chứng thay công thức hoặc thêm mốc phổ biến cần mã chạy riêng và phải được giao người thực hiện trước đợt chạy.

## Báo cáo và demo

- **R · Báo cáo** — Mỗi người viết phần phương pháp, quyết định triển khai và phân tích kết quả model phụ trách trong quá trình làm. Nhóm thống nhất một bản LaTeX và PDF tiếng Việt theo mẫu ACL của lớp, tối đa 9 trang chính. Bảng kết quả phải truy được về từng lần chạy. Tổng hợp cơ sở phương pháp, chiến lược đánh giá, giới hạn dataset và kết quả thực nghiệm.
- **D2 · Demo** — Có thể dựng giao diện bằng dữ liệu mô phỏng ngay trong giai đoạn triển khai. Khi hoàn thiện, dùng model và cấu hình đã khóa cùng [recommend](viwiki/evaluation.py), mask đúng kỳ và `item_ids=data.items`. Đối chiếu bài và thứ hạng với evaluator, hiển thị tiêu đề, URL và [ghi công](dataset/README.md#giấy-phép-và-ghi-công). Không hiển thị nhãn tương lai hay gắn lịch sử cá nhân với ví dụ demo.

Trưởng nhóm phân công người tích hợp, demo và tổng hợp báo cáo trong nhóm chat theo khối lượng công việc thực tế.
