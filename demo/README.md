# D2 · Demo VNWiki

Nếu đã có **VNWiki-Demo.html**, mở trực tiếp bằng Chrome, Edge hoặc Firefox. Bạn có thể đổi hồ sơ, mô hình, Top 10/20 và xem bảng so sánh khi ngoại tuyến. Các liên kết Wikipedia và nguồn ảnh cần mạng. Có hai chế độ.

- **Tự chọn bài** cho phép nhập tên không dấu hoặc thử một chủ đề. Chọn 1–5 bài. Thêm hoặc bỏ một bài để xem thứ hạng thay đổi. Nhấn **Vì sao gợi ý?** để xem đóng góp của từng bài. So sánh hai mô hình để tìm bài chung.
- **Hồ sơ mẫu** dùng thứ hạng đã tính trước của năm mô hình. Bảng NDCG và Recall áp dụng cho lần đánh giá trên các hồ sơ này.

### Cách xếp hạng khi tự chọn bài

Danh sách đầu vào gồm 2.500 bài có nhiều biên tập viên trong train nhất, hòa thì ưu tiên page ID nhỏ. Láng giềng được tính trên cả danh mục 3-core. ItemKNN dùng các hàng của ma trận tương đồng giữa các bài theo người sửa. ContentKNN dùng [TF-IDF](../viwiki/shared/text.py) của bản chụp ứng viên làm văn bản cho bài đã chọn vì hồ sơ giả lập không có phiên bản lịch sử. Hai mô hình dùng số láng giềng của cấu hình đã khóa.

Trình duyệt coi các bài được chọn là các lượt sửa cùng thời điểm với trọng số bằng 1. Điểm của bài ứng viên là tổng cosine từ các hàng đã chọn. Loại các bài đầu vào, giữ các bài có điểm dương, sắp giảm dần theo điểm rồi tăng theo page ID. Do đó có thể có ít hơn K kết quả. Đây là tình huống tương tác riêng, không đưa vào số liệu kiểm tra.

## Tạo bản HTML từ kết quả của nhóm

Từ thư mục gốc của repo, kích hoạt [môi trường dự án](../README.md#cài-đặt). Giải nén gói `final-test-3core.zip` của nhóm vào `results/final-test-3core/`. Thư mục này cần chứa trực tiếp `study.json`, `selection.json` và `test/k3/`. Mỗi thư mục mô hình cần `checksums.json`, `summary.json`, `maps.npz`, `rankings.csv.gz` và thêm `weights.npy` với BPR-MF và LightGCN.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS
python -m demo.build results/final-test-3core
```

Mở **dist/VNWiki-Demo.html**. Có thể sao chép tệp này sang máy trình chiếu. `demo/index.html` là mẫu để đóng gói. Thư mục `dist/` và kết quả chạy được giữ ngoài Git theo [quy định của nhóm](../CONTRIBUTING.md#quản-lý-thực-nghiệm).

## Kiểm tra thứ hạng trên hồ sơ mẫu

- Script đối chiếu cấu hình đã khóa, checksum, thứ tự ID, số hồ sơ và 20 vị trí cho từng hồ sơ. Bài trùng, bài đã sửa, điểm không hữu hạn và thứ tự phá hòa sai đều làm dừng quá trình xuất.
- ItemKNN được fit trên tập huấn luyện. BPR-MF và LightGCN nạp embedding cuối đã lưu. Cả ba gọi `recommend()` với `item_ids=train.items` và mask loại các bài đã sửa trong train hoặc validation. Script so từng bài theo thứ hạng với evaluator.
- Mặc định ContentKNN và LinearSVM dùng bảng xếp hạng đã kiểm tra của evaluator. Để fit lại hai mô hình văn bản và đối chiếu `recommend()` cho cả năm mô hình, chạy `python -m demo.build results/final-test-3core --verify-text`. Bước này tốn thêm thời gian. Không cần chạy lại validation hoặc chọn cấu hình.
- Bảng điểm lấy bốn độ đo tổng hợp từ `summary.json` của từng mô hình. Đổi số bài hiển thị không thay đổi điểm đánh giá.

## Dữ liệu và ghi công

Mỗi lần tạo HTML, script xáo trộn thứ tự hồ sơ giống nhau cho năm mô hình. Số hồ sơ chỉ có ý nghĩa trong bản HTML đó. Trang không chứa ID biên tập viên, lịch sử sửa bài, nhãn tương lai hay embedding cá nhân. Giữ bản có dữ liệu trong nhóm.

[Tiêu đề và trích đoạn](../dataset/README.md#giấy-phép-và-ghi-công) thuộc cộng đồng Wikipedia tiếng Việt, theo CC BY-SA 4.0. Nhấn tiêu đề để mở bài hiện hành bằng page ID. Chọn **Nguồn và ghi công** để xem phiên bản đã dùng và lịch sử tác giả. Trích đoạn có thể khác nội dung hiện nay. Hình Hồ Gươm được tạo bằng AI.

Khi bật **Tải ảnh từ Wikipedia**, trình duyệt gửi page ID của các bài đang hiển thị và chưa có ảnh cục bộ đến [PageImages](https://www.mediawiki.org/wiki/Extension:PageImages). Không gửi số hồ sơ, nội dung ô tìm kiếm hay lịch sử chỉnh sửa. Nhấn ảnh để xem trang nguồn. Nếu bài thiếu ảnh hoặc mạng bị gián đoạn, ô ảnh dùng chữ cái đầu. Tắt tùy chọn để chỉ dùng ảnh cục bộ.

Để đóng gói thêm ảnh có quyền sử dụng, thêm `--photos results/photos` vào lệnh tạo HTML. Đặt ảnh `<page_id>.png` hoặc `<page_id>.jpeg` cùng `credits.json` trong thư mục đó. Mỗi khóa là page ID dạng chuỗi, mỗi giá trị gồm `credit` (tác giả và giấy phép), `source` (URL HTTPS), `format` (`png` mặc định hoặc `jpeg`) và `license` (URL HTTPS nếu có). Ảnh và dữ liệu thực nghiệm được giữ ngoài repo.
