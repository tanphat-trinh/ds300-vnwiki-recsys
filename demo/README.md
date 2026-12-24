# D2 · Demo VNWiki

Nếu đã có **VNWiki-Demo.html**, mở trực tiếp bằng Chrome, Edge hoặc Firefox. Bạn có thể đổi hồ sơ, mô hình, Top 10/20 và xem bảng so sánh khi ngoại tuyến. Các liên kết Wikipedia và nguồn ảnh cần mạng. Trang dùng thứ hạng đã tính trước cho các hồ sơ có sẵn.

## Tạo bản HTML từ kết quả của nhóm

Từ thư mục gốc của repo, kích hoạt [môi trường dự án](../README.md#cài-đặt). Giải nén gói `final-test-3core.zip` của nhóm vào `results/final-test-3core/`. Thư mục này cần chứa trực tiếp `study.json`, `selection.json` và `test/k3/`. Mỗi thư mục mô hình cần `checksums.json`, `summary.json`, `maps.npz`, `rankings.csv.gz` và thêm `weights.npy` với BPR-MF và LightGCN.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c SHA256SUMS
python -m demo.build results/final-test-3core
```

Mở **dist/VNWiki-Demo.html**. Có thể sao chép tệp này sang máy trình chiếu. `demo/index.html` là mẫu để đóng gói. Thư mục `dist/` và kết quả chạy được giữ ngoài Git theo [quy định của nhóm](../CONTRIBUTING.md#quản-lý-thực-nghiệm).

## Kiểm tra thứ hạng

- Script đối chiếu cấu hình đã khóa, checksum, thứ tự ID, số hồ sơ và 20 vị trí cho từng hồ sơ. Bài trùng, bài đã sửa, điểm không hữu hạn và thứ tự phá hòa sai đều làm dừng quá trình xuất.
- ItemKNN được fit trên tập huấn luyện. BPR-MF và LightGCN nạp embedding cuối đã lưu. Cả ba gọi `recommend()` với `item_ids=train.items` và mask loại các bài đã sửa trong train hoặc validation. Script so từng bài theo thứ hạng với evaluator.
- Mặc định ContentKNN và LinearSVM dùng bảng xếp hạng đã kiểm tra của evaluator. Để fit lại hai mô hình văn bản và đối chiếu `recommend()` cho cả năm mô hình, chạy `python -m demo.build results/final-test-3core --verify-text`. Bước này tốn thêm thời gian. Không cần chạy lại validation hoặc chọn cấu hình.
- Bảng điểm lấy bốn độ đo tổng hợp từ `summary.json` của từng mô hình. Đổi số bài hiển thị không thay đổi điểm đánh giá.

## Dữ liệu và ghi công

Mỗi lần tạo HTML, script xáo trộn thứ tự hồ sơ giống nhau cho năm mô hình. Số hồ sơ chỉ có ý nghĩa trong bản HTML đó. Trang không chứa ID biên tập viên, lịch sử sửa bài, nhãn tương lai hay trọng số mô hình. Giữ bản có dữ liệu trong nhóm.

[Tiêu đề và trích đoạn](../dataset/README.md#giấy-phép-và-ghi-công) thuộc cộng đồng Wikipedia tiếng Việt, theo CC BY-SA 4.0. Nhấn tiêu đề để mở phiên bản dùng trong dữ liệu. Chọn **Nguồn và ghi công** để xem lịch sử tác giả. Hình Hồ Gươm được tạo bằng AI.

Ảnh thu nhỏ là tùy chọn. Để thêm ảnh có quyền sử dụng, thêm `--photos results/photos` vào lệnh tạo HTML. Đặt ảnh PNG tên `<page_id>.png` và `credits.json` trong thư mục đó. Mỗi khóa là page ID dạng chuỗi, mỗi giá trị gồm `credit` (ghi công và giấy phép) và `source` (URL HTTPS). Nếu thiếu ảnh, trang hiển thị tiêu đề và trích đoạn.
