# Hướng dẫn cho coding agent

- Đọc [README](README.md), [CONTRIBUTING](CONTRIBUTING.md), [TASKS](TASKS.md) và mục liên quan trong [spec](docs/spec.md), [architecture](docs/architecture.md). Kiểm tra branch và `git status` trước khi sửa.
- Giới hạn thay đổi trong phạm vi task đã nhận và test tương ứng. Dùng module chung đúng interface; dùng fixture/mock nếu dependency chưa sẵn sàng. Không sửa các phần của thành viên khác hoặc triển khai lại module chung. Khi phát hiện bất nhất, nêu cách tái hiện và đề xuất sửa có phạm vi rõ ràng.
- Tuân thủ công thức, tham số, kiểu dữ liệu, thứ tự ID/CSR và giao thức đánh giá. Không tự đổi dataset, checksum, interface, công thức hoặc kế hoạch thực nghiệm ngoài task. Model và module dùng chung chỉ nhận dữ liệu qua interface; giữ dữ liệu train chỉ đọc và trả điểm trước mask.
- Không đọc nhãn hay điểm test để phát triển hoặc chọn model. Chỉ chạy `select` và `test` của runner khi được giao bước tương ứng. Kết quả thử phải tách khỏi đợt chính. Không ghi cứng kết quả, bỏ test hoặc nới dung sai để qua CI.
- Chạy [kiểm tra trước PR](CONTRIBUTING.md#kiểm-tra-trước-pr) và nêu phần đã xác minh cùng giới hạn còn lại. Làm trên branch riêng, nộp PR theo task; không push trực tiếp lên `main`, tự review/phê duyệt thay trưởng nhóm hoặc tự merge.
