# Hướng dẫn cho coding agent

- Đọc [README](README.md), [CONTRIBUTING](CONTRIBUTING.md) và [task](TASKS.md) liên quan. Kiểm tra `git status` trước khi sửa để tránh ghi đè thay đổi của người khác.
- Giới hạn thay đổi trong task đã nhận và test tương ứng. Dùng fixture hoặc mock cho dependency chưa triển khai.
- Tuân thủ [interface](docs/architecture.md#interface) và [giao thức thực nghiệm](docs/spec.md). Nếu phát hiện bất nhất giữa đặc tả, code và dataset, ghi rõ cách tái hiện để nhóm review trước khi thay đổi giao thức hoặc checksum.
- Chỉ chạy `select` hoặc `test` của runner khi được giao bước tương ứng. Không dùng nhãn hay điểm test để phát triển model. Không ghi cứng kết quả, bỏ test hoặc nới dung sai để qua CI.
- Chạy [kiểm tra trước PR](CONTRIBUTING.md#kiểm-tra-trước-pr), nêu phần đã xác minh và giới hạn còn lại. Không push trực tiếp lên `main` hoặc tự merge.
