# Hướng dẫn cho coding agent

- Đọc [README](README.md), [CONTRIBUTING](CONTRIBUTING.md) và [task](TASKS.md) liên quan. Kiểm tra `git status` trước khi sửa. Dùng checkout hiện tại, chỉ tạo worktree khi được yêu cầu.
- Chỉ làm task được giao và test tương ứng. Giữ phần việc của thành viên khác, kể cả các hàm còn `NotImplementedError`.
- Tuân thủ [interface](docs/architecture.md#interface) và [giao thức thực nghiệm](docs/spec.md). Không tự thay dataset, checksum, evaluator hoặc kế hoạch của nhóm. Báo mâu thuẫn kèm cách tái hiện.
- Chỉ chạy `select` hoặc `test` của runner khi được giao bước tương ứng. Không dùng nhãn hay điểm test để phát triển model. Không ghi cứng kết quả, bỏ test hoặc nới dung sai để qua CI.
- Chạy [kiểm tra trước PR](CONTRIBUTING.md#kiểm-tra-trước-pr), nêu phần đã xác minh và giới hạn còn lại. Không push trực tiếp lên `main` hoặc tự merge.
