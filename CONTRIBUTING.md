# Đóng góp cho dự án

## Phối hợp

- Nhận [task](TASKS.md) trên issue, ghi phạm vi và dependency. Mỗi module dùng chung có một người phụ trách. Thành viên triển khai các model dùng module đó review interface và test.
- Mỗi PR tập trung vào một task, mở từ branch riêng về `main`. Liên kết các PR phụ thuộc. Dùng fixture hoặc mock trong test khi cần làm song song.
- Thay đổi interface, dataset hoặc giao thức cần thảo luận trước với các bên sử dụng. Không gộp các thay đổi này vào PR triển khai riêng một model.

## Kiểm tra trước PR

Dùng [môi trường của dự án](README.md#chạy-thử). Đặt tên file test theo module, ví dụ `tests/test_sampling.py`. Ưu tiên ví dụ nhỏ tính được bằng tay. Khi sửa lỗi, thêm test tái hiện lỗi.

```bash
python -m pip check
sha256sum -c SHA256SUMS
python -m pytest -q tests
git diff --check
```

[CI](.github/workflows/ci.yml) chạy trên PR và khi push lên `main`. Integration test kiểm tra checksum, cách chia tập và mask trên dataset của dự án. Khi sửa pipeline, [dựng lại dataset](dataset/README.md#dựng-lại) trong `rebuild/`, kiểm tra cả hai k và giải thích thay đổi fingerprint trước khi cập nhật checksum. Test runner dùng model giả và lịch sử mô phỏng.

## Review

Trong mô tả PR, ghi task, thay đổi chính, cách chạy lại và kết quả kiểm tra. Với model, nêu công thức, chi tiết khác paper và cách kiểm tra data leakage. Reviewer kiểm tra thứ tự ID, tính đúng của phép tính, trường hợp biên và tính lặp lại. Chờ CI và review trước khi merge.

## Quản lý thực nghiệm

- Có thể chạy thử validation cho từng model. Dùng thư mục riêng, tách khỏi [đợt thực nghiệm chung](docs/architecture.md#validation-và-lựa-chọn-cấu-hình).
- Review file kế hoạch trước đợt chạy chung. Lưu output và checksum ở nơi nhóm có quyền truy cập. Ghi commit, lệnh chạy, cấu hình và vị trí lưu trong issue thực nghiệm.
- Không commit output, dữ liệu thô, token hay lịch sử cá nhân. Chỉ chia sẻ số liệu tổng hợp và ví dụ đã ẩn danh.
