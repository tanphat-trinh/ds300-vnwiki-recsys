# Đóng góp cho dự án

## Phối hợp

- Nhận việc theo [TASKS.md](TASKS.md#triển-khai). Trưởng nhóm thống nhất phân công trong nhóm chat và gán assignee trên [GitHub Issues](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/issues). Mỗi Issue theo dõi một gói việc; cập nhật trở ngại, dependency và tiến độ ở đó khi cần.
- Các thành viên triển khai song song. Mỗi module dùng chung có một người phụ trách chính. Dùng fixture hoặc mock khi dependency chưa hoàn thành, rồi kiểm tra lại với module thật.
- Sửa các file thuộc nhiệm vụ và test tương ứng. Khi cần thay đổi phần của người khác, interface, dataset hoặc giao thức, trao đổi trước với người phụ trách và trưởng nhóm. Thành viên có thể trao đổi và góp ý kỹ thuật. Chỉ trưởng nhóm `@tanphat-trinh` quyết định nghiệm thu PR và merge.

## Làm việc trên GitHub

1. Đọc Issue đã được giao, lấy bản `main` mới nhất và tạo branch cho task (ví dụ `feat/m1-itemknn`). Kiểm tra `git status` trước khi sửa.
2. Triển khai và kiểm thử phần việc. Commit thay đổi có liên quan, không ghi đè công việc của người khác.
3. Push branch lên GitHub, mở PR về `main` và tham chiếu Issue theo mục dưới. Gắn liên kết PR phụ thuộc nếu có. Khi `main` được cập nhật, đồng bộ branch và kiểm thử lại.
4. Trưởng nhóm review theo tiêu chí nghiệm thu, yêu cầu chỉnh sửa nếu cần và merge sau khi CI đạt.

Hai [ruleset của repo](https://github.com/tanphat-trinh/ds300-vnwiki-recsys/rules) áp dụng trên nhánh `main`. Không push trực tiếp, force push, xóa `main` hoặc tự merge PR. GitHub yêu cầu PR cập nhật với `main`, vượt qua check `protocol` và chỉ cho Admin merge.

## Kiểm tra trước PR

Dùng [môi trường của dự án](README.md#chạy-thử). Ưu tiên test nhỏ có thể tính tay và đặt tên theo module, ví dụ `tests/test_itemknn.py`. Khi sửa lỗi, thêm test tái hiện.

```bash
python -m pip check
sha256sum -c SHA256SUMS
python -m pytest -q tests
git diff --check
```

[CI](.github/workflows/ci.yml) chạy các kiểm tra nền tảng và test trên PR. Nếu chưa có dependency để thử toàn bộ model hoặc không thể kiểm tra một phần ở máy local, ghi rõ giới hạn trong PR. CI chạy thành công không thay thế việc kiểm chứng công thức, thứ tự ID và kết quả tích hợp.

## Nội dung PR

- **Phạm vi** — Mã task, Issue, file thay đổi và dependency liên quan.
- **Thiết kế** — Cách triển khai, căn cứ đặc tả, các sai khác cần review nếu có.
- **Kiểm thử** — Lệnh chạy, kết quả, trường hợp biên và phần chưa kiểm chứng.

Trưởng nhóm kiểm tra kết quả và góp ý trực tiếp trên PR. Cập nhật cùng branch khi sửa theo góp ý.

- PR từng phần ghi `Refs #7` (thay bằng số Issue tương ứng). Issue vẫn mở nếu chưa đạt toàn bộ tiêu chí.
- PR hoàn tất gói việc ghi `Closes #7` trong mô tả để GitHub tự đóng Issue khi merge vào `main`. Chỉ dùng sau khi các dependency thật đã được tích hợp và kiểm thử.
- Trưởng nhóm xác nhận hoàn thành, đóng thủ công nếu không có PR cuối phù hợp và mở lại nếu phát hiện lỗi chưa nghiệm thu. Không cần cập nhật trạng thái trong `TASKS.md`.

## Quản lý thực nghiệm

- Thực nghiệm thử dùng thư mục output riêng. Đợt chạy chung dùng [kế hoạch đã duyệt](docs/architecture.md#kế-hoạch-thực-nghiệm) trên cùng commit, dataset và môi trường, do trưởng nhóm điều phối.
- Lưu plan, commit, lệnh, cấu hình, môi trường và output kèm checksum để nhóm đối chiếu. Nếu chạy tiếp hoặc chuyển máy, tuân thủ kiểm tra context của runner. Không trộn kết quả từ các đợt khác nhau. Chỉ người được giao thực hiện bước khóa cấu hình và chạy test.
- Không commit output thực nghiệm, dữ liệu thô, credential hoặc lịch sử cá nhân. Chia sẻ số liệu tổng hợp, ví dụ đã ẩn danh và đường dẫn lưu kết quả qua nhóm chat.
