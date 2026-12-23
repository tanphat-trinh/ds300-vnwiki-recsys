# Mission: Hiểu sâu BPR-MF trong dự án DS300

## Why
Thuận Phát phụ trách phần BPR-MF của đồ án gợi ý bài viết cho editor Wikipedia tiếng Việt: cần triển khai đúng trainer dùng chung `viwiki/shared/bpr.py` và model `viwiki/models/bpr_mf.py`, giải thích được toán phía sau cho nhóm, và tránh các lỗi tinh vi về gradient, sampling, offset và regularization.

## Success looks like
- Viết được `loss_grad` đúng công thức, khớp sai phân hữu hạn kể cả khi một nút lặp trong batch.
- Viết được `train_bpr` với một RNG duy nhất: khởi tạo, xáo trộn cạnh, lấy mẫu âm, Adam; trả `Z` cuối.
- Viết được `BPRMF.fit` / `score` đúng interface, lưu `self.emb` và trả điểm từ tích vô hướng có offset `U`.
- Giải thích được vì sao dùng cặp dương–âm, vì sao phạt L2 trên `E` gốc theo từng lần xuất hiện, và cách `P` đối xứng tham gia backprop.

## Constraints
- Chỉ cần hiểu sâu phần BPR (S4 + M3); các model ItemKNN, ContentKNN, LinearSVM, LightGCN chỉ cần biết chúng nằm ở đâu và liên quan thế nào.
- Học bằng tiếng Việt, ưu tiên công thức, mô phỏng tương tác và chỉ rõ vị trí code trong repo.
- Không sửa code model trong buổi học này; mục tiêu là hiểu.

## Out of scope
- Cài đặt chi tiết ItemKNN, ContentKNN, LinearSVM.
- Lan truyền đồ thị của LightGCN (chỉ dùng chung trainer BPR).
- Chạy thí nghiệm validation/test hoặc chọn cấu hình.
