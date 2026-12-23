# BPR-MF Resources

## Knowledge

- [Paper: "BPR: Bayesian Personalized Ranking from Implicit Feedback" — Rendle et al. (2009)](https://arxiv.org/abs/1205.2618)
  Nguồn gốc của BPR-Opt, cách học xếp hạng theo cặp dương–âm và SGD lấy mẫu bootstrap. Dùng khi cần hiểu vì sao tối ưu xếp hạng thay vì dự đoán nhị phân.
- [Paper: "Adam: A Method for Stochastic Optimization" — Kingma & Ba (2015)](https://arxiv.org/abs/1412.6980)
  Định nghĩa Adam, bias correction và khuyến nghị $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$. Dùng khi kiểm tra công thức cập nhật embedding.
- [Đặc tả dự án: `docs/spec.md`](../docs/spec.md)
  Quy ước của nhóm cho BPR-MF: khởi tạo $E$, batch, sampler, loss, gradient, Adam, thứ tự RNG. Đây là nguồn chuẩn khi spec và paper khác nhau về chi tiết triển khai.
- [Kiến trúc: `docs/architecture.md`](../docs/architecture.md)
  `TrainData`, interface `fit`/`score`, vai trò của `train`, `known`, `shared/bpr.py`, `models/bpr_mf.py` và nơi lưu `weights.npy`.
- [Mã nguồn: `viwiki/shared/bpr.py`](../viwiki/shared/bpr.py), [`viwiki/shared/sampling.py`](../viwiki/shared/sampling.py), [`viwiki/models/bpr_mf.py`](../viwiki/models/bpr_mf.py)
  Skeleton cần triển khai và sampler `bpr_negatives` đã có sẵn.
- [Task list: `TASKS.md`](../TASKS.md)
  Tiêu chí nghiệm thu S3 (sampler), S4 (`bpr.py`), M3 (`bpr_mf.py`) và các test tương ứng.

## Wisdom (Communities)

- Chưa thêm cộng đồng ngoài; nhóm ưu tiên review nội bộ qua issue/PR của repo.

## Gaps

- Chưa có bài hướng dẫn tiếng Việt sẵn có cho BPR trong bối cảnh dự án này; bài học tự soạn dựa trên paper và đặc tả.
