# Dataset Wikipedia tiếng Việt

Dataset gồm lịch sử chỉnh sửa (`history.npz`) và văn bản bài viết (`articles.jsonl.gz`), ghép theo ID trang. Cả hai file đã được xử lý và có [checksum](../SHA256SUMS) trong repo.

Sau khi [cài đặt](../README.md#cài-đặt), dùng [`load_train`](../viwiki/data.py) để lấy dữ liệu cho model. [`load_targets`](../viwiki/targets.py) dựng nhãn và mask theo [kỳ đánh giá](../docs/spec.md#chia-tập).

## Nguồn dữ liệu

- **[MediaWiki History](https://dumps.wikimedia.org/other/mediawiki_history/readme.html)** của Wikimedia Foundation. Dùng 5 file TSV nén Bzip2 cho các năm 2022–2026 từ [snapshot viwiki tháng 11/2026](https://dumps.wikimedia.org/other/mediawiki_history/2026-11/viwiki/). Wikimedia dựng lại lịch sử từ dữ liệu MediaWiki. Pipeline chia tập theo thời điểm xảy ra sự kiện.
- **[Wikipedia Monthly](https://huggingface.co/datasets/omarkamali/wikipedia-monthly/blob/155cc6a7906ee0cfa0e4f80ad5dd77630e29720c/README.md)** của Omar Kamali và Omneity Labs. Bản `20251201/vi/train` gồm 260 file Parquet, tổng cộng 883.879.968 byte. Mỗi bản ghi có ID trang, tiêu đề, văn bản và URL, không có revision ID cho từng đoạn trích.

[Danh mục file](corpus-source.json), [ngày cập nhật](corpus-dates.json) và [kết quả đối chiếu](corpus-archive-evidence.json) xác nhận đường dẫn, kích thước và SHA-256 LFS khớp [cây Git ngày 03/12/2025](https://huggingface.co/datasets/omarkamali/wikipedia-monthly/tree/4448d8b62e2e1dc49143c28058bc449fb044ef94/20251201/vi/train). Bản văn bản có trước khi kết thúc train nên có thể thiếu bài mới trong tháng 12/2025.

## Pipeline

1. [Lọc sự kiện](../scripts/history_data.py). Kiểm tra 78 cột và mã `viwiki`. Giữ `revision/create` ở namespace 0 tại thời điểm sửa, tài khoản đăng ký thường trực, ID editor, trang và revision dương. Loại tài khoản ẩn danh, tạm thời và tài khoản có dấu hiệu bot tại thời điểm sửa.
2. Loại thao tác hoàn tác theo cờ `revision_is_identity_revert` hoặc tag `mw-undo`, `mw-rollback`, `mw-manual-revert`. Vẫn giữ lượt sửa hợp lệ nếu sau đó có người hoàn tác. Việc lọc lượt sửa chỉ dựa vào thông tin tại thời điểm xảy ra sự kiện.
3. Dừng nếu trùng revision ID. Sắp theo editor, trang, thời gian và revision ID tăng dần. Giữ lượt đầu của mỗi cặp và ghi riêng thời điểm sửa cuối trong train.
4. [Ghép văn bản](../scripts/harvest.py). Tính 3-core trên train được 52.172 bài. Bỏ 345 bài đổi tên, bị xóa hoặc khôi phục trong tháng 12/2025 để hạn chế ghép sai phiên bản. Quét 1.296.685 bản ghi, ghép theo `page_id`.
5. Giữ bài có tiêu đề và ít nhất 10 đơn vị tách theo khoảng trắng bằng `str.split()`. Loại bài nếu đơn vị đầu sau `casefold()` là `#redirect` hoặc `#đổi`. Lấy tối đa 240 đơn vị đầu, nối bằng một khoảng trắng. Còn 48.481 bài.
6. Lọc cạnh train theo các bài có văn bản, sau đó tính lại k-core. Mỗi vòng loại đồng thời editor sửa dưới k bài và bài có dưới k editor. Lặp đến khi tập cạnh ổn định.

### Giới hạn của dataset

- **k-core.** Mỗi editor và mỗi bài còn lại đều có ít nhất k tương tác phân biệt. Đổi lại, các editor ít hoạt động và bài ít người sửa dễ bị loại. Bộ văn bản đã lọc từ 3-core nên dùng k=3 làm tập chính. k=5 kiểm tra độ nhạy với ngưỡng cao hơn, đồng thời thay đổi cả editor, nhãn và ứng viên. Muốn khảo sát k thấp hơn 3 phải dựng lại danh mục văn bản.
- **Độ dài văn bản.** Ngưỡng 10 loại đoạn quá ngắn, trần 240 giới hạn lượng văn bản mỗi bài. Đây là quy ước khi trích văn bản. Cách lọc này có thể bỏ sót bài ngắn hợp lệ và thông tin ở cuối bài. Đơn vị đếm không tương đương từ tiếng Việt hay token của TF-IDF.
- **Lookback.** “Lần đầu” tính từ 01/01/2022. Để kiểm tra ảnh hưởng của lịch sử bị cắt, [lookback-mask.npz](lookback-mask.npz) đánh dấu cặp từng xuất hiện trong [hai năm liền trước (2020–2021)](lookback-upstream.sha256) theo cùng điều kiện lọc lượt sửa. Cờ 0 không loại trừ khả năng đã sửa trước 2020. Không dùng cờ để train, sửa nhãn hay lọc ứng viên.

## Schema

[history.npz](history.npz) chứa ba mảng `int64`. Thời gian tính bằng giây Unix, UTC.

| Mảng | Shape | Nội dung |
|---|---|---|
| `pairs` | `(768461, 4)` | `[user_id, page_id, first_ts, revision_id]` của lượt sửa hợp lệ đầu tiên trong khoảng quan sát |
| `last_train` | `(768461,)` | Cùng thứ tự với `pairs`. Thời điểm sửa cuối trong train, bằng 0 nếu cặp chưa xuất hiện trong train |
| `december_changes` | `(2527174,)` | ID trang có biến động trong tháng 12/2025 trước khi lọc theo danh mục |

[articles.jsonl.gz](articles.jsonl.gz) chứa các dòng JSON UTF-8 dạng `[page_id, title, lead, url]`, sắp tăng theo ID trang. `page_id` là số nguyên, các trường còn lại là chuỗi. Dùng `data.docs[i]` để lấy bài ở cột i sau khi lọc.

Trong `lookback-mask.npz`, `history_sha256` xác định bản lịch sử. Mảng `flags` kiểu `uint8` theo thứ tự `pairs`. Với mỗi cặp trùng cả `user_id` và `page_id`, bật bit giá trị 1 cho năm 2020, 2 cho năm 2021, được 3 nếu xuất hiện cả hai năm. Để kiểm chứng cờ, đối chiếu checksum hai file năm 2020 và 2021, áp dụng bước 1–2 của pipeline trong từng năm rồi ghép theo cặp ID. Không dùng trực tiếp `parse()` vì hàm này bỏ sự kiện trước 2022. Bước đối chiếu này chưa có script riêng.

## Thống kê

Từ 24.171.794 dòng thô, pipeline giữ 2.099.019 lượt sửa, tạo 768.461 cặp của 38.072 editor và 349.702 bài. Trước khi lọc theo danh mục, train có 604.578 cặp, validation có 69.275 cặp mới và test có 94.608 cặp mới.

| k | Editor train | Bài train | Cặp train | Validation (nhãn / số editor) | Test (nhãn / số editor) |
|---|---:|---:|---:|---:|---:|
| 3 | 6.781 | 48.419 | 267.199 | 13.706 / 680 | 13.157 / 588 |
| 5 | 3.319 | 18.113 | 155.837 | 7.881 / 462 | 7.140 / 399 |

[splits.json](splits.json) lưu số lượng và SHA-256 của mảng ID và ma trận từng tập. [Integration test](../tests/test_integration.py) băm các mảng theo thứ tự C, little-endian. Với CSR, ghép byte của `indptr`, `indices` và `data` theo thứ tự này.

## Dựng lại dataset

Chỉ cần bước này khi kiểm chứng pipeline từ dữ liệu thô. Chạy từ gốc repo trong môi trường đã cài đặt. Năm file lịch sử và 260 file văn bản chiếm khoảng 1,82 GB, chưa tính hai năm lookback. Nếu snapshot không còn công khai, cần bản lưu khớp checksum.

### Lịch sử

Đặt 5 file từ Wikimedia theo tên trong [upstream.sha256](upstream.sha256) vào `rebuild/raw/`. Kiểm tra SHA-256 trước khi chạy.

```bash
(
  set -e
  mkdir -p rebuild/dataset
  manifest="$PWD/dataset/upstream.sha256"
  (cd rebuild/raw && sha256sum -c "$manifest")
  python -m scripts.history_data rebuild/raw
  python - <<'PY'
import numpy as np
with np.load("dataset/history.npz") as a, np.load("rebuild/dataset/history.npz") as b:
    assert set(a.files) == set(b.files)
    for key in a.files:
        np.testing.assert_array_equal(a[key], b[key], strict=True)
PY
)
```

### Văn bản

Sau khi lịch sử khớp, dùng `curl` và kết nối tới Hugging Face để tải, kiểm tra ngày và trích văn bản. So từng dòng sau khi giải nén vì header gzip có thể khác.

```bash
(
  set -e
  python -m scripts.fetch_corpus rebuild/corpus
  python -m scripts.verify_corpus_date
  python -m scripts.verify_historical_tree rebuild/corpus --evidence rebuild/tree.json
  python -m scripts.harvest rebuild/corpus
  python - <<'PY'
import gzip
with gzip.open("dataset/articles.jsonl.gz") as a, gzip.open("rebuild/dataset/articles.jsonl.gz") as b:
    assert all(x == y for x, y in zip(a, b, strict=True))
PY
)
```

## Giấy phép và ghi công

- Wikimedia Foundation cung cấp MediaWiki History theo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). ID công khai có thể nhận diện cá nhân. Chỉ chia sẻ ví dụ giả lập hoặc số liệu tổng hợp.
- Tiêu đề và đoạn trích thuộc về những người đóng góp Wikipedia tiếng Việt. Omar Kamali và Omneity Labs chuyển wikitext sang văn bản thuần. Dự án rút gọn và chuẩn hóa khoảng trắng. Khi phân phối lại, giữ URL từng bài, ghi nguồn, phiên bản và các thay đổi, chia sẻ bản phái sinh theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Tra tác giả tại `https://vi.wikipedia.org/w/index.php?curid=PAGE_ID&action=history`. Xem [điều khoản Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
