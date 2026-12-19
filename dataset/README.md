# Dataset Wikipedia tiếng Việt

Dùng [load_train](../viwiki/data.py) để lấy dữ liệu train và [load_targets](../viwiki/targets.py) để dựng nhãn. Dataset đã xử lý có sẵn trong repo. Chỉ cần tải dump khi dựng lại dữ liệu.

## Nguồn

- [MediaWiki History 2026-11](https://dumps.wikimedia.org/other/mediawiki_history/2026-11/viwiki/) cung cấp sự kiện, ID và trạng thái trang theo thời gian. Dùng [5 file TSV](upstream.sha256) từ 2022 đến 2026.
- [MediaWiki Content History v2 ngày 01/12/2026](https://dumps.wikimedia.org/other/mediawiki_content_history/viwiki/2026-12-01/xml/7z/) cung cấp wikitext theo revision. [Manifest](xml.json) ghi kích thước và SHA-256 của 46 file XML nén 7z.

## Pipeline

1. [Lọc sự kiện](../scripts/history_data.py) từ 01/01/2022 đến trước 01/12/2026 UTC. Giữ `revision/create` ở namespace 0 tại thời điểm sửa, tài khoản đăng ký thường trực, ID editor, trang và revision dương. Loại bot tại thời điểm sửa, tài khoản ẩn danh, tạm thời và các thao tác hoàn tác theo cờ `revision_is_identity_revert` hoặc tag `mw-undo`, `mw-rollback`, `mw-manual-revert`. Một lượt sửa bị người khác hoàn tác sau đó vẫn có thể hợp lệ.
2. Loại mọi trang có `page/delete` trong toàn kỳ, kể cả trang được khôi phục. Ba sự kiện xóa thiếu ID không thể ghép theo trang. Không loại trang chỉ vì đổi tên. Từ 2.099.019 lượt sửa đủ điều kiện, bước này loại 125.791 lượt trên 40.485 trang.
3. Sắp theo editor, trang, timestamp và revision ID tăng dần. Giữ lần đầu mỗi cặp để [chia tập](../docs/spec.md#chia-tập), đồng thời lưu thời điểm sửa cuối trong train. Tính 3-core sơ bộ trên train để giới hạn số revision cần đọc. Mọi 5-core sau lọc đều nằm trong tập này vì việc bỏ cạnh không thể làm tăng bậc.
4. [Trích hai loại văn bản](../scripts/harvest.py) trước 01/01/2026 UTC. **Historical** dùng đúng revision và tiêu đề tại lần sửa hợp lệ đầu tiên của cặp. **Candidate** dùng revision cuối theo cặp `(timestamp, revision_id)` trên toàn lịch sử trang, kể cả lượt sửa của bot, ẩn danh và hoàn tác. Lấy tiêu đề và namespace từ sự kiện sửa hoặc đổi tên cuối trước cutoff. Chỉ nhận trang thuộc namespace 0, có tiêu đề xác định. Không dùng tiêu đề cấp page trong XML để suy ra tên lịch sử.
5. Đối chiếu page ID, revision ID, timestamp, độ dài UTF-8 và SHA-1 khi có. Kiểm tra riêng revision cuối trong XML. Nếu thiếu, lệch trang, bị ẩn hoặc không đạt điều kiện văn bản thì bỏ cạnh với historical, bỏ bài với candidate. Không thay revision khác.
6. [Làm sạch](../scripts/clean.py) bằng [bộ quét markup lồng nhau](../scripts/strip.cpp). Loại redirect, template, infobox, bảng, chú thích, dòng tham số sót và ngoặc rỗng. Giữ nhãn liên kết thông thường. Tách bằng `str.split()`, yêu cầu ít nhất 10 đơn vị và lấy tối đa 240 đơn vị đầu trước khi ghép tiêu đề.
7. [Lọc lại k-core](../viwiki/data.py) cho từng k. Mỗi vòng bỏ đồng thời editor và bài có bậc dưới k cho đến khi ổn định. Chỉ giữ nhãn có cả hai ID thuộc train. Cặp train mất historical nhưng còn cả hai ID được giữ trong [known](../docs/architecture.md#traindata).

## Schema

[history.npz](history.npz) có 700.613 cặp sau lọc xóa, gồm 545.789 train, 65.170 validation và 89.654 test trước lọc danh mục. Thời gian tính bằng giây Unix. Các file JSONL dùng UTF-8.

| Dữ liệu | Nội dung |
|---|---|
| `pairs` | Ma trận int64 gồm editor ID, page ID, thời điểm đầu, revision ID đầu |
| `last_train` | Mảng int64 theo thứ tự `pairs`, bằng 0 nếu cặp chưa xuất hiện trong train |
| [revisions.jsonl.gz](revisions.jsonl.gz) | Mỗi dòng gồm vai trò (`hist` hoặc `cand`), page ID, revision ID, timestamp revision, tiêu đề theo vai trò và chỉ số lead |
| [leads-0](leads-0.jsonl.gz), [leads-1](leads-1.jsonl.gz) | Nối theo thứ tự 0 rồi 1, đánh chỉ số từ 0. Mỗi dòng là một chuỗi JSON. 313.125 ánh xạ dùng chung 158.504 lead phân biệt trước khi lọc lại k-core |

Ghép historical theo revision ID đầu và kiểm tra trang cùng timestamp. Ghép candidate theo page ID. Một revision có thể dùng chung lead nhưng mang hai tiêu đề nếu bài đã đổi tên.

## Thống kê

[Số liệu và fingerprint](splits.json) sau khi lọc. Cột cuối đếm cặp chỉ dùng để loại ứng viên và mẫu âm.

| k | Editor | Bài | Cặp train | Validation editor / nhãn | Test editor / nhãn | Chỉ trong known |
|---|---:|---:|---:|---:|---:|---:|
| 3 | 6.726 | 47.748 | 264.422 | 679 / 13.836 | 586 / 13.166 | 711 |
| 5 | 3.308 | 18.009 | 155.067 | 459 / 7.905 | 396 / 7.099 | 358 |

## Giới hạn của dataset

- **Danh mục hồi cứu.** Nghiên cứu chỉ xét các trang không ghi nhận sự kiện xóa trong toàn kỳ. Quy tắc này dùng cả sự kiện sau cutoff, gây thiên lệch về các trang tồn tại lâu. Không diễn giải kết quả như mô phỏng chính xác danh mục có thể biết ngày 01/01/2026. Dump công khai cũng có thể thiếu revision đã bị ẩn.
- **K-core.** Ngưỡng tối thiểu giảm số lịch sử quá ngắn nhưng loại nhiều editor ít hoạt động và bài ít người sửa. k=3 là tập chính. k=5 kiểm tra độ nhạy trên tập editor, bài và nhãn khác.
- **Nội dung.** Historical là văn bản sau khi lưu, có thể khác nội dung editor nhìn thấy trước khi sửa. Ngưỡng 10 giảm đoạn quá ngắn, trần 240 giới hạn chi phí. Lead có thể thiếu đoạn vừa sửa, mất thông tin trong template hoặc còn dấu markup. Các đơn vị này không tương đương từ tiếng Việt.
- **Lookback.** Lần đầu chỉ tính từ năm 2022. [lookback-mask.npz](lookback-mask.npz) dùng để kiểm toán, không đưa vào model hay mask đánh giá. `history_sha256` xác định bản lịch sử. `flags` kiểu uint8 theo thứ tự `pairs`, bật bit 1 cho cặp từng xuất hiện năm 2020, bit 2 cho năm 2021. Cờ 0 không loại trừ tương tác trước đó. Để kiểm chứng, áp dụng điều kiện lọc lượt sửa ở bước 1 trong [từng năm tương ứng](lookback-upstream.sha256) rồi ghép theo cặp ID.

## Dựng lại

Chạy từ thư mục gốc trong [môi trường dự án](../README.md#cài-đặt), cần curl, g++, libarchive.so.13 và khoảng 5,43 GB cho dump nén, cộng thêm dung lượng cho file trung gian. Nếu Wikimedia không còn lưu snapshot, dùng bản lưu có cùng checksum. Không đổi ngày dump.

```bash
set -eu
python -m scripts.fetch_corpus rebuild/raw
python -m scripts.history_data rebuild/raw
g++ -O3 -std=c++17 scripts/extract.cpp -l:libarchive.so.13 -o rebuild/extract
g++ -O3 -std=c++17 -shared -fPIC scripts/strip.cpp -o rebuild/strip.so
python -m scripts.harvest rebuild/raw
python -m scripts.splits
for file in history.npz leads-{0,1}.jsonl.gz revisions.jsonl.gz splits.json; do
  cmp "dataset/$file" "rebuild/dataset/$file"
done
```

[Extractor](../scripts/extract.cpp) đọc tuần tự từng shard theo layout XML export-0.11, chỉ ghi các revision cần dùng và metadata cuối trang. Có thể thêm `--pack-only` vào lệnh harvest khi đã xác minh toàn bộ `rebuild/clean/` và không đổi nguồn, yêu cầu revision hay bộ làm sạch. Lookback là kiểm toán riêng. Khi khác phiên bản thư viện nén, đối chiếu từng mảng NPZ và nội dung giải nén trước khi kết luận dữ liệu khác.

## Giấy phép và ghi công

- Wikimedia Foundation cung cấp [MediaWiki History](https://dumps.wikimedia.org/other/mediawiki_history/readme.html) theo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). ID công khai có thể nhận diện cá nhân. Chỉ chia sẻ ví dụ giả lập hoặc số liệu tổng hợp khi phân tích editor.
- Tiêu đề và đoạn trích từ [MediaWiki Content History](https://dumps.wikimedia.org/other/mediawiki_content_history/readme.html) thuộc về cộng đồng Wikipedia tiếng Việt. Dự án loại markup, rút ngắn và chuẩn hóa khoảng trắng. Khi phân phối lại, ghi nguồn, thay đổi và chia sẻ theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Dẫn đến revision bằng `https://vi.wikipedia.org/w/index.php?oldid=REVISION_ID` và lịch sử tác giả bằng `https://vi.wikipedia.org/w/index.php?curid=PAGE_ID&action=history`. Xem [điều khoản Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
