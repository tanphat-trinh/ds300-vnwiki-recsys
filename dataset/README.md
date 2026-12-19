# Lịch sử chỉnh sửa Wikipedia tiếng Việt

Dataset dùng để dự đoán những bài một editor sẽ sửa lần đầu trong kỳ tới. Dữ liệu gồm **700.613 cặp editor–bài** của 32.625 editor trên 309.217 bài. Mỗi cặp chỉ tính một lần, theo lượt sửa hợp lệ đầu tiên kể từ 01/01/2022.

Dữ liệu đã có sẵn trong repo. Dùng [`load_train(k=3)`](../viwiki/data.py) cho thí nghiệm chính, `k=5` để kiểm tra độ nhạy và [`load_targets`](../viwiki/targets.py) để lấy nhãn theo kỳ.

## Chia tập và quy mô

Các mốc tính từ 00:00 UTC. Cột `pairs` đếm cặp sau lọc xóa. Hai cột cuối đếm cạnh train hoặc nhãn còn lại sau khi lọc văn bản và k-core.

| Tập | Từ | Đến trước | `pairs` | 3-core | 5-core |
|---|---|---|---:|---:|---:|
| Train | 01/01/2022 | 01/01/2026 | 545.789 | 264.422 | 155.067 |
| Validation | 01/01/2026 | 01/06/2026 | 65.170 | 13.836 | 7.905 |
| Test | 01/06/2026 | 01/12/2026 | 89.654 | 13.166 | 7.099 |

Train yêu cầu mỗi editor sửa ít nhất k bài và mỗi bài có ít nhất k editor. Chỉ giữ nhãn khi cả hai ID thuộc train và chỉ chấm editor có nhãn trong kỳ.

| k | Editor train | Bài train | Editor validation | Editor test | Cặp chỉ trong `known` |
|---|---:|---:|---:|---:|---:|
| 3 | 6.726 | 47.748 | 679 | 586 | 711 |
| 5 | 3.308 | 18.009 | 459 | 396 | 358 |

`known` gồm các cạnh train và những cặp thiếu văn bản lịch sử nhưng còn cả hai ID (cột cuối). Loại mọi cặp đã biết khi lấy mẫu âm và xếp hạng. Khi [chấm test](../docs/spec.md#chia-tập), loại thêm các cặp validation mà không cập nhật hồ sơ train.

## Nguồn

- [MediaWiki History 2026-11](https://dumps.wikimedia.org/other/mediawiki_history/2026-11/viwiki/) gồm [5 file TSV nén Bzip2](upstream.sha256) ghi sự kiện sửa, xóa và đổi tên từ 2022 đến 2026.
- [MediaWiki Content History v2 ngày 01/12/2026](https://dumps.wikimedia.org/other/mediawiki_content_history/viwiki/2026-12-01/xml/7z/) gồm [46 file XML nén 7z](xml.json) chứa wikitext theo phiên bản đã lưu (revision).

## Schema

[history.npz](history.npz) chứa cả ba kỳ. Hai mảng dùng chung thứ tự dòng, sắp theo editor rồi theo bài. Thời gian tính bằng giây Unix.

| Mảng | Kiểu và kích thước | Nội dung |
|---|---|---|
| `pairs` | `int64[700613, 4]` | `[editor_id, page_id, first_ts, revision_id]` của lượt sửa hợp lệ đầu tiên |
| `last_train` | `int64[700613]` | Thời điểm sửa hợp lệ cuối của cặp trong train, bằng 0 nếu cặp xuất hiện sau train |

Mỗi dòng trong [revisions.jsonl.gz](revisions.jsonl.gz) có dạng `[role, page_id, revision_id, timestamp, title, lead_idx]`. Hai vai trò dùng hai khóa tra cứu.

| Vai trò | Khóa từ `pairs` | Nội dung | Tiêu đề |
|---|---|---|---|
| Historical (`hist`) | `revision_id` | Bản lưu sau lần sửa đầu của cặp trong train | Lúc sửa |
| Candidate (`cand`) | `page_id` | Bản lưu cuối trước 01/01/2026 | Cuối train |

Nối [leads-0](leads-0.jsonl.gz) và [leads-1](leads-1.jsonl.gz) theo thứ tự này. Mỗi dòng là một chuỗi JSON chứa đoạn mở đầu (lead). `lead_idx` bắt đầu từ 0 và chạy liên tục qua hai file. Các file JSONL dùng UTF-8.

Trước khi lọc lại k-core, 313.125 dòng revision (265.088 `hist`, 48.037 `cand`) dùng chung 158.504 lead. Trong [TrainData](../docs/architecture.md#traindata), historical theo thứ tự cạnh CSR, candidate theo thứ tự cột bài.

### Ví dụ giả lập

Ngày 01/01/2025 lúc 00:00 UTC, editor 7 sửa bài 42 lần đầu. XML của revision 901 chứa `Cầu bắc qua [[sông Lam]] và nối hai bờ của thị trấn.` Sau đó History ghi nhận một lần đổi tên. Không có revision mới trước cuối train.

```text
pairs[i]       [7, 42, 1735689600, 901]
last_train[i]  1735689600

revisions      ["hist", 42, 901, 1735689600, "Cầu Đông", 12]
               ["cand", 42, 901, 1735689600, "Cầu Đông (Nghệ An)", 12]
leads[12]      "Cầu bắc qua sông Lam và nối hai bờ của thị trấn."
```

Hai dòng dùng chung revision và lead. Tiêu đề candidate lấy theo tên mới.

## Pipeline

1. **Lượt sửa.** [history_data.py](../scripts/history_data.py) giữ `revision/create` ở namespace 0 (bài viết) tại lúc sửa, với ba ID editor, trang và revision dương. Chỉ nhận tài khoản đăng ký thường trực. Loại tài khoản ẩn danh, tạm thời và bot tại thời điểm sửa. Loại thao tác hoàn tác theo cờ `revision_is_identity_revert` hoặc tag `mw-undo`, `mw-rollback`, `mw-manual-revert`. Lượt sửa bị hoàn tác sau đó vẫn có thể hợp lệ.
2. **Trang.** Loại mọi trang có `page/delete` trong toàn kỳ, kể cả trang đã khôi phục. Trong 2.099.019 lượt sửa hợp lệ, 125.791 lượt trên 40.485 trang bị loại. Ba sự kiện xóa thiếu ID không ghép được. Giữ bài đổi tên nếu cùng `page_id` và namespace hợp lệ.
3. **Cặp train.** Nếu nhiều lượt sửa đầu trùng timestamp, chọn revision ID nhỏ nhất. Để giảm số revision cần đọc, tính 3-core sơ bộ bằng cách lặp việc loại đồng thời editor và bài dưới ngưỡng đến khi ổn định. Tập này bao phủ cả 5-core cuối vì bỏ cạnh không làm tăng bậc.
4. **Revision.** [harvest.py](../scripts/harvest.py) yêu cầu khớp trang, revision và timestamp, kiểm tra độ dài UTF-8 và SHA-1 khi có. Candidate phải là bản cuối trước 01/01/2026 theo `(timestamp, revision_id)` trong cả hai nguồn, kể cả lượt sửa của bot, người ẩn danh và thao tác hoàn tác. Sự kiện sửa hoặc đổi tên cuối trong History phải xác định được tiêu đề và namespace 0. Không suy tên lịch sử từ tiêu đề cấp trang trong XML.
5. **Lead.** [Bộ làm sạch](../scripts/clean.py) bỏ redirect, nội dung rỗng và định dạng ngoài wikitext. [Bộ quét](../scripts/strip.cpp) bỏ template, infobox, bảng, chú thích và giữ nhãn liên kết. Sau khi dọn tham số thừa và ngoặc rỗng, bỏ đoạn dưới 10 đơn vị tách theo khoảng trắng, giữ tối đa 240 đơn vị đầu để giới hạn chi phí. Không tính tiêu đề.
6. **Danh mục.** Nếu revision thiếu, bị ẩn, sai lệch hoặc không đạt yêu cầu, bỏ cạnh với historical và bỏ bài với candidate. Không lấy bản thay thế. Tính lại từng k-core độc lập trên train rồi lọc nhãn.

## Giới hạn của dataset

- **Chọn mẫu hồi cứu.** Lọc xóa toàn kỳ dùng cả sự kiện sau train, thiên về trang tồn tại lâu. Danh mục có thể khác tập bài thực sự quan sát được ngày 01/01/2026. Dump công khai có thể thiếu revision bị ẩn.
- **Độ phủ.** Tăng k loại thêm editor ít hoạt động và bài ít người sửa. So sánh hai k cũng thay đổi tập ứng viên và nhãn. Kỳ test đã được [khảo sát sơ bộ](../docs/spec.md#chia-tập).
- **Văn bản.** Lead có thể thiếu đoạn vừa sửa, mất thông tin trong template hoặc còn markup. Đơn vị tách theo khoảng trắng không tương đương từ tiếng Việt.
- **Lịch sử trước 2022.** [lookback-mask.npz](lookback-mask.npz) chỉ dùng kiểm toán. `history_sha256` xác định bản lịch sử. Mảng `flags` kiểu `uint8` cùng thứ tự với `pairs`, cộng 1 nếu gặp cặp năm 2020 và 2 nếu gặp năm 2021. Giá trị 0 không loại trừ lượt sửa trước 2020. Để kiểm chứng, áp dụng bộ lọc lượt sửa cho [từng năm](lookback-upstream.sha256) rồi ghép theo editor và trang.

## Dựng lại

Chạy `sha256sum -c SHA256SUMS` từ thư mục gốc để kiểm tra bản có sẵn. [splits.json](splits.json) lưu thống kê và fingerprint của ID, ma trận train, thời điểm, mask và nhãn theo k.

Để dựng lại dữ liệu chính, cần [môi trường dự án](../README.md#cài-đặt), Bash, curl, g++, `libarchive.so.13`, khoảng 5,43 GB cho dump nén và chỗ cho file trung gian. Nếu snapshot hết hạn, dùng bản lưu cùng SHA-256. Kiểm chứng lookback riêng như trên.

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

[Extractor](../scripts/extract.cpp) đọc tuần tự từng file XML export-0.11. Chỉ dùng `--pack-only` với `scripts.harvest` khi đã xác minh `rebuild/clean/` và giữ nguyên nguồn, danh sách revision và bộ làm sạch. Nếu `cmp` báo khác, so từng mảng NPZ và nội dung JSONL sau giải nén để loại trừ khác biệt do thư viện nén.

## Giấy phép và ghi công

- Wikimedia Foundation cung cấp [MediaWiki History](https://dumps.wikimedia.org/other/mediawiki_history/readme.html) theo [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). ID công khai có thể nhận diện cá nhân. Chỉ chia sẻ ví dụ giả lập hoặc số liệu tổng hợp khi phân tích editor.
- Tiêu đề và đoạn trích từ [MediaWiki Content History](https://dumps.wikimedia.org/other/mediawiki_content_history/readme.html) thuộc về cộng đồng Wikipedia tiếng Việt. Dự án loại markup, rút ngắn và chuẩn hóa khoảng trắng. Khi phân phối lại, ghi nguồn, thay đổi và chia sẻ theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Dẫn đến revision bằng `https://vi.wikipedia.org/w/index.php?oldid=REVISION_ID` và lịch sử tác giả bằng `https://vi.wikipedia.org/w/index.php?curid=PAGE_ID&action=history`. Xem [điều khoản Wikimedia](https://foundation.wikimedia.org/wiki/Policy:Terms_of_Use).
