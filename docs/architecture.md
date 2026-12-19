# Kiến trúc và thực nghiệm

## TrainData

[`load_train(k)`](../viwiki/data.py) dựng [`TrainData`](../viwiki/api.py) cho U editor và I bài. Chỉ số nội bộ bắt đầu từ 0. Mỗi k có ánh xạ riêng. Khi so sánh giữa hai tập, ghép theo ID gốc.

| Trường | Kiểu và ý nghĩa |
|---|---|
| `users`, `items` | Mảng ID gốc tăng dần, shape `(U,)` và `(I,)` |
| `train` | R, CSR `float32[U, I]`. Mỗi cặp trong train có giá trị 1 |
| `last` | T, CSR `int64[U, I]`. Thời điểm sửa cuối trong train, tính bằng giây Unix |
| `historical` | Một Article cho mỗi phần tử trong `train.data`, cùng thứ tự CSR |
| `candidates` | Một Article cho mỗi cột, theo thứ tự `items` |
| `known` | K, CSR nhị phân cùng shape với R, gồm cả cặp đã sửa bị loại do thiếu historical |

R và T có cùng `indptr` và `indices`. Các mảng chỉ đọc. Sao chép trước khi đổi trọng số. Với `a, b = train.indptr[u:u+2]`, các văn bản dương của editor u là `historical[a:b]`. Cạnh e thuộc đoạn này trỏ đến bài `candidates[train.indices[e]]`. Hai văn bản có cùng page ID nhưng có thể khác revision và tiêu đề.

`Article` lưu `page_id, revision_id, timestamp, title, lead` và cung cấp thuộc tính `url` theo revision. Dùng R cho cạnh dương và đồ thị, K cho negative sampling và mask. Không lấy offset của K để truy cập historical.

## Interface

Mỗi class trong [`MODELS`](../viwiki/models/__init__.py) khởi tạo không cần tham số và tuân theo [`Recommender`](../viwiki/api.py).

- `fit(self, data, config)` nhận `TrainData` và dict chứa tham số của một cấu hình cùng `seed`, trả `self`. BPR-MF và LightGCN lưu embedding cuối vào `self.emb` kiểu `float32[U+I, dim]`.
- `score(self, user_indices)` nhận mảng một chiều gồm B chỉ số editor, trả mảng NumPy số thực hữu hạn `(B, I)`. Ví dụ, với đầu vào `[7, 2]`, ô `[0, 3]` là điểm của `users[7]` cho `items[3]`. Giữ đủ I cột, kể cả bài đã sửa.

[`history.npz`](../dataset/README.md#schema) chứa cả ba kỳ. Loader lọc các cặp train trước khi dựng danh mục. Để tránh leakage, `models/` và `shared/` chỉ dùng đầu vào qua interface. Không đọc file, gọi loader, truy cập mạng hoặc lấy nhãn từ evaluator, kể cả khi SVM train trong `score`.

Sau `fit`, [runner](../viwiki/run.py) gọi [`load_targets`](../viwiki/targets.py). `truth` chứa nhãn, `exclude` đánh dấu cặp phải loại theo [kỳ đánh giá](spec.md#chia-tập). [Evaluator](../viwiki/evaluation.py) chấm theo batch 16 editor, áp dụng mask rồi xếp hạng. Kích thước batch này độc lập với `batch_size` của BPR.

### Module dùng chung

| Module | Interface |
|---|---|
| [text](../viwiki/shared/text.py) | `tfidf(data)` trả X theo cột bài và Y theo cạnh CSR, cùng vocabulary |
| [similarity](../viwiki/shared/similarity.py) | `neighbors(source, target, source_items, n, block_size=...)` trả CSR từ nguồn đến ứng viên. `source_items` là cột bài cần bỏ ở từng hàng nguồn. `history_weights(data, days)` trả H cùng cấu trúc với R |
| [sampling](../viwiki/shared/sampling.py) | `bpr_negatives(rng, users, known)` và `svm_negatives(train, known, user_idx, neg_ratio=..., seed=...)` trả chỉ số bài nội bộ |
| [bpr](../viwiki/shared/bpr.py) | `train_bpr(train, known, propagate, ...)` gọi sampler trước khi cộng offset U. `loss_grad` nhận các chỉ số nút đã cộng offset |

## Kế hoạch thực nghiệm

Trước khi chạy, ghi câu hỏi, lý do chọn khoảng tham số, số cấu hình và ngân sách tính toán trong issue hoặc PR. Tạo file JSON với một `seed` nguyên từ 0 đến $2^{32}-1$ và `models`. Mỗi model có danh sách các cấu hình **tường minh** theo [schema](spec.md#tham-số). Không khai báo seed riêng cho từng cấu hình.

Ví dụ `plan.json` để kiểm tra hai cấu hình ItemKNN chỉ khác nhau ở số láng giềng.

```json
{
  "seed": 7,
  "models": {
    "ItemKNN": [
      {"n": 10, "days": 0},
      {"n": 25, "days": 0}
    ]
  }
}
```

```bash
python -m viwiki.run check plan.json
```

`check` chạy ngay cả khi chưa triển khai model. Lệnh báo lỗi nếu thiếu hoặc thừa tham số, sai kiểu, giá trị ngoài miền hay cấu hình trùng. Để kiểm tra một module trong lúc phát triển, có thể dùng kế hoạch chỉ gồm model đó.

## Validation và lựa chọn cấu hình

Sau khi tích hợp, thống nhất một `plan.json` đủ 5 model, một commit và một thư mục output mới. Mỗi cấu hình gọi `fit` riêng. Khi khảo sát `epochs`, tính ngân sách theo tổng số epoch của các lượt. Chạy từ [môi trường chuẩn](../README.md#chạy-thử).

```bash
out=results/study
python -m viwiki.run validate plan.json --output "$out"
python -m viwiki.run compare --output "$out" > "$out/validation.csv"
```

- `validate` chạy theo thứ tự từng danh sách, đánh số từ 1. Thêm `--model ItemKNN` để chỉ chạy một model. Chạy lại cùng lệnh sẽ bỏ qua các lượt đã hoàn tất và còn nguyên checksum.
- `compare` xuất CSV các lượt validation hợp lệ, báo lượt còn thiếu qua stderr. Kiểm tra độ phủ (`n_labels / total_pairs`), thời gian và các metric phụ. File CSV phục vụ phân tích. Runner đọc trực tiếp kết quả từng lượt khi chọn cấu hình.
- Nếu đổi kế hoạch, code trong `viwiki/`, dataset hoặc môi trường đã ghi, dùng thư mục mới. Không ghép điểm từ các phiên bản khác nhau.

Sau khi review bảng validation, chạy

```bash
python -m viwiki.run select --output "$out"
```

`select` yêu cầu đầy đủ các lượt đã đăng ký của cả 5 model. Runner chọn NDCG@10 validation cao nhất cho từng model. Nếu bằng điểm, ưu tiên cấu hình đứng trước trong kế hoạch. `selection.json` lưu lựa chọn cùng hash của kế hoạch và bằng chứng validation. Từ đây runner chặn validation mới trong cùng thư mục và không ghi đè lựa chọn.

## Test

Runner kiểm tra lựa chọn đã chốt, mã nguồn, dataset, môi trường và các file validation trước khi dựng nhãn test. Lệnh test không nhận tham số model hoặc file kế hoạch khác.

```bash
python -m viwiki.run test --output "$out"
```

Nếu đã đăng ký phân tích độ nhạy, chạy thêm `python -m viwiki.run test --output "$out" --k 5`. Cả hai lượt đều train lại từ đầu trên train tương ứng. Chạy lại chỉ tiếp tục các model chưa hoàn tất.

Khóa chỉ có hiệu lực trong thư mục thực nghiệm. Nhóm lưu mã commit, kế hoạch và lựa chọn đã review trước khi chạy test. Tuân thủ [quy tắc sử dụng kết quả test](spec.md#tham-số) cho cả các lần chạy ở thư mục khác.

## Output

Mặc định runner ghi vào `results/`. `study.json` lưu kế hoạch, mã giao thức, phiên bản Python và thư viện, hash của mã nguồn, `requirements.txt` và [manifest dataset](../SHA256SUMS).

Mỗi lượt nằm trong `validation/<model>/<số thứ tự>/` hoặc `test/k<k>/<model>/`.

| File | Nội dung |
|---|---|
| `summary.json` | Cấu hình, kỳ, k, metric, số editor, bài, nhãn, tổng cặp mới, thời gian fit và đánh giá |
| `maps.npz` | Hai mảng `users` và `items` |
| `by_editor.csv.gz` | `user_idx` và bốn metric |
| `rankings.csv.gz` | `user_idx`, `item_idx`, `rank` từ 1 và `score` |
| `weights.npy` | Chỉ BPR-MF và LightGCN. Embedding cuối để tính lại điểm |
| `checksums.json` | SHA-256 của các file trên |

So sánh thời gian chạy bằng `fit_seconds + evaluation_seconds`. Khoảng thứ hai gồm dựng nhãn, tính điểm, xếp hạng và tính metric. Với Linear SVM, bước tính điểm bao gồm cả train classifier. Hai khoảng này không tính thời gian nạp `TrainData` và ghi file.
