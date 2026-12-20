# Kiến trúc và thực nghiệm

Mỗi model trả điểm cho toàn bộ danh mục. [Evaluator](../viwiki/evaluation.py) loại bài đã sửa, xếp hạng và tính metric. Cách [tách tính điểm khỏi xếp hạng](https://github.com/lenskit/lkpy/blob/main/docs/guide/pipeline.rst) giúp cả năm model và demo dùng chung quy tắc chọn bài.

- **Triển khai** · [Dữ liệu đầu vào](#traindata) → [Interface](#interface) → [Module dùng chung](#module-dùng-chung) → [Kiểm thử](#kiểm-thử-và-tích-hợp)
- **Thực nghiệm** · [Kế hoạch](#kế-hoạch-thực-nghiệm) → [Validation và lựa chọn](#validation-và-lựa-chọn-cấu-hình) → [Đối chứng](#đối-chứng-trên-validation) → [Test](#test) → [Báo cáo](#báo-cáo-kết-quả)

## Luồng dữ liệu

[Runner](../viwiki/run.py) điều phối từng lượt theo thứ tự sau.

| Bước | Đầu vào và đầu ra |
|---|---|
| 1. [`load_train(k)`](../viwiki/data.py) | Đọc [dataset](../dataset/README.md#schema), lọc cặp train, ghép văn bản và dựng k-core → `TrainData` |
| 2. `model.fit(data, config)` | Khởi tạo model mới cho từng cấu hình, chuẩn bị đặc trưng và học từ train |
| 3. [`load_targets(data, final=...)`](../viwiki/targets.py) | Chiếu nhãn lên danh mục train → `truth`, mask `exclude` và số cặp trước khi chiếu `total_pairs` |
| 4. `evaluate(...)` | Gọi `score` theo batch tối đa 16 editor có nhãn, áp dụng `exclude` rồi đối chiếu top 20 với `truth` → thứ hạng, metric từng editor và trung bình |
| 5. Ghi [output](#output) | Lưu kết quả cùng ánh xạ ID và checksum của từng lượt |

`history.npz` chứa cả ba kỳ. `models/` và `shared/` chỉ dùng dữ liệu truyền qua interface. Không đọc file, gọi loader, truy cập mạng hay lấy nhãn từ evaluator. Ràng buộc này áp dụng cả khi Linear SVM học classifier trong `score`.

`final=False` lấy nhãn validation, `final=True` lấy nhãn test. Cả `truth` và `exclude` là CSR nhị phân cùng shape với `train` và không giao nhau. [Quy tắc mask theo kỳ](spec.md#chia-tập) do `targets.py` xử lý.

Khi làm demo, gọi `recommend(model, user_indices, known=mask, item_ids=data.items, k=...)` với mask đúng kỳ. Hàm này dùng chung bước xếp hạng với `evaluate` và không cần nhãn. Tham số `k` ở đây là độ dài danh sách.

## TrainData

Một **cạnh** là một cặp editor–bài dùng để học. Trong ma trận thưa CSR, các cạnh của cùng editor nằm liền nhau. Vì thế có thể lấy văn bản theo vị trí cạnh mà không phải lưu một bảng văn bản cho mọi cặp có thể có.

[`TrainData` và `Article`](../viwiki/api.py) dùng các [ký hiệu trong đặc tả](spec.md#ký-hiệu). Mỗi k-core có ánh xạ riêng. Chỉ số nội bộ bắt đầu từ 0, **cột 0 là một bài thật**.

| Trường | Kiểu | Ý nghĩa |
|---|---|---|
| `users`, `items` | `int64[U]`, `int64[I]` | ID gốc tăng dần |
| `train` | CSR `float32[U, I]` | $R$, cạnh dương cho cả năm model |
| `last` | CSR `int64[U, I]` | $T$, giây Unix, cùng `indptr` và `indices` với $R$ |
| `known` | CSR `float32[U, I]` | $K$, dùng cho negative sampling và loại bài đã sửa |
| `historical` | Tuple gồm $M$ `Article` | Bản lưu sau lượt sửa đầu, theo vị trí trong `train.data` |
| `candidates` | Tuple gồm $I$ `Article` | Bản lưu cuối trước cutoff, theo thứ tự `items` |

Mỗi `Article` có `page_id, revision_id, timestamp, title, lead` và thuộc tính `url` trỏ đến revision. Để lấy đúng hai văn bản cho một cạnh của editor `u`, dùng vị trí trong CSR của `train`.

```python
R = data.train
a, b = R.indptr[u:u+2]
for e in range(a, b):
    i = R.indices[e]
    hist, cand = data.historical[e], data.candidates[i]
    assert hist.page_id == cand.page_id == data.items[i]
    assert hist.timestamp <= data.last.data[e]
```

**Ví dụ.** An sửa bài A ở revision 10 rồi sửa lại ở revision 12. Bình lưu revision 15, bản cuối của A trước cutoff. Với cạnh An–A, `historical` lấy bản 10, `last` lấy thời điểm bản 12 và `candidates` lấy bản 15. Nếu An còn sửa B nhưng bản đầu thiếu văn bản hợp lệ và cả hai ID vẫn được giữ, An–B chỉ nằm trong `known`. Cặp này không được học, lấy làm mẫu âm hay gợi ý lại.

Ở [3-core](../dataset/README.md#chia-tập-và-quy-mô) có 711 cặp chỉ trong `known`. Không dùng vị trí của cạnh trong `known` để tra văn bản. Runner dùng lại `TrainData` giữa các cấu hình. Các mảng chỉ đọc. Khi tạo $H$, sao chép $R$ và giữ nguyên vị trí từng cạnh, kể cả khi trọng số làm tròn về 0.

## Interface

Mỗi class trong [`MODELS`](../viwiki/models/__init__.py) khởi tạo không cần tham số và tuân theo [`Recommender`](../viwiki/api.py).

- `fit(data, config) -> self` nhận `TrainData` và dict gồm đúng tham số của model cùng `seed` do runner thêm vào.
- `score(user_indices)` nhận mảng một chiều gồm `B` chỉ số editor, trả mảng NumPy số thực hữu hạn shape `(B, I)` trước mask. Với đầu vào `[7, 2]`, ô `[0, 3]` là điểm của `users[7]` cho `items[3]`. Điểm của từng editor phải nhất quán khi đổi thứ tự hoặc kích thước batch.

### Module dùng chung

[Negative sampling](../viwiki/shared/sampling.py) đã có sẵn. TF-IDF, similarity, BPR trainer và năm model đang ở mức skeleton. Dùng [tiêu chí từng task](../TASKS.md#triển-khai) để review đầu ra trước khi ghép module.

| Module | Interface và nơi sử dụng |
|---|---|
| S1 · [text](../viwiki/shared/text.py) | `tfidf(data) -> X, Y`. ContentKNN và Linear SVM nhận hai CSR `float32` shape `(I, F)` và `(M, F)` với $F$ đặc trưng, chỉ số cột tăng dần trong mỗi hàng. |
| S2 · [similarity](../viwiki/shared/similarity.py) | `neighbors(source, target, source_items, n, block_size=...)` trả CSR từ hàng nguồn đến bài đích. `history_weights(data, days)` trả $H$ cùng cấu trúc CSR với $R$. Dùng cho cả hai KNN. |
| S3 · [sampling](../viwiki/shared/sampling.py) | `bpr_negatives(rng, users, known)` và `svm_negatives(train, known, user_idx, neg_ratio=..., seed=...)` trả chỉ số bài cục bộ. |
| S4 · [bpr](../viwiki/shared/bpr.py) | `train_bpr(train, known, propagate, ...)` trả $Z$. `batch_loss(ego, propagate, u, i, j, reg)` nhận tensor dense `float32` và tensor chỉ số `int64` đã cộng offset cho bài, trả tensor loss vô hướng còn liên kết autograd. |

**Hai KNN.** [ItemKNN](../viwiki/models/itemknn.py) truyền `(V, V, np.arange(I))` cho ba đối số đầu của `neighbors`. [ContentKNN](../viwiki/models/contentknn.py) truyền `(Y, X, R.indices)`. Các hàng đầu vào đã chuẩn hóa L2 hoặc bằng 0. Dùng [`sparse-dot-topn`](https://github.com/ing-bank/sparse_dot_topn) để tính [láng giềng](spec.md#itemknn-và-contentknn) theo block hàng nguồn.

1. Chuẩn bị `right = target.T.tocsr()` một lần. Với mỗi block, gọi `sp_matmul_topn(block, right, top_n=min(n+1, I), sort=True, n_threads=1)`. Lấy dư một vị trí để có thể loại bài nguồn.
2. Với hàng nguồn có chỉ số toàn cục `a`, bỏ cột `source_items[a]` và các giá trị không dương. Lấy tối đa `n` phần tử còn lại theo cosine giảm dần rồi chỉ số cột tăng dần. Ghép các block theo thứ tự nguồn.

Khi nhiều cột hòa ở ngưỡng `n+1`, thư viện có thể chỉ trả về một phần trong số đó. Quy tắc ưu tiên cột nhỏ chỉ áp dụng trên tập trả về. Giữ nguyên phiên bản thư viện và thứ tự CSR. [Evaluator](spec.md#đánh-giá) xử lý hòa trên toàn bộ ứng viên ở bước xếp hạng cuối.

**[LinearSVM](../viwiki/models/linear_svm.py).** `fit` chuẩn bị $R,K,X,Y$. `score` học [classifier](spec.md#linear-svm) cho từng editor trong batch. Sampler khởi tạo `np.random.default_rng(np.random.SeedSequence([seed, int(user_idx)]))` và rút mẫu từ phần bù đã sắp tăng dần. Mẫu của mỗi editor độc lập với thứ tự gọi `score`.

**[BPR-MF](../viwiki/models/bpr_mf.py) và [LightGCN](../viwiki/models/lightgcn.py).** Model cung cấp `propagate: Callable[[torch.Tensor], torch.Tensor]`, đồng nhất hoặc lan truyền trên đồ thị của $R$. Giữ input/output của trainer là SciPy CSR và NumPy. Trong trainer, dùng PyTorch CPU, tensor embedding dense `float32` có gradient, chỉ số `int64`; giữ RNG NumPy cho khởi tạo, shuffle và sampler như [đặc tả](spec.md#bpr-mf-và-lightgcn). Tính loss và gọi autograd/Adam theo batch. Không chuyển tensor sang NumPy, `detach` hoặc ngắt gradient trong phép lan truyền khi học.

LightGCN dựng $B$ một lần từ $R$, chuyển thành tensor CSR `float32` cố định không yêu cầu gradient, dùng [`torch.sparse.mm`](https://docs.pytorch.org/docs/stable/generated/torch.sparse.mm.html) để nhân với embedding dense ở từng tầng. BPR-MF dùng phép đồng nhất. Sau bước Adam cuối, tính lại $Z$ trong `torch.no_grad()` rồi chuyển về NumPy `float32[U+I, dim]`. Hai model lưu vào `self.emb` và tính `self.emb[user_indices] @ self.emb[U:].T`. `batch_size` của trainer độc lập với batch của evaluator.

### Chi phí

Ước tính từ [kích thước 3-core](../dataset/splits.json), một ma trận đặc `float32` cần **8,49 GiB** cho $I\times I$, **47,03 GiB** cho $M\times I$, nhưng chỉ **2,91 MiB** cho batch điểm $16\times I$. Các số này chưa tính bộ nhớ tạm.

- **KNN.** Giữ CSR tối đa $In$ hoặc $Mn$ phần tử. Chia block giới hạn bộ nhớ tạm. Chi phí nhân vẫn phụ thuộc vào số editor hoặc n-gram chung. Chỉ chuyển kết quả của batch cần chấm sang dạng đặc.
- **Văn bản.** Giữ $X,Y$ thưa. Có thể transform historical theo block với vocabulary và IDF đã fit. `max_features` chỉ giới hạn số cột sau khi đếm n-gram trên candidate. SVM chỉ cần giữ trọng số của các editor đang chấm.
- **BPR.** Adam cập nhật toàn bảng $(U+I)\times d$ mỗi batch. LightGCN cần thêm $L$ phép nhân CSR với ma trận đặc cho mỗi chiều truyền xuôi và ngược. Ma trận $B$ của đồ thị có $2M$ phần tử khác 0. Autograd có thể giữ tensor trung gian cần thiết cho backward; đo RAM thực tế thay vì coi chi phí bộ nhớ bằng bản backward tự viết. Cộng tích lũy các tầng, tránh dựng lũy thừa hoặc bản dense của $B$.

### Kiểm thử và tích hợp

Có thể phát triển song song với fixture nhỏ. Dùng $X,Y$ tính tay để kiểm tra hai model văn bản, bộ ba cố định để kiểm loss và gradient autograd của S4 bằng phép tính tay hoặc sai phân hữu hạn và ma trận kề nhỏ để đối chiếu từng tầng LightGCN. Khi ghép module, kiểm tra lại thứ tự cạnh, offset bài, chỉ số lặp, batch cuối và điểm trước mask theo [tiêu chí nghiệm thu](../TASKS.md#triển-khai).

[Integration test](../tests/test_integration.py) kiểm fingerprint dữ liệu và mask của cả hai k. [Test evaluator](../tests/test_evaluation.py) kiểm thứ hạng và metric. [Test runner](../tests/test_run.py) dùng model giả trên dữ liệu mô phỏng. Mỗi model cần test riêng cho công thức tính điểm và tính độc lập với batch.

## Kế hoạch thực nghiệm

**Chọn cấu hình bằng 45 lượt validation trên 3-core**, chín lượt mỗi model, seed 7. Dùng lại các lượt này để phân tích từng tham số theo [đặc tả](spec.md#tham-số). Đợt mở rộng gồm ba đối chứng và sáu lượt đổi seed, tổng 54. Nếu làm cả sáu đối chứng tùy chọn thì tổng là 60. Các số này chưa tính kiểm thử, đo tốc độ và năm lượt test cho mỗi k.

### Tạo kế hoạch chính

Chạy trong [môi trường dự án](../README.md#chạy-thử) từ thư mục gốc. Đoạn sau tạo `plan.json` mới và kiểm tra được ngay khi model còn là skeleton. Nếu file đã tồn tại, Python báo lỗi và giữ nguyên file cũ.

```bash
python - <<'PY'
import json

knn = [{"n": n, "days": h} for h in (0, 180, 730) for n in (40, 20, 80)]
svm = [{"C": c, "neg_ratio": r} for r in (8, 2, 16) for c in (1, 0.1, 10)]

base = dict(dim=64, epochs=30, lr=0.001, reg=0.0001, batch_size=2048)
changes = [{}, {"epochs": 10}, {"epochs": 90}, {"dim": 32},
           {"reg": 1e-5}, {"reg": 1e-3}, {"lr": 0.003}]
mf = changes + [{"lr": 0.0003}, {"batch_size": 4096}]
gcn = changes + [{"layers": 1}, {"layers": 3}]
models = {
    "ItemKNN": knn,
    "ContentKNN": knn,
    "LinearSVM": svm,
    "BPR-MF": [base | delta for delta in mf],
    "LightGCN": [base | {"layers": 2} | delta for delta in gcn],
}
with open("plan.json", "x", encoding="utf-8") as f:
    print(json.dumps({"seed": 7, "models": models}, indent=2), file=f)
PY
python -m viwiki.run check plan.json
```

Kết quả mong đợi là năm tên model, mỗi tên có số đếm 9. [`check`](../viwiki/plan.py) kiểm seed nguyên 32 bit không dấu, tên, khóa, kiểu, miền giá trị và cấu hình trùng. Nó cho phép kế hoạch con và không kiểm tra tài nguyên hay chất lượng mô hình.

**Số cấu hình** là vị trí trong danh sách của từng model, bắt đầu từ 1. Đây là cột `candidate` trong CSV. Vì `compare` sắp xếp theo điểm trong từng model, hãy tra bằng cặp `(model, candidate)`. Ví dụ, `(LinearSVM, 4)` luôn là `C=1, neg_ratio=2` dù đứng cuối bảng điểm.

| Model | Số 1–3 | Số 4–6 | Số 7–9 |
|---|---|---|---|
| Hai KNN | `days=0` | `days=180` | `days=730` |
| LinearSVM | `neg_ratio=8` | `neg_ratio=2` | `neg_ratio=16` |
| BPR-MF | Mốc, 10 rồi 90 epoch | 32 chiều, `reg=1e-5` rồi `1e-3` | `lr=0.003`, `lr=0.0003`, batch 4.096 |
| LightGCN | Như BPR-MF, 2 tầng | Như BPR-MF, 2 tầng | `lr=0.003`, 1 tầng, 3 tầng |

Trong mỗi nhóm ba cấu hình, KNN duyệt `n` theo 40, 20, 80 và SVM duyệt `C` theo 1, 0.1, 10. Với BPR-MF và LightGCN, mỗi cấu hình sau số 1 chỉ thay một trường so với mốc số 1.

### Trước khi chạy chung

1. Tích hợp các module trên một commit. Chạy [kiểm tra trước PR](../CONTRIBUTING.md#kiểm-tra-trước-pr). Chốt kế hoạch, danh sách đối chứng, thời gian và RAM có thể dùng, cùng quyết định có chấm thêm 5-core hay không trước khi xem điểm.
2. Đo chi phí trên train. Với LightGCN, chạy một epoch khởi động và đo hai epoch tiếp theo ở cấu hình mốc. Ghi giây mỗi bước và RAM đỉnh. Chín cấu hình BPR-MF cần 38.350 bước Adam, LightGCN cần 40.300 bước, tương ứng 161.200 phép nhân đồ thị khi học và 18 phép nhân để tính lại embedding sau bước cập nhật cuối. Chi phí mỗi bước còn phụ thuộc số chiều và số tầng.
3. Kiểm tra đặc trưng trước khi dùng nhãn. Đếm hàng rỗng của $X,Y$, editor mất toàn bộ tín hiệu văn bản và số phần tử khác 0. Nếu cần xác định bộ lọc gây mất tín hiệu, lần lượt bỏ từng giới hạn DF hoặc số chiều trên train rồi đối chiếu các số đếm, thời gian và RAM. Giữ nguyên cấu hình TF-IDF chung khi chấm.

Nếu kế hoạch vượt ngân sách, điều chỉnh và review lại trước validation. Khi đã bắt đầu, không bỏ các lượt tốn thời gian hay thêm cấu hình theo điểm đang thấy. Mỗi lượt học lại từ đầu, kể cả khi chỉ đổi số epoch.

## Validation và lựa chọn cấu hình

Sau khi triển khai đủ model, dùng thư mục output mới cho đợt chạy chung.

```bash
out=results/study
python -m viwiki.run validate plan.json --output "$out"
python -m viwiki.run compare --output "$out" > "$out/validation.csv"
```

- `validate` chạy trên 3-core theo thứ tự cấu hình của từng model, đánh số từ 1. Thêm `--model ItemKNN` để giới hạn model. Chạy lại cùng lệnh để tiếp tục. Runner chỉ công bố thư mục của một lượt sau khi ghi đủ file. Lượt hoàn tất được kiểm checksum rồi bỏ qua. Lượt bị ngắt phải chạy lại từ đầu.
- `compare` xuất CSV các lượt hợp lệ, báo lượt thiếu qua stderr. Kiểm tra số editor, số nhãn, bốn metric và chi phí. Để đối chiếu đúng từng editor, ghép `by_editor.csv.gz` với `maps.npz` của từng lượt. Runner chọn cấu hình từ output gốc.

### Đọc kết quả trước khi khóa

- **Cùng tập chấm.** Đối chiếu 45 dòng, mỗi dòng phải có 679 editor, 13.836 nhãn và 65.170 cặp trước khi chiếu theo [splits.json](../dataset/splits.json). Kiểm tra cùng ID editor, cùng ánh xạ bài và thứ hạng không chứa bài trong mask. Nếu phát hiện sai dữ liệu hoặc công thức, dừng để sửa và chạy lại trên một thư mục mới.
- **KNN.** Từ `rankings.csv.gz`, đếm tỷ lệ editor có dưới 10 hoặc 20 bài điểm dương sau mask. Đối chiếu với `truth` để biết có bao nhiêu lượt trúng ở vị trí điểm 0 do thứ tự ID. Xem cùng Recall và NDCG khi tăng `n`.
- **SVM.** Ghi riêng số mẫu thực và cảnh báo hội tụ theo cấu hình vì runner không lưu các thông tin này. Nếu có cảnh báo, kiểm tra lại trên đúng mẫu đó với tối đa 3.000 vòng, so top 20 và ghi mức đổi hạng. Đây là kiểm tra bộ giải, không thay điểm của lượt chính.
- **BPR-MF và LightGCN.** So các cấu hình số 1–3 để xem ảnh hưởng của số epoch. Ghép hai model theo cùng `candidate` từ 1 đến 7 để xem tác động của lan truyền. Trên fixture, đối chiếu cả khởi tạo và bộ ba trước khi diễn giải chênh lệch.

### Khóa cấu hình

Sau khi review kết quả validation, chốt cấu hình bằng lệnh sau.

```bash
python -m viwiki.run select --output "$out"
```

`select` yêu cầu đủ mọi lượt của cả năm model. Mỗi model lấy cấu hình có NDCG@10 validation cao nhất, hòa thì lấy cấu hình đứng trước trong kế hoạch. `selection.json` lưu lựa chọn, hash của `study.json` và hash tổng hợp kết quả validation kèm checksum. Runner không ghi đè lựa chọn hoặc nhận thêm validation trong thư mục này.

## Đối chứng trên validation

Các lượt sau chỉ giúp giải thích kết quả. Dùng cùng 3-core, editor, mask, evaluator và bốn metric. Lưu riêng cấu hình, mã nguồn, thời gian và [output](#output) từng lượt. Không trộn vào thư mục chính hoặc đổi lựa chọn đã khóa.

> Runner hỗ trợ kế hoạch chính và các kế hoạch đổi seed sau khi model được triển khai. Ba đối chứng ưu tiên và sáu biến thể tùy chọn cần mã chạy riêng có kiểm thử. [Schema hiện tại](../viwiki/plan.py) không nhận model phổ biến hoặc các cờ thay đổi công thức.

**Ba lượt ưu tiên.** Hai lượt đầu thay văn bản lịch sử bằng phiên bản cuối train. Lượt còn lại đo hiệu quả khi chỉ dùng độ phổ biến.

| Lượt | Mốc để so | Thay đổi duy nhất |
|---|---|---|
| 1–2 | ContentKNN và LinearSVM, cấu hình số 1 | Thay $Y$ bằng `X[data.train.indices]`. Giữ $X$, IDF, thứ tự cạnh, seed và mẫu âm. |
| 3 | Năm model đã chọn | Xếp mọi editor theo `np.asarray(data.train.sum(axis=0)).ravel()`, tức số editor từng sửa mỗi bài. Áp dụng mask riêng cho từng người. |

Đổi phiên bản có thể thay cả tiêu đề, độ dài và chủ đề. Chênh lệch của SVM chưa đủ để kết luận model dựa vào tuổi bài. [Mốc phổ biến](https://arxiv.org/pdf/1907.06902#page=3) cho biết mức điểm có thể đạt khi bỏ qua sở thích riêng.

**Sáu lượt đổi seed.** Từ `selection.json` lấy `winners[name]["config"]` của LinearSVM, BPR-MF và LightGCN. Bỏ trường `seed` khỏi từng cấu hình và bọc mỗi cấu hình trong danh sách một phần tử. Tạo hai kế hoạch con, đặt `seed` cấp ngoài lần lượt là 17 và 27. Chạy `check`, `validate` và `compare` với hai thư mục mới. Báo điểm từng seed 7, 17, 27, khoảng nhỏ nhất–lớn nhất và việc thứ tự model có đảo hay không. Không chọn lại seed hoặc chấm test từ các kế hoạch con.

**Sáu lượt tùy chọn.** Mỗi biến thể bắt đầu từ cấu hình số 1 với seed 7, trừ trường hợp ghi rõ dưới đây.

| Số lượt | Câu hỏi | Cách đối chiếu |
|---|---|---|
| 2 | Lặp tiêu đề có giúp ích? | Chạy ContentKNN và SVM với `title lead`. Fit lại vocabulary và IDF trên candidate rồi transform historical. |
| 1 | ItemKNN có ưu tiên quá mức hai bài ít editor? | Theo [công thức (1) của Ferrari Dacrema và cộng sự](https://arxiv.org/pdf/1907.06902#page=3), cộng 3 vào mẫu số cosine trước khi cắt. Nhóm chọn 3 để giảm một nửa điểm khi cả hai bài có bậc 3. |
| 1 | Sàn 16 mẫu âm ảnh hưởng đến ai? | Bỏ sàn ở cấu hình SVM số 4 (`C=1`, `neg_ratio=2`). Tách editor có 3–7 bài train và từ 8 bài trở lên. Từ 8 bài, số mẫu không đổi. |
| 2 | Khởi tạo có làm đổi kết luận về lan truyền? | Cùng đổi độ lệch chuẩn từ 0,05 lên 0,1 cho BPR-MF và LightGCN. Dùng cùng dãy số chuẩn và so lại chênh lệch giữa hai model. |

## Test

Lưu commit, kế hoạch và lựa chọn đã review trước khi chạy test. Runner kiểm lại môi trường, các lượt validation và kết quả chọn cấu hình. Mỗi model được fit lại từ đầu trên train của k tương ứng, không nạp trọng số validation hoặc gộp nhãn validation vào train.

```bash
python -m viwiki.run test --output "$out"
```

Chỉ chạy thêm `python -m viwiki.run test --output "$out" --k 5` nếu đã đăng ký phân tích độ nhạy. Lệnh test không nhận cấu hình thay thế. Khóa của runner chỉ có hiệu lực trong một thư mục. [Nguyên tắc dùng test](spec.md#điều-kiện-so-sánh) áp dụng cho toàn bộ nghiên cứu.

### Báo cáo kết quả

Với mỗi cặp cần so trong cùng kỳ và cùng k, ghép theo ID editor gốc rồi tính điểm A trừ B trên từng editor. Báo trung bình chênh lệch, số editor tăng, giảm, hòa, cả bốn metric, độ phủ và chi phí. Chẳng hạn, NDCG@10 tăng trong khi Recall@20 đứng yên có thể do bài trúng được đẩy lên đầu. Kiểm tra thứ hạng trước khi kết luận.

Nếu cần mô tả độ bất định, [lấy mẫu lại](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) có hoàn lại các chênh lệch theo editor, mỗi lần giữ nguyên số editor, 10.000 lần với seed 7. Báo phân vị 2,5% và 97,5% của các trung bình. Khoảng này chỉ mô tả biến động theo editor trong cùng kỳ và cùng lần huấn luyện. Các editor có thể cùng sửa một bài nên không hoàn toàn độc lập.

## Output

Mặc định runner ghi vào `results/`. `study.json` lưu kế hoạch và thông tin dùng để phát hiện thay đổi giữa các lượt.

- Mã giao thức, hash [`SHA256SUMS`](../SHA256SUMS) sau khi kiểm từng file, hash các file Python trong `viwiki/` và [`requirements.txt`](../requirements.txt).
- Phiên bản Python, NumPy, SciPy, pandas, scikit-learn, sparse-dot-topn và PyTorch. Môi trường tham chiếu dùng bản PyTorch CPU trong `requirements.txt`; ghi thiết bị cùng số luồng và không trộn kết quả khác môi trường.

Nếu thay đổi kế hoạch hoặc các thông tin trên, dùng thư mục mới. Ghi riêng commit, lệnh chạy, CPU, BLAS và số luồng để đối chiếu chi phí. Checksum kiểm tra tính toàn vẹn của một lượt. Hai lần chạy lại có thể khác thời gian ghi trong output.

Mỗi lượt nằm trong `validation/<model>/<số thứ tự>/` hoặc `test/k<k>/<model>/`.

| File | Nội dung |
|---|---|
| `summary.json` | Cấu hình, kỳ, k, metric, số editor được chấm, số bài trong danh mục, số nhãn, tổng cặp mới, thời gian fit và đánh giá |
| `maps.npz` | `users` và `items` để chuyển chỉ số nội bộ về ID gốc |
| `by_editor.csv.gz` | `user_idx` và bốn metric để so sánh theo editor |
| `rankings.csv.gz` | `user_idx`, `item_idx`, `rank` từ 1 và `score` |
| `weights.npy` | Chỉ BPR-MF và LightGCN. Lưu $Z$ cuối để tính lại điểm, không chứa trạng thái Adam |
| `checksums.json` | SHA-256 của các file trên |

So sánh thời gian bằng `fit_seconds + evaluation_seconds` trên cùng máy và cùng kỳ. Khoảng thứ hai gồm dựng nhãn, tính điểm, xếp hạng và tính metric, kể cả huấn luyện classifier của Linear SVM. Cả hai khoảng đều loại trừ thời gian nạp `TrainData` và ghi output.
