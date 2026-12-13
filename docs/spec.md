# Phương pháp và giao thức thực nghiệm

Từ lịch sử chỉnh sửa, xếp hạng các bài mà editor có thể sửa lần đầu trong kỳ tiếp theo. Bài toán gợi ý việc cho editor từng được nghiên cứu trong [SuggestBot, Cosley và cộng sự (2007)](https://www.cs.cornell.edu/~danco/research/papers/suggestbot-iui07.pdf). Ở đây, lượt sửa là tín hiệu ngầm. Đánh giá offline chỉ đo khả năng dự đoán hành vi, không đo tác động của việc gửi gợi ý.

## Chia tập

Dùng chung mốc thời gian cho mọi editor để [hạn chế data leakage](https://arxiv.org/abs/2010.11060). Lần sửa hợp lệ đầu tiên của một cặp editor–bài kể từ 01/01/2022 quyết định cặp đó thuộc tập nào. Tất cả mốc tính từ 00 giờ UTC.

| Tập | Từ | Đến trước | Bài bị loại khi xếp hạng cho editor u |
|---|---|---|---|
| Train | 01/01/2022 | 01/01/2026 | — |
| Validation | 01/01/2026 | 01/06/2026 | Bài u đã sửa trong train |
| Test | 01/06/2026 | 01/12/2026 | Bài u đã sửa trong train hoặc validation |

- **Warm** — Chỉ giữ nhãn khi cả editor và bài đều thuộc [k-core của train](../dataset/README.md#pipeline). Mỗi kỳ chỉ chấm editor có ít nhất một nhãn hợp lệ trong kỳ đó. Editor trong test có thể không có nhãn validation.
- **Frozen** — Cả hai kỳ đều dùng lịch sử, từ vựng, đồ thị và tham số học từ train. Bài u sửa lần đầu trong validation bị loại khi chấm test nhưng không được thêm vào hồ sơ của u.
- **Negative sampling** — Bài chưa sửa có thể là bài editor chưa thấy. SVM và BPR chỉ rút mẫu âm từ những bài editor chưa sửa trong train, kể cả bài về sau trở thành nhãn dương.

## Tham số

Nhóm **cố định trước** cách chia tập, đặc trưng văn bản, cách lấy mẫu và metric. Khi lập [kế hoạch validation](../viwiki/plan.py), chọn một `seed` chung cho tất cả cấu hình. Dùng lại seed giúp tái lập lần chạy, chưa đủ để đánh giá độ ổn định của model.

Dự án **kế thừa từ paper** mục tiêu xếp hạng theo cặp của BPR, phép lan truyền của LightGCN và các hệ số moment và epsilon của Adam. Cách biểu diễn văn bản, khởi tạo embedding và duyệt mẫu là quy ước triển khai của nhóm.

Với **tham số cần khảo sát**, xác định trước miền giá trị và ngân sách chạy. Để đo riêng ảnh hưởng của số tầng, chẳng hạn, chỉ thay `layers` và giữ nguyên các tham số khác.

| Model | Tham số trong mỗi cấu hình | Ý nghĩa |
|---|---|---|
| `ItemKNN`, `ContentKNN` | `n` nguyên dương, `days` nguyên không âm | Số láng giềng tối đa, chu kỳ bán rã theo ngày. Dùng 0 để bỏ trọng số thời gian |
| `LinearSVM` | `C` dương, `neg_ratio` nguyên dương | Hệ số phạt lỗi và số mẫu âm trên mỗi mẫu dương |
| `BPR-MF`, `LightGCN` | `dim`, `epochs`, `batch_size` nguyên dương | Số chiều embedding, số lượt duyệt train và số cạnh tối đa mỗi batch |
| `BPR-MF`, `LightGCN` | `lr` dương, `reg` không âm | Learning rate và hệ số L2 |
| Riêng `LightGCN` | `layers` nguyên dương | Số tầng lan truyền |

Chọn cấu hình riêng cho từng model theo **NDCG@10 trung bình trên validation k=3**. Chốt cấu hình trước khi chấm test k=3. Nếu kiểm tra độ nhạy ở k=5, giữ cấu hình đã chốt, dựng lại ánh xạ ID, đặc trưng và train từ đầu trên k=5. Tập editor, bài và nhãn cũng thay đổi theo k.

Kỳ test đã xuất hiện trong khảo sát khả thi. Cần nêu giới hạn này khi báo cáo. Không dùng kết quả test để sửa model, chọn tham số hay seed.

## TF-IDF

Theo [`TrainData`](architecture.md#traindata), R là ma trận train nhị phân của U editor và I bài, T lưu thời điểm sửa cuối trong train. Ký hiệu u là chỉ số editor, i và j là chỉ số bài.

ContentKNN và Linear SVM dùng cùng ma trận [TF-IDF](https://doi.org/10.1016/0306-4573%2888%2990021-0) X để so sánh hai cách xếp hạng trên cùng đặc trưng.

1. Ghép tiêu đề và đoạn mở đầu bằng một khoảng trắng, mỗi phần một lần. Fit trên đúng I bài theo thứ tự `docs`.
2. Dùng `CountVectorizer` với unigram, lowercase và regex mặc định `(?u)\b\w\w+\b`. Giữ dấu tiếng Việt, không lọc stop word hay giới hạn từ vựng.
3. Dùng [`TfidfTransformer`](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html) với `sublinear_tf=True`, `smooth_idf=True`, `norm="l2"`. Trả CSR `float32`, sắp chỉ số cột trong mỗi hàng.

Với $c_{it}>0$ lần xuất hiện của token t trong bài i và $df_t$ bài chứa t, tính

$$
w_{it}=(1+\ln c_{it})\left(1+\ln\frac{1+I}{1+df_t}\right),
\qquad X_i=\frac{w_i}{\lVert w_i\rVert_2}.
$$

Ô có tần suất bằng 0 và hàng rỗng giữ nguyên giá trị 0.

## ItemKNN và ContentKNN

Hai model dùng chung cách tính điểm, khác nhau ở vector đại diện cho bài viết.

- **ItemKNN** áp dụng [item-based CF, Sarwar và cộng sự (2001)](https://files.grouplens.org/papers/www10_sarwar.pdf) trên tương tác nhị phân. Chuẩn hóa L2 từng hàng của $R^\top$ để có V. Cosine giữa hai bài bằng số editor chung chia cho $\sqrt{d_i d_j}$, với $d_i$ là số editor đã sửa bài i trong train.
- **ContentKNN** dùng $V=X$ theo hướng [gợi ý dựa trên nội dung, Pazzani và Billsus (2007)](https://cs.fit.edu/~pkc/apweb/related/pazzani07aw.pdf).

Mỗi hàng i của S giữ tối đa n bài khác có cosine $S_{ij}=V_i V_j^\top$ dương lớn nhất. Các ô khác bằng 0. S là CSR có hướng, hàng là bài nguồn, cột là bài đích.

Dùng `sp_matmul_topn` trên V và $V^\top$ với `top_n=min(n+1, I)`, `sort=True`, `n_threads=1` để tránh dựng ma trận đặc. Bỏ đường chéo và số 0. Nếu các vector trùng nhau khiến hàng còn dư, cắt về n theo cosine giảm dần rồi chỉ số cột tăng dần trong tập vừa giữ. Giữ nguyên thứ tự bài và phiên bản thư viện để tái lập cách xử lý đồng điểm ở ngưỡng n+1.

Sao chép R sang H. Khi `days=0`, giữ nguyên H. Khi `days` dương, đặt h là chu kỳ bán rã tính bằng ngày và dùng mốc $t_0=1767225600$ (01/01/2026 UTC) cho cả hai kỳ. Trên mỗi cạnh, lượt sửa cách mốc h ngày có trọng số 0,5.

$$
H_{ui}=2^{(T_{ui}-t_0)/(86400h)},\qquad
f(u,j)=\sum_i H_{ui}S_{ij}.
$$

Điểm là tổng có trọng số, không chia thêm cho tổng cosine. Bài có điểm 0 vẫn là ứng viên.

## Linear SVM

Áp dụng [SVM cho phân loại văn bản, Joachims (1998)](https://www.cs.cornell.edu/~tj/publications/joachims_98a.pdf). `fit` chuẩn bị R và X. `score` train một bộ phân loại cho từng editor trong batch, không dùng trọng số thời gian.

Lấy $m_+$ bài dương theo thứ tự CSR của hàng u. Với tỷ lệ âm r (`neg_ratio`), rút đều $m_-=\min(I-m_+,r m_+)$ bài không hoàn lại từ phần bù tăng dần. Tạo RNG riêng bằng `default_rng(SeedSequence([seed, int(u)]))` để thứ tự batch không ảnh hưởng mẫu. Ghép hàng dương trước, âm sau theo thứ tự rút. Báo lỗi nếu thiếu một lớp.

Dùng [`LinearSVC`](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.LinearSVC.html) với `penalty="l2"`, `loss="squared_hinge"`, `dual=True`, `fit_intercept=True`, `intercept_scaling=1`, `class_weight="balanced"` và `random_state=seed`. Hai lớp có tổng trọng số bằng nhau. Gọi $x_a$ là vector văn bản, $y_a\in\{+1,-1\}$ là nhãn, $m_{y_a}$ là số mẫu cùng lớp và $N=m_++m_-$. Tối thiểu hóa

$$
\frac{\lVert w\rVert_2^2+b^2}{2}+
C\sum_{a=1}^{N}\frac{N}{2m_{y_a}}\max(0,1-y_a(w^\top x_a+b))^2.
$$

Dùng $Xw$ để xếp hạng. Intercept b chịu phạt L2 khi train nhưng cộng cùng một giá trị vào mọi điểm của một editor.

## BPR-MF và LightGCN

[BPR, Rendle và cộng sự (2009)](https://arxiv.org/abs/1205.2618) học thứ tự ưu tiên giữa bài đã sửa i và bài chưa quan sát j. Hai model dùng chung trainer. Mỗi model cung cấp toán tử tuyến tính đối xứng P cho trainer.

Với d là `dim`, embedding gốc E có shape $(U+I)\times d$. Hàng u là editor, hàng $U+i$ là bài. **BPR-MF** dùng $P(E)=E$, tương ứng với $L=0$.

**[LightGCN, He và cộng sự (2020)](https://arxiv.org/abs/2002.02126)** dùng ma trận kề hai phía A, ma trận đường chéo D chứa bậc các nút và L tầng (`layers`).

$$
A=\begin{pmatrix}0&R\\R^\top&0\end{pmatrix},\qquad
B=D^{-1/2}AD^{-1/2},\qquad E^{(0)}=E,\quad E^{(\ell+1)}=BE^{(\ell)}.
$$

$$
Z=P(E)=\frac{1}{L+1}\sum_{\ell=0}^{L} E^{(\ell)},\qquad f(u,i)=Z_u^\top Z_{U+i}.
$$

Dùng B dạng CSR, không thêm self-loop, activation hay phép biến đổi học được. Cộng từng tầng rồi chia một lần để các tầng có trọng số bằng nhau.

### Batch và negative sampling

1. Tạo `default_rng(seed)`. Khởi tạo E kiểu `float32` theo [Glorot uniform](https://proceedings.mlr.press/v9/glorot10a.html) trên ma trận chung. Rút đều trong $[-a,a]$ với $a=\sqrt{6/(U+I+d)}$ để điều chỉnh biên độ theo kích thước ma trận và bắt đầu với các vector khác nhau. Dùng tiếp RNG này cho các epoch.
2. Mỗi epoch hoán vị toàn bộ cạnh từ `R.nonzero()`. Duyệt mỗi cạnh một lần, chia theo `batch_size` và giữ batch cuối.
3. Rút đều một bài j cho mỗi cạnh. Rút lại đồng thời các vị trí trúng $R_{uj}=1$ đến khi hết. Cho phép trùng mẫu âm giữa các bộ ba. Báo lỗi trước khi rút nếu editor đã sửa mọi bài.
4. Sampler trả chỉ số bài cục bộ. Cộng U vào i và j đúng một lần trước khi gọi `loss_grad`.

### Loss và gradient

Tính lại Z cho mỗi batch b bộ ba. Đặt $x=Z_u$, $y=Z_{U+i}$, $z=Z_{U+j}$, $\Delta=x^\top(y-z)$ và $\lambda$ là `reg`. Dùng `logaddexp` để tính ổn định phần loss xếp hạng.

$$
\mathcal L=\frac{1}{b}\sum_{(u,i,j)}\log(1+\exp(-\Delta))
+\frac{\lambda}{2b}\sum_{(u,i,j)}
\left(\lVert E_u\rVert_2^2+\lVert E_{U+i}\rVert_2^2+\lVert E_{U+j}\rVert_2^2\right).
$$

Đặt $s=-\sigma(-\Delta)/b$ với $\sigma$ là sigmoid. Cộng dồn $s(y-z), sx, -sx$ vào ba hàng tương ứng của gradient theo Z. Truyền về E bằng $P^\top=P$, sau đó cộng $\lambda E_v/b$ cho **mỗi lần** nút v xuất hiện trong batch. Phần phạt L2 dùng embedding gốc.

### Adam

[Adam, Kingma và Ba (2015)](https://arxiv.org/abs/1412.6980) cập nhật toàn bộ E sau mỗi batch với learning rate $\alpha$ (`lr`). Dùng $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ theo khuyến nghị của tác giả. Khởi tạo m, v bằng 0. Với gradient g và bước t bắt đầu từ 1, tăng liên tục qua các epoch,

$$
m\gets\beta_1m+(1-\beta_1)g,\qquad v\gets\beta_2v+(1-\beta_2)g^2,\qquad
E\gets E-\alpha\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}.
$$

Chạy đủ số epoch trong cấu hình. Tính lại Z sau lần cập nhật cuối, lưu vào `self.emb` và dùng Z để chấm điểm.

## Đánh giá

[Evaluator](../viwiki/evaluation.py) xét toàn bộ danh mục sau khi áp dụng mask. [Lấy mẫu ứng viên khi đánh giá](https://arxiv.org/abs/1912.02263) có thể làm đảo thứ tự các model. Xếp điểm giảm dần, không làm tròn. Nếu bằng điểm, ưu tiên `page_id` gốc dạng số nhỏ hơn. Giữ tối đa 20 bài khác nhau cho mỗi editor.

Với tập nhãn $G_u$ khác rỗng, $q_r=1$ nếu bài ở hạng r thuộc $G_u$, ngược lại bằng 0, kể cả vị trí thiếu. Tính Recall và [NDCG](https://doi.org/10.1145/582415.582418) tại $K\in\{10,20\}$ với nhãn nhị phân.

$$
\mathrm{Recall}@K=\frac{\sum_{r=1}^{K}q_r}{|G_u|},\qquad
\mathrm{NDCG}@K=\frac{\sum_{r=1}^{K}q_r/\log_2(1+r)}
{\sum_{r=1}^{\min(K,|G_u|)}1/\log_2(1+r)}.
$$

Báo cáo trung bình từng metric trên các editor, mỗi editor có trọng số bằng nhau. Kèm số editor, số nhãn và độ phủ cặp, tức số nhãn hợp lệ chia cho tổng số cặp mới trong kỳ trước khi lọc theo k-core.
