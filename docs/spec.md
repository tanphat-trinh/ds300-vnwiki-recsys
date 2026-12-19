# Phương pháp và giao thức thực nghiệm

[SuggestBot, Cosley và cộng sự (2007)](https://www.cs.cornell.edu/~danco/research/papers/suggestbot-iui07.pdf) nghiên cứu cách gợi ý bài viết cho editor Wikipedia. Trong đồ án này, nhóm dùng lượt sửa làm tín hiệu ngầm để xếp hạng các bài editor có thể sửa trong kỳ tới. Đánh giá offline đo khả năng dự đoán hành vi. Muốn đo tác động của việc gửi gợi ý cần một thiết kế thực nghiệm khác.

## Chia tập

Dùng chung mốc thời gian cho mọi editor để [hạn chế data leakage](https://arxiv.org/abs/2010.11060). Lần sửa hợp lệ đầu tiên của một cặp editor–bài kể từ 01/01/2022 quyết định cặp đó thuộc tập nào. Tất cả mốc tính từ 00 giờ UTC.

| Tập | Từ | Đến trước | Bài bị loại khi xếp hạng cho editor u |
|---|---|---|---|
| Train | 01/01/2022 | 01/01/2026 | — |
| Validation | 01/01/2026 | 01/06/2026 | Mọi cặp đã biết trong train |
| Test | 01/06/2026 | 01/12/2026 | Mọi cặp đã biết trong train và bài u sửa trong validation |

- **Warm** — Chỉ giữ nhãn khi cả editor và bài đều thuộc [k-core của train](../dataset/README.md#pipeline). Mỗi kỳ chỉ chấm editor có ít nhất một nhãn hợp lệ trong kỳ đó. Editor trong test có thể không có nhãn validation.
- **Frozen** — Cả hai kỳ đều dùng lịch sử, từ vựng, đồ thị và tham số học từ train. Bài u sửa lần đầu trong validation bị loại khi chấm test nhưng không được thêm vào hồ sơ của u.
- **Negative sampling** — Bài chưa sửa có thể là bài editor chưa thấy. SVM và BPR chỉ lấy mẫu âm ngoài `known` của editor trong train. Không dùng nhãn tương lai để loại mẫu âm. Một bài được lấy làm mẫu âm vẫn có thể trở thành nhãn dương ở kỳ sau.

**Giới hạn của kỳ test.** Dữ liệu tháng 6–11/2026 đã được dùng để đánh giá sơ bộ trước khi chốt thiết kế nghiên cứu. Kết quả đã biết có thể ảnh hưởng đến lựa chọn phương pháp. Vì vậy, điểm trên kỳ này có thể đánh giá quá cao khả năng dự đoán ở một kỳ hoàn toàn mới.

## Tham số

- **Theo paper** — Dùng mục tiêu xếp hạng theo cặp của BPR, phép lan truyền của LightGCN và các giá trị $\beta_1, \beta_2, \epsilon$ được đề xuất cho Adam.
- **Quy ước của nhóm** — Cố định cách chia tập, đặc trưng văn bản, phân phối khởi tạo, cách lấy mẫu và metric. Chọn một `seed` chung cho [kế hoạch validation](../viwiki/plan.py). Một seed giúp tái lập lần chạy nhưng chưa cho biết độ ổn định giữa các lần khởi tạo.
- **Khảo sát trên validation** — Đăng ký trước các cấu hình và ngân sách cho từng model. Bảng dưới đây liệt kê các trường bắt buộc. Có thể giữ một tham số cố định trong cả kế hoạch để khảo sát tham số khác.

| Model | Tham số trong mỗi cấu hình | Ý nghĩa |
|---|---|---|
| `ItemKNN`, `ContentKNN` | `n` nguyên dương, `days` nguyên không âm | Số láng giềng tối đa, chu kỳ bán rã theo ngày. Dùng 0 để bỏ trọng số thời gian |
| `LinearSVM` | `C` dương, `neg_ratio` nguyên dương | Hệ số phạt lỗi và tỷ lệ lấy mẫu âm trước khi áp dụng [giới hạn số mẫu](#linear-svm) |
| `BPR-MF`, `LightGCN` | `dim`, `epochs`, `batch_size` nguyên dương | Số chiều embedding, số lượt duyệt train và số cạnh tối đa mỗi batch |
| `BPR-MF`, `LightGCN` | `lr` dương, `reg` không âm | Learning rate và hệ số L2 |
| Riêng `LightGCN` | `layers` nguyên dương | Số tầng lan truyền |

Chọn cấu hình riêng cho từng model theo **NDCG@10 trung bình trên validation k=3** để ưu tiên các gợi ý trúng ở đầu danh sách. Chỉ chấm test sau khi chốt cấu hình. Không dùng điểm test để điều chỉnh model, tham số hay seed. Nếu kiểm tra độ nhạy ở k=5, giữ cấu hình đã chốt, dựng lại ánh xạ ID, đặc trưng và train từ đầu trên k=5. Tập editor, bài và nhãn cũng thay đổi theo k.

## Ký hiệu

Trong [`TrainData`](architecture.md#traindata), R là ma trận train nhị phân của U editor và I bài. T lưu thời điểm sửa cuối trong train. Ký hiệu u là chỉ số editor, i và j là chỉ số bài. K là mask đã biết, gồm cả các cặp train mất văn bản nhưng còn hai ID trong danh mục. X là TF-IDF của I candidate, Y là TF-IDF của E = nnz(R) historical theo thứ tự cạnh CSR. H lưu trọng số lịch sử.

## TF-IDF

ContentKNN và Linear SVM dùng chung cách biểu diễn [TF-IDF](https://doi.org/10.1016/0306-4573%2888%2990021-0) để loại trừ chênh lệch do cách trích đặc trưng.

1. Ghép `title title lead` bằng một khoảng trắng giữa các phần. Lặp tiêu đề để tăng tần suất các cụm từ nêu chủ đề bài. Do TF dùng log và vector được chuẩn hóa, trọng số cuối không tăng theo tỷ lệ cố định.
2. Dùng [`CountVectorizer`](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html) với `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.45`, `max_features=90000` và `dtype=np.float32`. Chuyển về chữ thường, dùng regex Unicode mặc định `(?u)\b\w\w+\b`, giữ dấu và không lọc stop word. Fit trên đúng I bài theo thứ tự `candidates`.
3. Dùng [`TfidfTransformer`](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html) với `sublinear_tf=True`, `smooth_idf=True`, `norm="l2"`. Fit IDF trên candidate rồi dùng cả hai transformer đã fit cho historical. Mỗi bài đóng góp một lần vào DF dù có nhiều editor. Trả X và Y dạng CSR `float32` với chỉ số cột tăng dần trong mỗi hàng.

Unigram giữ từng token. Bigram giữ cả cặp liền nhau như “Hà Nội” mà không cần bộ tách từ tiếng Việt. Do xử lý cả chuỗi một lần, bigram có thể đi qua ranh giới giữa các phần.

Ngưỡng DF tính trên candidate nên có thể bỏ cụm chỉ xuất hiện ở một candidate nhưng có mặt trong nhiều historical. N-gram có mặt trong hơn 45% số bài làm tăng chi phí nhân ma trận thưa. Sau khi loại hai nhóm này, giữ tối đa 90.000 n-gram có tổng tần suất cao nhất để giới hạn số chiều của X và vector trọng số SVM. Cách lọc này có thể loại cả tên riêng hiếm. Bigram cũng có thể làm tăng số phần tử khác 0 và bộ nhớ cần cho X.

Với $c_{it}>0$ lần xuất hiện của n-gram t trong bài i và $df_t$ bài chứa t, tính

$$
w_{it}=(1+\ln c_{it})\left(1+\ln\frac{1+I}{1+df_t}\right),
\qquad X_i=\frac{w_i}{\lVert w_i\rVert_2}.
$$

Với hàng e của Y, thay số lần xuất hiện bằng tần suất trong historical e, giữ I và DF của candidate. Ô có tần suất bằng 0 và hàng rỗng giữ nguyên giá trị 0. Báo lỗi nếu sau khi lọc, toàn bộ từ vựng rỗng.

## ItemKNN và ContentKNN

Mỗi cạnh lịch sử đóng góp một hàng tương tự đến các ứng viên.

- **ItemKNN** áp dụng [item-based CF, Sarwar và cộng sự (2001)](https://files.grouplens.org/papers/www10_sarwar.pdf) trên tương tác nhị phân. Chuẩn hóa L2 từng hàng của $R^\top$ để có V. Cosine giữa hai bài bằng số editor chung chia cho $\sqrt{d_i d_j}$, với $d_i$ là số editor đã sửa bài i trong train.
- **ContentKNN** dùng hàng $Y_e$ của lượt sửa làm nguồn và $X_j$ của bài ứng viên làm đích theo hướng [gợi ý dựa trên nội dung, Pazzani và Billsus (2007)](https://cs.fit.edu/~pkc/apweb/related/pazzani07aw.pdf).

ItemKNN tính $S_{ij}=V_i V_j^\top$ với nguồn và đích đều là V. ContentKNN tính $C_{ej}=Y_e X_j^\top$. Hàng e có bài nguồn $i(e)$ tại `R.indices[e]`. Mỗi hàng giữ tối đa n cosine dương lớn nhất sau khi loại bài nguồn. S và C là CSR có hướng.

Dùng `sp_matmul_topn` theo block các hàng nguồn với `target.T.tocsr()` với `top_n=min(n+1, I)`, `sort=True`, `n_threads=1` để tránh dựng ma trận đặc. Bỏ cột nguồn theo `source_items` (thứ tự cột cho ItemKNN, `R.indices` cho ContentKNN) và số 0. Không dựng ma trận đặc E × I. Nếu các vector trùng nhau khiến hàng còn dư, cắt về n theo cosine giảm dần rồi chỉ số cột tăng dần trong tập vừa giữ. Giữ nguyên thứ tự bài và phiên bản thư viện để tái lập cách xử lý đồng điểm ở ngưỡng lấy láng giềng.

Sao chép R sang H. Khi `days=0`, giữ nguyên H. Khi `days` dương, đặt h là chu kỳ bán rã tính bằng ngày và dùng mốc $t_0=1767225600$ (01/01/2026 UTC) cho cả hai kỳ. Trên mỗi cạnh, lượt sửa cách mốc h ngày có trọng số 0,5.

$$
H_{ui}=2^{(T_{ui}-t_0)/(86400h)},\qquad
f_{\mathrm{item}}(u,j)=\sum_i H_{ui}S_{ij},\qquad f_{\mathrm{content}}(u,j)=\sum_{e\in R_u} H_{u,i(e)}C_{ej}.
$$

$R_u$ là đoạn chỉ số cạnh CSR của u. Điểm là tổng có trọng số, không chia thêm cho tổng cosine. Bài có điểm 0 vẫn là ứng viên.

## Linear SVM

Áp dụng [SVM cho phân loại văn bản, Joachims (1998)](https://www.cs.cornell.edu/~tj/publications/joachims_98a.pdf). `fit` chuẩn bị R, K, X và Y. `score` train một bộ phân loại cho từng editor trong batch, không dùng trọng số thời gian.

Lấy $m_+$ mẫu dương từ Y theo thứ tự CSR của hàng u. Mẫu âm và bài cần chấm dùng X. Thời điểm tạo văn bản hai lớp khác nhau có thể ảnh hưởng classifier. Gọi $k_u$ là số bài đã biết theo K và `other` là các chỉ số ngoài K của u theo thứ tự tăng dần. Với $r$ là `neg_ratio`, số bài âm cần rút là

$$
m_-=\min(I-k_u, \max(16, r m_+)).
$$

Nhóm đặt mức sàn 16 để tăng số ví dụ âm cho editor có ít bài dương. Nếu phần bù nhỏ hơn 16, lấy toàn bộ. Báo lỗi nếu thiếu một lớp.

Tạo RNG riêng cho từng editor bằng `np.random.default_rng(np.random.SeedSequence([seed, int(u)]))` để thứ tự batch không ảnh hưởng mẫu. Rút đều bằng `rng.choice(other, size=m_minus, replace=False)`. Ghép các bài dương (nhãn 1) trước, sau đó đến các bài âm (nhãn 0) theo thứ tự rút.

Dùng [`LinearSVC`](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.LinearSVC.html) với `C` trong cấu hình, `penalty="l2"`, `loss="squared_hinge"`, `dual=True`, `fit_intercept=True`, `intercept_scaling=1`, `class_weight="balanced"` và `random_state=seed`. Dùng chung `tol=1e-3` và `max_iter=1500` để giới hạn chi phí giải cho từng editor. Kiểm tra cảnh báo hội tụ khi so sánh các cấu hình.

Trong hàm mục tiêu, $x_a$ là vector văn bản, $y_a\in\{+1,-1\}$ lần lượt ứng với nhãn 1 và 0, $m_{y_a}$ là số mẫu cùng lớp và $N=m_++m_-$. Tối thiểu hóa

$$
\frac{\lVert w\rVert_2^2+b^2}{2}+
C\sum_{a=1}^{N}\frac{N}{2m_{y_a}}\max(0,1-y_a(w^\top x_a+b))^2.
$$

Hai lớp có tổng trọng số bằng nhau. Khi thay `neg_ratio`, số mẫu N có thể thay đổi, kéo theo thay đổi tổng trọng số của loss so với phần phạt L2. Cần xét cả `C` khi phân tích kết quả.

Dùng `w = model.coef_[0].astype(np.float32)` và xếp hạng theo $Xw$. Intercept b chịu phạt L2 khi train nhưng cộng cùng một giá trị vào mọi điểm của một editor.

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

1. Tạo `rng = np.random.default_rng(seed)`. Khởi tạo `E = rng.normal(0, 0.05, (U + I, d)).astype(np.float32)`. Hai model cùng dùng phân phối chuẩn có kỳ vọng 0 và độ lệch chuẩn 0,05. Thang giá trị ban đầu của từng tọa độ độc lập với số editor và số bài.
2. Dùng tiếp RNG này cho toàn bộ quá trình train. Mỗi epoch, lấy thứ tự cạnh bằng `rng.permutation(R.nnz)` trên các cặp từ `R.nonzero()`. Duyệt mỗi cạnh một lần, chia theo `batch_size` và giữ batch cuối.
3. Báo lỗi trước khi rút nếu editor đã sửa mọi bài. Với b cạnh trong batch, rút đều `j = rng.integers(I, size=b)`. Rút lại đồng thời các vị trí trúng $K_{uj}=1$ đến khi hết. Cho phép trùng mẫu âm giữa các bộ ba.
4. Sampler trả chỉ số bài cục bộ. Cộng U vào i và j đúng một lần trước khi gọi `loss_grad`.

Để đo riêng ảnh hưởng của lan truyền, so sánh BPR-MF và LightGCN trên cùng tập train, cùng seed và giữ nguyên mọi tham số khác ngoài số tầng. Như vậy, hai model bắt đầu từ cùng E và nhận cùng các bộ ba theo cùng thứ tự.

### Loss và gradient

Tính lại Z cho mỗi batch b bộ ba. Đặt $x=Z_u$, $y=Z_{U+i}$, $z=Z_{U+j}$, $\Delta=x^\top(y-z)$ và $\lambda$ là `reg`. Dùng `logaddexp` để tính ổn định phần loss xếp hạng.

$$
\mathcal L=\frac{1}{b}\sum_{(u,i,j)}\log(1+\exp(-\Delta))
+\frac{\lambda}{2b}\sum_{(u,i,j)}
\left(\lVert E_u\rVert_2^2+\lVert E_{U+i}\rVert_2^2+\lVert E_{U+j}\rVert_2^2\right).
$$

Đặt $s=-\sigma(-\Delta)/b$ với $\sigma$ là sigmoid. Dùng `np.add.at` để cộng dồn $s(y-z), sx, -sx$ vào ba hàng tương ứng của gradient theo Z, kể cả khi chỉ số lặp. Truyền về E bằng $P^\top=P$, sau đó cộng $\lambda E_v/b$ cho **mỗi lần** nút v xuất hiện trong batch. Phần phạt L2 dùng embedding gốc.

### Adam

[Adam, Kingma và Ba (2015)](https://arxiv.org/abs/1412.6980) cập nhật toàn bộ E sau mỗi batch với learning rate $\alpha$ (`lr`). Dùng $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ theo khuyến nghị của tác giả. Khởi tạo m, v bằng 0. Lưu gradient và hai moment cùng kiểu `float32` với E. Với gradient g và bước t bắt đầu từ 1, tăng liên tục qua các epoch,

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
