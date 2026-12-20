# Phương pháp và giao thức thực nghiệm

Đầu mỗi kỳ, xếp hạng những bài editor chưa có [lượt sửa hợp lệ](../dataset/README.md#pipeline) nào kể từ 01/01/2022. Một gợi ý trúng nếu editor sửa bài đó trong kỳ. Dữ liệu chỉ ghi nhận hành vi sửa bài. Editor có thể chưa từng thấy những bài còn lại.

Bài toán xuất phát từ nhu cầu [gợi ý bài cho editor Wikipedia](https://www.cs.cornell.edu/~danco/research/papers/suggestbot-iui07.pdf). Đánh giá offline đo khả năng dự đoán lượt sửa. Muốn biết việc gửi gợi ý có làm tăng đóng góp hay không cần một thí nghiệm riêng.

| Câu hỏi | Phương pháp |
|---|---|
| Những bài nào có chung người sửa với bài đã biết? | [ItemKNN](#itemknn-và-contentknn) tìm láng giềng theo editor chung. |
| Bài nào có nội dung giống các bài editor đã sửa? | [ContentKNN](#itemknn-và-contentknn) so sánh văn bản bằng [TF-IDF](#tf-idf). |
| Những từ và cụm từ nào giúp phân biệt bài editor đã sửa với bài chưa quan sát? | [Linear SVM](#linear-svm) học một bộ phân loại cho mỗi editor. |
| Có thể học trực tiếp cách ưu tiên bài đã sửa hơn bài chưa quan sát? | [BPR-MF](#bpr-mf-và-lightgcn) học vector của editor và bài từ các cặp so sánh. |
| Truyền thêm thông tin qua các liên kết editor–bài có ích không? | [LightGCN](#bpr-mf-và-lightgcn) lan truyền vector trên đồ thị trước khi tính điểm. |

Các công thức dưới đây là quy ước để triển khai. [Bảng tham số](#tham-số) giải thích các mức cần thử. [Kế hoạch thực nghiệm](architecture.md#kế-hoạch-thực-nghiệm) quy định thứ tự chạy, cách chọn và các đối chứng tách riêng.

## Chia tập

Dùng [mốc thời gian chung](https://arxiv.org/abs/2010.11060) để model không học từ lượt sửa của editor khác sau thời điểm dự đoán. Lần sửa hợp lệ đầu tiên trong khoảng quan sát quyết định kỳ duy nhất của mỗi cặp editor–bài. Các mốc tính từ 00:00 UTC.

| Kỳ | Từ | Đến trước | Cách dùng |
|---|---|---|---|
| Train | 01/01/2022 | 01/01/2026 | Dựng danh mục, tạo đặc trưng và huấn luyện model |
| Validation | 01/01/2026 | 01/06/2026 | Chọn cấu hình trên 3-core |
| Test | 01/06/2026 | 01/12/2026 | Đánh giá cấu hình đã chốt |

**Danh mục cố định.** Sau [lọc văn bản và k-core](../dataset/README.md#pipeline) trên train, chỉ giữ nhãn có cả editor và bài trong danh mục. Mỗi kỳ chấm các editor có ít nhất một nhãn như vậy. Editor test có thể không có nhãn validation.

**Vì sao dùng 3-core?** Mỗi editor còn ít nhất ba bài và mỗi bài còn ít nhất ba editor. Như vậy hai phía đều có lịch sử, đồng thời giữ được nhiều nhãn hơn 5-core. Trong [65.170 cặp mới của validation](../dataset/splits.json), 3-core giữ 13.836 (21,23%), 5-core giữ 7.905 (12,13%). Đây là đánh giá trên editor và bài đã có trong train. Điểm số không đại diện cho toàn bộ Wikipedia hay cho bài mới tạo.

**Lịch sử khi xếp hạng.** Gọi $\mathcal I$ là tập bài train, $K_u$ là tập bài editor $u$ đã sửa trong train và $G_u^v$ là tập nhãn validation của họ. Dùng toàn bộ ứng viên còn lại.

$$
\mathcal A_u^v=\mathcal I\setminus K_u,\qquad
\mathcal A_u^t=\mathcal I\setminus(K_u\cup G_u^v).
$$

Khi chấm test, chỉ mask thêm bài đã sửa trong validation. Hồ sơ editor, văn bản, IDF, đồ thị và dữ liệu học vẫn dừng ở cuối train. Khi train, cả SVM và BPR chỉ lấy mẫu âm ngoài $K_u$. Một mẫu âm có thể trở thành nhãn dương sau này. Loại trước những bài đó sẽ làm lộ tương lai.

Ví dụ, An từng sửa A trong train và sửa B lần đầu vào tháng 3/2026. Khi chấm validation, B có thể được gợi ý và tính trúng. Khi chấm test, loại cả A và B. Model vẫn chỉ học sở thích của An từ train. Cách này cho phép so sánh cùng một hồ sơ qua hai kỳ nhưng bỏ qua thay đổi sở thích trong validation.

**Giới hạn suy luận.** [Lọc trang từng bị xóa](../dataset/README.md#giới-hạn-của-dataset) dùng cả sự kiện sau train. Kết quả chỉ phản ánh các trang còn đủ dữ liệu và thỏa điều kiện lọc hồi cứu. Kỳ test đã được dùng để khảo sát sơ bộ, có thể ảnh hưởng đến lựa chọn phương pháp. Điểm test vì thế có thể lạc quan so với một kỳ hoàn toàn mới.

## Đánh giá

[Evaluator](../viwiki/evaluation.py) xếp theo điểm giảm dần, không làm tròn, hòa thì lấy `page_id` gốc dạng số nhỏ hơn trước. Giữ tối đa 20 bài khác nhau sau mask, kể cả bài có điểm 0. Không lấy mẫu ứng viên khi chấm vì [thứ tự các model có thể đảo](https://doi.org/10.1145/3394486.3403226) khi giảm số bài cạnh tranh.

Gọi $G_u$ là tập nhãn trong kỳ của editor $u$, $q_r=1$ nếu bài ở hạng $r$ thuộc $G_u$, còn lại bằng 0, kể cả hạng thiếu. Dùng [quy ước nhãn nhị phân và chiết khấu theo hạng như RecBole](https://github.com/RUCAIBox/RecBole/blob/master/recbole/evaluator/metrics.py#L139-L200). Với $p\in\{10,20\}$, tính trên từng editor rồi lấy trung bình, mỗi editor có trọng số như nhau.

$$
\mathrm{Recall}@p=\frac{\sum_{r=1}^{p}q_r}{|G_u|},\qquad
\mathrm{NDCG}@p=\frac{\sum_{r=1}^{p}q_r/\log_2(1+r)}
{\sum_{r=1}^{\min(p,|G_u|)}1/\log_2(1+r)}.
$$

- **[NDCG](https://doi.org/10.1145/582415.582418)** ưu tiên bài trúng ở đầu danh sách và chuẩn hóa theo thứ hạng lý tưởng. Dùng **NDCG@10** làm tiêu chí chọn cấu hình cho danh sách ngắn.
- **Recall** đo phần nhãn tìm lại được, không phụ thuộc thứ tự trong top $p$. Nếu có 25 nhãn, ngay cả top 10 lý tưởng cũng chỉ đạt Recall@10 bằng 0,4. Mốc 20 cho biết lợi ích khi mở rộng danh sách.
- **Độ phủ cặp** bằng `n_labels / total_pairs`, tức tỷ lệ cặp mới trong kỳ còn lại sau khi chiếu lên danh mục train. Báo kèm số editor và số nhãn để thấy phạm vi đánh giá. Chỉ số này không đo số bài khác nhau được gợi ý.

## Ký hiệu

Với $U$ editor và $I$ bài trong [`TrainData`](architecture.md#traindata), $u$ chỉ editor, $i,j$ chỉ bài.

| Ký hiệu | Ý nghĩa |
|---|---|
| $R$, $T$ | Ma trận tương tác nhị phân và thời điểm sửa hợp lệ cuối của từng cặp train |
| $K$ | Mask lịch sử đã biết, gồm cả cặp thiếu historical nhưng còn hai ID trong danh mục |
| $M$, $\mathcal E_u$ | $M=\mathrm{nnz}(R)$ cạnh train. $\mathcal E_u$ là đoạn chỉ số cạnh của $u$ trong CSR |
| $i(e)$ | Bài nguồn của cạnh $e$, bằng `R.indices[e]` |
| $X$, $Y$ | TF-IDF của $I$ candidate theo bài và $M$ historical theo cạnh |
| $H$ | Trọng số của các cạnh trong $R$ dùng cho hai model KNN |

## TF-IDF

ContentKNN và Linear SVM dùng chung cách tính [TF-IDF](https://doi.org/10.1016/0306-4573%2888%2990021-0). Chỉ fit vocabulary và IDF trên **candidate**, mỗi bài một văn bản ở cuối train bất kể số editor. Dùng lại cả hai transformer cho **historical**, tức bản đã lưu sau lần sửa hợp lệ đầu tiên của từng cặp, để hai loại văn bản có cùng không gian đặc trưng.

1. Ghép `title title lead` bằng một khoảng trắng giữa các phần. Lặp tiêu đề để nhấn mạnh chủ đề. Với TF dạng log và chuẩn hóa L2, trọng số cuối không tăng gấp đôi.
2. [`CountVectorizer`](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html) dùng `ngram_range=(1, 2)`, `min_df=2`, `max_df=0.45`, `max_features=90000`, `dtype=np.float32`. Chuyển về chữ thường, giữ dấu, dùng regex Unicode `(?u)\b\w\w+\b` và giữ stop word.
3. [`TfidfTransformer`](https://scikit-learn.org/1.8/modules/generated/sklearn.feature_extraction.text.TfidfTransformer.html) dùng `sublinear_tf=True`, `use_idf=True`, `smooth_idf=True` và `norm="l2"`. Với $c_t>0$ lần xuất hiện trong văn bản đang xét và $df_t$ candidate chứa n-gram $t$, tính

$$
w_t=(1+\ln c_t)\left(1+\ln\frac{1+I}{1+df_t}\right),\qquad
x=\frac{w}{\lVert w\rVert_2}.
$$

Đặt $w_t=0$ khi $c_t=0$. Bỏ n-gram ngoài vocabulary, giữ hàng toàn 0 nếu không còn đặc trưng. Báo lỗi nếu toàn bộ vocabulary rỗng.

Trong [tiếng Việt](https://aclanthology.org/L08-1355/), khoảng trắng có thể nằm giữa các tiếng của cùng một từ. Unigram giữ “hà” và “nội”, bigram giữ thêm “hà nội”. Cách ghép trên cũng tạo bigram giả “nội hà” giữa hai bản sao tiêu đề. [Đối chứng một tiêu đề](architecture.md#đối-chứng-trên-validation) đo cả hai hiệu ứng.

Bỏ n-gram chỉ có ở một candidate hoặc có mặt trong hơn 45% số bài, rồi giữ tối đa 90.000 n-gram theo **tổng số lần xuất hiện**. Ngưỡng dưới loại cụm không thể nối hai candidate khác nhau, nhưng có thể làm mất tên riêng hữu ích khi nối historical với candidate. Ngưỡng trên hạn chế số cặp cùng chứa một cụm quá phổ biến. Trần số chiều giữ mỗi vector trọng số SVM sau khi chuyển sang `float32` ở mức tối đa 360.000 byte. Đây là giới hạn kỹ thuật của nhóm. [Kiểm tra trên train](architecture.md#trước-khi-chạy-chung) để lượng hóa phần tín hiệu mất đi.

## ItemKNN và ContentKNN

Mỗi bài hoặc cạnh lịch sử chọn tối đa `n` bài gần nhất theo cosine. Hai model khác nhau ở nguồn tín hiệu.

**ItemKNN.** Dùng cosine giữa hai vector bài trong không gian editor theo [Sarwar và cộng sự (2001), mục 3.1.1](https://files.grouplens.org/papers/www10_sarwar.pdf). Chuẩn hóa L2 từng hàng của $R^\top$ để có $V$. Với $d_i=\sum_u R_{ui}$, độ tương tự trước khi cắt là

$$
s_{ij}=V_iV_j^\top=\frac{\sum_u R_{ui}R_{uj}}{\sqrt{d_i d_j}}.
$$

Chia cho căn tích hai bậc giúp giảm lợi thế của bài có nhiều editor. Với hai bài ít editor, chỉ một editor chung vẫn có thể tạo cosine cao. Nhóm dùng cosine trực tiếp vì mọi cặp quan sát đều có giá trị 1. Trừ rating trung bình của editor trên các bài đã sửa sẽ triệt tiêu tín hiệu.

**ContentKNN.** Dùng [nội dung](https://cs.fit.edu/~pkc/apweb/related/pazzani07aw.pdf) để tìm bài cùng chủ đề kể cả khi không có editor chung. Tính $c_{ej}=Y_eX_j^\top$ giữa bản lưu sau lần sửa đầu của cặp và bản ứng viên cuối train. Đoạn mở đầu đại diện cho chủ đề bài, có thể không chứa phần editor vừa sửa.

**Chọn láng giềng.** Dùng nguyên tắc lưu láng giềng của từng bài nguồn trong [Deshpande và Karypis (2004)](https://doi.org/10.1145/963770.963776). Repo đặt nguồn theo hàng. Trên từng hàng nguồn, bỏ chính bài nguồn theo ID, giữ tối đa `n` cosine dương lớn nhất. Gọi hai ma trận sau khi cắt là $S$ và $C$. Cắt theo hàng có thể làm $S$ mất đối xứng. Với $C$, bài nguồn có thể vắng ngay trong top đầu vì hai phiên bản khác nhau. [Quy tắc cắt theo block và xử lý hòa](architecture.md#module-dùng-chung) áp dụng trước mask của từng editor.

**Tính điểm.** Với `days=0`, đặt $H=R$. Khi `days` dương, lấy giá trị này làm [chu kỳ bán rã](https://github.com/recommenders-team/recommenders/blob/main/recommenders/utils/python_utils.py) $h$ tính bằng ngày. Mỗi cặp đóng góp một lần theo **lần sửa cuối**. Dùng mốc cuối train $t_0=1767225600$ (giây Unix) cho cả hai kỳ. Lượt sửa cách mốc $h$ ngày có trọng số 0,5.

$$
H_{ui}=2^{(T_{ui}-t_0)/(86400h)}\quad\text{khi }R_{ui}=1.
$$

$$
f_{\mathrm{item}}(u,j)=\sum_i H_{ui}S_{ij},\qquad
f_{\mathrm{content}}(u,j)=\sum_{e\in\mathcal E_u}H_{u,i(e)}C_{ej}.
$$

Điểm là tổng có trọng số. Nếu chia thêm cho tổng cosine như khi dự đoán rating, với `days=0` mọi ứng viên có ít nhất một láng giềng đóng góp đều được 1. Không lấy thêm láng giềng để bù cho bài bị mask.

## Linear SVM

[Joachims (1998)](https://doi.org/10.1007/BFb0026683) phân tích vì sao SVM phù hợp với văn bản có nhiều đặc trưng thưa. Nhóm huấn luyện **một classifier tuyến tính cho mỗi editor** để học trọng số riêng cho từng n-gram. Không dùng trọng số thời gian.

**Tập học của editor $u$.** Lấy $m_+=|\mathcal E_u|$ hàng dương từ $Y$ theo thứ tự CSR. Với $r$ là `neg_ratio`, lấy đều, không hoàn lại $m_-$ bài ngoài $K_u$ và dùng các hàng tương ứng của $X$ làm mẫu âm.

$$
m_-=\min\big(I-|K_u|,\ \max(16,r m_+)\big).
$$

Mức sàn 16 là quy ước để editor ít lượt sửa vẫn có nhiều ví dụ đối chiếu. Nếu chỉ còn ít hơn 16 bài, lấy hết. Ghép mẫu dương (nhãn 1) trước rồi mẫu âm (nhãn 0) theo thứ tự [sampler](architecture.md#module-dùng-chung) trả về. Báo lỗi khi thiếu một lớp.

**Hàm mục tiêu.** Gọi $x_a$ là vector văn bản, $y_a\in\{+1,-1\}$ tương ứng nhãn 1 và 0, $N=m_++m_-$ và $m_{y_a}$ là số mẫu cùng lớp. [`LinearSVC`](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.LinearSVC.html) tối thiểu hóa

$$
\frac{\lVert w\rVert_2^2+b^2}{2}
+C\sum_{a=1}^{N}\frac{N}{2m_{y_a}}\max(0,1-y_a(w^\top x_a+b))^2.
$$

- `penalty="l2"`, `loss="squared_hinge"`, `dual=True`. Giải bài toán đối ngẫu phù hợp khi số mẫu của một editor nhỏ so với số chiều TF-IDF.
- `fit_intercept=True`, `intercept_scaling=1`. LIBLINEAR thêm đặc trưng hằng bằng 1, nên $b$ cũng chịu phạt L2.
- `class_weight="balanced"` cho tổng trọng số mỗi lớp bằng $N/2$. Tăng số mẫu âm vẫn làm tăng tổng trọng số của loss so với L2 nếu $N$ tăng.
- `random_state=seed`, `tol=1e-3`, `max_iter=1500`. Hai giới hạn của solver dùng chung cho mọi editor. Ghi nhận `ConvergenceWarning` khi đánh giá cấu hình.

**Xếp hạng.** Tính `X @ model.coef_[0].astype(np.float32)`. Với cùng editor, cộng $b$ vào mọi điểm không đổi thứ tự về mặt toán học. Lưu ý mẫu dương lấy ở thời điểm sửa, còn mẫu âm và bài cần chấm đều ở cuối train. Classifier có thể học cả dấu hiệu về độ hoàn thiện của bài bên cạnh chủ đề.

## BPR-MF và LightGCN

[BPR, Rendle và cộng sự (2009)](https://arxiv.org/abs/1205.2618) học để điểm bài đã sửa $i$ cao hơn bài chưa quan sát $j$ của cùng editor $u$. Hai model dùng chung loss, sampler và optimizer. Khác biệt nằm ở cách tạo embedding để tính điểm. Nhóm tự triển khai công thức điểm, phép lan truyền và loss; dùng [PyTorch autograd](https://docs.pytorch.org/docs/stable/notes/autograd.html) để tính gradient và [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html) để cập nhật tham số, như hướng triển khai trong [mã LightGCN của tác giả](https://github.com/gusye1234/LightGCN-PyTorch). Cách này giảm code bộ giải và nguy cơ sai đạo hàm khi ghép nhiều tầng, không thay đổi hàm mục tiêu.

Gọi $E\in\mathbb R^{(U+I)\times d}$ là bảng embedding gốc, $d$ là `dim`. Hàng $u$ ứng với editor, hàng $U+i$ ứng với bài. Đặt $Z=P(E)$ và $f(u,i)=Z_u^\top Z_{U+i}$. **BPR-MF** dùng $P(E)=E$, tương ứng với 0 tầng lan truyền.

**[LightGCN, He và cộng sự (2020)](https://arxiv.org/abs/2002.02126)** dùng đồ thị hai phía từ $R$. Với $D$ là ma trận đường chéo bậc nút và $L$ là `layers`, áp dụng công thức (3)–(8) của paper với trọng số các tầng bằng nhau.

$$
A=\begin{pmatrix}0&R\\R^\top&0\end{pmatrix},\qquad
B=D^{-1/2}AD^{-1/2}.
$$

$$
E^{(0)}=E,\qquad E^{(\ell+1)}=BE^{(\ell)},\qquad
Z=P(E)=\frac{1}{L+1}\sum_{\ell=0}^{L}E^{(\ell)}.
$$

Chuẩn hóa đối xứng giảm đóng góp của mỗi liên kết với nút bậc cao. Tầng 1 trao đổi tín hiệu giữa editor và bài. Tầng 2 nối các bài có chung editor và ngược lại. Lấy trung bình cả tầng 0 giữ thông tin riêng của nút khi các tầng sâu dần làm các biểu diễn giống nhau. Không thêm self-loop, activation hay ma trận trọng số. Cộng các tầng rồi chia một lần.

### Batch và negative sampling

LearnBPR gốc lấy mẫu có hoàn lại từ tập bộ ba và cập nhật bằng SGD. Nhóm duyệt mỗi cạnh dương đúng một lần mỗi epoch để kiểm soát chi phí, lấy một mẫu âm cho mỗi cạnh và dùng Adam theo mini-batch.

1. Tạo `rng = np.random.default_rng(seed)`. Khởi tạo `E = rng.normal(0, 0.05, (U + I, d)).astype(np.float32)`. Độ lệch chuẩn 0,05 là quy ước chung để hai model khởi đầu cùng thang giá trị. Với hai vector độc lập trước lan truyền, độ lệch chuẩn của tích vô hướng là $\sqrt{d}\cdot 0.05^2$, bằng 0,02 ở 64 chiều. Điểm ban đầu gần 0 nên đạo hàm loss xếp hạng chưa bão hòa. Paper LightGCN dùng Xavier, còn [mã PyTorch của tác giả](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/model.py#L103-L110) dùng độ lệch chuẩn 0,1.
2. Dùng tiếp RNG đó cho mọi epoch. Lấy `u, i = R.nonzero()`, xáo trộn vị trí bằng `rng.permutation(R.nnz)` rồi chia theo `batch_size`. Giữ cả batch cuối.
3. [Sampler](../viwiki/shared/sampling.py) rút đều một $j$ ngoài $K_u$ cho từng cạnh. Rút lại đồng thời các vị trí trúng mask đến khi hết. Cho phép lặp giữa các bộ ba. Báo lỗi nếu editor đã biết mọi bài.
4. Cộng $U$ vào chỉ số bài dương và âm đúng một lần trước khi gọi `batch_loss`.

Editor có nhiều cạnh đóng góp nhiều bộ ba hơn trong một epoch. Khi đánh giá, mỗi editor có cùng trọng số. Tối ưu loss theo cặp cũng không trực tiếp tối ưu vị trí trúng trong top 10.

### Loss và gradient

Tính lại $Z$ ở đầu mỗi batch $\mathcal B$ gồm $b$ bộ ba. Trong công thức dưới đây, $i,j$ là chỉ số bài cục bộ và $\lambda$ là `reg`. Đặt $x=Z_u$, $y=Z_{U+i}$, $z=Z_{U+j}$ và $\Delta=x^\top(y-z)$.

$$
\mathcal L=\frac{1}{b}\sum_{(u,i,j)\in\mathcal B}
\left[\log(1+\exp(-\Delta))+
\frac{\lambda}{2}\left(\lVert E_u\rVert_2^2+\lVert E_{U+i}\rVert_2^2+\lVert E_{U+j}\rVert_2^2\right)\right].
$$

Tính phần xếp hạng bằng `torch.nn.functional.softplus(-delta)`. Công thức (15) của LightGCN viết L2 trên toàn bộ $E$. Ở đây dùng cách tính trong [`bpr_loss` của LightGCN-PyTorch](https://github.com/gusye1234/LightGCN-PyTorch/blob/master/code/model.py#L191-L204) trên **embedding gốc theo từng lần xuất hiện** trong batch. Thay bằng weight decay toàn bảng sẽ đổi mức phạt theo nút.

**Gradient tự động.** Embedding gốc là một tensor dense có `requires_grad=True`. Chỉ dùng phép toán PyTorch từ $E$ đến loss; gọi `loss.backward()` sau khi xóa gradient batch trước. Các nút lặp phải được tính theo từng lần xuất hiện, không lấy tập ID phân biệt. Đồ thị $B$ cố định và không học tham số.

Để kiểm chứng gradient trên fixture, đặt $s=-\sigma(-\Delta)/b$ cho từng bộ ba. Cộng $s(y-z)$, $sx$, $-sx$ vào các hàng $u,U+i,U+j$ của $G_Z$. Vì $P^\top=P$, gradient cuối theo $E$ là $g_v=[P(G_Z)]_v+\lambda a_v E_v/b$, với $a_v$ là số lần nút $v$ xuất hiện trong batch. Dùng công thức này hoặc sai phân hữu hạn làm oracle kiểm thử, không triển khai backward riêng.

### Adam

Dùng `torch.optim.Adam([ego], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, foreach=False, fused=False)` trên tensor dense `float32`. `weight_decay=0` vì L2 đã có trong loss. Khởi tạo optimizer một lần mỗi lượt; mỗi batch gọi `zero_grad(set_to_none=True)`, tính loss, `backward()` và `step()` theo thứ tự. Công thức [Adam, Kingma và Ba (2015), thuật toán 1](https://arxiv.org/abs/1412.6980) bên dưới dùng để hiểu và kiểm chứng optimizer; PyTorch quản lý moment và bước $t$.

$$
m\gets\beta_1m+(1-\beta_1)g,\qquad
v\gets\beta_2v+(1-\beta_2)g^2.
$$

$$
E\gets E-\alpha\frac{m/(1-\beta_1^t)}{\sqrt{v/(1-\beta_2^t)}+\epsilon}.
$$

Cập nhật **toàn bộ** $E$ theo từng phần tử. Hàng có gradient bằng 0 vẫn có thể thay đổi do moment từ bước trước. Chạy đủ `epochs`, tính lại $Z$ sau cập nhật cuối trong `torch.no_grad()` để chấm điểm. Không dùng `SparseAdam`. Môi trường tham chiếu chạy CPU; các lượt chính dùng cùng phiên bản, thiết bị và số luồng. Chưa giả định chạy nhanh hơn hoặc cho điểm tốt hơn bộ giải tự viết.

## Tham số

**Giữ cố định** cách chia tập, đặc trưng TF-IDF, quy tắc lấy mẫu, khởi tạo, solver, Adam và cách chấm. **Chọn trên validation 3-core** một trong chín cấu hình của mỗi model theo NDCG@10. Các mức dưới đây xác định phạm vi khảo sát. [Đoạn tạo kế hoạch](architecture.md#kế-hoạch-thực-nghiệm) xác định tổ hợp và thứ tự chính xác. Không có cấu hình mặc định trong [schema](../viwiki/plan.py).

### Hai KNN và Linear SVM

Với mỗi model, thử đủ chín tổ hợp của hai tham số để thấy liệu lựa chọn tốt ở mức này còn phù hợp khi thay tham số kia.

| Tham số | Mức thử | Cơ sở |
|---|---|---|
| KNN · `n` | 20, 40, 80 | [Deshpande và Karypis, mục 6.2.1.3](https://emunix.emich.edu/~wsverdlik/COSC562/ItemBasedTopTen.pdf#page=21) thử từ 10 đến 50, gồm 20 và 40. Nhóm thêm 80 để xem tăng gấp đôi từ 40 có giúp đủ bài nhận điểm hay thêm quá nhiều liên kết yếu. Dùng cùng dải cho ContentKNN để đối chiếu. |
| KNN · `days` | 0, 180, 730 | So trọng số đều với bán rã nửa năm và hai năm. Một cạnh cũ 730 ngày nhận trọng số tương ứng 1, khoảng 0,06 và 0,5. Giữ 0 vì [giảm trọng số dữ liệu cũ có thể làm giảm chất lượng](https://courses.ischool.berkeley.edu/i290-dm/s11/SECURE/p89-koren.pdf#page=4). |
| SVM · `C` | 0.1, 1, 10 | Lấy 1 từ mặc định của [LinearSVC](https://scikit-learn.org/1.8/modules/generated/sklearn.svm.LinearSVC.html). Giảm và tăng mười lần để so mức phạt vi phạm biên ở từng tỷ lệ âm. |
| SVM · `neg_ratio` | 2, 8, 16 | Với ba mẫu dương và đủ ứng viên, lần lượt lấy 16, 24 và 48 mẫu âm. Mức 2 chịu sàn, 8 vượt sàn ngay ở bậc 3, 16 tăng gấp đôi từ 8. Thử 1, 2, 4 sẽ cho cùng 16 mẫu ở bậc 3 với cùng seed. |

Khi phân tích SVM, báo cả số mẫu thực lấy. Dù hai lớp cân bằng, đổi số mẫu làm thay đổi cả $CN$, tức hệ số của loss trung bình so với L2. Với KNN, khoảng 150 chu kỳ bán rã có thể làm trọng số `float32` về 0. Với mức ngắn nhất là 180 ngày, một cạnh trong bốn năm train có tuổi tối đa khoảng 8,12 chu kỳ.

### BPR-MF và LightGCN

[He và cộng sự, mục 4.1.2](https://arxiv.org/pdf/2002.02126#page=6) dùng 64 chiều, Adam với `lr=0.001`, batch 1.024 hoặc 2.048, thử L2 từ $10^{-6}$ đến $10^{-2}$ và 1–4 tầng. Nhóm lấy một mốc chung cho hai model rồi đổi từng tham số quanh mốc. Số lượt bằng nhau giúp giới hạn ngân sách, nhưng chi phí và mức độ bao phủ không gian tham số khác nhau.

| Tham số | Mốc | Thay đổi so với mốc và lý do |
|---|---:|---|
| `dim` | 64 | Thử 32 để giảm một nửa dung lượng bảng embedding và kiểm tra ảnh hưởng của số chiều với lịch sử thưa. |
| `epochs` | 30 | Với batch 2.048, các mức 10, 30 và 90 epoch tương ứng 1.300, 3.900 và 11.700 bước Adam. Ba mức cách nhau ba lần về chi phí cập nhật. |
| `reg` | 0.0001 | Thử 0.00001 và 0.001. Mốc giữa thường hiệu quả trong paper, nhưng [cách tính L2 theo batch](#loss-và-gradient) làm mức phạt phụ thuộc cả tần suất nút. |
| `lr` | 0.001 | Thử 0.003 để kiểm tra bước học lớn hơn. BPR-MF thử thêm 0.0003 để khảo sát chiều ngược lại. |
| `batch_size` | 2048 | Giảm số lần lan truyền so với batch 1.024. Chỉ BPR-MF thử thêm 4.096, làm số lần cập nhật mỗi epoch giảm từ 130 còn 65. |
| `layers` | 2 | Riêng LightGCN dành hai lượt cuối để thử 1 và 3. Mốc 2 như [RecBole](https://github.com/RUCAIBox/RecBole/blob/master/recbole/properties/model/LightGCN.yaml) là độ sâu đầu tiên nối hai bài qua một editor. |

### Điều kiện so sánh

- **Chọn cấu hình.** Chạy một vòng theo danh sách đã duyệt. Hòa chính xác thì ưu tiên thứ tự trong kế hoạch. Nếu điểm vẫn tăng ở 90 epoch, ghi nhận chưa xác định được điểm dừng. Kết luận giới hạn trong các cấu hình đã thử. Không dùng test để chỉnh thiết kế, epoch, tham số hoặc seed.
- **Giải thích cơ chế.** So `days` ở cùng `n` trong một KNN. Để đo riêng lan truyền, ghép BPR-MF và LightGCN theo cùng [số cấu hình](architecture.md#tạo-kế-hoạch-chính) (`candidate` từ 1 đến 7), kiểm tra cùng khởi tạo và chuỗi bộ ba. Cùng seed chưa đủ nếu đổi `dim` vì số lần rút ngẫu nhiên lúc khởi tạo thay đổi. So hai cấu hình thắng riêng chỉ cho biết hiệu quả của hai hệ thống đã chọn.
- **Đọc kết quả.** Ghép theo editor trong cùng kỳ và cùng k. Báo bốn metric, độ phủ và chi phí. Validation và test khác cả độ dài kỳ, mask và tập editor. Nếu đánh giá thêm 5-core, giữ cấu hình đã khóa và học lại từ đầu. Thay k cũng thay danh mục, editor và nhãn, nên không thể quy toàn bộ chênh lệch cho mật độ dữ liệu.
