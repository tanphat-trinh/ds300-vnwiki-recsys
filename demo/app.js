const icons = {
  help: '<circle cx="12" cy="12" r="9.5"/><path d="M9 9a3 3 0 1 1 5 2c-1.4 1-2 1-2 3m0 3h.01"/>',
  tune: '<path d="M2 5h4m4 0h12M2 12h12m4 0h4M2 19h6m4 0h10"/><circle cx="8" cy="5" r="2"/><circle cx="16" cy="12" r="2"/><circle cx="10" cy="19" r="2"/>',
  person: '<circle cx="12" cy="7" r="4"/><path d="M4 21v-2a8 6 0 0 1 16 0v2"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  arrow: '<path d="M3 12h17m-7-7 7 7-7 7"/>',
  shield:
    '<path d="M12 2 3.5 5v6c0 6 5 9 8.5 11 3.5-2 8.5-5 8.5-11V5Z"/><path d="m8.5 12 2.5 2.5 5-5"/>',
  switch: '<path d="M3 7h18l-4-4M21 17H3l4 4"/>',
  ext: '<path d="M10 5H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-5M14 3h7v7M21 3 10 14"/>',
  next: '<path d="m9 6 6 6-6 6"/>',
  prev: '<path d="m15 6-6 6 6 6"/>',
};
function icon(n, s = 19) {
  return (
    '<svg class="' +
    (n === "person" ? "left" : "") +
    '" width="' +
    s +
    '" height="' +
    s +
    '" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">' +
    icons[n] +
    "</svg>"
  );
}
document
  .querySelectorAll("i")
  .forEach(
    (el) =>
      (el.outerHTML = icon(el.dataset.icon, { tune: 24, shield: 17, help: 20 }[el.dataset.icon])),
  );
const pad = (n) => String(n).padStart(2, "0"),
  esc = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const get = (id) => document.getElementById(id);
const list = get("list"),
  profile = get("profile"),
  model = get("model");
const data = JSON.parse(get("payload").textContent || "null");
const tabs = document.querySelectorAll(".tab");
const pageSize = 3;
let currentPage = 0,
  selectedLimit = 10,
  limit,
  user,
  selectedModel,
  activeTab = 0;
if (data) {
  const names = Object.keys(data.out);
  const count = data.out[names[0]].length;
  for (let i = 0; i < count; i++) profile.add(new Option("Hồ sơ mẫu " + pad(i + 1), i));
  profile.selectedIndex = Math.min(2, count - 1);
  for (const el of [profile, model])
    el.onchange = () => {
      changes.clear();
      applyFilters();
    };
  get("online").onchange = () => {
    if (activeTab === 0 && (!custom || choices.length)) render(currentPage);
  };
  document.body.classList.add("ready");
  limit = 10;
  get("limit").firstElementChild.setAttribute("aria-pressed", "true");
  initExplore();
}
function pick(n) {
  changes.clear();
  selectedLimit = n;
  document.querySelectorAll("fieldset button").forEach((button, i) => {
    const active = n === 10 * (i + 1);
    button.classList.toggle("on", active);
    button.setAttribute("aria-pressed", active);
  });
  applyFilters();
}
function applyFilters() {
  limit = selectedLimit;
  user = Number(profile.value);
  selectedModel = model.value;
  if (custom) personalModel = selectedModel;
  else sampleModel = selectedModel;
  get("privacy").textContent = custom
    ? "Lựa chọn chỉ lưu trong phiên này."
    : "Hồ sơ đã được ẩn danh.";
  view(activeTab);
}
function view(index) {
  activeTab = index;
  pendingImages?.abort();
  get("compareButton").textContent = index === 1 ? "Xem gợi ý" : "So sánh mô hình";
  document.body.classList.toggle("metrics-view", index === 2);
  tabs.forEach((tab, i) => {
    tab.classList.toggle("active", index === i);
    if (index === i) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  document.querySelector("h1").textContent = tabs[index].textContent;
  document.title = "VNWiki · " + tabs[index].textContent;
  get("sub").textContent = [
    custom
      ? "Chọn vài bài bạn quan tâm để khám phá bài viết liên quan."
      : "Khám phá gợi ý từ năm mô hình trên hồ sơ ẩn danh.",
    custom
      ? "So sánh gợi ý theo nội dung và theo người cùng biên tập."
      : "Đối chiếu các bài viết được gợi ý cho cùng một hồ sơ.",
    "Tập kiểm tra 3-core gồm " + profile.length + " biên tập viên.",
  ][index];
  get("credits").replaceChildren();
  get("photoCredits").replaceChildren();
  if (custom && !choices.length && index !== 2) {
    list.innerHTML =
      '<h2>Bạn muốn khám phá chủ đề nào?</h2><p class="hint">Tìm một bài hoặc chọn một trong các chủ đề gợi ý để bắt đầu.</p>';
    return;
  }
  if (index === 0) render(0);
  if (index === 1) compare();
  if (index === 2) metrics();
}
function articleUrl(id) {
  return "https://vi.wikipedia.org/w/index.php?curid=" + id;
}
function authors(ids) {
  const unique = [...new Set(ids)];
  get("credits").innerHTML =
    "<b>Nguồn trích đoạn</b><br>" +
    unique
      .map((id) => {
        const [title, , revision] = data.articles[id];
        return (
          esc(title) +
          ' · <a target="_blank" rel="noopener" href="https://vi.wikipedia.org/w/index.php?oldid=' +
          revision +
          '">Bản lưu</a> · <a target="_blank" rel="noopener" href="' +
          articleUrl(id) +
          '&amp;action=history">Tác giả</a>'
        );
      })
      .join("<br>");
  for (const id of unique) {
    const photo = data.photos?.[id];
    if (!photo) continue;
    const link = document.createElement("a");
    link.href = photo.source;
    link.textContent = photo.credit;
    link.target = "_blank";
    link.rel = "noopener";
    get("photoCredits").append(link);
    if (photo.license) {
      const license = link.cloneNode();
      license.href = photo.license;
      license.textContent = "Giấy phép";
      get("photoCredits").append(" · ", license);
    }
    get("photoCredits").append(document.createElement("br"));
  }
}
function table(kind, labels, rows) {
  return (
    '<div class="scroll" tabindex="0"><table class="' +
    kind +
    '"><thead><tr>' +
    labels.map((s) => '<th scope="col">' + s + "</th>").join("") +
    "</tr></thead><tbody>" +
    rows.map((row) => "<tr>" + row + "</tr>").join("") +
    "</tbody></table></div>"
  );
}
function compare() {
  const names = custom ? ["ContentKNN", "ItemKNN"] : Object.keys(data.out);
  const orders = names.map(ranking);
  const ids = orders.flat();
  const shared = orders[0].filter((id) => orders.every((order) => order.includes(id)));
  const rows = Array.from({ length: Math.max(...orders.map((o) => o.length)) }, (_, i) => {
    const cells = orders.map((order, col) => {
      const id = order[i];
      if (!id) return "<td>—</td>";
      return (
        '<td class="' +
        (names[col] === selectedModel ? "chosen" : "") +
        '"><a target="_blank" rel="noopener" href="' +
        articleUrl(id) +
        '">' +
        esc(data.articles[id][0]) +
        "</a>" +
        (shared.includes(id) ? '<small class="match">Chung</small>' : "") +
        "</td>"
      );
    });
    return "<td>" + (i + 1) + "</td>" + cells.join("");
  });
  const label = custom
    ? choices.map((i) => esc(seedTitles[i])).join(" · ")
    : profile.selectedOptions[0].textContent;
  list.innerHTML =
    '<div class="hrow"><h2>Top ' +
    limit +
    " · " +
    label +
    '</h2><button class="link" onclick="view(0)">Xem ' +
    selectedModel +
    icon("next") +
    '</button></div><p class="hint">' +
    shared.length +
    " bài xuất hiện trong cả " +
    names.length +
    " danh sách. Tổng cộng " +
    new Set(ids).size +
    " bài khác nhau.</p>" +
    table(custom ? "pair" : "compare", ["Hạng", ...names], rows);
  authors(ids);
}
function metrics() {
  const keys = ["ndcg10", "recall10", "ndcg20", "recall20"];
  const max = keys.map((k) => Math.max(...Object.values(data.bench).map((b) => b[k])));
  const rows = Object.entries(data.bench).map(
    ([name, b]) =>
      "<td>" +
      name +
      "</td>" +
      keys
        .map(
          (k, i) =>
            '<td class="' + (max[i] === b[k] ? "best" : "") + '">' + b[k].toFixed(5) + "</td>",
        )
        .join(""),
  );
  list.innerHTML =
    '<div class="hrow"><h2>So sánh chất lượng khuyến nghị</h2><button class="link" onclick="view(0)">Xem gợi ý ' +
    icon("next") +
    '</button></div><p class="hint">Giá trị cao nhất mỗi cột được tô đậm. Kết quả được tính trung bình theo biên tập viên.</p>' +
    table("metrics", ["Mô hình", "NDCG@10", "Recall@10", "NDCG@20", "Recall@20"], rows) +
    '<p class="hint"><b>Recall@K</b> cho biết trong số các bài thuộc danh mục mà mỗi biên tập viên sửa lần đầu trong kỳ, bao nhiêu phần trăm nằm trong K gợi ý đầu. Bảng hiển thị tỷ lệ từ 0 đến 1.<br><b>NDCG@K</b> ưu tiên các bài dự đoán đúng ở thứ hạng cao và chuẩn hóa theo thứ tự lý tưởng.</p>';
}
function excerpt(lead) {
  const text = lead.replace(/\s+([,.)])/g, "$1").trim();
  const end = text.search(/\.\s/);
  if (end >= 50 && end < 155) return text.slice(0, end + 1);
  if (text.length <= 145) return text;
  const chunk = text.slice(0, 145);
  const last = chunk.lastIndexOf(", ");
  return (last >= 85 ? chunk.slice(0, last) : chunk.replace(/\s+\S*$/, "")) + "…";
}
function articleRow(id, rank) {
  const [title, lead] = data.articles[id],
    url = articleUrl(id);
  const delta = custom ? changes.get(id) : null;
  const badge = delta ? '<span class="delta">' + delta + "</span>" : "";
  const target = ' target="_blank" rel="noopener" href="' + url + '"';
  return (
    '<div class="row"><span class="rank">' +
    pad(rank) +
    badge +
    "</span>" +
    thumb(id) +
    '<div class="copy"><a class="title"' +
    target +
    ">" +
    esc(title) +
    icon("ext", 16) +
    "</a><p>" +
    esc(excerpt(lead)) +
    "</p>" +
    (custom ? explain(rank) : "") +
    "</div>" +
    '<a class="more" aria-label="Mở bài hạng ' +
    rank +
    '"' +
    target +
    ">" +
    icon("next", 18) +
    "</a></div>"
  );
}
function switchModel() {
  model.selectedIndex = (model.selectedIndex + 1) % model.length;
  changes.clear();
  applyFilters();
}
function render(page) {
  currentPage = page;
  const order = ranking(selectedModel),
    count = order.length;
  const from = page * pageSize,
    to = Math.min(from + pageSize, count),
    total = Math.ceil(count / pageSize);
  const rec = order.slice(from, to);
  authors(rec);
  let html =
    '<div class="hrow"><h2>' +
    count +
    ' bài viết đề xuất</h2><button class="link" onclick="switchModel()">' +
    icon("switch") +
    " Thử " +
    model.options[(model.selectedIndex + 1) % model.length].text +
    "</button></div>";
  if (custom)
    html +=
      '<p class="method">' +
      (selectedModel === "ContentKNN"
        ? "ContentKNN ưu tiên các bài có tiêu đề và đoạn mở đầu tương tự."
        : "ItemKNN ưu tiên các bài có chung biên tập viên, kể cả khi chủ đề khác nhau.") +
      "</p>";
  if (!count) {
    list.innerHTML = html + "<p>Chưa có bài phù hợp. Hãy thử một bài khác.</p>";
    return;
  }
  html += rec.map((id, i) => articleRow(id, from + i + 1)).join("");
  html +=
    '<div class="bottom"><span>Hiển thị ' +
    (from + 1) +
    "–" +
    to +
    " trong " +
    count +
    ' bài viết</span><div class="pager">';
  for (let j = -1; j <= total; j++) {
    const n = j < 0 ? page - 1 : j === total ? page + 1 : j;
    const label = j < 0 ? "Trang trước" : j === total ? "Trang sau" : "Trang " + (j + 1);
    const content = j < 0 ? icon("prev", 16) : j === total ? icon("next", 16) : j + 1;
    html +=
      '<button aria-label="' +
      label +
      '" ' +
      (n < 0 || n >= total ? "disabled" : "") +
      (j === page ? ' class="current" aria-current="page"' : "") +
      ' onclick="render(' +
      n +
      ')">' +
      content +
      "</button>";
  }
  list.innerHTML = html + "</div></div>";
  loadImages();
}
