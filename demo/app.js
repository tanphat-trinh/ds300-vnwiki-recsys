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
let selectedLimit = 10,
  limit,
  user,
  selectedModel,
  activeTab = 0;
if (data) {
  const names = Object.keys(data.out);
  const count = data.out[names[0]].length;
  for (let i = 0; i < count; i++) profile.add(new Option("Hồ sơ mẫu " + pad(i + 1), i));
  for (const name of names) model.add(new Option(name, name));
  profile.selectedIndex = Math.min(2, count - 1);
  model.value = "LightGCN";
  for (const el of [profile, model]) el.onchange = applyFilters;
  for (const { source, credit } of Object.values(data.photos || {})) {
    const link = document.createElement("a");
    link.textContent = credit;
    link.href = source;
    get("photoCredits").append(link, document.createElement("br"));
  }
  document.body.classList.add("ready");
  pick(10);
}
function pick(n) {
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
  view(activeTab);
}
function view(index) {
  activeTab = index;
  document.body.classList.toggle("metrics-view", index === 2);
  tabs.forEach((tab, i) => {
    tab.classList.toggle("active", index === i);
    if (index === i) tab.setAttribute("aria-current", "page");
    else tab.removeAttribute("aria-current");
  });
  document.querySelector("h1").textContent = tabs[index].textContent;
  document.title = "VNWiki · " + tabs[index].textContent;
  get("sub").textContent = [
    "Tìm bài viết mới để biên tập trên Wikipedia tiếng Việt.",
    "Đối chiếu các bài viết được gợi ý cho cùng một hồ sơ.",
    "Tập kiểm tra 3-core gồm " + profile.length + " biên tập viên.",
  ][index];
  get("credits").replaceChildren();
  if (index === 0) render(0);
  if (index === 1) compare();
  if (index === 2) metrics();
}
function articleUrl(id) {
  return "https://vi.wikipedia.org/w/index.php?oldid=" + data.articles[id][2];
}
function authors(ids) {
  const unique = [...new Set(ids)];
  get("credits").innerHTML =
    "Lịch sử tác giả của các bài đang hiển thị<br>" +
    unique
      .map(
        (id) =>
          '<a target="_blank" rel="noopener" href="https://vi.wikipedia.org/w/index.php?curid=' +
          id +
          '&amp;action=history">' +
          esc(data.articles[id][0]) +
          "</a>",
      )
      .join(" · ");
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
  const names = Object.keys(data.out);
  const ids = [];
  const rows = Array.from({ length: limit }, (_, i) => {
    const cells = names.map((name) => {
      const id = data.out[name][user][i];
      ids.push(id);
      return (
        '<td class="' +
        (name === selectedModel ? "chosen" : "") +
        '"><a target="_blank" rel="noopener" href="' +
        articleUrl(id) +
        '">' +
        esc(data.articles[id][0]) +
        "</a></td>"
      );
    });
    return "<td>" + (i + 1) + "</td>" + cells.join("");
  });
  list.innerHTML =
    '<div class="hrow"><h2>Top ' +
    limit +
    " · " +
    profile.selectedOptions[0].textContent +
    '</h2><button class="link" onclick="view(0)">Xem ' +
    selectedModel +
    icon("next") +
    '</button></div><p class="hint">Cột màu xanh đánh dấu mô hình đang chọn. Mỗi hàng là một thứ hạng.</p>' +
    table("compare", ["Hạng", ...names], rows);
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
  const photo = data.photos?.[id];
  const thumb = photo
    ? '<img class="pic" alt="" src="data:image/png;base64,' + photo.image + '">'
    : "";
  const target = ' target="_blank" rel="noopener" href="' + url + '"';
  return (
    '<div class="row"><span class="rank">' +
    pad(rank) +
    "</span>" +
    thumb +
    '<div class="copy"><a class="title"' +
    target +
    ">" +
    esc(title) +
    icon("ext", 16) +
    "</a><p>" +
    esc(excerpt(lead)) +
    "</p></div>" +
    '<a class="more" aria-label="Mở bài hạng ' +
    rank +
    '"' +
    target +
    ">" +
    icon("next", 18) +
    "</a></div>"
  );
}
function render(page) {
  const from = page * pageSize,
    to = Math.min(from + pageSize, limit),
    total = Math.ceil(limit / pageSize);
  const rec = data.out[selectedModel][user].slice(from, to);
  authors(rec);
  let html =
    '<div class="hrow"><h2>' +
    limit +
    ' bài viết đề xuất</h2><button class="link" onclick="view(1)">' +
    icon("switch") +
    " So sánh mô hình</button></div>";
  html += rec.map((id, i) => articleRow(id, from + i + 1)).join("");
  html +=
    '<div class="bottom"><span>Hiển thị ' +
    (from + 1) +
    "–" +
    to +
    " trong " +
    limit +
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
}
