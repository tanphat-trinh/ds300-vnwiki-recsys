// A synthetic profile has equal-strength, same-day edits. Only sparse edges are stored.
function rankSeeds(graph, selected, model) {
  const scores = new Map();
  const ordered = [...selected].sort((a, b) => graph.seeds[a] - graph.seeds[b]);
  const seen = new Set(ordered.map((i) => graph.seeds[i]));
  for (const i of ordered) {
    const row = graph[model][i];
    for (let j = 0; j < row.length; j += 2) {
      const id = row[j];
      if (seen.has(id)) continue;
      const weight = Math.fround(row[j + 1]);
      const hit = scores.get(id) || { id, score: 0, parts: [] };
      hit.score = Math.fround(hit.score + weight);
      hit.parts.push({ id: graph.seeds[i], weight });
      scores.set(id, hit);
    }
  }
  return [...scores.values()].sort((a, b) => b.score - a.score || a.id - b.id);
}

function normalized(text) {
  return text
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .replaceAll("đ", "d")
    .trim();
}
const examples = [
  ["Đô thị", "Đà Nẵng", "Hà Nội"],
  ["Thiên văn", "Hệ Mặt Trời", "Mặt Trăng"],
  ["Bóng đá", "Lionel Messi", "Cristiano Ronaldo"],
  ["Cờ vua", "Cờ vua"],
];
let custom = true,
  choices = [],
  seedTitles = [],
  personalModel = "ItemKNN",
  sampleModel = "LightGCN";
let live = {},
  changes = new Map();
function initExplore() {
  seedTitles = data.explore.seeds.map((id) => data.articles[id][0]);
  get("examples").innerHTML = examples
    .map(([name], i) => '<button onclick="preset(' + i + ')">' + name + "</button>")
    .join("");
  get("search").addEventListener("input", searchSeeds);
  get("search").addEventListener("keydown", (e) => {
    if (e.key === "Enter") get("matches").querySelector("button")?.click();
    if (e.key === "Escape") clearSearch();
  });
  chooseMode(true);
  preset(0);
}
function chooseMode(next) {
  custom = next;
  get("picker").hidden = !custom;
  get("saved").hidden = custom;
  get("manual").setAttribute("aria-pressed", custom);
  get("existing").setAttribute("aria-pressed", !custom);
  model.replaceChildren();
  const names = custom ? ["ContentKNN", "ItemKNN"] : Object.keys(data.out);
  for (const name of names) model.add(new Option(name, name));
  model.value = custom ? personalModel : sampleModel;
  changes.clear();
  applyFilters();
}
function updateChoices(next) {
  const before = (live[model.value] || []).slice(0, limit);
  choices = next;
  clearSearch();
  for (const name of ["ContentKNN", "ItemKNN"])
    live[name] = rankSeeds(data.explore, choices, name);
  changes.clear();
  if (custom && before.length) {
    live[model.value].slice(0, limit).forEach(({ id }, i) => {
      const old = before.findIndex((r) => r.id === id);
      if (old !== i)
        changes.set(id, old < 0 ? "Mới" : (old > i ? "↑ " : "↓ ") + Math.abs(old - i));
    });
  }
  get("chosen").innerHTML = choices
    .map(
      (i) =>
        '<button onclick="removeSeed(' +
        i +
        ')" title="Bỏ bài này">' +
        esc(seedTitles[i]) +
        " ×</button>",
    )
    .join("");
  get("search").disabled = choices.length >= 5;
  get("search").placeholder = choices.length >= 5 ? "Đã chọn đủ 5 bài" : "Tìm bài, ví dụ Cờ vua";
  get("clear").hidden = !choices.length;
  get("counter").textContent = choices.length + "/5";
  view(activeTab);
}
function preset(i) {
  const ids = examples[i]
    .slice(1)
    .map((s) => seedTitles.indexOf(s))
    .filter((i) => i >= 0);
  updateChoices(ids.length ? ids : [0]);
}
function addSeed(i) {
  if (!choices.includes(i) && choices.length < 5) updateChoices([...choices, i]);
}
function removeSeed(i) {
  updateChoices(choices.filter((x) => x !== i));
}
function clearSearch() {
  get("search").value = "";
  get("matches").replaceChildren();
}
function searchSeeds() {
  const q = normalized(get("search").value);
  if (!q) return clearSearch();
  const found = seedTitles
    .map((title, i) => ({ i, pos: normalized(title).indexOf(q) }))
    .filter(({ i, pos }) => pos >= 0 && !choices.includes(i))
    .sort((a, b) => a.pos - b.pos || seedTitles[a.i].length - seedTitles[b.i].length)
    .slice(0, 6);
  get("matches").innerHTML = found.length
    ? found
        .map(
          ({ i }) => '<button onclick="addSeed(' + i + ')">+ ' + esc(seedTitles[i]) + "</button>",
        )
        .join("")
    : "Không tìm thấy trong danh sách. Thử từ khóa khác.";
}
function ranking(name) {
  return custom
    ? live[name].slice(0, limit).map((row) => row.id)
    : data.out[name][user].slice(0, limit);
}
function explain(rank) {
  const { parts, score } = live[selectedModel][rank - 1];
  const content = selectedModel === "ContentKNN";
  const summary = content ? "Nội dung gần với" : "Có biên tập viên chung với";
  const reasons = parts
    .map((p) => esc(data.articles[p.id][0]) + " (" + p.weight.toFixed(3) + ")")
    .join(" + ");
  return (
    '<details class="why"><summary>Vì sao gợi ý? <span>· ' +
    score.toFixed(3) +
    "</span></summary><div>" +
    summary +
    " " +
    reasons +
    ". Điểm là tổng độ tương đồng cosine trên các liên kết được giữ lại, không phải xác suất.</div></details>"
  );
}
