const imageCache = new Map();
let pendingImages;
function thumb(id) {
  const letter = Array.from(data.articles[id][0])[0];
  return (
    '<div class="pic cover" data-page="' +
    id +
    '" aria-hidden="true"><span>' +
    esc(letter) +
    "</span></div>"
  );
}
function showImage(el, src, source, credit) {
  const img = new Image();
  img.alt = "";
  img.referrerPolicy = "no-referrer";
  const link = document.createElement("a");
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  link.href = source;
  link.title = credit;
  link.setAttribute("aria-label", "Nguồn ảnh · " + credit);
  img.onload = () => {
    link.append(img);
    el.removeAttribute("aria-hidden");
    el.replaceChildren(link);
  };
  img.src = src;
}
async function loadImages() {
  pendingImages?.abort();
  const missing = [];
  for (const el of list.querySelectorAll(".cover")) {
    const id = el.dataset.page,
      photo = data.photos?.[id];
    if (photo)
      showImage(
        el,
        "data:image/" + (photo.format || "png") + ";base64," + photo.image,
        photo.source,
        photo.credit,
      );
    else if (get("online").checked) missing.push(el);
  }
  if (!missing.length) return;
  const unknown = missing.map((el) => el.dataset.page).filter((id) => !imageCache.has(id));
  if (unknown.length && navigator.onLine) {
    const controller = new AbortController();
    pendingImages = controller;
    const timer = setTimeout(() => controller.abort(), 12000);
    try {
      const params = new URLSearchParams({
        action: "query",
        prop: "pageimages",
        piprop: "name|thumbnail",
        pilicense: "free",
        pithumbsize: 320,
        pilimit: 10,
        format: "json",
        formatversion: 2,
        origin: "*",
        pageids: unknown.join("|"),
      });
      const res = await fetch("https://vi.wikipedia.org/w/api.php?" + params, {
        signal: controller.signal,
        credentials: "omit",
        referrerPolicy: "no-referrer",
      });
      if (!res.ok) return;
      const { query } = await res.json();
      for (const page of query.pages) {
        imageCache.set(String(page.pageid), page);
      }
    } catch {
      // The recommendation list remains usable offline or after a network timeout.
    } finally {
      clearTimeout(timer);
    }
  }
  for (const el of missing) {
    const page = imageCache.get(el.dataset.page);
    if (!page?.thumbnail || !page.pageimage || !el.isConnected) continue;
    const url = new URL(page.thumbnail.source);
    if (
      url.protocol !== "https:" ||
      !["upload.wikimedia.org", "thumb.wikimedia.org"].includes(url.hostname)
    )
      continue;
    const wiki = url.pathname.includes("/commons/")
      ? "commons.wikimedia.org"
      : "vi.wikipedia.org";
    showImage(
      el,
      url.href,
      "https://" + wiki + "/wiki/File:" + encodeURIComponent(page.pageimage),
      page.pageimage,
    );
  }
}
