// Dùng được khi mất mạng: luôn ưu tiên bản mới trên mạng, chỉ lấy bản lưu khi không tải được.
const CACHE = "cham-binh-luan";
const CORE = [
  "./", "css/style.css", "manifest.webmanifest", "favicon.svg",
  ...["app", "batch", "card", "charts", "csv", "desk", "duty", "engine", "lab", "map", "model", "pen", "quiz", "theme", "ui", "worker"].map((f) => `js/${f}.js`),
  "model/model.json", "model/model.bin", "data/site.json", "data/quiz.json", "data/map.json",
  "fonts/playwrite-vn.woff2",
  ...["vietnamese", "latin"].flatMap((s) => [400, 600, 800].map((w) => `fonts/be-vietnam-pro-${s}-${w}-normal.woff2`)),
];

addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(CORE)));
  skipWaiting();
});
addEventListener("activate", (e) => e.waitUntil(clients.claim()));
addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin || url.pathname.endsWith(".zip")) return;
  e.respondWith((async () => {
    const cache = await caches.open(CACHE);
    try {
      const response = await fetch(e.request);
      if (response.ok) e.waitUntil(cache.put(e.request, response.clone()));
      return response;
    } catch (error) {
      const saved = await cache.match(e.request, { ignoreSearch: true }) ?? (e.request.mode === "navigate" ? await cache.match("./") : null);
      if (saved) return saved;
      throw error;
    }
  })());
});
