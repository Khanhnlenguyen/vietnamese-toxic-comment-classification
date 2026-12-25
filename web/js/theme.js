// Chạy trước khi vẽ trang để không bị nháy màu.
(() => {
  let saved = null;
  try {
    saved = localStorage.getItem("theme");
  } catch {}
  const dark = saved ? saved === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.classList.add("js");
  document.documentElement.dataset.theme = dark ? "dark" : "light";
})();
