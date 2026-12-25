const by = (id) => document.getElementById(id);
const WORDS = [[30, "Dễ tính"], [50, "Hơi dễ"], [60, "Vừa phải"], [80, "Nghiêm"], [101, "Rất nghiêm"]];

const saved = { enabled: true, strict: 50, whole: false, ...(await chrome.storage.local.get(["enabled", "strict", "whole"])) };
const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });

function sync() {
  by("enabled").checked = saved.enabled;
  by("whole").checked = saved.whole;
  by("strict").value = saved.strict;
  by("word").textContent = WORDS.find(([limit]) => saved.strict < limit)[1];
  by("strict-row").hidden = !saved.whole;
}
async function tally() {
  const badge = tab?.id ? await chrome.action.getBadgeText({ tabId: tab.id }) : "";
  by("count").textContent = badge ? `Đã làm mờ ${badge} chỗ trên trang này.` : "Chưa làm mờ gì trên trang này.";
}

for (const id of ["enabled", "whole"])
  by(id).addEventListener("change", (e) => {
    saved[id] = e.target.checked;
    chrome.storage.local.set({ [id]: saved[id] });
    sync();
    setTimeout(tally, 900);
  });
by("strict").addEventListener("input", (e) => ((saved.strict = +e.target.value), sync()));
by("strict").addEventListener("change", () => (chrome.storage.local.set({ strict: saved.strict }), setTimeout(tally, 900)));

by("here").addEventListener("click", async () => {
  try {
    await chrome.scripting.insertCSS({ target: { tabId: tab.id }, files: ["content.css"] });
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
    by("here").textContent = "Đã bật";
    by("here").disabled = true;
    setTimeout(tally, 1200);
  } catch {
    by("here").textContent = "Trang này không cho phép";
  }
});

sync();
tally();
