const storageKey = "miniann.language";

function preferredLanguage() {
  try {
    return localStorage.getItem(storageKey) === "zh-CN" ? "zh-CN" : "en";
  } catch {
    return "en";
  }
}

export let language = preferredLanguage();
export const t = (english, chinese) => language === "zh-CN" ? chinese : english;

export function initLanguage(onChange = () => {}) {
  const select = document.getElementById("language");
  const text = [...document.querySelectorAll("[data-zh]")].map(node => [node, node.textContent]);
  const labels = [...document.querySelectorAll("[data-zh-label]")].map(node => [node, node.getAttribute("aria-label")]);
  const title = document.querySelector("title");
  const englishTitle = title.textContent;
  const description = document.querySelector('meta[name="description"][data-zh-content]');
  const englishDescription = description?.content;

  function apply() {
    document.documentElement.lang = language;
    select.value = language;
    title.textContent = t(englishTitle, title.dataset.zhTitle ?? englishTitle);
    if (description) description.content = t(englishDescription, description.dataset.zhContent);
    text.forEach(([node, english]) => { node.textContent = t(english, node.dataset.zh); });
    labels.forEach(([node, english]) => node.setAttribute("aria-label", t(english, node.dataset.zhLabel)));
    onChange();
  }

  apply();
  select.addEventListener("change", () => {
    language = select.value === "zh-CN" ? "zh-CN" : "en";
    try { localStorage.setItem(storageKey, language); } catch { /* Storage can be disabled. */ }
    apply();
  });
}
