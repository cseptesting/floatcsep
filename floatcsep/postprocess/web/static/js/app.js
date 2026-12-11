import { getJSON, el, isDark } from "./util.js";

const pages = {
  experiment: () => import("./pages/experiment.js"),
  catalogs: () => import("./pages/catalogs.js"),
  forecasts: () => import("./pages/forecasts.js"),
  results: () => import("./pages/results.js"),
};
const ctx = { manifest: null, page: null, params: {}, win: null };
const root = document.getElementById("page");
const html = document.documentElement;

// theme: the page is drawn again in the new colours
const themeSeg = document.getElementById("theme-seg");
const pressed = () => {
  for (const b of themeSeg.children) b.setAttribute("aria-pressed", String((b.dataset.theme === "dark") === isDark()));
};
themeSeg.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  html.setAttribute("data-theme", b.dataset.theme);
  try { localStorage.setItem("fc-theme", b.dataset.theme); } catch (err) {}
  pressed();
  route();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (!html.getAttribute("data-theme")) { pressed(); route(); }
});
pressed();

// embed: the host page sizes its iframe from the posted height
const embedded = html.hasAttribute("data-embed") && window.parent !== window;
let height = 0;
function postHeight() {
  const h = Math.ceil(document.body.getBoundingClientRect().height);
  if (embedded && h !== height) window.parent.postMessage({ type: "csep-viewer-height", height: h }, "*");
  height = h;
}
if (embedded) new ResizeObserver(postHeight).observe(document.body);

async function route() {
  const [name, query] = (location.hash.replace(/^#\/?/, "") || "experiment").split("?");
  const page = pages[name] ? name : "experiment";
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("active", a.dataset.page === page);
  if (ctx.page && ctx.page.destroy) ctx.page.destroy();
  root.replaceChildren(el("div", { class: "empty" }, "Loading…"));
  ctx.params = Object.fromEntries(new URLSearchParams(query || ""));
  ctx.page = await pages[page]();
  root.replaceChildren();
  try {
    await ctx.page.render(root, ctx);
  } catch (err) {
    console.error(err);
    root.replaceChildren(el("div", { class: "empty" }, `This page could not be built: ${err.message}`));
  }
  postHeight();
}

async function main() {
  try {
    ctx.manifest = await getJSON("manifest.json");
  } catch (err) {
    root.replaceChildren(el("div", { class: "empty" }, "No manifest.json. Run floatcsep export and serve the folder over HTTP."));
    return;
  }
  const m = ctx.manifest, e = m.experiment;
  document.title = `floatCSEP: ${e.name}`;
  document.getElementById("exp-name").textContent = e.name;
  document.getElementById("footer-version").textContent =
    `floatCSEP ${e.floatcsep_version || ""}`.trim() + (e.pycsep_version ? ` · pyCSEP ${e.pycsep_version}` : "");
  for (const l of (m.branding && m.branding.logos) || []) {
    const img = el("img", { src: l.src, alt: l.alt || "" });
    document.getElementById("footer-logos").append(l.url ? el("a", { href: l.url, target: "_blank", rel: "noopener" }, img) : img);
  }
  if (m.grid && m.grid.file) ctx.gridPromise = getJSON(m.grid.file);
  window.addEventListener("hashchange", route);
  route();
}

main();
