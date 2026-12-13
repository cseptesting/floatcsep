import { getJSON, el, isDark } from "./util.js";
import { timebar } from "./timebar.js";

const pages = {
  experiment: () => import("./pages/experiment.js"),
  catalogs: () => import("./pages/catalogs.js"),
  forecasts: () => import("./pages/forecasts.js"),
  results: () => import("./pages/results.js"),
};
const ctx = { manifest: null, page: null, params: {}, win: null, model: null };
let tb = null, keepScroll = false;
const tbHost = el("div", { class: "panel tb-panel", "aria-label": "Time window and model" });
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
  reset();
  route();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  if (!html.getAttribute("data-theme")) { pressed(); reset(); route(); }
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

// each page is built once and kept, hidden, while another is shown; links that change more
// than the window or model build it again
const views = {};
const base = (q) => {
  const p = new URLSearchParams(q || "");
  p.delete("win");
  p.delete("model");
  return p.toString();
};

function reset() {
  for (const [k, v] of Object.entries(views)) {
    if (v.mod && v.mod.destroy) v.mod.destroy();
    v.node.remove();
    delete views[k];
  }
  warmed = false;
}

function build(page, b, c) {
  const node = el("div", { class: "view off" }, el("div", { class: "empty" }, "Loading…"));
  root.append(node);
  const v = views[page] = { node, base: b, win: c.win, model: c.model };
  v.ready = (async () => {
    v.mod = await pages[page]();
    node.replaceChildren();
    try {
      await v.mod.render(node, c);
    } catch (err) {
      console.error(err);
      node.replaceChildren(el("div", { class: "empty" }, `This page could not be built: ${err.message}`));
    }
  })();
  return v;
}

// once the first page is up, the others are built in the background so switching is instant
let warmed = false;
const idle = (f) => (window.requestIdleCallback ? requestIdleCallback(f, { timeout: 2000 }) : setTimeout(f, 200));
function warm() {
  const next = Object.keys(pages).find((k) => !views[k]);
  if (next) build(next, "", Object.assign(Object.create(ctx), { params: { win: ctx.win, model: ctx.model } })).ready.then(() => idle(warm));
}

async function route() {
  const [name, query] = (location.hash.replace(/^#\/?/, "") || "experiment").split("?");
  const page = pages[name] ? name : "experiment";
  for (const a of document.querySelectorAll("#nav a")) a.classList.toggle("active", a.dataset.page === page);
  ctx.params = Object.fromEntries(new URLSearchParams(query || ""));
  if (ctx.params.win) ctx.win = ctx.params.win;
  if (ctx.params.model) ctx.model = ctx.params.model;
  if (tb) {
    if (!ctx.params.win && ctx.win) ctx.params.win = ctx.win;
    if (!ctx.params.model && ctx.model) ctx.params.model = ctx.model;
  }
  const y = keepScroll ? window.scrollY : 0;
  keepScroll = false;
  for (const v of Object.values(views)) v.node.classList.add("off");
  let v = views[page];
  const b = base(query);
  if (v && b && b !== v.base) {
    await v.ready;
    if (v.mod.destroy) v.mod.destroy();
    v.node.remove();
    v = null;
  }
  if (!v) v = build(page, b, ctx);
  v.node.classList.remove("off");
  await v.ready;
  ctx.page = v.mod;
  if (v.mod.pick && (v.win !== ctx.win || v.model !== ctx.model)) v.mod.pick(ctx.win, ctx.model);
  Object.assign(v, { win: ctx.win, model: ctx.model });
  // the time bar heads the right column of the page shown
  if (tb) {
    const slot = v.node.querySelector(".span-8");
    if (slot && tbHost.parentNode !== slot) slot.prepend(tbHost);
    tbHost.hidden = !slot;
    tb.sync();
  }
  window.scrollTo(0, y);
  postHeight();
  if (!warmed && !embedded) {
    warmed = true;
    idle(warm);
  }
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
  const td = m.experiment.exp_class === "Time-Dependent" && m.time_windows.length > 1;
  if (td) {
    const w = m.time_windows;
    ctx.model = ctx.model || m.models[0].id;
    // a pick in the time bar updates the shown page in place when it can, else routes to it again
    tb = await timebar(tbHost, ctx, () => {
      const [name, query] = (location.hash.replace(/^#\/?/, "") || "experiment").split("?");
      const url = `#/${name}?${new URLSearchParams({ ...Object.fromEntries(new URLSearchParams(query || "")), win: ctx.win, model: ctx.model })}`;
      if (ctx.page && ctx.page.pick) {
        ctx.page.pick(ctx.win, ctx.model);
        history.replaceState(null, "", url);
      } else {
        keepScroll = true;
        location.hash = url;
      }
    }).catch((e) => { console.warn("timebar", e); return null; });
    ctx.win = ctx.win || w[w.length - 1].id;
    if (tb) html.setAttribute("data-timebar", "");
  }
  window.addEventListener("fc-keep", (e) => {
    const d = e.detail || {};
    if (d.win) ctx.win = d.win;
    if (d.model) ctx.model = d.model;
    if (tb) tb.sync();
  });
  window.addEventListener("hashchange", route);
  route();
}

main();
