import { el, panel, seg, fmt, doiBadge, regionMap, seriesColor, css, getJSON, TEST_TYPES } from "../util.js";
import { makeChart, disposeChart, chartNode, chrome, axis } from "../charts.js";
import { GridLayer } from "../gridlayer.js";

let map = null, chart = null, setWin = null;

const PRINCIPLES = [["F", "Findable"], ["A", "Accessible"], ["I", "Interoperable"], ["R", "Reusable"]];
const NS = "http://www.w3.org/2000/svg";

const link = (href, text) => el("a", { href, target: "_blank", rel: "noopener" }, text);
const file = (p) => (p ? String(p).split(/[\\/]/).pop() : null);
const capital = (s) => (s ? s[0].toUpperCase() + s.slice(1) : null);

function code(v) {
  if (v === null || v === undefined) return null;
  return el("code", {}, typeof v === "object" ? JSON.stringify(v) : String(v));
}

function props(pairs) {
  const dl = el("dl", { class: "props" });
  for (const [k, v] of pairs) if (v !== null && v !== undefined && v !== "") dl.append(el("dt", {}, k), el("dd", {}, v));
  return dl;
}

function svg(tag, attrs) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
}

// F-UJI scores: one quarter of the ring per principle, filled up to its score
function fairPie(f) {
  const r0 = 18, r1 = 34, c = 36;
  const pie = svg("svg", { width: 2 * c, height: 2 * c });
  const pt = (r, a) => `${c + r * Math.sin(a)} ${c - r * Math.cos(a)}`;
  const sector = (a0, a1, fill, label) => {
    const d = `M ${pt(r1, a0)} A ${r1} ${r1} 0 0 1 ${pt(r1, a1)} L ${pt(r0, a1)} A ${r0} ${r0} 0 0 0 ${pt(r0, a0)} Z`;
    const p = svg("path", { d, fill, stroke: css("--surface") });
    p.append(Object.assign(svg("title", {}), { textContent: label }));
    pie.append(p);
  };
  const rows = [];
  PRINCIPLES.forEach(([k, name], i) => {
    if (f[k] === undefined) return;
    const a0 = (i * Math.PI) / 2, label = `${name}: ${Math.round(f[k])}%`;
    sector(a0, a0 + Math.PI / 2, css("--line"), label);
    if (f[k] > 0) sector(a0, a0 + (Math.PI / 2) * Math.min(f[k], 100) / 100, seriesColor(i), label);
    rows.push(el("span", { title: label }, el("i", { class: "swatch", style: { background: seriesColor(i) } }), name),
      el("b", {}, `${Math.round(f[k])}%`));
  });
  const mid = svg("text", { x: c, y: c + 4, "text-anchor": "middle", "font-size": 13, "font-weight": 700, fill: css("--ink") });
  mid.textContent = f.FAIR !== undefined ? `${Math.round(f.FAIR)}%` : "";
  pie.append(mid);
  return el("div", { class: "stack", style: { gap: "4px" } },
    el("div", { class: "fair-pie" }, pie, el("div", { class: "legend-fair" }, rows)),
    el("span", { class: "note" }, "FAIR score by ", link("https://www.f-uji.net/index.php?action=methods", "F-UJI"),
      f.assessed ? `, ${f.assessed}. ` : ". ", link("https://www.f-uji.net/index.php?action=test", "Assess it again")));
}

function header(m) {
  const e = m.experiment;
  const dois = [["Experiment", e.doi], ["Manuscript", e.manuscript_doi], ["Catalog", e.catalog_doi]].filter(([, d]) => d);
  return el("section", { class: "exp-head" },
    el("div", {},
      el("h1", {}, e.name),
      e.authors ? el("p", { class: "authors" }, e.authors) : null,
      e.journal ? el("p", { class: "note", style: { margin: "-6px 0 10px" } }, e.journal) : null,
      el("dl", { class: "dois" }, dois.flatMap(([k, d]) => [el("dt", {}, k), el("dd", {}, doiBadge(d))])),
      el("div", { class: "badges" },
        e.license ? el("span", { class: "chip" }, el("b", {}, e.license)) : null,
        el("span", { class: "chip accent" }, el("b", {}, e.exp_class)))),
    e.fair ? fairPie(e.fair) : null);
}

// time, region, models and tests, each linking to its page
function summary(m) {
  const e = m.experiment, r = m.region || {}, nw = m.time_windows.length;
  const lines = (...xs) => {
    xs = xs.filter(Boolean);
    const shown = xs.length > 4 ? xs.slice(0, 3) : xs;
    return el("ul", { class: "lines" }, shown.map((x) => el("li", { title: x }, x)),
      xs.length > shown.length ? el("li", { class: "more" }, `+ ${xs.length - shown.length} more`) : null);
  };
  const cell = (title, n, unit, href, body) => el("a", { class: "flow-cell", href },
    el("h3", {}, title), el("div", { class: "n" }, n, unit ? el("span", { class: "unit" }, unit) : null), body);
  const mag = (v) => (v === null || v === undefined ? "?" : Number(v).toFixed(1));
  return el("section", { class: "panel" }, el("div", { class: "flow" },
    cell("Time Configuration", String(nw), nw === 1 ? "window" : "windows", "#/catalogs", lines(
      `${fmt.iso(e.start_date)} – ${fmt.iso(e.end_date)}`, e.horizon ? `Horizon ${e.horizon}` : null,
      e.growth ? `${capital(e.growth)} windows` : null)),
    cell("Region", fmt.int(r.n_cells), "cells", "#/catalogs", lines(
      r.name, r.dh ? `${r.dh}° grid` : null, `M ${mag(r.mag_min)} – ${mag(r.mag_max)}`)),
    cell("Models", String(m.models.length), "", "#/forecasts", lines(...m.models.map((x) => x.name))),
    cell("Tests", String(m.tests.length), "", "#/results", lines(...m.tests.map((x) => x.name)))));
}

// one row per model; values shared by every model are listed once above the table
function models(m) {
  const fields = [
    ["Type", (x) => (x.forecast_class === "CatalogForecastRepository" ? "Catalog-based" : "Gridded"), true],
    ["Forecasts", (x) => `${Object.keys(x.forecasts || {}).length} / ${m.time_windows.length} windows`, true],
    ["Forecast unit", (x) => (x.forecast_unit ? `${x.forecast_unit} years` : null), true],
    ["Format", (x) => x.fmt, true],
    ["Authors", (x) => x.authors],
    ["Source", (x) => x.giturl],
    ["Commit", (x) => x.git_hash],
    ["Zenodo", (x) => (x.zenodo_id ? String(x.zenodo_id) : null)],
    ["Path", (x) => x.path],
    ["Function", (x) => x.func],
    ["Arguments", (x) => (x.func_kwargs && Object.keys(x.func_kwargs).length ? JSON.stringify(x.func_kwargs) : null)],
  ];
  const show = (k, v) => {
    if (k === "Source") return link(v, v.replace(/^https?:\/\//, ""));
    if (k === "Zenodo") return link(`https://zenodo.org/records/${v}`, v);
    return ["Commit", "Path", "Function", "Arguments"].includes(k) ? code(v) : v;
  };
  const same = fields.filter(([, f]) => {
    const vs = m.models.map(f);
    return vs[0] !== null && vs[0] !== undefined && vs.every((v) => v === vs[0]);
  });
  const cols = fields.filter((x) => x[2] && !same.includes(x) && m.models.some((mod) => x[1](mod)));
  const rest = fields.filter((x) => !x[2] && !same.includes(x));
  const hasDoi = m.models.some((x) => x.doi), body = el("tbody");
  m.models.forEach((mod, i) => {
    const info = props(rest.map(([k, f]) => [k, f(mod) ? show(k, f(mod)) : null]));
    const extra = el("tr", { class: "model-extra", hidden: true }, el("td", { colspan: cols.length + (hasDoi ? 3 : 2) }, info));
    const toggle = info.children.length
      ? el("a", { href: "javascript:void 0", onclick: () => { extra.hidden = !extra.hidden; } }, "details") : "";
    body.append(el("tr", {},
      el("td", {}, el("span", { class: "swatch", style: { background: seriesColor(i) } }),
        el("a", { href: `#/forecasts?model=${mod.id}` }, mod.name)),
      hasDoi ? el("td", {}, mod.doi ? link(`https://doi.org/${mod.doi}`, mod.doi) : "") : null,
      cols.map(([, f]) => el("td", {}, f(mod) || "")),
      el("td", { class: "more" }, toggle)), extra);
  });
  const head = ["Model", hasDoi ? "DOI" : null, ...cols.map((x) => x[0]), ""].filter((h) => h !== null);
  return el("div", {},
    same.length ? el("div", { class: "model-common" }, el("span", { class: "note" }, "All models"),
      props(same.map(([k, f]) => [k, show(k, f(m.models[0]))]))) : null,
    el("table", { class: "data models" }, el("thead", {}, el("tr", {}, head.map((h) => el("th", {}, h)))), body));
}

function tests(m) {
  return m.tests.map((t) => el("div", { class: "model-card" },
    el("h4", {}, el("a", { href: `#/results?test=${t.id}` }, t.name), el("span", { class: "note" }, TEST_TYPES[t.type] || t.type || "")),
    props([
      ["Function", code(t.func)],
      ["Arguments", t.func_kwargs && Object.keys(t.func_kwargs).length ? code(t.func_kwargs) : null],
      ["Reference", [].concat(t.ref_model || []).join(", ")],
      ["Plot", t.plot_func && t.plot_func.length ? el("div", {}, t.plot_func.map(code)) : null],
    ])));
}

function citation(e) {
  const c = e.citation;
  if (!c) return null;
  const box = el("textarea", { class: "cite-box", readonly: true, "aria-label": "Citation" });
  box.value = c.apa;
  const copy = el("button", { class: "btn small", onclick: async () => {
    try {
      await navigator.clipboard.writeText(box.value);
      copy.textContent = "Copied";
    } catch (err) {
      box.select();
      copy.textContent = "Press Ctrl+C";
    }
    setTimeout(() => { copy.textContent = "Copy"; }, 1500);
  } }, "Copy");
  const format = seg([["apa", "APA"], ["bibtex", "BibTeX"], ["ris", "RIS"]], "apa", (v) => { box.value = c[v] || ""; });
  return panel("Citation", el("div", { class: "stack", style: { gap: "8px" } }, el("div", { class: "row" }, format, copy), box));
}

function windowsChart(node, m) {
  chart = makeChart(node);
  const c = chrome(), wins = m.time_windows, accent = css("--accent");
  chart.setOption({
    ...c,
    grid: { left: 10, right: 18, top: 10, bottom: 30, containLabel: true },
    tooltip: { ...c.tooltip, trigger: "item", formatter: (p) => `Window ${p.data[2] + 1}<br>${p.data[3]}` },
    xAxis: { type: "time", ...axis() },
    yAxis: {
      type: "category", data: wins.map((_, i) => `${i + 1}`), inverse: true, ...axis(),
      axisLine: { show: false }, splitLine: { show: false }, axisLabel: { show: wins.length <= 30, color: css("--ink-3") },
    },
    series: [{
      type: "custom",
      encode: { x: [0, 1], y: 2 },
      data: wins.map((w, i) => [Date.parse(w.start), Date.parse(w.end), i, w.label]),
      renderItem: (_, api) => {
        const a = api.coord([api.value(0), api.value(2)]), b = api.coord([api.value(1), api.value(2)]);
        const h = Math.max(2, Math.min(14, api.size([0, 1])[1] * 0.6));
        return { type: "rect", shape: { x: a[0], y: a[1] - h / 2, width: Math.max(2, b[0] - a[0]), height: h, r: 2 },
          style: { fill: accent, opacity: 0.85 } };
      },
    }],
  });
  chart.on("click", (p) => { location.hash = `#/results?win=${wins[p.data[2]].id}&view=window`; });
}

export async function render(root, ctx) {
  const m = ctx.manifest, e = m.experiment, r = m.region || {};
  const mapNode = el("div", { class: "map" });
  const winNode = m.time_windows.length > 1 && m.time_windows.length <= 60 ? chartNode("short") : null;
  const depth = r.depth_min !== null && r.depth_min !== undefined ? `${r.depth_min} – ${r.depth_max} km` : null;
  root.append(
    el("div", { class: "span-4 stack" },
      header(m), summary(m),
      panel("Models", models(m), { sub: `${m.models.length} models`, flush: true }),
      panel("Tests", el("div", { class: "scroll-list" }, tests(m)), { sub: m.tests.length > 4 ? `${m.tests.length} tests` : "" }),
      citation(e),
      panel("Run", props([
        ["floatCSEP", e.floatcsep_version],
        ["pyCSEP", e.pycsep_version],
        ["Last run", e.last_run],
        ["Run mode", capital(e.run_mode)],
        ["Configuration", code(file(e.config_file))],
        ["Models file", code(file(e.model_config))],
        ["Tests file", code(file(e.test_config))],
        ["Exported", fmt.iso(m.generated)],
      ]))),
    el("div", { class: "span-8 stack" },
      panel("Testing Region", el("div", {}, mapNode, el("div", { style: { padding: "12px 16px" } }, props([
        ["Name", r.name],
        ["Cell size", r.dh ? `${r.dh}°` : null],
        ["Magnitudes", `${Number(r.mag_min).toFixed(1)} – ${Number(r.mag_max).toFixed(1)}`],
        ["Bin width", r.mag_bin ? `ΔM ${r.mag_bin}` : null],
        ["Depth", depth],
      ]))), { flush: true }),
      panel("Time Windows", el("div", {}, winNode, el("div", { style: { padding: "4px 8px 8px" } }, props([
        ["Class", e.exp_class],
        ["Start", fmt.iso(e.start_date)],
        ["End", fmt.iso(e.end_date)],
        ["Horizon", e.horizon],
        ["Offset", e.offset],
        ["Growth", capital(e.growth)],
      ]))), { tight: true })));
  if (winNode) windowsChart(winNode, m);

  // region cells, outline and the testing catalog
  map = regionMap(mapNode, m);
  const g = ctx.gridPromise && (await ctx.gridPromise);
  if (!g || !map) return;
  new GridLayer({ fill: css("--soft") }).addTo(map).setData({ origins: g.origins, dh: g.dh, values: new Float32Array(g.origins.length).fill(1) });
  map.drawOutline(g);
  const c = m.catalog && m.catalog.file ? (await getJSON(m.catalog.file).catch(() => null))?.testing : null;
  if (!c || !map) return;
  const canvas = L.canvas({ padding: 0.3 }), m0 = r.mag_min ?? Math.min(...c.mag), dots = L.layerGroup().addTo(map);
  // events of the chosen window on top, in the accent colour with a red ring
  setWin = (win) => {
    const wi = m.time_windows.length > 1 ? m.time_windows.findIndex((w) => w.id === win) : -1;
    const on = (i) => wi >= 0 && c.w[i].includes(wi);
    dots.clearLayers();
    for (const i of [...Array(c.n).keys()].sort((a, b) => on(a) - on(b))) {
      const hit = on(i), s = Math.max(0, c.mag[i] - m0);
      dots.addLayer(L.circleMarker([c.lat[i], c.lon[i]], {
        renderer: canvas, interactive: false, radius: hit ? 4 + s * 2.6 : 3 + s * 2.2,
        color: hit ? css("--bad") : css("--surface"), weight: hit ? 2.5 : 1,
        fillColor: hit ? css("--accent") : css("--ink"), fillOpacity: hit ? 1 : wi >= 0 ? 0.55 : 0.85,
      }));
    }
  };
  setWin(ctx.win);
}

export function pick(win) {
  if (setWin) setWin(win);
}

export function destroy() {
  if (map) { map.remove(); map = null; }
  setWin = null;
  disposeChart(chart);
  chart = null;
}
