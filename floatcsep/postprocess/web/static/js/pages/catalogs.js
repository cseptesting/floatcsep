import {
  el, panel, seg, field, fmt, getJSON, regionMap, css, downloadCSV, debounce, dualRange, swatch, keep,
} from "../util.js";
import { makeChart, disposeChart, chartNode, chrome, axis, windowPicker } from "../charts.js";

let map = null, charts = [], picker = null, setWin = null;

const LABEL = { input: "Input", testing: "Testing" };

// incremental and cumulative counts per magnitude bin
function gr(mags, bin) {
  if (!mags.length) return { x: [], inc: [], cum: [] };
  const lo = Math.floor(Math.min(...mags) / bin + 1e-6) * bin;
  const n = Math.round((Math.max(...mags) - lo) / bin) + 1;
  const inc = new Array(n).fill(0);
  for (const m of mags) inc[Math.min(n - 1, Math.max(0, Math.round((m - lo) / bin - 1e-6)))]++;
  const cum = [];
  for (let i = n - 1, c = 0; i >= 0; i--) cum[i] = c += inc[i];
  return { x: inc.map((_, i) => +(lo + i * bin).toFixed(2)), inc, cum };
}

function filterList(k, f) {
  if (!f) return null;
  const range = (a, b, unit = "") => (a === null && b === null) || (a === undefined && b === undefined)
    ? "none" : `${a ?? "–"} to ${b ?? "–"}${unit}`;
  const rows = [
    ["Region", f.region || "none"],
    ["Magnitude", range(f.mag_min, f.mag_max)],
    ["Depth", range(f.depth_min, f.depth_max, " km")],
    f.start_date !== undefined ? ["Start", fmt.iso(f.start_date)] : null,
    ["Time", k === "testing" ? "within each window" : "before each window starts"],
  ].filter(Boolean);
  return el("ul", { class: "filters" }, rows.map(([a, b]) => el("li", {}, el("span", {}, a), el("span", {}, b))));
}

export async function render(root, ctx) {
  const m = ctx.manifest, r = m.region || {};
  if (!m.catalog || !m.catalog.file) {
    root.append(el("div", { class: "empty" }, "No catalog was exported for this experiment."));
    return;
  }
  const [data, grid] = await Promise.all([getJSON(m.catalog.file), ctx.gridPromise]);
  const windows = m.time_windows.map((w, i) => ({ ...w, i, s: Date.parse(w.start), e: Date.parse(w.end) }));
  const cats = { input: data.input && data.input.n ? data.input : null, testing: data.testing };
  const bin = r.mag_bin || 0.1;
  const color = (k) => (k === "input" ? css("--series-1") : css("--accent"));

  const all = [...cats.testing.mag, ...(cats.input ? cats.input.mag : [])];
  const magLo = all.length ? Math.floor(Math.min(...all) * 10) / 10 : 0;
  const magHi = all.length ? Math.ceil(Math.max(...all) * 10) / 10 : 1;
  const radius = (mag) => 3 + Math.max(0, mag - magLo) * 3;

  const p = ctx.params;
  const win = windows.find((w) => w.id === (p.win || ctx.win));
  const state = {
    kind: ["both", "input", "testing"].includes(p.kind) && (cats.input || p.kind === "testing") ? p.kind
      : cats.input && !document.documentElement.hasAttribute("data-timebar") ? "both" : "testing",
    win: win && p.win ? win.i : null,
    mag: [magLo, magHi],
  };
  const kinds = () => (state.kind === "both" ? ["input", "testing"] : [state.kind]);

  // events in view as {k, i}, input first so testing is drawn on top
  function selection() {
    const [m0, m1] = state.mag, w = state.win, out = [];
    for (const k of kinds()) {
      const c = cats[k];
      for (let i = 0; i < c.n; i++) {
        if (c.mag[i] < m0 - 1e-9 || c.mag[i] > m1 + 1e-9) continue;
        if (k === "testing" && w !== null && !c.w[i].includes(w)) continue;
        if (k === "input" && c.t[i] >= windows[w ?? windows.length - 1].s) continue;
        out.push({ k, i });
      }
    }
    return out;
  }

  // controls
  const winSel = picker = windowPicker(m, state.win === null ? "all" : windows[state.win].id, (id) => {
    state.win = id === "all" ? null : windows.findIndex((w) => w.id === id);
    update();
  }, true);
  const kindSeg = seg(
    cats.input ? [["both", "Both"], ["input", "Input"], ["testing", "Testing"]] : [["testing", "Testing"]],
    state.kind, (v) => { state.kind = v; update(); });
  const magCtl = dualRange(magLo, magHi, 0.1, state.mag, debounce((v) => { state.mag = v; update(); }, 60),
    ([a, b]) => `M ${a.toFixed(1)} – ${b.toFixed(1)}`);
  const readout = el("div", { class: "readout", "aria-live": "polite" });
  const csv = el("button", { class: "btn", onclick: () => {
    const name = `${m.experiment.name.replace(/\s+/g, "_")}_${state.kind}_catalog.csv`;
    const rows = selection().map(({ k, i }) => {
      const c = cats[k];
      return [k, c.id[i], new Date(c.t[i]).toISOString(), c.lat[i], c.lon[i], c.depth[i], c.mag[i]];
    });
    downloadCSV(name, ["catalog", "id", "origin_time", "latitude", "longitude", "depth", "magnitude"], rows);
  } }, "Download CSV");

  const filters = el("div");
  const thead = el("tr"), tbody = el("tbody");
  const left = el("div", { class: "span-4 stack" }, panel("Catalogs", el("div", {},
    cats.input ? el("div", { class: "group" }, field("Show", kindSeg)) : null,
    el("div", { class: "group" }, field("Time window", winSel), field("Magnitude", magCtl)),
    el("div", { class: "group" }, readout, el("div", { class: "row" }, csv)),
  ), { class: "rail" }),
  panel("Catalog Properties", filters),
  panel("Largest Events", el("div", { class: "table-scroll" },
    el("table", { class: "data" }, el("thead", {}, thead), tbody)), { flush: true }));

  const mapNode = el("div", { class: "map", role: "region", "aria-label": "Map of catalog events" });
  const legend = el("div", { class: "map-legend" });
  const mtNode = chartNode(), grNode = chartNode(), perNode = windows.length > 1 ? chartNode("short") : null;
  const right = el("div", { class: "span-8 stack" },
    panel("Event Map", el("div", { class: "map-wrap" }, mapNode, legend), { flush: true }),
    el("div", { class: "two" },
      panel("Magnitude–Time", mtNode, { tight: true }), panel("Frequency–Magnitude", grNode, { tight: true })),
    perNode ? panel("Events per Time Window", perNode, { tight: true }) : null);
  root.append(left, right);

  // map
  map = regionMap(mapNode, m);
  map.drawOutline(grid, { weight: 1.2, opacity: 0.8 });
  const markers = L.layerGroup().addTo(map), marker = new Map();

  function drawMap(sel) {
    markers.clearLayers();
    marker.clear();
    if (state.win !== null && kinds().includes("testing")) {
      const c = cats.testing, canvas = L.canvas({ padding: 0.3 });
      for (let i = 0; i < c.n; i++) {
        if (c.w[i].includes(state.win)) continue;
        markers.addLayer(L.circleMarker([c.lat[i], c.lon[i]], {
          renderer: canvas, interactive: false, radius: radius(c.mag[i]), color: css("--ink-2"), weight: 0.8, opacity: 0.8,
          fillColor: color("testing"), fillOpacity: 0.5,
        }));
      }
    }
    for (const k of kinds()) {
      const c = cats[k], canvas = L.canvas({ padding: 0.3 }), testing = k === "testing";
      const items = sel.filter((x) => x.k === k).sort((a, b) => c.mag[a.i] - c.mag[b.i]);
      for (const { i } of items) {
        const mk = L.circleMarker([c.lat[i], c.lon[i]], {
          renderer: canvas, radius: radius(c.mag[i]) + (testing && state.win !== null ? 1 : 0),
          color: testing && state.win !== null ? css("--bad") : css("--surface"), weight: testing ? (state.win !== null ? 2.5 : 1) : 0.6,
          fillColor: color(k), fillOpacity: testing ? 0.92 : 0.7,
        });
        const wins = testing ? `<br>Window ${c.w[i].map((x) => x + 1).join(", ")}` : "";
        mk.bindPopup(`<b>M ${fmt.num(c.mag[i], 1)}</b>, ${LABEL[k].toLowerCase()} catalog<br>${fmt.datetime(c.t[i])} UTC`
          + `<br>${fmt.lat(c.lat[i])} ${fmt.lon(c.lon[i])}, depth ${fmt.num(c.depth[i], 1)} km${wins}<br>ID ${c.id[i]}`);
        markers.addLayer(mk);
        marker.set(`${k}:${i}`, mk);
      }
    }
    const ticks = [magLo, (magLo + magHi) / 2, magHi].map((v) => +v.toFixed(1));
    const dot = (bg, border, opacity = 1) => el("i", { class: "swatch dot", style: { background: bg, border, opacity } });
    const one = state.win !== null && kinds().includes("testing");
    legend.replaceChildren(...[
      ...kinds().slice().reverse().map((k) => el("span", {}, one && k === "testing"
        ? [dot(color(k), `2px solid ${css("--bad")}`), "Testing catalog, this window"]
        : [swatch(color(k), "dot"), `${LABEL[k]} catalog`])),
      one ? el("span", {}, dot(color("testing"), `1px solid ${css("--ink-2")}`, 0.5), "Testing catalog, other windows") : null,
      el("span", {}, ticks.map((t) => el("i", {
        class: "swatch dot",
        style: { width: `${2 * radius(t)}px`, height: `${2 * radius(t)}px`, background: "none", border: `1px solid ${css("--ink-2")}` },
      })), ticks.map((t) => `M${t}`).join(" / ")),
    ].filter(Boolean));
  }

  const [grc, mt, per] = charts = [makeChart(grNode), makeChart(mtNode), perNode && makeChart(perNode)];

  function drawCharts(sel) {
    const c = chrome(), ks = kinds(), w = state.win, z = (k) => (k === "testing" ? 3 : 2);
    const grSeries = ks.flatMap((k) => {
      const d = gr(sel.filter((x) => x.k === k).map((x) => cats[k].mag[x.i]), bin);
      const nz = (v) => (v > 0 ? v : null);
      return d.x.length ? [
        { name: `${LABEL[k]} N(≥M)`, type: "line", step: "end", symbol: "none", z: z(k), lineStyle: { width: 2, color: color(k) },
          itemStyle: { color: color(k) }, data: d.x.map((x, i) => [x, nz(d.cum[i])]) },
        { name: `${LABEL[k]} N(M)`, type: "scatter", symbolSize: 6, z: z(k), itemStyle: { color: color(k), opacity: 0.55 },
          data: d.x.map((x, i) => [x, nz(d.inc[i])]) },
      ] : [];
    });
    grc.setOption({
      ...c,
      legend: { ...c.legend, data: grSeries.filter((s) => s.type === "line").map((s) => s.name) },
      tooltip: { ...c.tooltip, trigger: "axis" },
      grid: { ...c.grid, left: 44, top: 34 },
      xAxis: { type: "value", name: "Magnitude", nameLocation: "middle", nameGap: 24, min: magLo, max: magHi, ...axis() },
      yAxis: { type: "log", min: 0.8, ...axis() },
      series: grSeries,
    }, true);

    const shade = state.kind === "input"
      ? [[{ xAxis: windows[w ?? windows.length - 1].s }, { xAxis: windows[windows.length - 1].e }]]
      : w !== null || windows.length === 1 ? [[{ xAxis: windows[w ?? 0].s }, { xAxis: windows[w ?? 0].e }]] : [];
    mt.setOption({
      ...c,
      grid: { ...c.grid, left: 40 },
      tooltip: {
        ...c.tooltip, trigger: "item",
        formatter: (q) => `${q.seriesName}<br>M ${fmt.num(q.value[1], 1)}<br>${fmt.datetime(q.value[0])}`,
      },
      xAxis: { type: "time", ...axis() },
      yAxis: { type: "value", name: "M", min: Math.floor(magLo * 2) / 2, max: Math.ceil(magHi * 2) / 2, ...axis() },
      series: ks.map((k, j) => ({
        name: LABEL[k], type: "scatter", z: z(k),
        data: sel.filter((x) => x.k === k).map(({ i }) => [cats[k].t[i], cats[k].mag[i]]),
        symbolSize: (v) => 1.4 * radius(v[1]),
        itemStyle: { color: color(k), opacity: k === "testing" ? 0.9 : 0.55, borderColor: css("--surface"), borderWidth: 0.5 },
        markArea: j === ks.length - 1 ? { silent: true, itemStyle: { color: css("--soft") }, data: shade } : undefined,
      })),
    }, true);

    if (!per) return;
    const counts = (k) => {
      const c = cats[k];
      if (k === "testing") {
        const n = windows.map(() => 0);
        for (let i = 0; i < c.n; i++) for (const w of c.w[i]) n[w]++;
        return n;
      }
      const t = Array.from(c.t).sort((x, y) => x - y);
      let j = 0;
      return windows.map((win) => { while (j < t.length && t[j] < win.s) j++; return j; });
    };
    const many = windows.length > 30, log = ks.length > 1;
    per.setOption({
      ...c,
      legend: { ...c.legend, data: ks.map((k) => LABEL[k]) },
      grid: { ...c.grid, left: 20, right: 30, top: 34, bottom: 10, containLabel: true },
      tooltip: {
        ...c.tooltip, trigger: "axis",
        formatter: (ps) => `${windows[ps[0].dataIndex].label}<br>` + ps.map((q) => `${q.seriesName}: ${q.value ?? 0}`).join("<br>"),
      },
      xAxis: {
        type: "category", ...axis(),
        data: windows.map((x) => (many ? x.end.slice(0, 10) : x.label)),
        axisLabel: {
          ...axis().axisLabel, interval: many ? Math.ceil(windows.length / 8) : 0, hideOverlap: true, rotate: !many && windows.length > 6 ? 30 : 0,
        },
      },
      yAxis: { type: log ? "log" : "value", minInterval: 1, min: log ? 1 : 0, ...axis() },
      series: ks.map((k) => ({
        name: LABEL[k], type: many ? "line" : "bar", barMaxWidth: 26, symbol: "none",
        lineStyle: { width: 2, color: color(k) }, itemStyle: { color: color(k) },
        data: counts(k).map((v, i) => ({
          value: log && !v ? null : v, itemStyle: { opacity: w === null || w === i ? 1 : 0.35 },
        })),
      })),
    }, true);
    per.off("click");
    per.on("click", (q) => {
      state.win = state.win === q.dataIndex ? null : q.dataIndex;
      winSel.set(state.win === null ? "all" : windows[state.win].id);
      update();
    });
  }

  function drawTable(sel) {
    const both = state.kind === "both";
    thead.replaceChildren(...["Origin time UTC", "M", "Depth km", both ? "Catalog" : null].filter(Boolean)
      .map((h, j) => el("th", { class: j && j < 3 ? "num" : null }, h)));
    const top = [...sel].sort((a, b) => cats[b.k].mag[b.i] - cats[a.k].mag[a.i]).slice(0, 12);
    const focus = (k, i) => {
      map.setView([cats[k].lat[i], cats[k].lon[i]], Math.max(map.getZoom(), 8));
      const mk = marker.get(`${k}:${i}`);
      if (mk) mk.openPopup();
    };
    tbody.replaceChildren(...top.map(({ k, i }) => el("tr", {
      class: "clickable", tabindex: "0", onclick: () => focus(k, i), onkeydown: (e) => { if (e.key === "Enter") focus(k, i); },
    }, el("td", { class: "num" }, fmt.datetime(cats[k].t[i])), el("td", { class: "num" }, fmt.num(cats[k].mag[i], 1)),
    el("td", { class: "num" }, fmt.num(cats[k].depth[i], 0)), both ? el("td", {}, swatch(color(k), "dot"), LABEL[k]) : null)));
    if (!top.length) tbody.append(el("tr", {}, el("td", { colspan: 4, class: "empty" }, "No events match these filters.")));
  }

  function drawReadout(sel) {
    const rows = kinds().slice().reverse().map((k) => {
      const ms = sel.filter((x) => x.k === k).map((x) => cats[k].mag[x.i]);
      return el("tr", {}, el("td", {}, swatch(color(k)), LABEL[k]), el("td", {}, fmt.int(ms.length)),
        el("td", {}, ms.length ? fmt.num(Math.max(...ms), 1) : "–"));
    });
    const w = state.win === null ? null : windows[state.win];
    readout.replaceChildren(...[
      el("table", { class: "mini" },
        el("thead", {}, el("tr", {}, ["Catalog", "Events", "M max"].map((h) => el("th", {}, h)))), el("tbody", {}, rows)),
      w ? el("p", {}, el("a", { href: `#/results?win=${w.id}` }, "Results"), " and ",
        el("a", { href: `#/forecasts?win=${w.id}` }, "forecasts"), ` for window ${w.i + 1}`) : null,
    ].filter(Boolean));
  }

  setWin = (id) => {
    state.win = windows.findIndex((w) => w.id === id);
    winSel.set(id);
    update();
  };

  function update() {
    if (state.win !== null) ctx.win = windows[state.win].id;
    keep("catalogs", { kind: state.kind, ...(state.win !== null ? { win: windows[state.win].id } : {}) });
    const sel = selection();
    filters.replaceChildren(...kinds().slice().reverse().map((k) => el("div", {},
      el("h3", { class: "note" }, swatch(color(k), "dot"), `${LABEL[k]} catalog`), filterList(k, cats[k].filters))));
    drawMap(sel);
    drawCharts(sel);
    drawTable(sel);
    drawReadout(sel);
  }
  update();
}

export function pick(win) {
  if (setWin) setWin(win);
}

export function destroy() {
  setWin = null;
  if (map) { map.remove(); map = null; }
  if (picker) disposeChart(picker.chart);
  charts.forEach(disposeChart);
  charts = [];
}
