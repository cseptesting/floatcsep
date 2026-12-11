import {
  el, panel, select, field, fmt, getJSON, getBytes, regionMap, css, seriesColor, debounce, keep, dualRange, checkbox,
  poissonQuantiles,
} from "../util.js";
import { makeChart, disposeChart, chartNode, chrome, axis, windowPicker } from "../charts.js";
import { GridLayer, drawColorbar } from "../gridlayer.js";

let map = null, chart = null, timeChart = null, picker = null;

async function loadForecast(mod, winId) {
  const rel = mod && mod.forecasts[winId];
  if (!rel) return null;
  const fc = await getJSON(rel);
  if (!fc.q) {
    fc.q = await getBytes(fc.data, fc.enc);
    fc.lut = Float64Array.from({ length: 256 }, (_, q) => (q ? 10 ** (fc.vmin + ((q - 1) / 254) * (fc.vmax - fc.vmin)) : 0));
  }
  return fc;
}

// log10 rate per cell summed over the magnitude bins k0..k1
function valuesAt(fc, k0, k1) {
  const nm = fc.mags.length, out = new Float32Array(fc.n_cells), finite = [];
  for (let i = 0; i < fc.n_cells; i++) {
    let s = 0;
    for (let k = k0; k <= Math.min(k1, nm - 1); k++) s += fc.lut[fc.q[i * nm + k]];
    out[i] = s > 0 ? Math.log10(s) : NaN;
    if (s > 0) finite.push(out[i]);
  }
  finite.sort((a, b) => a - b);
  const n = finite.length;
  return { values: out, count: n, lo: n ? finite[Math.floor(n * 0.01)] : NaN, hi: n ? finite[n - 1] : NaN };
}

export async function render(root, ctx) {
  const m = ctx.manifest, r = m.region || {}, windows = m.time_windows;
  const models = m.models.filter((x) => Object.keys(x.forecasts || {}).length);
  if (!models.length) {
    root.append(el("div", { class: "empty" }, "No forecasts were exported for this experiment."));
    return;
  }
  const grid = await ctx.gridPromise;
  const p = ctx.params, mags = m.magnitudes || [];
  const first = models.find((x) => x.id === p.model) || models[0];
  const win = p.win || ctx.win;
  const state = {
    model: first.id, win: first.forecasts[win] ? win : Object.keys(first.forecasts)[0],
    k: 0, k1: Math.max(0, mags.length - 1), range: null, lock: false, events: true,
  };
  const model = () => m.models.find((x) => x.id === state.model);
  const wi = () => windows.findIndex((w) => w.id === state.win);
  let fc = null, catalog = null;

  const fmags = () => (fc ? fc.mags : mags);
  const dm = mags.length > 1 ? +(mags[1] - mags[0]).toFixed(4) : r.mag_bin || 0.1;
  const top = () => state.k1 >= fmags().length - 1;
  const mlo = () => fmags()[state.k];
  const mhi = () => (top() ? r.mag_max ?? fmags()[fmags().length - 1] + dm : fmags()[state.k1] + dm);
  const magLabel = () => `M ${fmt.num(mlo(), 1)} – ${fmt.num(mhi(), 1)}`;
  const inRange = (mg) => mg >= mlo() - 1e-9 && (top() || mg < mhi() - 1e-9);

  // controls
  const modelSel = select(models.map((x) => [x.id, x.name]), state.model, (v) => { state.model = v; refresh(); });
  const winStep = picker = windowPicker(m, state.win, (v) => { state.win = v; refresh(); });
  const magCtl = dualRange(0, mags.length - 1, 1, [state.k, state.k1], ([a, b]) => {
    state.k = a;
    state.k1 = b;
    draw();
    drawTotals();
    drawTime();
  }, () => magLabel());
  const scaleCtl = dualRange(-10, 3, 0.05, [-10, 3], debounce(([a, b]) => {
    state.range = [a, Math.max(b, a + 0.05)];
    applyRange();
  }, 30), ([a, b]) => `${fmt.num(a, 2)} – ${fmt.num(b, 2)}`);
  const reset = el("button", { class: "btn small", onclick: () => { state.range = null; draw(); } }, "Reset scale");
  const summary = el("div", { class: "readout", "aria-live": "polite" });
  const details = el("dl", { class: "props" });

  const left = el("div", { class: "span-4 stack" },
    panel("Forecast", el("div", {},
      el("div", { class: "group" }, field("Model", modelSel), field("Time window", winStep)),
      el("div", { class: "group" },
        field("Magnitude range", magCtl),
        field("Colour scale, log₁₀ rate per cell", scaleCtl),
        el("div", { class: "row" }, reset, checkbox("Lock scale", false, (v) => { state.lock = v; }))),
      m.catalog
        ? el("div", { class: "group" }, checkbox("Observed events", true, (v) => { state.events = v; drawEvents(); })) : null,
      el("div", { class: "group" }, summary)), { class: "rail" }),
    panel("Forecast Details", details));

  const mapNode = el("div", { class: "map", role: "region", "aria-label": "Forecast map" });
  const tip = el("div", { class: "cell-tip", role: "status" });
  const cb = el("canvas", { "aria-hidden": "true" }), cbLo = el("span"), cbHi = el("span"), note = el("span", { class: "note" });
  const totalsNode = chartNode(), timeNode = windows.length > 1 ? chartNode() : null;
  const right = el("div", { class: "span-8 stack" },
    panel("Forecast Map", el("div", {}, el("div", { class: "map-wrap" }, mapNode, tip),
      el("div", { class: "colorbar" }, el("span", {}, "log₁₀ rate per cell"), cbLo, cb, cbHi, note)), { flush: true }),
    timeNode ? panel("Expected and Observed Events per Window", timeNode, { tight: true }) : null,
    mags.length > 1 ? panel("Expected N(≥M) per Model", totalsNode, { tight: true }) : null);
  root.append(left, right);

  // map
  map = regionMap(mapNode, m);
  const layer = new GridLayer().addTo(map);
  map.drawOutline(grid, { weight: 1, opacity: 0.6 });
  const events = L.layerGroup().addTo(map);
  map.on("mousemove", (e) => {
    const hit = layer.valueAt(e.latlng);
    tip.style.display = hit ? "block" : "none";
    if (!hit) return;
    const q = map.latLngToContainerPoint(e.latlng);
    tip.style.left = q.x + 14 + "px";
    tip.style.top = q.y + 14 + "px";
    tip.innerHTML = `Rate ${fmt.sci(10 ** hit.value)}<br>log₁₀ ${fmt.num(hit.value, 2)}`
      + `<br>Cell ${fmt.lon(hit.origin[0])} ${fmt.lat(hit.origin[1])}`;
  });
  map.on("mouseout", () => { tip.style.display = "none"; });
  chart = makeChart(totalsNode);
  timeChart = timeNode && makeChart(timeNode);

  // number test records, for the 95% range of the expected events
  let ntest = null;
  const nt = m.tests.find((t) => t.func && t.func.endsWith(".number_test"));
  if (nt && m.results && m.results.index) {
    getJSON(m.results.index).then((index) => {
      ntest = {};
      for (const x of index) if (x.test === nt.id) ntest[`${x.model}:${x.window}`] = x;
      drawTime();
    });
  }

  function applyRange() {
    const [lo, hi] = state.range;
    layer.setRange(lo, hi);
    const min = Math.floor(Math.min(lo, fc ? fc.vmin : lo) - 0.5), max = Math.ceil(Math.max(hi, fc ? fc.vmax : hi) + 0.5);
    scaleCtl.set(min, max, [lo, hi]);
    cbLo.textContent = fmt.num(lo, 1);
    cbHi.textContent = fmt.num(hi, 1);
    drawColorbar(cb);
  }

  function draw() {
    if (!fc) return;
    const cur = valuesAt(fc, state.k, state.k1);
    const g = fc.grid === "region" ? grid : fc.grid;
    layer.setData({ origins: g.origins, dh: g.dh, values: cur.values });
    if (!state.range || !state.lock) {
      state.range = !cur.count ? [0, 1] : cur.hi - cur.lo < 0.05 ? [cur.lo - 0.5, cur.hi + 0.5] : [cur.lo, cur.hi];
    }
    applyRange();
    const total = fc.totals[state.k] - (top() ? 0 : fc.totals[state.k1 + 1] || 0);
    let obs = null;
    if (catalog) {
      obs = 0;
      for (let i = 0; i < catalog.n; i++) if (catalog.w[i].includes(wi()) && inRange(catalog.mag[i])) obs++;
    }
    summary.replaceChildren(el("table", { class: "mini" },
      el("thead", {}, el("tr", {}, el("th", {}, magLabel()), el("th", {}, "Events"))),
      el("tbody", {},
        el("tr", {}, el("td", {}, "Expected"), el("td", {}, fmt.num(total, total >= 100 ? 0 : 2))),
        obs !== null ? el("tr", {}, el("td", {}, "Observed"), el("td", {}, String(obs))) : null)));
    const mod = model();
    const src = mod.giturl
      ? el("a", { href: mod.giturl, target: "_blank", rel: "noopener" }, mod.giturl.replace(/^https?:\/\//, "")) : null;
    const rows = [
      ["Authors", mod.authors],
      ["Type", mod.forecast_class === "CatalogForecastRepository" ? "Catalog-based" : "Gridded"],
      ["Source", src],
      ["Commit", mod.git_hash ? el("code", {}, mod.git_hash) : null],
      ["Active cells", `${fmt.int(cur.count)} of ${fmt.int(fc.n_cells)}`],
      ["Largest rate", cur.count ? fmt.sci(10 ** cur.hi) : null],
      ["Forecast unit", mod.forecast_unit ? `${mod.forecast_unit} years` : null],
      ["Results", el("a", { href: `#/results?win=${state.win}` }, `window ${wi() + 1}`)],
    ];
    details.replaceChildren(...rows.filter(([, v]) => v).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]));
    drawEvents();
  }

  function drawEvents() {
    events.clearLayers();
    if (!state.events || !catalog) return;
    const canvas = L.canvas({ padding: 0.3 });
    for (let i = 0; i < catalog.n; i++) {
      if (!catalog.w[i].includes(wi()) || !inRange(catalog.mag[i])) continue;
      L.circleMarker([catalog.lat[i], catalog.lon[i]], {
        renderer: canvas, radius: 3 + Math.max(0, catalog.mag[i] - mlo()) * 1.8,
        color: "#ffffff", weight: 1.2, fillColor: css("--accent"), fillOpacity: 0.95,
      }).bindPopup(`<b>M ${fmt.num(catalog.mag[i], 1)}</b><br>${fmt.datetime(catalog.t[i])} UTC`
        + `<br><a href="#/catalogs?kind=testing&win=${state.win}">Testing catalog of this window</a>`).addTo(events);
    }
  }

  function drawTotals() {
    if (mags.length < 2) return;
    const c = chrome();
    const series = m.models.map((mod, i) => {
      const t = mod.totals && mod.totals[state.win];
      return t && {
        name: mod.name, type: "line", symbol: "circle", symbolSize: 5, emphasis: { focus: "series" },
        lineStyle: { width: mod.id === state.model ? 3 : 1.5, color: seriesColor(i) }, itemStyle: { color: seriesColor(i) },
        data: mod.mags.map((mg, k) => [mg, t[k] > 0 ? t[k] : null]),
      };
    }).filter(Boolean);
    const band = { type: "line", data: [], silent: true, markArea: {
      silent: true, itemStyle: { color: css("--soft") },
      data: [[{ xAxis: mlo() }, { xAxis: Math.min(mhi(), mags[mags.length - 1]) }]],
    } };
    chart.setOption({
      ...c,
      legend: { ...c.legend, data: series.map((s) => s.name) },
      tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => (v === null ? "0" : fmt.sci(v)) },
      xAxis: {
        type: "value", name: "Magnitude", nameLocation: "middle", nameGap: 24, min: mags[0], max: mags[mags.length - 1], ...axis(),
      },
      yAxis: { type: "log", name: "Expected events", ...axis() },
      series: [...series, band],
    }, true);
    chart.off("click");
    chart.on("click", (q) => {
      const mod = m.models.find((x) => x.name === q.seriesName);
      if (mod && mod.forecasts[state.win]) { state.model = mod.id; modelSel.value = mod.id; refresh(); }
    });
  }

  // expected events of every model per window (lines), observed events (bars) and the 95%
  // range of the selected model: from its N-test when the whole magnitude range is shown, else Poisson
  function drawTime() {
    if (!timeChart) return;
    const c = chrome(), k = state.k, k1 = state.k1;
    // without an exported forecast, the expected number comes from the N-test of that window
    const expected = (mod, w) => {
      const t = mod.totals && mod.totals[w.id];
      if (t) return t[k] - (top() ? 0 : t[k1 + 1] || 0);
      const rec = k === 0 && top() && ntest && ntest[`${mod.id}:${w.id}`];
      if (!rec || rec.status === "not-valid") return null;
      if (rec.dist && rec.dist.type === "poisson") return rec.dist.params[0];
      return rec.dist_mean ?? (rec.dist_q ? rec.dist_q[3] : null);
    };
    const observed = windows.map((w, i) => {
      if (!catalog) return null;
      let n = 0;
      for (let j = 0; j < catalog.n; j++) if (catalog.w[j].includes(i) && inRange(catalog.mag[j])) n++;
      return n || null;
    });
    const mod = model(), full = k === 0 && top();
    const range = windows.map((w) => {
      const lam = expected(mod, w), rec = full && ntest && ntest[`${mod.id}:${w.id}`];
      if (rec && rec.dist_q) return [rec.dist_q[0], rec.dist_q[6]];
      if (rec && rec.dist && rec.dist.type === "poisson") return poissonQuantiles(rec.dist.params[0], [0.025, 0.975]);
      return lam === null ? null : poissonQuantiles(lam, [0.025, 0.975]);
    });
    const fromTest = full && ntest && windows.some((w) => ntest[`${mod.id}:${w.id}`]);
    const pos = (v) => (v > 0 ? v : null);
    const color = seriesColor(m.models.indexOf(mod));
    const series = m.models.map((x, i) => ({
      name: x.name, type: "line", symbol: "none", z: x.id === mod.id ? 5 : 3,
      lineStyle: { width: x.id === mod.id ? 2.5 : 1.2, color: seriesColor(i), opacity: x.id === mod.id ? 1 : 0.35 },
      itemStyle: { color: seriesColor(i) },
      data: windows.map((w) => pos(expected(x, w))),
    }));
    const bandName = `95% range, ${mod.name}${fromTest ? " (N-test)" : " (Poisson)"}`;
    const edge = (j) => ({
      name: bandName, type: "line", symbol: "none", silent: true, z: 4,
      lineStyle: { color, width: 1, type: "dashed" }, itemStyle: { color },
      data: windows.map((w, i) => (expected(mod, w) !== null && range[i] ? pos(range[i][j]) : null)),
    });
    series.push(edge(0), edge(1),
      { name: "Observed", type: "bar", yAxisIndex: 1, barMaxWidth: 8, z: 4, data: observed,
        itemStyle: { color: css("--ink"), opacity: 0.7 },
        markLine: { silent: true, symbol: "none", lineStyle: { color: css("--accent"), width: 2 }, label: { show: false },
          data: [{ xAxis: windows.findIndex((w) => w.id === state.win) }] } },
    );
    timeChart.setOption({
      ...c,
      legend: { ...c.legend, data: [...m.models.map((x) => x.name), bandName, "Observed"] },
      grid: { ...c.grid, left: 56, right: 48, top: 48, bottom: 44 },
      tooltip: { ...c.tooltip, trigger: "axis", formatter: (ps) => `${windows[ps[0].dataIndex].label}<br>`
        + ps.filter((q) => !q.seriesName.startsWith("95%") && q.value !== null && q.value !== undefined)
          .map((q) => `${q.seriesName}: ${q.seriesName === "Observed" ? q.value : fmt.sci(q.value)}`).join("<br>") },
      xAxis: { type: "category", data: windows.map((w) => w.start.slice(0, 10)), ...axis() },
      yAxis: [{ type: "log", name: "Expected", ...axis() },
        { type: "value", name: "Observed", minInterval: 1, position: "right", ...axis(), splitLine: { show: false } }],
      series,
    }, true);
    timeChart.off("click");
    timeChart.getZr().off("click");
    timeChart.getZr().on("click", (e) => {
      const [i] = timeChart.convertFromPixel({ seriesIndex: 0 }, [e.offsetX, e.offsetY]);
      if (i >= 0 && i < windows.length) { state.win = windows[i].id; picker.set(state.win); refresh(); }
    });
  }

  async function refresh() {
    ctx.win = state.win;
    keep("forecasts", { model: state.model, win: state.win });
    note.textContent = "loading";
    fc = await loadForecast(model(), state.win).catch((e) => { console.error(e); return null; });
    note.textContent = "";
    if (!fc) {
      layer.setData(null);
      summary.replaceChildren("No forecast for this model and window.");
      return;
    }
    const n = fc.mags.length - 1;
    state.k = Math.min(state.k, n);
    state.k1 = Math.min(state.k1, n);
    magCtl.set(0, n, [state.k, state.k1]);
    draw();
    drawTotals();
    drawTime();
  }

  if (m.catalog && m.catalog.file) getJSON(m.catalog.file).then((c) => { catalog = c.testing; draw(); drawTime(); });
  await refresh();
}

export function destroy() {
  if (map) { map.remove(); map = null; }
  [chart, timeChart, picker && picker.chart].forEach(disposeChart);
  chart = timeChart = picker = null;
}
