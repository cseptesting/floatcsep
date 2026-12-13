import {
  el, panel, select, field, fmt, getJSON, getBytes, regionMap, css, seriesColor, debounce, keep, dualRange, checkbox,
  poissonQuantiles, forecastNumber,
} from "../util.js";
import { makeChart, disposeChart, chartNode, chrome, axis, windowPicker } from "../charts.js";
import { GridLayer, drawColorbar } from "../gridlayer.js";
import { sideOf, verdict } from "./results.js";

let map = null, chart = null, timeChart = null, picker = null, setWin = null, spanListener = null;
const byKey = new WeakMap();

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
    model: first.id, win: first.forecasts[win] || windows.some((w) => w.id === win) ? win : Object.keys(first.forecasts)[0],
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
  const verdictBox = el("div", { class: "table-scroll" });

  const left = el("div", { class: "span-4 stack" },
    panel("Forecast", el("div", {},
      document.documentElement.hasAttribute("data-timebar") ? null
        : el("div", { class: "group" }, field("Model", modelSel), field("Time window", winStep)),
      el("div", { class: "group" },
        field("Magnitude range", magCtl),
        field("Colour scale, log₁₀ rate per cell", scaleCtl),
        el("div", { class: "row" }, reset, checkbox("Lock scale", false, (v) => { state.lock = v; }))),
      m.catalog
        ? el("div", { class: "group" }, checkbox("Observed events", true, (v) => { state.events = v; drawEvents(); })) : null,
      el("div", { class: "group" }, summary)), { class: "rail" }),
    m.results && m.results.index ? panel("This Window", verdictBox, { flush: true, sub: "Test results at α = 0.05" }) : null,
    panel("Forecast Details", details));

  const mapNode = el("div", { class: "map", role: "region", "aria-label": "Forecast map" });
  const tip = el("div", { class: "cell-tip", role: "status" });
  const cb = el("canvas", { "aria-hidden": "true" }), cbLo = el("span"), cbHi = el("span"), note = el("span", { class: "note" });
  const totalsNode = chartNode(), timeNode = windows.length > 1 ? chartNode() : null;
  const right = el("div", { class: "span-8 stack" },
    panel("Forecast Map", el("div", {}, el("div", { class: "map-wrap" }, mapNode, tip),
      el("div", { class: "colorbar" }, el("span", {}, "log₁₀ rate per cell"), cbLo, cb, cbHi, note)), { flush: true }),
    timeNode ? panel("Observed and Forecast Number of Events", timeNode, { tight: true, sub: "Square-root scale" }) : null,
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

  // test verdicts of every model in the shown window, next to the map
  let recs = null, sm = null;
  if (m.results && m.results.index) {
    Promise.all([getJSON(m.results.index), m.summary ? getJSON(m.summary).catch(() => null) : null]).then(([index, s]) => {
      if (!byKey.has(index)) byKey.set(index, Object.fromEntries(index.map((x) => [`${x.model}:${x.window}:${x.test}`, x])));
      recs = byKey.get(index);
      sm = s;
      drawVerdicts();
    });
  }
  const short = (t) => t.name.replace(/^(Catalog|Poisson)[_ ]/, "").replace(/[-_ ]test$/i, "");
  function drawVerdicts() {
    if (!recs) return;
    const tests = m.tests.filter((t) => t.type === "consistency");
    const ig = sm && sm.series && sm.series.ig_ll;
    const head = el("tr", {}, el("th", { class: "name" }, "Model"), tests.map((t) => el("th", { title: t.name }, short(t))),
      ig ? el("th", { title: `Cumulative information gain vs ${sm.ref} up to this window` }, "IG") : null);
    const rows = m.models.map((x) => {
      const cells = tests.map((t) => {
        const r = recs[`${x.id}:${state.win}:${t.id}`], ok = r ? verdict(r, 0.05, sideOf(t)) : null;
        const label = ok === null ? "Not evaluated" : ok ? "Consistent" : "Inconsistent";
        return el("td", {}, el("span", { class: "vdot " + (ok === null ? "na" : ok ? "pass" : "fail"), title: `${t.name}: ${label}` }));
      });
      const v = ig && ig[x.name] ? ig[x.name][wi()] : null;
      return el("tr", { class: x.id === state.model ? "on" : "" },
        el("td", { class: "name" }, el("button", { class: "lnk", onclick: () => { state.model = x.id; modelSel.value = x.id; refresh(); } }, x.name)),
        cells, ig ? el("td", { class: "ig" }, x.name === sm.ref ? "ref" : v === null ? "–" : fmt.num(v, 1)) : null);
    });
    verdictBox.replaceChildren(el("table", { class: "verdicts" }, el("thead", {}, head), el("tbody", {}, rows)));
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

  // observed events per window (bars) against the forecast mean of every model and the 95% range of
  // the chosen one, over the range picked in the time bar: from the number test over the whole
  // magnitude range, else from the exported forecast totals (Poisson)
  let timeKey = null;
  function drawTime() {
    if (!timeChart) return;
    const span = ctx.span || [0, windows.length - 1], a = span[0];
    const idx = windows.map((w, i) => i).slice(span[0], span[1] + 1);
    const key = [state.model, state.k, state.k1, span.join(), !!catalog, !!ntest].join("|");
    const cur = wi() - a, cursor = cur >= 0 && cur < idx.length ? [{ xAxis: cur }] : [];
    if (key === timeKey) {
      timeChart.setOption({ series: [{ id: "obs", markLine: { data: cursor } }] });
      return;
    }
    timeKey = key;
    const c = chrome(), mod = model(), full = state.k === 0 && top(), sq = (v) => Math.sqrt(Math.max(0, v));
    const obs = idx.map(() => 0);
    if (catalog) {
      for (let j = 0; j < catalog.n; j++) {
        if (!inRange(catalog.mag[j])) continue;
        for (const i of catalog.w[j]) if (i >= span[0] && i <= span[1]) obs[i - a]++;
      }
    }
    const nf = (x, i) => {
      const f = full && ntest ? forecastNumber(ntest[`${x.id}:${windows[i].id}`]) : null;
      const t = !f && x.totals && x.totals[windows[i].id];
      if (!t) return f;
      const lam = t[state.k] - (top() ? 0 : t[state.k1 + 1] || 0), [lo, hi] = poissonQuantiles(lam, [0.025, 0.975]);
      return { mean: lam, lo, hi };
    };
    const fm = m.models.map((x) => idx.map((i) => nf(x, i))), fs = fm[m.models.indexOf(mod)];
    const band = `${mod.name}, 95% range`, col = seriesColor(m.models.indexOf(mod));
    const series = m.models.map((x, j) => ({
      name: x.name, type: "line", symbol: "none", sampling: "average", silent: true, z: x.id === mod.id ? 5 : 3,
      lineStyle: { width: x.id === mod.id ? 1.8 : 1, color: seriesColor(j), opacity: x.id === mod.id ? 1 : 0.6 },
      itemStyle: { color: seriesColor(j) },
      data: fm[j].map((f) => (f ? sq(f.mean) : null)),
    }));
    series.push(
      { type: "line", stack: "band", sampling: "max", symbol: "none", silent: true, z: 1, lineStyle: { opacity: 0 },
        data: fs.map((f) => (f ? sq(f.lo) : null)) },
      { name: band, type: "line", stack: "band", sampling: "max", symbol: "none", silent: true, z: 1, lineStyle: { opacity: 0 },
        areaStyle: { color: col, opacity: 0.15 }, itemStyle: { color: col, opacity: 0.3 },
        data: fs.map((f) => (f ? sq(f.hi) - sq(f.lo) : null)) },
      { id: "obs", name: "Observed", type: "bar", barMinWidth: 1, barCategoryGap: "10%", z: 6,
        data: obs.map(sq), itemStyle: { color: css("--accent") },
        markLine: { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: css("--bad"), width: 2, type: "solid" }, data: cursor } },
    );
    const topv = Math.max(1, ...obs, ...fm.flat().map((f) => (f ? f.mean : 0)), ...fs.map((f) => (f ? f.hi : 0)));
    const ticks = [0, 1, 2, 5, 10, 20, 50, 100, 200, 500].filter((t) => t <= topv * 1.1);
    timeChart.setOption({
      ...c,
      animation: false,
      legend: { ...c.legend, data: ["Observed", ...m.models.map((x) => x.name), { name: band, icon: "rect" }],
        selected: Object.fromEntries(m.models.map((x) => [x.name, x.id === mod.id])) },
      grid: { ...c.grid, left: 48, right: 20, top: 48, bottom: 40 },
      tooltip: { ...c.tooltip, trigger: "axis", formatter: (ps) => {
        const f = fs[ps[0].dataIndex];
        return `${windows[ps[0].dataIndex + a].label}<br>`
          + ps.filter((p) => p.seriesName && p.seriesName !== band && p.value !== null && p.value !== undefined)
            .map((p) => `${p.marker}${p.seriesName}${p.seriesName === "Observed" ? "" : ", mean"}: ${fmt.num(p.value * p.value, p.seriesName === "Observed" ? 0 : 1)}`).join("<br>")
          + (f ? `<br>${band}: ${fmt.num(f.lo, 0)}–${fmt.num(f.hi, 0)}` : "");
      } },
      xAxis: { type: "category", data: idx.map((i) => windows[i].start.slice(0, 10)), ...axis() },
      yAxis: { type: "value", min: 0, max: sq(topv * 1.1), splitLine: { show: false }, ...axis(),
        axisLabel: { ...axis().axisLabel, customValues: ticks.map(sq), formatter: (v) => fmt.num(v * v, 0) },
        axisTick: { show: true, customValues: ticks.map(sq) } },
      series,
    }, true);
    timeChart.getZr().off("click");
    timeChart.getZr().on("click", (e) => {
      const [i] = timeChart.convertFromPixel({ seriesIndex: 0 }, [e.offsetX, e.offsetY]);
      if (i >= 0 && i < idx.length) { state.win = windows[i + a].id; picker.set(state.win); refresh(); }
    });
  }
  if (spanListener) window.removeEventListener("fc-span", spanListener);
  spanListener = drawTime;
  window.addEventListener("fc-span", drawTime);

  setWin = (win, model) => {
    state.win = win;
    if (model && m.models.some((x) => x.id === model)) { state.model = model; modelSel.value = model; }
    picker.set(win);
    refresh();
  };

  async function refresh() {
    ctx.win = state.win;
    keep("forecasts", { model: state.model, win: state.win });
    drawVerdicts();
    drawTime();
    note.textContent = "loading";
    fc = await loadForecast(model(), state.win).catch((e) => { console.error(e); return null; });
    note.textContent = "";
    if (!fc) {
      layer.setData(null);
      const exported = !!(model().forecasts || {})[state.win];
      const have = Object.keys(model().forecasts || {}).map((id) => windows.findIndex((w) => w.id === id)).filter((i) => i !== wi());
      const near = exported ? undefined : have.sort((a, b) => Math.abs(a - wi()) - Math.abs(b - wi()))[0];
      summary.replaceChildren(el("p", { style: { margin: 0 } },
        exported ? "The forecast for this window could not be loaded." : "No forecast map was exported for this window.",
        near !== undefined ? [" ", el("a", { href: `#/forecasts?model=${state.model}&win=${windows[near].id}` }, `Nearest: ${windows[near].label}`)] : null));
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

export function pick(win, model) {
  if (setWin) setWin(win, model);
}

export function destroy() {
  setWin = null;
  if (map) { map.remove(); map = null; }
  window.removeEventListener("fc-span", spanListener);
  [chart, timeChart, picker && picker.chart].forEach(disposeChart);
  chart = timeChart = picker = null;
}
