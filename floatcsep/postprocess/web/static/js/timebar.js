import { el, css, getJSON, select, seg, fmt, forecastNumber } from "./util.js";
import { makeChart, chrome, axis } from "./charts.js";

// shared window and model for all pages of a time-dependent experiment: observed events per
// window against the chosen model's forecast mean and 95% range, with steppers over windows
export async function timebar(host, ctx, onPick) {
  const m = ctx.manifest, windows = m.time_windows;
  if (windows.length < 2 || !m.catalog || !m.catalog.file) return null;
  const cat = (await getJSON(m.catalog.file)).testing;
  const counts = windows.map(() => 0), mmax = windows.map(() => 0);
  cat.w.forEach((ws, k) => ws.forEach((i) => { counts[i]++; mmax[i] = Math.max(mmax[i], cat.mag[k]); }));
  const daily = windows.every((w) => Date.parse(w.end) - Date.parse(w.start) === 864e5);
  const unit = daily ? "Events per day" : "Events per window";
  const evIdx = counts.map((n, i) => (n ? i : -1)).filter((i) => i >= 0);
  // land on the day of the largest event
  if (!ctx.win && evIdx.length) ctx.win = windows[evIdx.reduce((a, i) => (mmax[i] > mmax[a] ? i : a))].id;
  const wIdx = Object.fromEntries(windows.map((w, i) => [w.id, i]));
  const models = m.models;
  const nTest = (m.tests || []).find((t) => /number_test$/.test(t.func || ""));
  const nq = {};

  const cur = () => wIdx[ctx.win] ?? windows.length - 1;
  const pick = (i, model) => {
    i = Math.max(0, Math.min(windows.length - 1, i));
    ctx.win = windows[i].id;
    if (model) ctx.model = model;
    sync();
    onPick();
  };

  const modelSel = select(models.map((x) => [x.id, x.name]), ctx.model || models[0].id, (v) => pick(cur(), v));
  const winSel = select(windows.map((w) => [w.id, w.start.slice(0, 10)]), ctx.win, (v) => pick(wIdx[v]));
  const btn = (label, aria, fn) => el("button", { class: "btn", "aria-label": aria, onclick: fn }, label);
  const nextEv = (d) => {
    const i = cur(), j = d > 0 ? evIdx.find((x) => x > i) : [...evIdx].reverse().find((x) => x < i);
    if (j !== undefined) pick(j);
  };
  const readout = el("span", { class: "tb-readout" });

  // sequences: days with 5+ events or an M5.5+ event, merged when less than 90 days apart,
  // then grown over event days less than 15 days apart
  const peaks = windows.map((w, i) => i).filter((i) => counts[i] >= 5 || mmax[i] >= 5.5);
  const seqs = [];
  for (const i of peaks) {
    const g = seqs[seqs.length - 1];
    if (g && i - g[1] <= 90) g[1] = i;
    else seqs.push([i, i]);
  }
  for (const g of seqs) {
    let k;
    while ((k = evIdx.findLast((x) => x < g[0])) !== undefined && g[0] - k <= 15) g[0] = k;
    while ((k = evIdx.find((x) => x > g[1])) !== undefined && k - g[1] <= 15) g[1] = k;
  }
  const years = seqs.map(([a]) => windows[a].start.slice(0, 4));
  const ranges = seqs.map(([a, b], j) => [String(j),
    years.filter((y) => y === years[j]).length > 1 ? windows[a].start.slice(0, 7) : years[j],
    [Math.max(0, a - 10), Math.min(windows.length - 1, b + 10)]]);
  const full = [0, windows.length - 1];
  let span = ctx.span = full;
  const setSpan = (r) => {
    span = ctx.span = r;
    draw();
    window.dispatchEvent(new Event("fc-span"));
  };
  const seqSel = select(ranges.map(([k, label]) => [k, label]), "0", (k) => { zoomSeg.set("seq"); setSpan(ranges[+k][2]); });
  seqSel.classList.add("tb-seq");
  seqSel.setAttribute("aria-label", "Sequence");
  const zoomSeg = seg(ranges.length ? [["all", "Full run"], ["seq", ranges.length > 1 ? "Sequences" : "Sequence"]] : [["all", "Full run"]],
    "all", (k) => setSpan(k === "all" ? full : ranges[+seqSel.value][2]));
  zoomSeg.classList.add("small");

  const node = el("div", { class: "chart tb-chart" });
  const bar = el("div", { class: "timebar" },
    el("div", { class: "tb-row" },
      modelSel,
      el("div", { class: "tb-step" },
        btn("«", "Previous day with events", () => nextEv(-1)),
        btn("‹", "Previous window", () => pick(cur() - 1)), winSel,
        btn("›", "Next window", () => pick(cur() + 1)),
        btn("»", "Next day with events", () => nextEv(1))),
      readout, el("div", { class: "tb-fill" }), el("div", { class: "tb-zoom" }, zoomSeg, ranges.length ? seqSel : null)),
    node);
  modelSel.classList.add("tb-model");
  modelSel.setAttribute("aria-label", "Model");
  winSel.setAttribute("aria-label", "Time window start");
  host.append(bar);

  const chart = makeChart(node);
  const name = () => (models.find((x) => x.id === ctx.model) || models[0]).name;
  const cut = (arr) => arr.slice(span[0], span[1] + 1);
  const sq = (v) => Math.sqrt(Math.max(0, v));
  let ytop = 1, drawn = null, dragging = false;
  const cursor = () => {
    const i = cur() - span[0], on = i >= 0 && i <= span[1] - span[0];
    return [
      { id: "obs", markLine: { data: on ? [{ xAxis: i }] : [] } },
      { id: "cursor", data: on ? [[i, ytop]] : [] },
    ];
  };
  function draw() {
    drawn = ctx.model;
    const a = span[0];
    const c = chrome(), acc = css("--accent"), red = css("--bad"), fcol = css("--link");
    const q = nq[ctx.model || models[0].id];
    const top = Math.max(...cut(counts), ...(q ? cut(q).map((d) => (d ? d.hi : 0)) : [0]), 1);
    const ticks = [0, 1, 5, 10, 20, 50, 100, 200, 500].filter((t) => t <= top * 1.1);
    ytop = sq(top * 1.1);
    chart.setOption({
      ...c,
      animation: false,
      grid: { left: 36, right: 12, top: 28, bottom: 22 },
      legend: { top: 0, right: 8, itemWidth: 14, itemHeight: 8, itemGap: 12, selectedMode: false,
        textStyle: { color: c.legend.textStyle.color, fontSize: 10.5 },
        data: [{ name: unit, icon: "rect" }, { name: "M5.5+", icon: "rect" },
          ...(q ? [{ name: "Forecast mean", icon: "path://M0,0L0,0M0,3.4h14v1.6h-14zM0,8L0,8" }, { name: "95% range", icon: "rect" }] : [])] },
      tooltip: { ...c.tooltip, trigger: "axis", axisPointer: { type: "line", lineStyle: { color: css("--line-2") } }, formatter: (p) => {
        const i = p[0].dataIndex + a, d = q && q[i];
        return `${windows[i].label}<br>Observed: ${counts[i]} event${counts[i] === 1 ? "" : "s"}`
          + (counts[i] ? `, largest M${fmt.num(mmax[i], 1)}` : "")
          + (d ? `<br>${name()} forecast: ${fmt.num(d.mean, 1)}, 95% range ${fmt.num(d.lo, 0)}–${fmt.num(d.hi, 0)}` : "");
      } },
      xAxis: { type: "category", data: cut(windows.map((w) => w.start.slice(0, 10))), ...axis(), axisLabel: { ...axis().axisLabel, fontSize: 10 } },
      yAxis: { type: "value", min: 0, max: ytop, splitLine: { show: false }, ...axis(),
        axisLabel: { ...axis().axisLabel, fontSize: 10, customValues: ticks.map(sq), formatter: (v) => fmt.num(v * v, 0) },
        axisTick: { show: true, customValues: ticks.map(sq) } },
      series: [
        { id: "obs", name: unit, type: "bar", itemStyle: { color: acc }, data: cut(counts).map((n, i) => ({ value: sq(n), itemStyle: { color: mmax[i + a] >= 5.5 ? css("--ink") : acc } })),
          barMinWidth: 1, barCategoryGap: "10%", z: 2, markLine: {
            silent: true, symbol: "none", label: { show: false }, lineStyle: { color: red, width: 2, type: "solid", opacity: 0.9 }, data: [] } },
        { name: "M5.5+", type: "scatter", data: [], itemStyle: { color: css("--ink") }, silent: true },
        q ? { type: "line", stack: "band", sampling: "max", data: cut(q).map((d) => (d ? sq(d.lo) : null)), showSymbol: false,
          lineStyle: { opacity: 0 }, silent: true, z: 1 } : null,
        q ? { name: "95% range", type: "line", stack: "band", sampling: "max", data: cut(q).map((d) => (d ? sq(d.hi) - sq(d.lo) : null)), showSymbol: false,
          lineStyle: { opacity: 0 }, areaStyle: { color: fcol, opacity: 0.16 }, itemStyle: { color: fcol, opacity: 0.3 }, silent: true, z: 1 } : null,
        q ? { name: "Forecast mean", type: "line", data: cut(q).map((d) => (d ? sq(d.mean) : null)), symbol: "none", sampling: "average",
          lineStyle: { width: 1, color: fcol, opacity: 0.85 }, itemStyle: { color: fcol }, silent: true, z: 1 } : null,
        { id: "cursor", type: "scatter", data: [], symbolSize: 11, silent: true, z: 5, clip: false,
          itemStyle: { color: red, borderColor: acc, borderWidth: 2.5, opacity: 1 } },
      ].filter(Boolean),
    }, true);
    chart.setOption({ series: cursor() });
  }
  const at = (e) => {
    const [i] = chart.convertFromPixel({ seriesIndex: 0 }, [e.offsetX, e.offsetY]);
    return i >= 0 && i <= span[1] - span[0] ? i + span[0] : null;
  };
  const zr = chart.getZr();
  zr.on("mousedown", (e) => {
    const i = at(e);
    if (i === null) return;
    dragging = true;
    ctx.win = windows[i].id;
    sync();
  });
  zr.on("mousemove", (e) => {
    if (!dragging) return;
    const i = at(e);
    if (i !== null && windows[i].id !== ctx.win) { ctx.win = windows[i].id; sync(); }
  });
  const drop = () => { if (dragging) { dragging = false; pick(cur()); } };
  zr.on("mouseup", drop);
  zr.on("globalout", drop);

  function sync() {
    if (drawn !== ctx.model) draw();
    winSel.value = ctx.win;
    modelSel.value = ctx.model || models[0].id;
    const i = cur(), n = counts[i];
    readout.textContent = `${n} event${n === 1 ? "" : "s"}`;
    readout.title = n ? `Largest M${fmt.num(mmax[i], 1)}` : "";
    chart.setOption({ series: cursor() });
  }
  draw();
  sync();
  // the forecast lines need the results index, which is large: draw it once loaded
  if (nTest && m.results && m.results.index) {
    getJSON(m.results.index).then((index) => {
      for (const r of index) {
        const f = r.test === nTest.id && forecastNumber(r);
        if (f) (nq[r.model] ||= windows.map(() => null))[wIdx[r.window]] = f;
      }
      draw();
      sync();
    }).catch(() => {});
  }
  return { sync, draw };
}
