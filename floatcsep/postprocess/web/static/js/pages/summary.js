import { el, panel, seg, fmt, getJSON, css, seriesColor } from "../util.js";
import { makeChart, chartNode, chrome, axis } from "../charts.js";

const PARTS = [["", "Total"], ["_n", "Number"], ["_s", "Spatial"], ["_m", "Magnitude"]];

/** Summary block of a time-dependent experiment: cumulative log-likelihood and information gain over
 * all windows, drawn above the per-window results. Reads manifest.summary (summary.json). */
export async function summary(root, m, charts) {
  const sm = await getJSON(m.summary);
  const models = m.models.map((x) => x.name).filter((n) => sm.series.ll[n]);
  const t = sm.days.map((d) => Date.parse(d + "T00:00:00Z"));
  const st = { kind: "ig_ll", part: "" };

  const node = chartNode("tall");
  const kindSeg = seg([["ig_ll", `Information gain vs ${sm.ref}`], ["ll", "Log-likelihood"]], st.kind, (v) => { st.kind = v; draw(); });
  const partSeg = seg(PARTS, st.part, (v) => { st.part = v; draw(); });
  const tableWrap = el("div", { class: "table-scroll" });
  const nEv = Object.values(sm.events).reduce((a, b) => a + b, 0);
  const note = el("p", { class: "note", style: { margin: "8px 14px 12px" } },
    `${sm.days.length} days, ${nEv} target events on ${Object.keys(sm.events).length} days. ${sm.note}`);
  const head = el("div", { style: { display: "flex", gap: "12px", flexWrap: "wrap", padding: "10px 14px 0" } }, kindSeg, partSeg);
  const p = panel("Summary", el("div", {}, head, node, note), { class: "span-12", sub: `Cumulative over all windows · ${sm.rule}`, tight: true });
  root.append(p);
  const sp = panel("Summary table", tableWrap, { class: "span-12", flush: true, sub: `Totals at ${sm.days[sm.days.length - 1]} [nats]` });
  root.append(sp);
  const chart = makeChart(node);
  charts.push(chart);

  function draw() {
    const key = st.kind + st.part;
    const c = chrome();
    const series = models.map((n, i) => ({
      name: n, type: "line", showSymbol: false, sampling: "lttb", lineStyle: { width: n === sm.ref && st.kind === "ig_ll" ? 1 : 1.8 },
      color: seriesColor(m.models.findIndex((x) => x.name === n)),
      data: sm.series[key][n].map((v, j) => [t[j], v]),
    }));
    chart.setOption({
      ...c, legend: { ...c.legend },
      grid: { ...c.grid, left: 64, top: 36, bottom: 64 },
      tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, 1) },
      xAxis: axis({ type: "time" }),
      yAxis: axis({ type: "value", scale: true, nameLocation: "middle", nameGap: 46, name: st.kind === "ll" ? "cumulative log-likelihood" : `cumulative IG vs ${sm.ref}` }),
      dataZoom: [{ type: "inside", xAxisIndex: 0 }, { type: "slider", xAxisIndex: 0, height: 18, bottom: 12, borderColor: css("--line"), textStyle: { color: css("--ink-2") } }],
      series,
    }, true);
    const cols = [["ll", "LL"], ["ig_ll", "IG"], ["ig_ll_n", "IG number"], ["ig_ll_s", "IG spatial"], ["ig_ll_m", "IG magnitude"]];
    const rows = models.slice().sort((a, b) => sm.final[b].ig_ll - sm.final[a].ig_ll);
    tableWrap.replaceChildren(el("table", { class: "data" },
      el("thead", {}, el("tr", {}, el("th", {}, "Model"), cols.map(([, h]) => el("th", { class: "num" }, h)))),
      el("tbody", {}, rows.map((n) => el("tr", {}, el("td", {}, n), cols.map(([k]) => el("td", { class: "num" }, fmt.num(sm.final[n][k], 1))))))));
  }
  const draws = [draw];
  if (sm.n && Object.keys(sm.n.cum).length) draws.push(numberBlock(root, m, sm, t, models, charts));
  if (sm.pit) draws.push(pitBlock(root, m, sm, models, charts));
  if (sm.paired) draws.push(pairedBlock(root, m, sm, models, charts));
  const all = () => draws.forEach((f) => f());
  all();
  return all;
}

const col = (m, n) => seriesColor(m.models.findIndex((x) => x.name === n));
const verdictText = (d1, d2) => (Math.min(d1, d2) < 0.025 ? "rejected" : "consistent");

/** Cumulative and yearly N-test: observed against the forecast 95% interval of the total. */
function numberBlock(root, m, sm, t, models, charts) {
  const st = { model: models.find((n) => sm.n.cum[n]) , view: "cum" };
  const node = chartNode("tall");
  const msel = el("select", { onchange: (e) => { st.model = e.target.value; draw(); } }, models.filter((n) => sm.n.cum[n]).map((n) => el("option", { value: n }, n)));
  const vseg = seg([["cum", "Cumulative"], ["year", "Per year"]], st.view, (v) => { st.view = v; draw(); });
  const sub = el("p", { class: "note", style: { margin: "8px 14px 12px" } });
  const head = el("div", { style: { display: "flex", gap: "12px", flexWrap: "wrap", alignItems: "center", padding: "10px 14px 0" } }, vseg, msel);
  root.append(panel("Number of events", el("div", {}, head, node, sub), { class: "span-12", sub: "N-test over all windows: the forecast distribution of a total is the convolution of the daily ones", tight: true }));
  const chart = makeChart(node);
  charts.push(chart);
  function draw() {
    const c = chrome(), n = st.model, cu = sm.n.cum[n], color = col(m, n), ink = css("--ink");
    msel.style.display = st.view === "cum" ? "" : "none";
    if (st.view === "cum") {
      const lo = cu.q025.map((v, j) => [t[j], v]), band = cu.q975.map((v, j) => [t[j], v - cu.q025[j]]);
      chart.setOption({
        ...c, legend: { ...c.legend, data: ["observed", "forecast median", "95% interval"] },
        grid: { ...c.grid, left: 64, top: 36, bottom: 64 },
        tooltip: { ...c.tooltip, trigger: "axis", formatter: (ps) => { const j = ps[0].dataIndex; return `${sm.days[j]}<br>observed ${sm.n.obs_cum[j]}<br>forecast ${cu.q50[j]} [${cu.q025[j]}, ${cu.q975[j]}]`; } },
        xAxis: axis({ type: "time" }),
        yAxis: axis({ type: "value", nameLocation: "middle", nameGap: 46, name: "cumulative number of events" }),
        dataZoom: [{ type: "inside" }, { type: "slider", height: 18, bottom: 12 }],
        series: [
          { name: "lo", type: "line", data: lo, stack: "b", showSymbol: false, lineStyle: { opacity: 0 }, tooltip: { show: false } },
          { name: "95% interval", type: "line", data: band, stack: "b", showSymbol: false, lineStyle: { opacity: 0 }, areaStyle: { color, opacity: 0.25 }, itemStyle: { color } },
          { name: "forecast median", type: "line", showSymbol: false, data: cu.q50.map((v, j) => [t[j], v]), lineStyle: { color, width: 1.5 }, itemStyle: { color } },
          { name: "observed", type: "line", step: "end", showSymbol: false, data: sm.n.obs_cum.map((v, j) => [t[j], v]), lineStyle: { color: ink, width: 1.8 }, itemStyle: { color: ink } },
        ],
      }, true);
      const k = sm.n.obs_cum[sm.n.obs_cum.length - 1], e = cu.q50.length - 1;
      sub.textContent = `${n}: ${k} observed, forecast ${cu.q50[e]} [${cu.q975[e] === undefined ? "" : cu.q025[e] + ", " + cu.q975[e]}], δ1 = ${fmt.num(cu.d1, 3)}, δ2 = ${fmt.num(cu.d2, 3)}: ${verdictText(cu.d1, cu.d2)} at α = 0.05.`;
    } else {
      const ys = Object.keys(sm.n.obs_year), names = models.filter((x) => sm.n.yearly[x]);
      const w = 0.8 / names.length;
      const data = [];
      names.forEach((x, i) => ys.forEach((y, j) => { const r = sm.n.yearly[x][y]; if (r) data.push([j + (i - (names.length - 1) / 2) * w, r[0], r[2], r[1], Math.min(r[3], r[4]) < 0.025 ? 1 : 0, i]); }));
      chart.setOption({
        ...c, legend: { ...c.legend, data: names },
        grid: { ...c.grid, left: 64, top: 36, bottom: 40 },
        tooltip: { ...c.tooltip, trigger: "item", formatter: (p) => { const [x, lo, hi, me, bad, i] = p.data; const y = ys[Math.round(x)]; return `<b>${names[i]}</b> ${y}<br>observed ${sm.n.obs_year[y]}<br>forecast ${me} [${lo}, ${hi}]${bad ? "<br>rejected" : ""}`; } },
        xAxis: [axis({ type: "value", min: -0.5, max: ys.length - 0.5, show: false }), axis({ type: "category", data: ys, position: "bottom", axisPointer: { show: false } })],
        yAxis: axis({ type: "log", min: 1, axisLine: { show: false }, nameLocation: "middle", nameGap: 46, name: "events per year" }),
        series: [
          ...names.map((x, i) => ({ name: x, type: "custom", itemStyle: { color: col(m, x) }, data: data.filter((d) => d[5] === i), encode: { x: 0, y: [1, 2] },
            renderItem: (p, api) => {
              const a = api.coord([api.value(0), Math.max(api.value(1), 1)]), b = api.coord([api.value(0), api.value(2)]), me = api.coord([api.value(0), Math.max(api.value(3), 1)]);
              const cc = col(m, x);
              return { type: "group", children: [
                { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: cc, lineWidth: 3, opacity: 0.85 } },
                { type: "circle", shape: { cx: me[0], cy: me[1], r: 3.5 }, style: { fill: api.value(4) ? css("--surface") : cc, stroke: cc, lineWidth: 1.5 } },
              ] };
            } })),
          { name: "observed", type: "custom", data: ys.map((y, j) => [j, sm.n.obs_year[y]]), renderItem: (p, api) => {
            const a = api.coord([api.value(0) - 0.45, Math.max(api.value(1), 1)]), b = api.coord([api.value(0) + 0.45, Math.max(api.value(1), 1)]);
            return { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: ink, lineWidth: 2.5 } };
          }, tooltip: { formatter: (p) => `${ys[p.data[0]]}: ${p.data[1]} observed` } },
        ],
      }, true);
      sub.textContent = `Black: observed events in the year. Bars: 95% forecast interval, dot: median (open dot: rejected at α = 0.05). ${ys[ys.length - 1]} until ${sm.days[sm.days.length - 1]}.`;
    }
  }
  return draw;
}

/** Randomized PIT of the daily number of events, all days pooled: flat when calibrated. */
function pitBlock(root, m, sm, models, charts) {
  const node = chartNode();
  const names = models.filter((n) => sm.pit[n]);
  const note = el("p", { class: "note", style: { margin: "8px 14px 12px" } },
    "Probability integral transform of the observed daily count under each day's forecast, randomized within the jump of the discrete distribution, over all days. A calibrated forecast gives a flat histogram (dashed line); a deficit in the top bins means too many forecast events. χ² with 9 degrees of freedom, 16.9 at α = 0.05.");
  root.append(panel("Calibration of the daily number", el("div", {}, node, note), { class: "span-12", sub: names.map((n) => `${n} χ² ${sm.pit[n].chi2}`).join(" · "), tight: true }));
  const chart = makeChart(node);
  charts.push(chart);
  return () => {
    const c = chrome();
    chart.setOption({
      ...c, legend: { ...c.legend, data: names },
      grid: { ...c.grid, left: 52, top: 36, bottom: 36 },
      tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, 2) },
      xAxis: axis({ type: "category", data: [...Array(10).keys()].map((i) => `${i / 10}–${(i + 1) / 10}`) }),
      yAxis: axis({ type: "value", name: "density", min: 0 }),
      series: names.map((n) => ({ name: n, type: "bar", data: sm.pit[n].hist, itemStyle: { color: col(m, n) }, barGap: "5%",
        markLine: n === names[0] ? { silent: true, symbol: "none", lineStyle: { color: css("--ink-2"), type: "dashed" }, label: { show: false }, data: [{ yAxis: 1 }] } : undefined })),
    }, true);
  };
}

/** Paired information gain vs the reference with 95% interval, over all days and by period. */
function pairedBlock(root, m, sm, models, charts) {
  const node = chartNode();
  const names = models.filter((n) => sm.paired.ig[n]);
  const periods = Object.keys(sm.paired.periods);
  const pcol = [css("--ink"), css("--bad"), css("--accent-ink")];
  const seqs = sm.paired.sequences.map(([a, b]) => `${a} to ${b}`).join(", ");
  const note = el("p", { class: "note", style: { margin: "8px 14px 12px" } },
    `Sum of the daily log-score differences against ${sm.ref} (as in the summary curve), with a 95% interval from their day-to-day variance (paired T-test). Main sequences: ${seqs}. An interval not crossing zero is a significant difference.`);
  root.append(panel(`Paired information gain vs ${sm.ref}`, el("div", {}, node, note), { class: "span-12", sub: periods.map((p) => `${p}: ${sm.paired.periods[p]} events`).join(" · "), tight: true }));
  const chart = makeChart(node);
  charts.push(chart);
  return () => {
    const c = chrome();
    const series = periods.map((p, j) => ({
      name: p, type: "custom", itemStyle: { color: pcol[j] },
      data: names.map((n, i) => { const [ig, ci] = sm.paired.ig[n][p]; return [i + (j - 1) * 0.22, ig - ci, ig + ci, ig, j]; }),
      encode: { x: 0, y: [1, 2] },
      renderItem: (prm, api) => {
        const a = api.coord([api.value(0), api.value(1)]), b = api.coord([api.value(0), api.value(2)]), o = api.coord([api.value(0), api.value(3)]);
        const cc = pcol[api.value(4)];
        return { type: "group", children: [
          { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: cc, lineWidth: 1.6 } },
          { type: "line", shape: { x1: a[0] - 5, y1: a[1], x2: a[0] + 5, y2: a[1] }, style: { stroke: cc, lineWidth: 1.6 } },
          { type: "line", shape: { x1: b[0] - 5, y1: b[1], x2: b[0] + 5, y2: b[1] }, style: { stroke: cc, lineWidth: 1.6 } },
          { type: "circle", shape: { cx: o[0], cy: o[1], r: 4.5 }, style: { fill: cc } },
        ] };
      },
    }));
    chart.setOption({
      ...c, legend: { ...c.legend, data: periods },
      grid: { ...c.grid, left: 64, top: 36, bottom: 36 },
      tooltip: { ...c.tooltip, trigger: "item", formatter: (p) => { const [x, lo, hi, ig, j] = p.data; return `<b>${names[Math.round(x)]}</b>, ${periods[j]}<br>IG ${fmt.num(ig, 1)} [${fmt.num(lo, 1)}, ${fmt.num(hi, 1)}]`; } },
      xAxis: [axis({ type: "value", min: -0.5, max: names.length - 0.5, show: false }), axis({ type: "category", data: names, position: "bottom", axisPointer: { show: false } })],
      yAxis: axis({ type: "value", axisLine: { show: false }, nameLocation: "middle", nameGap: 46, name: `IG vs ${sm.ref} [nats]` }),
      series: [...series, { type: "line", data: [], markLine: { silent: true, symbol: "none", lineStyle: { color: css("--ink-3"), type: "dashed" }, label: { show: false }, data: [{ yAxis: 0 }] } }],
    }, true);
  };
}
