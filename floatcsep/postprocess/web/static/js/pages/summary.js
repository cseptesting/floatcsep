import { el, panel, seg, fmt, getJSON, css, seriesColor } from "../util.js";
import { makeChart, chartNode, chrome, axis } from "../charts.js";

// summary of a time-dependent experiment over all its windows, read from manifest.summary (summary.json):
// cumulative log-likelihood and information gain, number of events, calibration and paired information gain

const PARTS = [["", "Total"], ["_n", "Number"], ["_s", "Spatial"], ["_m", "Magnitude"]];
const note = (text) => el("p", { class: "note", style: { margin: "8px 14px 12px" } }, text);
const head = (...xs) => el("div", { class: "row", style: { gap: "12px", padding: "10px 14px 0" } }, xs);

export async function summary(root, m, charts) {
  const sm = await getJSON(m.summary);
  const models = m.models.map((x) => x.name).filter((n) => sm.series.ll[n]);
  const t = sm.days.map((d) => Date.parse(`${d}T00:00:00Z`));
  const col = (n) => seriesColor(m.models.findIndex((x) => x.name === n));
  const add = (title, body, opts, chart = true) => {
    root.append(panel(title, body, { class: "span-12", ...opts }));
    if (!chart) return null;
    const c = makeChart(body.querySelector(".chart"));
    charts.push(c);
    return c;
  };
  const draws = [scores(), sm.n && Object.keys(sm.n.cum).length && number(), sm.pit && pit(), sm.paired && paired()].filter(Boolean);
  const all = () => draws.forEach((f) => f());
  all();
  return all;

  // cumulative log-likelihood or information gain over the days, and their totals
  function scores() {
    const st = { kind: "ig_ll", part: "" };
    const kindSeg = seg([["ig_ll", `Information gain vs ${sm.ref}`], ["ll", "Log-likelihood"]], st.kind, (v) => { st.kind = v; draw(); });
    const partSeg = seg(PARTS, st.part, (v) => { st.part = v; draw(); });
    const nev = Object.values(sm.events).reduce((a, b) => a + b, 0);
    const text = `${sm.days.length} days, ${nev} target events on ${Object.keys(sm.events).length} days. ${sm.note}`;
    const chart = add("Summary", el("div", {}, head(kindSeg, partSeg), chartNode("tall"), note(text)),
      { sub: `Cumulative over all windows · ${sm.rule}`, tight: true });
    const tableWrap = el("div", { class: "table-scroll" });
    add("Summary Table", tableWrap, { flush: true, sub: `Totals at ${sm.days[sm.days.length - 1]} [nats]` }, false);
    const cols = [["ll", "LL"], ["ig_ll", "IG"], ["ig_ll_n", "IG number"], ["ig_ll_s", "IG spatial"], ["ig_ll_m", "IG magnitude"]];
    function draw() {
      const key = st.kind + st.part, c = chrome();
      chart.setOption({
        ...c,
        grid: { ...c.grid, left: 64, top: 36, bottom: 40 },
        tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, 1) },
        xAxis: axis({ type: "time" }),
        yAxis: axis({ type: "value", scale: true, nameLocation: "middle", nameGap: 46,
          name: st.kind === "ll" ? "cumulative log-likelihood" : `cumulative IG vs ${sm.ref}` }),
        series: models.map((n) => ({
          name: n, type: "line", showSymbol: false, sampling: "lttb", color: col(n),
          lineStyle: { width: n === sm.ref && st.kind === "ig_ll" ? 1 : 1.8 },
          data: sm.series[key][n].map((v, j) => [t[j], v]),
        })),
      }, true);
      const rows = models.slice().sort((a, b) => sm.final[b].ig_ll - sm.final[a].ig_ll);
      tableWrap.replaceChildren(el("table", { class: "data" },
        el("thead", {}, el("tr", {}, el("th", {}, "Model"), cols.map(([, h]) => el("th", { class: "num" }, h)))),
        el("tbody", {}, rows.map((n) => el("tr", {}, el("td", {}, n),
          cols.map(([k]) => el("td", { class: "num" }, fmt.num(sm.final[n][k], 1))))))));
    }
    return draw;
  }

  // N-test over all windows, cumulative or per year: observed against the forecast 95% interval of the total
  function number() {
    const names = models.filter((n) => sm.n.cum[n]), st = { model: names[0], view: "cum" };
    const msel = el("select", { onchange: (e) => { st.model = e.target.value; draw(); } }, names.map((n) => el("option", { value: n }, n)));
    const vseg = seg([["cum", "Cumulative"], ["year", "Per year"]], st.view, (v) => { st.view = v; draw(); });
    const sub = note("");
    const chart = add("Number of Events", el("div", {}, head(vseg, msel), chartNode("tall"), sub),
      { sub: "N-test over all windows: the forecast distribution of a total is the convolution of the daily ones", tight: true });
    const rejected = (d1, d2) => Math.min(d1, d2) < 0.025;
    function cumulative(c) {
      const n = st.model, cu = sm.n.cum[n], color = col(n), ink = css("--ink"), e = cu.q50.length - 1;
      chart.setOption({
        ...c,
        legend: { ...c.legend, data: ["observed", "forecast median", "95% interval"] },
        grid: { ...c.grid, left: 64, top: 36, bottom: 40 },
        tooltip: { ...c.tooltip, trigger: "axis", formatter: (ps) => {
          const j = ps[0].dataIndex;
          return `${sm.days[j]}<br>observed ${sm.n.obs_cum[j]}<br>forecast ${cu.q50[j]} [${cu.q025[j]}, ${cu.q975[j]}]`;
        } },
        xAxis: axis({ type: "time" }),
        yAxis: axis({ type: "value", nameLocation: "middle", nameGap: 46, name: "cumulative number of events" }),
        series: [
          { name: "lo", type: "line", stack: "b", showSymbol: false, lineStyle: { opacity: 0 }, tooltip: { show: false },
            data: cu.q025.map((v, j) => [t[j], v]) },
          { name: "95% interval", type: "line", stack: "b", showSymbol: false, lineStyle: { opacity: 0 },
            areaStyle: { color, opacity: 0.25 }, itemStyle: { color }, data: cu.q975.map((v, j) => [t[j], v - cu.q025[j]]) },
          { name: "forecast median", type: "line", showSymbol: false, lineStyle: { color, width: 1.5 }, itemStyle: { color },
            data: cu.q50.map((v, j) => [t[j], v]) },
          { name: "observed", type: "line", step: "end", showSymbol: false, lineStyle: { color: ink, width: 1.8 }, itemStyle: { color: ink },
            data: sm.n.obs_cum.map((v, j) => [t[j], v]) },
        ],
      }, true);
      const k = sm.n.obs_cum[sm.n.obs_cum.length - 1];
      sub.textContent = `${n}: ${k} observed, forecast ${cu.q50[e]} [${cu.q025[e]}, ${cu.q975[e]}], δ1 = ${fmt.num(cu.d1, 3)}, `
        + `δ2 = ${fmt.num(cu.d2, 3)}: ${rejected(cu.d1, cu.d2) ? "rejected" : "consistent"} at α = 0.05.`;
    }
    function yearly(c) {
      const ys = Object.keys(sm.n.obs_year), names = models.filter((x) => sm.n.yearly[x]), w = 0.8 / names.length, ink = css("--ink");
      const data = [];
      names.forEach((x, i) => ys.forEach((y, j) => {
        const r = sm.n.yearly[x][y];
        if (r) data.push([j + (i - (names.length - 1) / 2) * w, r[0], r[2], r[1], rejected(r[3], r[4]) ? 1 : 0, i]);
      }));
      chart.setOption({
        ...c,
        legend: { ...c.legend, data: names },
        grid: { ...c.grid, left: 64, top: 36, bottom: 40 },
        tooltip: { ...c.tooltip, trigger: "item", formatter: (p) => {
          const [x, lo, hi, me, bad, i] = p.data, y = ys[Math.round(x)];
          return `<b>${names[i]}</b> ${y}<br>observed ${sm.n.obs_year[y]}<br>forecast ${me} [${lo}, ${hi}]${bad ? "<br>rejected" : ""}`;
        } },
        xAxis: [axis({ type: "value", min: -0.5, max: ys.length - 0.5, show: false }),
          axis({ type: "category", data: ys, position: "bottom", axisPointer: { show: false } })],
        yAxis: axis({ type: "log", min: 1, axisLine: { show: false }, nameLocation: "middle", nameGap: 46, name: "events per year" }),
        series: [
          ...names.map((x, i) => ({
            name: x, type: "custom", itemStyle: { color: col(x) }, data: data.filter((d) => d[5] === i), encode: { x: 0, y: [1, 2] },
            renderItem: (_, api) => {
              const at = (k) => api.coord([api.value(0), Math.max(api.value(k), 1)]), [a, b, me] = [at(1), at(2), at(3)];
              return { type: "group", children: [
                { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: col(x), lineWidth: 3, opacity: 0.85 } },
                { type: "circle", shape: { cx: me[0], cy: me[1], r: 3.5 },
                  style: { fill: api.value(4) ? css("--surface") : col(x), stroke: col(x), lineWidth: 1.5 } },
              ] };
            },
          })),
          { name: "observed", type: "custom", data: ys.map((y, j) => [j, sm.n.obs_year[y]]),
            tooltip: { formatter: (p) => `${ys[p.data[0]]}: ${p.data[1]} observed` },
            renderItem: (_, api) => {
              const y = Math.max(api.value(1), 1), a = api.coord([api.value(0) - 0.45, y]), b = api.coord([api.value(0) + 0.45, y]);
              return { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: ink, lineWidth: 2.5 } };
            } },
        ],
      }, true);
      sub.textContent = "Black: observed events in the year. Bars: 95% forecast interval, dot: median (open dot: rejected at α = 0.05).";
    }
    function draw() {
      msel.style.display = st.view === "cum" ? "" : "none";
      (st.view === "cum" ? cumulative : yearly)(chrome());
    }
    return draw;
  }

  // randomized PIT of the daily number of events, all days pooled: flat when calibrated
  function pit() {
    const names = models.filter((n) => sm.pit[n]);
    const text = "Probability integral transform of the observed daily count under each day's forecast, randomized within the "
      + "jump of the discrete distribution, over all days. A calibrated forecast gives a flat histogram (dashed line); a deficit "
      + "in the top bins means too many forecast events. χ² with 9 degrees of freedom, 16.9 at α = 0.05.";
    const chart = add("Calibration of the Daily Number", el("div", {}, chartNode(), note(text)),
      { sub: names.map((n) => `${n} χ² ${sm.pit[n].chi2}`).join(" · "), tight: true });
    return () => {
      const c = chrome();
      chart.setOption({
        ...c,
        legend: { ...c.legend, data: names },
        grid: { ...c.grid, left: 52, top: 36, bottom: 36 },
        tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, 2) },
        xAxis: axis({ type: "category", data: [...Array(10).keys()].map((i) => `${i / 10}–${(i + 1) / 10}`) }),
        yAxis: axis({ type: "value", name: "density", min: 0 }),
        series: names.map((n, i) => ({
          name: n, type: "bar", data: sm.pit[n].hist, itemStyle: { color: col(n) }, barGap: "5%",
          markLine: i ? undefined : { silent: true, symbol: "none", lineStyle: { color: css("--ink-2"), type: "dashed" },
            label: { show: false }, data: [{ yAxis: 1 }] },
        })),
      }, true);
    };
  }

  // paired information gain vs the reference with its 95% interval, over all days and by period
  function paired() {
    const names = models.filter((n) => sm.paired.ig[n]), periods = Object.keys(sm.paired.periods);
    const seqs = sm.paired.sequences.map(([a, b]) => `${a} to ${b}`).join(", ");
    const text = `Sum of the daily log-score differences against ${sm.ref} (as in the summary curve), with a 95% interval from `
      + `their day-to-day variance (paired T-test). Main sequences: ${seqs}. An interval not crossing zero is a significant difference.`;
    const chart = add(`Paired Information Gain vs ${sm.ref}`, el("div", {}, chartNode(), note(text)),
      { sub: periods.map((p) => `${p}: ${sm.paired.periods[p]} events`).join(" · "), tight: true });
    return () => {
      const c = chrome(), pcol = [css("--ink"), css("--bad"), css("--link")];
      const series = periods.map((p, j) => ({
        name: p, type: "custom", itemStyle: { color: pcol[j] }, encode: { x: 0, y: [1, 2] },
        data: names.map((n, i) => {
          const [ig, ci] = sm.paired.ig[n][p];
          return [i + (j - 1) * 0.22, ig - ci, ig + ci, ig, j];
        }),
        renderItem: (_, api) => {
          const at = (k) => api.coord([api.value(0), api.value(k)]), [a, b, o] = [at(1), at(2), at(3)], cc = pcol[api.value(4)];
          return { type: "group", children: [
            { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke: cc, lineWidth: 1.6 } },
            { type: "line", shape: { x1: a[0] - 5, y1: a[1], x2: a[0] + 5, y2: a[1] }, style: { stroke: cc, lineWidth: 1.6 } },
            { type: "line", shape: { x1: b[0] - 5, y1: b[1], x2: b[0] + 5, y2: b[1] }, style: { stroke: cc, lineWidth: 1.6 } },
            { type: "circle", shape: { cx: o[0], cy: o[1], r: 4.5 }, style: { fill: cc } },
          ] };
        },
      }));
      chart.setOption({
        ...c,
        legend: { ...c.legend, data: periods },
        grid: { ...c.grid, left: 64, top: 36, bottom: 36 },
        tooltip: { ...c.tooltip, trigger: "item", formatter: (p) => {
          const [x, lo, hi, ig, j] = p.data;
          return `<b>${names[Math.round(x)]}</b>, ${periods[j]}<br>IG ${fmt.num(ig, 1)} [${fmt.num(lo, 1)}, ${fmt.num(hi, 1)}]`;
        } },
        xAxis: [axis({ type: "value", min: -0.5, max: names.length - 0.5, show: false }),
          axis({ type: "category", data: names, position: "bottom", axisPointer: { show: false } })],
        yAxis: axis({ type: "value", axisLine: { show: false }, nameLocation: "middle", nameGap: 46, name: `IG vs ${sm.ref} [nats]` }),
        series: [...series, { type: "line", data: [], markLine: { silent: true, symbol: "none",
          lineStyle: { color: css("--ink-3"), type: "dashed" }, label: { show: false }, data: [{ yAxis: 0 }] } }],
      }, true);
    };
  }
}
