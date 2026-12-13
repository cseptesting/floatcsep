import {
  el, panel, seg, select, field, fmt, getJSON, css, seriesColor, poissonPmf, poissonQuantiles, percentile, keep, checkbox,
  swatch, TEST_TYPES,
} from "../util.js";
import { makeChart, disposeChart, chartNode, chrome, axis, windowPicker } from "../charts.js";
import { summary } from "./summary.js";

let charts = [], picker = null, page = null, setWin = null;

// test descriptions, from the pyCSEP documentation and the floatCSEP functions
const ABOUT = {
  "csep.core.poisson_evaluations.number_test":
    "Compares the observed number of events with the number the forecast expects (Poisson). Two quantiles: δ1, the "
    + "probability of at least the observed count, and δ2, of at most. Inconsistent if either is below α/2: the forecast "
    + "predicted too few or too many events.",
  "csep.core.poisson_evaluations.spatial_test":
    "Compares where the events occurred with where the forecast places its rates, scaled to the observed number of events. "
    + "Inconsistent if the observed log-likelihood is lower than a fraction α of the catalogs simulated from the forecast.",
  "csep.core.poisson_evaluations.magnitude_test":
    "Compares the observed magnitudes with the forecast's magnitude distribution, scaled to the observed number of events. "
    + "Inconsistent if the observed log-likelihood is lower than a fraction α of the simulated catalogs.",
  "csep.core.poisson_evaluations.likelihood_test":
    "Log-likelihood of the observed events over all space-magnitude bins, compared with catalogs simulated from the "
    + "forecast. Inconsistent if it is lower than a fraction α of them.",
  "csep.core.poisson_evaluations.conditional_likelihood_test":
    "Like the likelihood test, with the forecast scaled to the observed number of events, so the result does not depend "
    + "on how well the forecast got the number of events.",
  "csep.core.poisson_evaluations.paired_t_test":
    "Information gain per earthquake of each model over the reference model, with its confidence interval. Positive "
    + "values mean the model did better; the difference is significant when the interval excludes zero.",
  "csep.core.poisson_evaluations.w_test":
    "Wilcoxon signed-rank test on the same per-earthquake differences as the T-test, without assuming they are normally "
    + "distributed.",
  "csep.core.catalog_evaluations.number_test":
    "Compares the observed number of events with the counts in the forecast's synthetic catalogs.",
  "csep.core.catalog_evaluations.spatial_test":
    "Compares where the events occurred with the spatial distribution of the forecast's synthetic catalogs.",
  "csep.core.catalog_evaluations.magnitude_test":
    "Compares the observed magnitude distribution with that of the forecast's synthetic catalogs.",
  "csep.core.catalog_evaluations.pseudolikelihood_test":
    "Spatial pseudo-likelihood of the observed events, compared with that of the forecast's synthetic catalogs.",
  "csep.core.catalog_evaluations.resampled_magnitude_test":
    "Magnitude test with the synthetic catalogs resampled to the observed number of events, which removes the bias of "
    + "the original test.",
  "csep.core.catalog_evaluations.MLL_magnitude_test":
    "Magnitude test based on a multinomial log-likelihood ratio between the observed and synthetic magnitude counts.",
  "floatcsep.utils.helpers.sequential_likelihood":
    "Log-likelihood of each model, accumulated window after window. Higher is better.",
  "floatcsep.utils.helpers.sequential_information_gain":
    "Information gain of each model over the reference model, accumulated window after window. Positive means better "
    + "than the reference.",
  "floatcsep.utils.helpers.vector_poisson_t_w_test":
    "T and W tests of each model against several reference models at once.",
};

const OVERVIEW = "Log-likelihood of the observed events under each model, window by window, as computed by the likelihood "
  + "test. The cumulative curve adds the windows up: the model with the highest curve explained the observed seismicity "
  + "best so far. Differences between models matter more than the values themselves.";

const READ = {
  consistency: "Dot: observed value. Grey box and line: range of the values expected from the forecast (50% and the "
    + "chosen level). The model is consistent when the dot falls within the expected range.",
  comparative: "Dot: information gain over the reference model. Line: its confidence interval. Green or red when the "
    + "interval excludes zero.",
};

const QUANTILE = {
  two: "δ1 / δ2: probability under the forecast of at least / at most the observed value. Inconsistent if either is below α/2.",
  upper: "δ1: probability under the forecast of a value at least as large as the observed one. Inconsistent if below α.",
  lower: "δ2: probability under the forecast of a value at most as large as the observed one. Inconsistent if below α.",
};

// tail where a consistency test rejects: both for the N and MLL tests, the upper one for the catalog magnitude
// tests built on square differences (Savran et al. 2020, Serafini et al. 2026), the lower one otherwise.
// pyCSEP gives catalog tests both δ1 = P(X >= obs) and δ2 = P(X <= obs).
export function sideOf(t) {
  const f = (t && t.func) || "";
  if (/\.(number_test|MLL_magnitude_test)$/.test(f)) return "two";
  if (/catalog_evaluations\.(magnitude_test|resampled_magnitude_test)$/.test(f)) return "upper";
  return "lower";
}

function score(rec, side) {
  const q = rec.quantile, ok = (x) => (Number.isFinite(x) && x >= 0 ? x : null);
  if (rec.status === "not-valid") return null;
  if (!Array.isArray(q)) return ok(q);
  return side === "two" ? q.map(ok) : ok(side === "upper" ? q[0] : q[1]);
}

// consistent or not at level alpha, null when undecided
export function verdict(rec, alpha, side) {
  const q = score(rec, side);
  if (Array.isArray(q)) {
    const v = q.filter((x) => x !== null);
    return v.length ? Math.min(...v) >= alpha / 2 : null;
  }
  return q === null ? null : q >= alpha;
}

// low, quartiles, median and high of the test distribution
function rangeOf(rec, alpha, side) {
  if (rec.dist && rec.dist.type === "poisson") {
    const [lo, q25, med, q75, hi] = poissonQuantiles(rec.dist.params[0], [alpha / 2, 0.25, 0.5, 0.75, 1 - alpha / 2]);
    return { lo, q25, med, q75, hi };
  }
  if (!rec.dist_q) return null;
  const [p2, p5, q25, med, q75, p95, p97] = rec.dist_q;
  if (side === "two") return { lo: p2, q25, med, q75, hi: p97 };
  if (side === "upper") return { lo: p2, q25, med, q75, hi: p95, oneSided: true };
  return { lo: p5, q25, med, q75, hi: p97, oneSided: true };
}

function quantile(rec, side) {
  const q = score(rec, side);
  return Array.isArray(q) ? q.map((x) => fmt.num(x, 3)).join(" / ") : fmt.num(q, 3);
}

// whisker with end caps between two points
const whisker = (a, b, stroke) => ({ type: "group", children: [
  { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style: { stroke, lineWidth: 1.5 } },
  { type: "line", shape: { x1: a[0], y1: a[1] - 6, x2: a[0], y2: a[1] + 6 }, style: { stroke, lineWidth: 1.5 } },
  { type: "line", shape: { x1: b[0], y1: b[1] - 6, x2: b[0], y2: b[1] + 6 }, style: { stroke, lineWidth: 1.5 } },
] });

const coords = (api, i, j, k) => [api.coord([api.value(i), api.value(k)]), api.coord([api.value(j), api.value(k)])];

export async function render(root, ctx) {
  const m = ctx.manifest;
  if (!m.results || !m.results.index) {
    root.append(el("div", { class: "empty" }, "No results were exported for this experiment."));
    return;
  }
  const index = await getJSON(m.results.index);
  const windows = m.time_windows, models = m.models;
  const mName = Object.fromEntries(models.map((x) => [x.id, x.name]));
  const mIdx = Object.fromEntries(models.map((x, i) => [x.id, i]));
  const wIdx = Object.fromEntries(windows.map((w, i) => [w.id, i]));
  const tests = m.tests.filter((t) => index.some((r) => r.test === t.id));
  if (!tests.length) {
    root.append(el("div", { class: "empty" }, "The results folder has no evaluation files yet."));
    return;
  }

  charts = [];
  let summaryDraw = null;
  const n0 = root.children.length;
  if (m.summary) {
    try {
      summaryDraw = await summary(root, m, charts);
    } catch (err) {
      console.warn("summary", err);
    }
  }

  // log-likelihood over the windows, from the likelihood test; first view of a time-dependent experiment
  const llTest = ["likelihood_test", "pseudolikelihood_test", "conditional_likelihood_test"]
    .map((f) => tests.find((t) => t.func && t.func.endsWith(`.${f}`))).find(Boolean);
  const disjoint = windows.every((w, i) => !i || Date.parse(w.start) >= Date.parse(windows[i - 1].end));
  if (llTest && windows.length > 1 && !summaryDraw) {
    tests.unshift({ id: "ll", name: "Log-likelihood over time", type: "overview", func: llTest.func, src: llTest });
  }

  const p = ctx.params, win = p.win || ctx.win;
  const td = m.experiment.exp_class === "Time-Dependent" && windows.length > 1;
  const state = {
    test: tests.some((t) => t.id === p.test) ? p.test : tests[0].id,
    win: wIdx[win] !== undefined ? win : windows[windows.length - 1].id,
    view: ["window", "time"].includes(p.view) ? p.view : p.win || !td ? "window" : "time",
    alpha: 0.05, figure: false, pick: models.some((x) => x.id === p.model) ? p.model : null, cum: disjoint, days: "event",
    sub: ["overview", "number", "tests"].includes(p.sub) ? p.sub : p.test || p.view ? "tests" : "overview",
  };
  const testOf = () => tests.find((t) => t.id === state.test);
  const refs = (t) => [].concat(t.ref_model || []);
  const recs = () => index.filter((r) => r.test === (testOf().src ? testOf().src.id : state.test));
  const winRecs = () => recs().filter((r) => r.window === state.win);
  const winLabel = () => `Window ${wIdx[state.win] + 1}, ${windows[wIdx[state.win]].label}`;
  const level = () => `${Math.round(100 * (1 - state.alpha))}%`;

  // controls
  const testSel = select(tests.map((t) => [t.id, t.name]), state.test, (v) => {
    state.test = v;
    state.pick = null;
    update();
  });
  const winStep = picker = windowPicker(m, state.win, (v) => { state.win = v; update(); });
  const viewSeg = seg([["window", "One window"], ["time", "All windows"]], state.view, (v) => {
    state.view = v;
    page = null;
    update();
  });
  const cumSeg = seg([["cum", "Cumulative"], ["win", "Per window"]], disjoint ? "cum" : "win", (v) => {
    state.cum = v === "cum";
    update();
  });
  const alphaSel = select([["0.01", "0.01"], ["0.05", "0.05"], ["0.1", "0.10"]], "0.05", (v) => { state.alpha = +v; update(); });
  const eventWins = new Set(index.filter((r) => r.test === (tests.find((t) => sideOf(t) === "two") || {}).id && r.observed_statistic > 0)
    .map((r) => r.window));
  const daysSeg = seg([["event", `Event days (${eventWins.size})`], ["all", "All days"]], state.days, (v) => {
    state.days = v;
    page = null;
    update();
  });
  const viewField = field("Show", viewSeg), cumField = field("Show", cumSeg), winField = field("Time window", winStep);
  const daysField = field("Windows", daysSeg);
  const tableWrap = el("div", { class: "table-scroll" });
  const testInfo = el("div", { class: "stack", style: { gap: "10px" } });
  root.append(el("div", { class: "span-4 stack" },
    panel("Tests", el("div", {},
      el("div", { class: "group" }, field("Test", testSel), windows.length > 1 ? viewField : null,
        disjoint ? cumField : null, td && eventWins.size ? daysField : null, winField),
      el("div", { class: "group" }, field("Significance level α", alphaSel),
        m.figures ? checkbox("pyCSEP figure", false, (v) => { state.figure = v; update(); }) : null),
    ), { class: "rail" }),
    panel("Scores", tableWrap, { flush: true }),
    panel("Test Definition", testInfo)));

  const mainNode = chartNode("tall"), detailNode = chartNode(), figBody = el("div");
  const mainPanel = panel("", mainNode, { tight: true });
  const detailPanel = panel("Test Distribution", detailNode, { tight: true });
  const figPanel = panel("pyCSEP Figure", figBody);
  const legend = el("div", { class: "legend" });
  const howto = el("p", { class: "note", style: { margin: "0 14px 12px" } });
  mainPanel.append(legend, howto);
  const title = mainPanel.querySelector("h2");
  const [sub, detailSub] = [mainPanel, detailPanel].map((x) => x.querySelector(".panel-head").appendChild(el("span", { class: "sub" })));
  root.append(el("div", { class: "span-8 stack" }, mainPanel, detailPanel, figPanel));

  // summary blocks and the test explorer as sub-pages, so each fits on a screen
  const kids = [...root.children].slice(n0);
  const nSum = kids.length - 2;
  if (nSum > 0) {
    const groups = { overview: kids.slice(0, Math.min(2, nSum)), number: kids.slice(2, nSum), tests: kids.slice(nSum) };
    const labels = [["overview", "Overview"], ["number", "Number and calibration"], ["tests", "Tests by window"]]
      .filter(([k]) => groups[k].length);
    const links = labels.map(([k, label]) => el("a", { href: "#", "data-k": k, onclick: (e) => { e.preventDefault(); show(k); } }, label));
    const nav = el("nav", { class: "subnav", "aria-label": "Results views" }, links);
    root.insertBefore(nav, kids[0]);
    function show(k) {
      state.sub = k;
      for (const [g, els] of Object.entries(groups)) els.forEach((x) => { x.hidden = g !== k; });
      links.forEach((a) => a.classList.toggle("on", a.dataset.k === k));
      charts.forEach((c) => c.resize());
      keepState();
    }
    requestAnimationFrame(() => show(state.sub));
  }

  const main = makeChart(mainNode), detail = makeChart(detailNode);
  charts.push(main, detail);
  const status = (ok, text) => el("span", { class: "status " + (ok === null ? "na" : ok ? "pass" : "fail") },
    text || (ok === null ? "–" : ok ? "Consistent" : "Inconsistent"));
  const modelLink = (id) => el("a", { href: `#/forecasts?model=${id}&win=${state.win}` }, mName[id]);
  const legendItems = (...items) => legend.replaceChildren(...items.map(([sw, text]) => el("span", {}, sw, text)));
  const nameAxis = (data) => ({
    type: "category", data, inverse: true, ...axis(), splitLine: { show: false }, axisLabel: { color: css("--ink"), interval: 0 },
  });
  const openWindow = (wid, mid) => {
    state.win = wid;
    state.view = "window";
    if (mid) state.pick = mid;
    viewSeg.set("window");
    winStep.set(wid);
    update();
  };

  function table(header, rows, keys) {
    const tr = (r, i) => el("tr", {
      class: keys ? "clickable" + (keys[i] === state.pick ? " selected" : "") : null,
      onclick: keys ? () => { state.pick = keys[i]; detailDraw(); table(header, rows, keys); keepState(); } : null,
    }, r.map((v, j) => el("td", { class: j && typeof v === "string" && /^[-–\d]/.test(v) ? "num" : null }, v)));
    tableWrap.replaceChildren(el("table", { class: "data" },
      el("thead", {}, el("tr", {}, header.map((h, j) => el("th", { class: j ? "num" : null }, h)))),
      el("tbody", {}, rows.map(tr))));
  }

  function consistencyWindow(t) {
    const rows = winRecs().sort((a, b) => mIdx[a.model] - mIdx[b.model]), side = sideOf(t);
    const ranges = rows.map((r) => rangeOf(r, state.alpha, side)), ok = rows.map((r) => verdict(r, state.alpha, side));
    const c = chrome(), good = css("--good"), bad = css("--bad"), ink2 = css("--ink-2"), ink3 = css("--ink-3");
    const at = (q) => (q.data.value ? q.data.value[1] : q.data[2]);
    title.textContent = t.name;
    sub.textContent = winLabel();
    main.setOption({
      ...c,
      grid: { left: 24, right: 24, top: 16, bottom: 40, containLabel: true },
      tooltip: { ...c.tooltip, trigger: "item", formatter: (q) => {
        const r = rows[at(q)], g = ranges[at(q)];
        return `<b>${mName[r.model]}</b><br>Observed ${fmt.num(r.observed_statistic, 2)}<br>Quantile ${quantile(r, side)}`
          + (g ? `<br>${level()} interval ${fmt.num(g.lo, 2)} – ${fmt.num(g.hi, 2)}` : "");
      } },
      xAxis: { type: "value", scale: true, ...axis() },
      yAxis: nameAxis(rows.map((r) => mName[r.model])),
      series: [
        { type: "custom", encode: { x: [0, 1], y: 2 }, data: ranges.map((g, i) => g && [g.lo, g.hi, i]).filter(Boolean),
          renderItem: (_, api) => whisker(...coords(api, 0, 1, 2), ink2) },
        { type: "custom", encode: { x: [0, 1], y: 2 }, data: ranges.map((g, i) => g && [g.q25, g.q75, i]).filter(Boolean),
          renderItem: (_, api) => {
            const [a, b] = coords(api, 0, 1, 2);
            return { type: "rect", shape: { x: a[0], y: a[1] - 4, width: Math.max(1, b[0] - a[0]), height: 8 },
              style: { fill: ink2, opacity: 0.45 } };
          } },
        { type: "scatter", symbolSize: 12, z: 10, itemStyle: { borderColor: css("--surface"), borderWidth: 1.5 },
          data: rows.map((r, i) => ({ value: [r.observed_statistic, i], itemStyle: { color: ok[i] === null ? ink3 : ok[i] ? good : bad } })) },
      ],
    }, true);
    const tail = side === "upper" ? ", one-sided upper" : ranges.some((g) => g && g.oneSided) ? ", one-sided" : "";
    legendItems([swatch(good, "dot"), "Consistent"], [swatch(bad, "dot"), "Inconsistent"], [swatch(ink2), "50% interval"],
      [swatch(ink2, "line"), `${level()} interval${tail}`]);
    main.off("click");
    main.on("click", (q) => { state.pick = rows[at(q)] && rows[at(q)].model; detailDraw(); keepState(); });
    if (!rows.some((r) => r.model === state.pick)) state.pick = rows.length ? rows[0].model : null;
    table(["Model", "Statistic", el("span", { title: QUANTILE[side] }, "Quantile ⓘ"), "Result"],
      rows.map((r, i) => [modelLink(r.model), fmt.num(r.observed_statistic, 2), quantile(r, side), status(ok[i])]),
      rows.map((r) => r.model));
  }

  // distribution of the selected model, with the values that reject it in red
  async function detailDraw() {
    const rec = winRecs().find((r) => r.model === state.pick);
    const hide = () => { detailPanel.style.display = "none"; };
    if (!rec || testOf().type !== "consistency" || state.view !== "window") return hide();
    const obs = rec.observed_statistic, a = state.alpha, side = sideOf(testOf()), two = side === "two";
    let xs, ys, yName, lo = -Infinity, hi = Infinity, hw = 0;
    if (rec.dist && rec.dist.type === "poisson") {
      const lam = rec.dist.params[0];
      ys = poissonPmf(lam, Math.ceil(Math.max(lam + 4 * Math.sqrt(lam) + 5, obs + 2)));
      xs = ys.map((_, k) => k);
      yName = "Probability";
      if (side !== "upper") lo = poissonQuantiles(lam, [two ? a / 2 : a])[0];
      if (side !== "lower") hi = poissonQuantiles(lam, [two ? 1 - a / 2 : 1 - a])[0];
    } else if (rec.dist_file) {
      const vals = (await getJSON(rec.dist_file)).test_distribution.filter(Number.isFinite).sort((x, y) => x - y);
      if (side !== "upper") lo = percentile(vals, two ? a / 2 : a);
      if (side !== "lower") hi = percentile(vals, two ? 1 - a / 2 : 1 - a);
      const x0 = Math.min(vals[0], obs), x1 = Math.max(vals[vals.length - 1], obs);
      const nb = Math.min(60, Math.max(15, Math.round(Math.sqrt(vals.length)))), w = (x1 - x0) / nb || 1;
      ys = new Array(nb).fill(0);
      for (const v of vals) ys[Math.min(nb - 1, Math.floor((v - x0) / w))]++;
      xs = ys.map((_, i) => +(x0 + (i + 0.5) * w).toFixed(4));
      hw = w / 2;
      yName = "Simulations";
    } else return hide();
    detailPanel.style.display = "";
    const tails = two ? "both tails, two-sided test" : `${side} tail, one-sided test`;
    detailSub.textContent = `${mName[rec.model]}. Red: values that make the model inconsistent at α = ${a} (${tails})`;
    const ok = verdict(rec, a, side), color = ok === null ? css("--ink-3") : ok ? css("--good") : css("--bad");
    const prob = yName === "Probability", c = chrome(), bad = css("--bad"), eps = hw * 1e-3;
    const low = (x) => x + hw < lo - eps, high = (x) => x - hw > hi + eps;
    const near = xs.reduce((b, x, i) => (Math.abs(x - obs) < Math.abs(xs[b] - obs) ? i : b), 0);
    const below = xs.filter(low).length, above = xs.findIndex(high);
    const shade = [below ? [{ xAxis: 0 }, { xAxis: below - 1 }] : null, above >= 0 ? [{ xAxis: above }, { xAxis: xs.length - 1 }] : null];
    detail.setOption({
      ...c,
      grid: { ...c.grid, left: 56 },
      tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, prob ? 4 : 0) },
      xAxis: {
        type: "category", name: "Statistic", nameLocation: "middle", nameGap: 24, ...axis(),
        data: xs.map((x) => fmt.num(x, prob ? 0 : 1)), axisLabel: { ...axis().axisLabel, interval: Math.max(0, Math.ceil(xs.length / 12) - 1) },
      },
      yAxis: { type: "value", name: yName, ...axis() },
      series: [{
        type: "bar", barCategoryGap: "10%", itemStyle: { color: css("--series-1") },
        data: ys.map((y, i) => (low(xs[i]) || high(xs[i]) ? { value: y, itemStyle: { color: bad } } : y)),
        markArea: { silent: true, itemStyle: { color: bad, opacity: 0.08 }, data: shade.filter(Boolean) },
        markLine: {
          silent: true, symbol: "none", lineStyle: { color, width: 2 }, data: [{ xAxis: near }],
          label: { color, formatter: `Observed ${fmt.num(obs, 2)}`, position: "end", align: near > xs.length / 2 ? "right" : "left" },
        },
      }],
    }, true);
  }

  // one line per model over the windows; a click opens that window
  function lines(name, subtitle, valueOf, yName) {
    const c = chrome();
    const series = models.map((mod, i) => {
      const data = windows.map((w) => valueOf(mod.id, w.id));
      return data.some((v) => v !== null && v !== undefined) && {
        name: mod.name, type: "line", data, symbol: "circle", symbolSize: 6, emphasis: { focus: "series" },
        lineStyle: { width: 2, color: seriesColor(i) }, itemStyle: { color: seriesColor(i) },
      };
    }).filter(Boolean);
    title.textContent = name;
    sub.textContent = subtitle;
    main.setOption({
      ...c,
      legend: { ...c.legend, data: series.map((s) => s.name) },
      grid: { ...c.grid, top: 36, bottom: 48, left: 64 },
      tooltip: { ...c.tooltip, trigger: "axis", valueFormatter: (v) => fmt.num(v, 3) },
      xAxis: { type: "category", ...axis(), name: "Window end", nameLocation: "middle", nameGap: 26, data: windows.map((w) => w.end.slice(0, 10)) },
      yAxis: { type: "value", name: yName, scale: true, ...axis(), nameTextStyle: { ...axis().nameTextStyle, align: "left" } },
      series: [...series, { type: "line", data: [], markLine: {
        silent: true, symbol: "none", data: [{ yAxis: 0 }], lineStyle: { color: css("--ink-3"), type: "dashed" }, label: { show: false },
      } }],
    }, true);
    legend.replaceChildren();
    main.off("click");
    main.on("click", (q) => openWindow(windows[q.dataIndex].id));
  }

  // one row per model and one column per window, coloured by the result, a page of windows at a time
  const PAGE = 60;
  function grid(name, subtitle, cellOf, classes) {
    const wl = state.days === "event" && eventWins.size ? windows.filter((w) => eventWins.has(w.id)) : windows;
    const c = chrome(), n = wl.length;
    if (page === null) page = Math.max(0, Math.floor(wl.findIndex((w) => w.id === state.win) / PAGE));
    page = Math.max(0, Math.min(page, Math.ceil(n / PAGE) - 1));
    const w0 = page * PAGE, shown = wl.slice(w0, w0 + PAGE), data = [];
    models.forEach((mod, yi) => shown.forEach((w, xi) => {
      const v = cellOf(mod.id, w.id);
      if (v !== null) data.push([xi, yi, v]);
    }));
    title.textContent = name;
    sub.textContent = subtitle;
    main.setOption({
      ...c,
      grid: { left: 24, right: 24, top: 10, bottom: 40, containLabel: true },
      tooltip: { ...c.tooltip, trigger: "item", formatter: (q) => {
        const [xi, yi, v] = q.data;
        return `<b>${models[yi].name}</b><br>Window ${wIdx[shown[xi].id] + 1}, ${shown[xi].label}<br>${classes[v][0]}`;
      } },
      xAxis: { type: "category", data: shown.map((w) => w.end.slice(0, 10)), ...axis(), splitLine: { show: false } },
      yAxis: nameAxis(models.map((x) => x.name)),
      series: [{
        type: "custom", data, encode: { x: 0, y: 1 },
        renderItem: (_, api) => {
          const at = api.coord([api.value(0), api.value(1)]), [w, h] = api.size([1, 1]);
          return { type: "rect", shape: { x: at[0] - w / 2 + 0.5, y: at[1] - h / 2 + 1, width: Math.max(1, w - 1), height: h - 2 },
            style: { fill: classes[api.value(2)][1] } };
        },
      }],
    }, true);
    legendItems(...Object.values(classes).map(([text, color]) => [swatch(color), text]));
    if (n > PAGE) {
      legend.append(el("span", { class: "row" },
        el("button", { class: "btn small", disabled: page === 0, onclick: () => { page--; update(); } }, "‹ Earlier"),
        `Windows ${w0 + 1}–${w0 + shown.length} of ${n}`,
        el("button", { class: "btn small", disabled: w0 + PAGE >= n, onclick: () => { page++; update(); } }, "Later ›")));
    }
    main.off("click");
    main.on("click", (q) => openWindow(shown[q.data[0]].id, models[q.data[1]].id));
    const keys = Object.keys(classes).map(Number);
    const count = (mid, v) => wl.filter((w) => cellOf(mid, w.id) === v).length;
    table(["Model", ...keys.map((v) => classes[v][0])],
      models.map((mod) => [modelLink(mod.id), ...keys.map((v) => String(count(mod.id, v)))]));
  }

  const find = (mid, wid) => recs().find((x) => x.model === mid && x.window === wid);

  function consistencyTime(t) {
    grid(t.name, "All windows. Select a cell to open that window", (mid, wid) => {
      const r = find(mid, wid), ok = r ? verdict(r, state.alpha, sideOf(t)) : null;
      return ok === null ? null : ok ? 1 : 0;
    }, { 1: ["Consistent", css("--good")], 0: ["Inconsistent", css("--bad")] });
  }

  function comparativeWindow(t) {
    const rows = winRecs().sort((a, b) => mIdx[a.model] - mIdx[b.model]);
    const c = chrome(), good = css("--good"), bad = css("--bad"), ink2 = css("--ink-2"), ink3 = css("--ink-3");
    const ci = (r) => r.ci && Number.isFinite(r.ci[0]) && Number.isFinite(r.ci[1]);
    const sig = (r) => (!ci(r) ? null : r.ci[0] > 0 ? 1 : r.ci[1] < 0 ? -1 : 0);
    const colorOf = { 1: good, "-1": bad, 0: ink2, null: ink3 };
    title.textContent = t.name;
    sub.textContent = `${winLabel()}. Reference ${refs(t).join(", ") || "–"}`;
    main.setOption({
      ...c,
      grid: { left: 24, right: 24, top: 16, bottom: 40, containLabel: true },
      tooltip: { ...c.tooltip, trigger: "item", formatter: (q) => {
        const r = rows[q.data.value ? q.data.value[1] : q.data[2]];
        return `<b>${mName[r.model]}</b><br>IG ${fmt.num(r.observed_statistic, 3)}`
          + (ci(r) ? `<br>${level()} CI ${fmt.num(r.ci[0], 3)} – ${fmt.num(r.ci[1], 3)}` : "");
      } },
      xAxis: { type: "value", name: "Information gain per event", nameLocation: "middle", nameGap: 26, scale: true, ...axis() },
      yAxis: nameAxis(rows.map((r) => mName[r.model] + (refs(t).includes(mName[r.model]) ? " (ref)" : ""))),
      series: [
        { type: "custom", encode: { x: [0, 1], y: 2 }, data: rows.map((r, i) => ci(r) && [r.ci[0], r.ci[1], i]).filter(Boolean),
          renderItem: (_, api) => whisker(...coords(api, 0, 1, 2), ink2) },
        { type: "scatter", symbolSize: 12, z: 10, itemStyle: { borderColor: css("--surface"), borderWidth: 1.5 },
          data: rows.map((r, i) => ({
            value: [Number.isFinite(r.observed_statistic) ? r.observed_statistic : null, i], itemStyle: { color: colorOf[sig(r)] },
          })),
          markLine: { silent: true, symbol: "none", lineStyle: { color: ink3, type: "dashed" }, data: [{ xAxis: 0 }] } },
      ],
    }, true);
    legendItems([swatch(good, "dot"), "Better than reference"], [swatch(bad, "dot"), "Worse than reference"],
      [swatch(ink2, "dot"), "No significant difference"], [swatch(ink2, "line"), `${level()} confidence interval`]);
    main.off("click");
    const result = { 1: [true, "Better"], "-1": [false, "Worse"], 0: [null, "Equal"], null: [null] };
    table(["Model", "IG", "CI", "Result"], rows.map((r) => [modelLink(r.model), fmt.num(r.observed_statistic, 3),
      ci(r) ? `${fmt.num(r.ci[0], 3)} – ${fmt.num(r.ci[1], 3)}` : "–", status(...result[sig(r)])]));
  }

  function comparativeTime(t) {
    grid(t.name, `All windows. Reference ${refs(t).join(", ") || "–"}. Select a cell to open that window`, (mid, wid) => {
      const r = find(mid, wid);
      if (!r || !r.ci || !Number.isFinite(r.ci[0]) || !Number.isFinite(r.ci[1])) return null;
      return r.ci[0] > 0 ? 1 : r.ci[1] < 0 ? 0 : 2;
    }, { 1: ["Better", css("--good")], 2: ["No difference", css("--ink-3")], 0: ["Worse", css("--bad")] });
  }

  function overview(t) {
    const pseudo = t.func.endsWith("pseudolikelihood_test"), what = pseudo ? "pseudo log-likelihood" : "log-likelihood";
    const per = (mid, wid) => {
      const r = find(mid, wid);
      return r && Number.isFinite(r.observed_statistic) ? r.observed_statistic : null;
    };
    const cum = {};
    for (const mod of models) {
      let acc = null;
      cum[mod.id] = windows.map((w) => {
        const v = per(mod.id, w.id);
        if (v !== null) acc = (acc || 0) + v;
        return acc;
      });
    }
    const value = state.cum ? (mid, wid) => cum[mid][wIdx[wid]] : per;
    lines(state.cum ? `Cumulative ${what}` : `${what[0].toUpperCase()}${what.slice(1)} per window`,
      `From the ${t.src.name}. Higher is better. Select a window to see the test there`, value,
      pseudo ? "Pseudo log-likelihood" : "Log-likelihood");
    main.off("click");
    main.on("click", (q) => {
      state.test = testSel.value = t.src.id;
      openWindow(windows[q.dataIndex].id);
    });
    table(["Window", ...models.map((x) => x.name)],
      windows.map((w, j) => [`${j + 1}`, ...models.map((mod) => fmt.num(value(mod.id, w.id), 1))]));
  }

  function sequential(t) {
    const best = {};
    for (const r of recs()) {
      const n = Array.isArray(r.observed_statistic) ? r.observed_statistic.length : 0;
      if (!best[r.model] || n > best[r.model].n) best[r.model] = { n, r };
    }
    const value = (mid, wid) => {
      const v = best[mid] && best[mid].r.observed_statistic[wIdx[wid]];
      return Number.isFinite(v) ? v : null;
    };
    const ig = t.type === "sequential_comparative";
    lines(ig ? "Cumulative information gain" : "Cumulative log-likelihood",
      refs(t).length ? `Reference ${refs(t).join(", ")}` : t.name, value, ig ? "Information gain" : "Log-likelihood");
    table(["Window", ...models.map((x) => x.name)],
      windows.map((w, j) => [`${j + 1}`, ...models.map((mod) => fmt.num(value(mod.id, w.id), 2))]));
  }

  // information gain of each model (row) over each reference (column)
  function batch(t) {
    const rows = winRecs().filter((r) => Array.isArray(r.observed_statistic));
    if (!rows.length) return generic(t);
    const cols = refs(t).length ? refs(t) : models.map((x) => x.name);
    const mean = (r) => r.observed_statistic.filter(Number.isFinite).reduce((a, b) => a + b, 0) / r.observed_statistic.length;
    rows.sort((a, b) => mean(b) - mean(a));
    const names = rows.map((r) => mName[r.model]), cells = [];
    let amax = 0;
    rows.forEach((r, yi) => {
      const [tq, wq] = Array.isArray(r.quantile) ? [r.quantile[0] || [], r.quantile[1] || []] : [[], []];
      r.observed_statistic.forEach((v, xi) => {
        if (!Number.isFinite(v) || names[yi] === cols[xi]) return;
        amax = Math.max(amax, Math.abs(v));
        cells.push({ xi, yi, v, t: tq[xi] > 0, w: wq[xi] < state.alpha });
      });
    });
    amax = amax || 1;
    const pos = css("--series-1"), neg = css("--series-8"), ink = css("--ink"), c = chrome();
    title.textContent = t.name;
    sub.textContent = `${winLabel()}. Information gain of each model (row) over each reference (column)`;
    main.setOption({
      ...c,
      grid: { left: 10, right: 20, top: 10, bottom: 60, containLabel: true },
      tooltip: { ...c.tooltip, trigger: "item", formatter: (q) => {
        const d = cells[q.dataIndex];
        return `<b>${names[d.yi]}</b> over <b>${cols[d.xi]}</b><br>IG ${fmt.num(d.v, 3)}`
          + `<br>T-test ${d.t ? "" : "not "}significant<br>W-test ${d.w ? "" : "not "}significant`;
      } },
      xAxis: {
        type: "category", data: cols, ...axis(), splitLine: { show: false },
        axisLabel: { ...axis().axisLabel, rotate: cols.length > 5 ? 30 : 0, interval: 0 },
      },
      yAxis: nameAxis(names),
      series: [{
        type: "custom", data: cells.map((d) => [d.xi, d.yi, d.v]),
        renderItem: (q, api) => {
          const d = cells[q.dataIndex], at = api.coord([d.xi, d.yi]), [sw, sh] = api.size([1, 1]), w = sw - 3, h = sh - 3;
          const x = at[0] - w / 2, y = at[1] - h / 2;
          const kids = [{ type: "rect", shape: { x, y, width: w, height: h },
            style: { fill: d.v >= 0 ? pos : neg, opacity: 0.15 + 0.85 * Math.min(1, Math.abs(d.v) / amax) } }];
          if (d.t) kids.push({ type: "rect", shape: { x: x + 1, y: y + 1, width: w - 2, height: h - 2 }, style: { fill: "none", stroke: ink, lineWidth: 2 } });
          kids.push({ type: "text", style: {
            x: at[0], y: at[1], text: fmt.num(d.v, 2) + (d.w ? "" : "*"), fill: ink, align: "center", verticalAlign: "middle",
            fontSize: 12, fontWeight: d.t ? 700 : 400,
          } });
          return { type: "group", children: kids };
        },
      }],
    }, true);
    const frame = el("i", { class: "swatch", style: { border: `2px solid ${ink}` } });
    legendItems([swatch(pos), "Row model better"], [swatch(neg), "Reference better"], [frame, "T-test significant"],
      ["", "* W-test not significant"]);
    main.off("click");
    table(["Model", "Mean IG"], rows.map((r) => [modelLink(r.model), fmt.num(mean(r), 3)]));
  }

  function generic(t) {
    title.textContent = t.name;
    sub.textContent = "No plot for this test type";
    main.clear();
    legend.replaceChildren();
    const join = (v, d) => (Array.isArray(v) ? v.map((x) => fmt.num(x, d)).join(", ") : fmt.num(v, d));
    table(["Model", "Statistic", "Quantile", "Status"],
      winRecs().map((r) => [modelLink(r.model), join(r.observed_statistic, 3), join(r.quantile, 3), r.status || ""]));
  }

  function figureDraw() {
    const wf = m.figures && (m.figures.windows || {})[state.win];
    figPanel.style.display = state.figure ? "" : "none";
    if (!state.figure || !wf) return figBody.replaceChildren();
    const srcs = [[testOf().name, wf.tests[state.test]], ...models.map((mod) => [mod.name, wf.tests[`${state.test}:${mod.id}`]])];
    const figs = srcs.filter(([, s]) => s).map(([label, src]) => el("figure", {},
      el("img", { class: "figure", src, alt: label }), el("figcaption", {}, label)));
    figBody.replaceChildren(...(figs.length ? figs : [el("div", { class: "empty" }, "No figure for this test and window.")]));
  }

  function definition(t) {
    const sided = t.type === "consistency" ? { two: ", two-sided", lower: ", one-sided (lower tail)", upper: ", one-sided (upper tail)" }[sideOf(t)] : "";
    const docs = t.func && t.func.startsWith("csep.")
      ? el("a", { href: `https://docs.cseptesting.org/reference/generated/${t.func}.html`, target: "_blank", rel: "noopener" }, "pyCSEP documentation")
      : null;
    const about = t.type === "overview" ? OVERVIEW : ABOUT[t.func];
    const rows = [
      ["Type", t.type === "overview" ? `From the ${t.src.name}` : (TEST_TYPES[t.type] || t.type) + sided],
      ["Function", t.func ? el("code", {}, t.func) : null],
      ["Reference", refs(t).join(", ")],
      ["Arguments", t.func_kwargs && Object.keys(t.func_kwargs).length ? el("code", {}, JSON.stringify(t.func_kwargs)) : null],
    ];
    testInfo.replaceChildren(...[
      about ? el("p", { style: { margin: 0 } }, about, docs ? [" ", docs] : null) : docs,
      el("dl", { class: "props" }, rows.filter(([, v]) => v).flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)])),
    ].filter(Boolean));
  }

  function keepState() {
    keep("results", { sub: state.sub, test: state.test, win: state.win, view: state.view, ...(state.pick ? { model: state.pick } : {}) });
  }

  setWin = (win, model) => {
    state.win = win;
    if (model) state.pick = model;
    picker.set(win);
    update();
  };

  function update() {
    ctx.win = state.win;
    keepState();
    const t = testOf(), overTime = ["sequential", "sequential_comparative", "overview"].includes(t.type);
    const time = state.view === "time" && windows.length > 1;
    definition(t);
    howto.textContent = !time && READ[t.type] ? READ[t.type] : "";
    winField.style.display = overTime || (time && t.type !== "batch") ? "none" : "";
    cumField.style.display = t.type === "overview" ? "" : "none";
    daysField.style.display = time && ["consistency", "comparative"].includes(t.type) ? "" : "none";
    viewField.style.display = overTime || t.type === "batch" ? "none" : "";
    // one chart row per model, so no name is dropped
    const rows = overTime || !["consistency", "comparative", "batch"].includes(t.type) ? 0 : time ? models.length + 2 : winRecs().length;
    mainNode.style.height = rows ? `${Math.max(420, 28 * rows + 80)}px` : "";
    main.resize();
    if (t.type === "overview") overview(t);
    else if (overTime) sequential(t);
    else if (t.type === "consistency") (time ? consistencyTime : consistencyWindow)(t);
    else if (t.type === "comparative") (time ? comparativeTime : comparativeWindow)(t);
    else if (t.type === "batch") batch(t);
    else generic(t);
    detailDraw();
    figureDraw();
  }
  update();
}

export function pick(win, model) {
  if (setWin) setWin(win, model);
}

export function destroy() {
  setWin = null;
  charts.forEach(disposeChart);
  if (picker) disposeChart(picker.chart);
  charts = [];
}
