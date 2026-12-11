import { css, el, stepper, checkbox, windowCounts } from "./util.js";

export function chrome() {
  const ink = css("--ink"), ink2 = css("--ink-2"), grid = css("--grid"), line = css("--line-2");
  return {
    textStyle: { fontFamily: "Source Code Pro, ui-monospace, monospace", color: ink2, fontSize: 12 },
    animationDuration: 250,
    useUTC: true,
    grid: { left: 52, right: 18, top: 28, bottom: 36, containLabel: false },
    tooltip: {
      backgroundColor: css("--surface"), borderColor: css("--line"), textStyle: { color: ink, fontSize: 12 },
      extraCssText: "box-shadow: 0 2px 10px rgba(0,0,0,0.25); border-radius: 4px;",
    },
    axis: {
      axisLine: { lineStyle: { color: line } },
      axisTick: { show: false },
      axisLabel: { color: ink2 },
      splitLine: { lineStyle: { color: grid } },
      nameTextStyle: { color: ink2, fontSize: 12 },
    },
    legend: {
      type: "scroll", textStyle: { color: ink2 }, icon: "roundRect", itemWidth: 12, itemHeight: 8, top: 0, left: "center",
      width: "72%", pageIconColor: ink2, pageTextStyle: { color: ink2 },
    },
  };
}

export function axis(extra = {}) {
  return { ...chrome().axis, ...extra };
}

// echarts instance that follows the size of its node
export function makeChart(node) {
  const inst = echarts.init(node, null, { renderer: "canvas" });
  const ro = new ResizeObserver(() => inst.resize());
  ro.observe(node);
  inst._ro = ro;
  return inst;
}

export function disposeChart(inst) {
  if (!inst) return;
  inst._ro && inst._ro.disconnect();
  inst.dispose();
}

export function chartNode(cls = "") {
  return el("div", { class: "chart " + cls });
}

// window selector: the stepper, a strip of observed events per window (a click picks
// the window) and an option to step only through windows with events
export function windowPicker(m, value, onChange, all = false) {
  const windows = m.time_windows;
  let counts = null, only = false;
  const strip = el("div", { class: "chart strip" });
  const pick = (id) => { box.set(id); onChange(id); };
  const step = stepper(windows, value, pick, (i) => only && counts && !counts[i]);
  const box = el("div", { class: "picker" }, step);
  if (all) step.select.prepend(el("option", { value: "all" }, "All windows"));
  step.select.value = value;
  const bars = (id) => counts.map((n, i) => ({
    value: n,
    itemStyle: { color: windows[i].id === id ? css("--accent") : css("--ink-3"), opacity: windows[i].id === id ? 1 : 0.5 },
  }));
  box.chart = null;
  const mark = (id) => ({
    silent: true, symbol: "none", label: { show: false }, lineStyle: { color: css("--accent"), width: 2, type: "solid" },
    data: id === "all" ? [] : [{ xAxis: windows.findIndex((w) => w.id === id) }],
  });
  box.set = (id) => {
    step.select.value = id;
    if (box.chart) box.chart.setOption({ series: [{ data: bars(id), markLine: mark(id) }] });
  };
  if (windows.length > 1 && m.catalog) {
    box.append(strip, checkbox("Only windows with events", false, (v) => { only = v; }));
    windowCounts(m).then((c) => {
      counts = c;
      const chart = (box.chart = makeChart(strip)), cc = chrome();
      chart.setOption({
        ...cc,
        animation: false,
        grid: { left: 2, right: 2, top: 4, bottom: 18 },
        tooltip: { ...cc.tooltip, trigger: "axis", formatter: (p) => `${windows[p[0].dataIndex].label}<br>${p[0].value} events` },
        xAxis: {
          type: "category", data: windows.map((w) => w.start.slice(0, 10)), ...axis(), axisLabel: { ...axis().axisLabel, fontSize: 10 },
        },
        yAxis: { type: "value", show: false },
        series: [{ type: "bar", data: bars(step.select.value), barCategoryGap: "15%", markLine: mark(step.select.value) }],
      });
      chart.getZr().on("click", (e) => {
        const [i] = chart.convertFromPixel({ seriesIndex: 0 }, [e.offsetX, e.offsetY]);
        if (i >= 0 && i < windows.length) pick(windows[i].id);
      });
    });
  }
  return box;
}
