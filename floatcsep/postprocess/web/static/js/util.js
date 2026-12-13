const cache = new Map();

export async function getJSON(url) {
  if (!cache.has(url)) {
    cache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`${r.status} ${url}`);
      return r.json();
    }));
  }
  try {
    return await cache.get(url);
  } catch (e) {
    cache.delete(url);
    throw e;
  }
}

export async function getBytes(url, enc) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  const body = enc === "deflate" ? new Response(r.body.pipeThrough(new DecompressionStream("deflate"))) : r;
  return new Uint8Array(await body.arrayBuffer());
}

// dom
export function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (k === "style") Object.assign(n.style, v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c !== null && c !== undefined && c !== false) n.append(c.nodeType ? c : String(c));
  }
  return n;
}

export function panel(title, body, opts = {}) {
  const head = el("div", { class: "panel-head" }, el("h2", {}, title), opts.sub ? el("span", { class: "sub" }, opts.sub) : null);
  const cls = "panel-body" + (opts.flush ? " flush" : "") + (opts.tight ? " tight" : "");
  return el("section", { class: "panel " + (opts.class || "") }, head, el("div", { class: cls }, body));
}

export function seg(options, value, onChange) {
  const box = el("div", { class: "seg", role: "group" });
  const set = (v) => { for (const b of box.children) b.setAttribute("aria-pressed", String(b.dataset.v === String(v))); };
  for (const [v, label] of options) {
    const onclick = () => { set(v); onChange(v); };
    box.append(el("button", { type: "button", "data-v": v, "aria-pressed": String(v === value), onclick }, label));
  }
  box.set = set;
  return box;
}

export function select(options, value, onChange) {
  const s = el("select", { onchange: () => onChange(s.value) });
  for (const [v, label] of options) s.append(el("option", { value: v, selected: String(v) === String(value) }, label));
  return s;
}

export function field(label, control) {
  return el("label", { class: "field" }, el("span", {}, label), control);
}

export function checkbox(label, checked, onChange) {
  const input = el("input", { type: "checkbox", checked, onchange: (e) => onChange(e.target.checked) });
  return el("label", { class: "checkbox" }, input, label);
}

export function swatch(color, kind = "") {
  return el("i", { class: `swatch ${kind}`, style: { background: color } });
}

// observed events of the testing catalog in each window
export async function windowCounts(m) {
  const counts = m.time_windows.map(() => 0);
  if (!m.catalog || !m.catalog.file) return counts;
  const cat = (await getJSON(m.catalog.file)).testing;
  for (const ws of cat.w) for (const i of ws) counts[i]++;
  return counts;
}

// window stepper; the arrows jump over windows where skip(i) is true
export function stepper(windows, value, onChange, skip = () => false) {
  const s = select(windows.map((w) => [w.id, w.label]), value, onChange);
  const step = (d) => {
    let i = windows.findIndex((w) => w.id === s.value) + d;
    while (i >= 0 && i < windows.length && skip(i)) i += d;
    if (i >= 0 && i < windows.length) { s.value = windows[i].id; onChange(s.value); }
  };
  const box = el("div", { class: "stepper" },
    el("button", { class: "btn", "aria-label": "Previous window", onclick: () => step(-1) }, "‹"), s,
    el("button", { class: "btn", "aria-label": "Next window", onclick: () => step(1) }, "›"));
  box.select = s;
  return box;
}

// dual-thumb slider; value is [lo, hi]
export function dualRange(min, max, step, value, onChange, label = (v) => v.join(" – ")) {
  const a = el("input", { type: "range", min, max, step, value: value[0], "aria-label": "Minimum" });
  const b = el("input", { type: "range", min, max, step, value: value[1], "aria-label": "Maximum" });
  const fill = el("div", { class: "fill" });
  const val = el("span", { class: "val" });
  const box = el("div", { class: "range" }, el("div", { class: "drange" }, el("div", { class: "track" }), fill, a, b), val);
  const show = () => {
    const lo = +a.min, span = (+a.max - lo) || 1;
    fill.style.left = ((+a.value - lo) / span) * 100 + "%";
    fill.style.width = ((+b.value - +a.value) / span) * 100 + "%";
    val.textContent = label([+a.value, +b.value]);
  };
  const input = (e) => {
    if (+a.value > +b.value) { if (e.target === a) b.value = a.value; else a.value = b.value; }
    onChange([+a.value, +b.value]);
    show();
  };
  a.addEventListener("input", input);
  b.addEventListener("input", input);
  box.set = (lo, hi, v) => { a.min = b.min = lo; a.max = b.max = hi; a.value = v[0]; b.value = v[1]; show(); };
  show();
  return box;
}

export function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export function isDark() {
  const t = document.documentElement.getAttribute("data-theme");
  return t ? t === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
}

export function outlineStyle() {
  return { color: css("--accent"), weight: 1.5, fill: false, opacity: 0.9, interactive: false };
}

// DOI as a two-part badge, in the style of the Zenodo badges
export function doiBadge(doi) {
  if (!doi) return null;
  doi = String(doi).replace(/^https?:\/\/(dx\.)?doi\.org\//, "").trim();
  return el("a", { class: "doi-badge", href: `https://doi.org/${doi}`, target: "_blank", rel: "noopener" },
    el("span", {}, "DOI"), el("span", {}, doi));
}

export function seriesColor(i) {
  return css(`--series-${(i % 10) + 1}`);
}

export const TEST_TYPES = {
  consistency: "Consistency", comparative: "Comparative", sequential: "Sequential",
  sequential_comparative: "Sequential comparative", batch: "Batch",
};

export const fmt = {
  int: (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Math.round(v).toLocaleString("en")),
  num: (v, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : Number(v).toFixed(d)),
  sci: (v) => {
    if (v === null || v === undefined || !Number.isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a === 0) return "0";
    return a >= 1000 || a < 0.01 ? v.toExponential(2) : v.toFixed(a < 1 ? 3 : 2);
  },
  lat: (v) => `${Math.abs(v).toFixed(3)}°${v >= 0 ? "N" : "S"}`,
  lon: (v) => `${Math.abs(v).toFixed(3)}°${v >= 0 ? "E" : "W"}`,
  datetime: (ms) => new Date(ms).toISOString().slice(0, 16).replace("T", " "),
  iso: (s) => (s ? String(s).slice(0, 10) : "–"),
};

// stats
export function percentile(sorted, p) {
  if (!sorted.length) return NaN;
  const i = (sorted.length - 1) * p, lo = Math.floor(i), hi = Math.ceil(i);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
}

export function poissonPmf(lambda, kmax) {
  const out = [Math.exp(-lambda)];
  for (let k = 1; k <= kmax; k++) out.push(out[k - 1] * lambda / k);
  return out;
}

export function poissonQuantiles(lambda, probs) {
  const kmax = Math.ceil(lambda + 10 * Math.sqrt(lambda) + 20);
  const pmf = poissonPmf(lambda, kmax);
  const out = probs.map(() => kmax);
  let c = 0;
  for (let k = 0; k <= kmax; k++) {
    c += pmf[k];
    probs.forEach((p, i) => { if (out[i] === kmax && c >= p) out[i] = k; });
  }
  return out;
}

// forecast number of events from a number test record: mean and 95% range, null if not valid
export function forecastNumber(rec) {
  if (!rec || rec.status === "not-valid") return null;
  if (rec.dist && rec.dist.type === "poisson") {
    const lam = rec.dist.params[0], [lo, hi] = poissonQuantiles(lam, [0.025, 0.975]);
    return { mean: lam, lo, hi };
  }
  if (!rec.dist_q) return null;
  return { mean: rec.dist_mean ?? rec.dist_q[3], lo: rec.dist_q[0], hi: rec.dist_q[6] };
}

export function downloadCSV(name, header, rows) {
  const esc = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : v);
  const text = [header, ...rows].map((r) => r.map(esc).join(",")).join("\n");
  const a = el("a", { href: URL.createObjectURL(new Blob([text], { type: "text/csv" })), download: name });
  document.body.append(a);
  a.click();
  a.remove();
}

// page state in the url, so a view can be linked
export function keep(page, params) {
  if (((location.hash.replace(/^#\/?/, "") || "experiment").split("?")[0]) !== page) return;
  history.replaceState(null, "", `#/${page}?${new URLSearchParams(params)}`);
  window.dispatchEvent(new CustomEvent("fc-keep", { detail: params }));
}

export function debounce(fn, ms = 80) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

// maps
const ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services";
const BASEMAPS = {
  terrain: ["Terrain", `${ESRI}/World_Terrain_Base/MapServer/tile/{z}/{y}/{x}`, "Tiles © Esri, USGS, NOAA", 13],
  satellite: ["Satellite", `${ESRI}/World_Imagery/MapServer/tile/{z}/{y}/{x}`, "Tiles © Esri, Maxar, Earthstar Geographics", 18],
};

export function makeMap(node) {
  const map = L.map(node, { preferCanvas: true, zoomSnap: 0.25 });
  const buttons = {};
  let tiles = null;
  const setBase = (name) => {
    const [, url, attribution, maxNativeZoom] = BASEMAPS[name] || BASEMAPS.terrain;
    if (tiles) tiles.remove();
    tiles = L.tileLayer(url, { attribution, maxNativeZoom, maxZoom: 18 }).addTo(map);
    for (const [k, b] of Object.entries(buttons)) b.classList.toggle("on", k === name);
    try { localStorage.setItem("fc-basemap", name); } catch (e) {}
  };
  const Switch = L.Control.extend({
    options: { position: "topleft" },
    onAdd() {
      const box = L.DomUtil.create("div", "leaflet-bar basemap-switch");
      for (const [k, [label]] of Object.entries(BASEMAPS)) {
        const a = L.DomUtil.create("a", "", box);
        a.href = "#";
        a.textContent = label;
        L.DomEvent.on(a, "click", (e) => { L.DomEvent.preventDefault(e); setBase(k); });
        buttons[k] = a;
      }
      L.DomEvent.disableClickPropagation(box);
      return box;
    },
  });
  new Switch().addTo(map);
  let base = "terrain";
  try { base = localStorage.getItem("fc-basemap") || base; } catch (e) {}
  setBase(base);
  return map;
}

// map fitted to the experiment region, with map.drawOutline(grid)
export function regionMap(node, manifest) {
  const map = makeMap(node), b = (manifest.region || {}).bbox;
  if (b) map.fitBounds([[b[1], b[0]], [b[3], b[2]]], { padding: [10, 10] });
  else map.setView([0, 0], 2);
  map.drawOutline = (grid, opts = {}) => {
    if (grid && grid.outline) {
      L.geoJSON(grid.outline, { style: { ...outlineStyle(), ...opts } }).addTo(map);
    }
  };
  return map;
}
