# floatCSEP static dashboard

A static web front end for an experiment. floatCSEP writes the experiment once as plain
files (`floatcsep export`), and the pages read those files in the browser. No server-side
code is needed to view it: any static web server works, including `floatcsep serve`,
`python -m http.server`, GitHub Pages or a Zenodo record.

## Commands

```bash
floatcsep export <config.yml>            # writes <run_dir>/dashboard/
floatcsep export <config.yml> -o DIR     # custom output folder
floatcsep serve  <config.yml>            # exports if needed, serves on http://localhost:8765 and opens the browser
floatcsep serve  <config.yml> -p 8080 --no-browser
```

Re-run `export` after a new `floatcsep run` to refresh the data.

## Folder layout

```
dashboard/
  index.html, css/, js/, vendor/, fonts/, logos/   front end (copied from floatcsep/postprocess/web/static)
  manifest.json          experiment, region, magnitudes, time_windows, models, tests + file references
  grid.json              region cell origins, cell size, outline (GeoJSON)
  catalog.json           main catalog as column arrays (id, t [ms], lat, lon, depth, mag)
  forecasts/m<i>_w<j>.json   header per model and window, with its .bin rates (see below)
  results/index.json     one record per (window, test, model): observed statistic, quantile, status,
                         distribution percentiles or Poisson parameters or confidence interval
  results/w*_t*_m*.json  full test distributions, loaded on demand
  figures/               pyCSEP figures copied from the results folder
```

### Forecast files

Each forecast is a small JSON header plus a binary file. The binary holds the rate of every
cell and magnitude bin as log10 values quantized to uint8 (row-major, cells x bins): `0`
means no rate, `1..255` map linearly onto `[vmin, vmax]` from the header. Rates more than 10
decades below the largest are stored as `vmin`, so a step is at most 0.04 decades (about
5%). The header holds `mags`, `vmin`, `vmax`, `totals` (expected events at or above each
bin, exact), `data` (the binary file) and `grid` (`"region"` when the forecast shares the
experiment grid, otherwise its own `{dh, origins}`). `totals` are also copied into the
manifest, so pages compare models without loading their forecasts.

## Front end

Plain ES modules, no build step. `js/app.js` loads the manifest, routes `#/experiment`,
`#/catalogs`, `#/forecasts`, `#/results` to `js/pages/*.js`, and handles the theme.
Maps are Leaflet (`vendor/leaflet`), charts are Apache ECharts (`vendor/echarts`), the
forecast raster is a canvas layer (`js/gridlayer.js`). Colours and spacing are CSS custom
properties in `css/app.css` (light and dark).

Basemap tiles come from CARTO, Esri and OpenStreetMap, so maps need internet access;
everything else works offline.
