.. _dashboard:

Results Dashboard
=================

An experiment can be browsed as a web dashboard: its region and catalog on a map, the forecasts of each model and time window, and the test results. **floatCSEP** writes the dashboard once as plain files, which are read by the browser, so any static web server can show it (``floatcsep serve``, ``python -m http.server``, GitHub Pages, a Zenodo record).

.. code-block:: console

    $ floatcsep view <config.yml>

``view`` exports the dashboard to ``<run_dir>/dashboard`` and opens it in the browser. The two steps can also be run separately:

.. code-block:: console

    $ floatcsep export <config.yml>              # writes <run_dir>/dashboard
    $ floatcsep export <config.yml> -o DIR       # another output folder
    $ floatcsep serve <config.yml>               # exports if needed, serves on http://localhost:8765
    $ floatcsep serve <config.yml> -p 8080 --no-browser

These commands only read the stored results: they do not run models or tests, and need no Docker. Run ``export`` (or ``view``) again after a new ``floatcsep run`` to refresh the data.

The dashboard folder holds the front end and the experiment data: ``manifest.json`` (experiment, region, magnitudes, time windows, models and tests), ``grid.json``, ``catalog.json``, one header and one binary rate file per forecast in ``forecasts/``, the results in ``results/`` and the pyCSEP test figures in ``figures/``. Map tiles are loaded from the internet; everything else works offline.

A forecast is stored as a JSON header and a deflate-compressed binary file. The binary holds the rate of every cell and magnitude bin as ``log10`` values quantized to ``uint8`` (cells x bins): ``0`` is no rate, and ``1`` to ``255`` map linearly onto ``[vmin, vmax]`` from the header. Rates more than 10 decades below the largest are stored as ``vmin``, so a step is at most 0.04 decades. The header also holds ``totals``, the expected number of events at or above each magnitude bin, which the manifest copies so pages compare models without loading their forecasts.

The front end is plain JavaScript modules with no build step, in ``floatcsep/postprocess/web/static``: ``js/app.js`` routes ``#/experiment``, ``#/catalogs``, ``#/forecasts`` and ``#/results`` to ``js/pages/``, with Leaflet maps and ECharts charts.


Options
-------

Optional settings go under ``postprocess: dashboard:`` in the experiment configuration. Paths are relative to the configuration file.

.. code-block:: yaml

    postprocess:
      dashboard:
        citation: citation.json      # {apa, bibtex, ris}; otherwise built from the experiment fields
        fair: fair.json              # F-UJI scores {F, A, I, R, FAIR} or a raw F-UJI response
        logos:                       # footer logos, none by default
          - logos/gfz.png
          - {path: logos/csep.png, alt: CSEP, url: https://cseptesting.org}
        summary: summary.json        # results over all windows, drawn above the per-window results
        map_days: events             # forecasts only for windows with events, or a file of start dates
        dist_points: 200             # quantiles kept of each simulated test distribution
        incremental: true            # keep forecasts and results already exported and not older than their sources


Links and embedding
-------------------

Each page keeps its state in the address, so a view can be linked, e.g. ``#/forecasts?model=m2&win=w40`` or ``#/results?test=t1&view=time``. Two query parameters change the page itself:

* ``?embed=1`` hides the top bar and footer, for use in an ``<iframe>``.
* ``?theme=light`` or ``?theme=dark`` forces a theme without saving it.

For example, ``https://<user>.github.io/<repo>/?embed=1&theme=light#/results``.


Publishing
----------

To publish a dashboard on GitHub Pages and assess its FAIRness, see :ref:`deploying`.
