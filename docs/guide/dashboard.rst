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

The dashboard folder holds the front end and the experiment data as JSON: ``manifest.json`` (experiment, region, magnitudes, time windows, models and tests), ``grid.json``, ``catalog.json``, one file per forecast in ``forecasts/``, the results in ``results/`` and the result figures in ``figures/``. Map tiles are loaded from the internet; everything else works offline.
