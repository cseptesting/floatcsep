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


Links and embedding
-------------------

Each page keeps its state in the address, so a view can be linked, e.g. ``#/forecasts?model=m2&win=w40`` or ``#/results?test=t1&view=time``. Two query parameters change the page itself:

* ``?embed=1`` hides the top bar and footer, for use in an ``<iframe>``.
* ``?theme=light`` or ``?theme=dark`` forces a theme without saving it.

For example, ``https://<user>.github.io/<repo>/?embed=1&theme=light#/results``.


Publishing on GitHub Pages
--------------------------

An experiment kept in a GitHub repository can publish its dashboard with GitHub Pages, with no server. The dashboard lives on its own ``gh-pages`` branch, which holds only the exported files, so the experiment history stays clean.

.. code-block:: console

    $ floatcsep run config.yml
    $ git worktree add --orphan -b gh-pages ../dashboard
    $ floatcsep export config.yml -o ../dashboard
    $ cd ../dashboard && touch .nojekyll && git add -A && git commit -m "dashboard"
    $ git push -u origin gh-pages

Then, on GitHub, open *Settings → Pages*, choose *Deploy from a branch*, branch ``gh-pages`` and folder ``/ (root)``. The dashboard appears at ``https://<user>.github.io/<repo>/`` about a minute later. To update it after a new run, export again into ``../dashboard``, commit and push.

* ``git worktree add --orphan`` needs git 2.42 or newer.
* The ``.nojekyll`` file is needed, otherwise GitHub Pages skips some files.
* A GitHub Pages site may not exceed 1 GB. A time-independent experiment takes a few MB to a few tens of MB; a daily time-dependent experiment grows with the number of days and models (about 0.4 MB per model and day on the 7,682-cell California RELM grid), so long ones need a web server instead.
