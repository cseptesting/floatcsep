.. _deploying:

Deploying an Experiment
=======================

.. note::

    This page is preliminary.

An experiment kept in a GitHub repository can publish its results as a web dashboard with GitHub Pages, with no server. The steps are: run the experiment, export the dashboard, put it on its own ``gh-pages`` branch, and switch GitHub Pages on. The experiment's own branches stay as they are; ``gh-pages`` holds only the dashboard files.


1. Run the experiment
---------------------

.. code-block:: console

    $ floatcsep run config.yml

Check the dashboard locally before publishing it:

.. code-block:: console

    $ floatcsep serve config.yml


2. Assess its FAIRness (optional)
---------------------------------

If the experiment has a published DOI (``doi:`` in ``config.yml``, e.g. a Zenodo record), the dashboard can show its FAIR scores from `F-UJI <https://github.com/pangaea-data-publisher/fuji>`_. The assessment runs once, here, and is stored in a small file, so the dashboard never calls F-UJI.

.. code-block:: console

    $ docker run -d --network host ghcr.io/pangaea-data-publisher/fuji
    $ floatcsep fair config.yml

This writes ``fair.json`` next to the configuration. Name it in the configuration, so the export reads it:

.. code-block:: yaml

    postprocess:
      dashboard:
        fair: fair.json

Another F-UJI server can be used with the ``FUJI_URL``, ``FUJI_USER`` and ``FUJI_PASSWORD`` environment variables. Run ``floatcsep fair`` again after publishing a new version of the DOI.


3. Export the dashboard into a ``gh-pages`` branch
--------------------------------------------------

A separate worktree keeps the experiment's files (results, logs) out of the dashboard branch:

.. code-block:: console

    $ git worktree add --orphan -b gh-pages ../dashboard
    $ floatcsep export config.yml -o ../dashboard
    $ cd ../dashboard
    $ touch .nojekyll
    $ git add -A
    $ git commit -m "dashboard"
    $ git push -u origin gh-pages

``git worktree add --orphan`` needs git 2.42 or newer. The ``.nojekyll`` file is needed, otherwise GitHub Pages skips some files.


4. Switch GitHub Pages on
-------------------------

On GitHub, open the repository's *Settings → Pages*, choose *Deploy from a branch*, branch ``gh-pages`` and folder ``/ (root)``, and save. The dashboard appears at ``https://<user>.github.io/<repo>/`` about a minute later.

To show it inside another page, such as a project website, embed it with ``?embed=1``, which hides its top bar and footer, and optionally ``&theme=light`` (see :ref:`dashboard`):

.. code-block:: html

    <iframe src="https://<user>.github.io/<repo>/?embed=1&theme=light#/results"></iframe>


Updating
--------

After a new run, export again into the same folder and push:

.. code-block:: console

    $ floatcsep export config.yml -o ../dashboard
    $ cd ../dashboard && git add -A && git commit -m "dashboard" && git push

A new FAIR assessment needs no new export: ``floatcsep fair config.yml -o ../dashboard`` writes the scores into the exported dashboard directly.


Size limits
-----------

A GitHub Pages site may not exceed 1 GB. A time-independent experiment takes a few MB to a few tens of MB. A daily time-dependent experiment grows with the number of days and models (about 0.4 MB per model and day on the 7,682-cell California RELM grid), so long ones need a web server instead of GitHub Pages.
