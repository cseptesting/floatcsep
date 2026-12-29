.. _experiment_config:

Experiment Configuration
========================

**floatCSEP** provides a standardized workflow for forecasting experiments, the instructions of which can be set in a configuration file. Here, we need to define the Experiments' temporal settings, geographic region, seismic catalogs, forecasting models, evaluation tests and any post-process options.


Configuration Structure
-----------------------
Configuration files are written in ``YAML`` format and are divided into different aspects of the experiment setup:

1. **Metadata**: Experiment's information such as its ``name``, ``authors``, ``doi``, ``URL``, etc.
2. **Temporal Configuration** (``time_config``): Temporal characteristics of the experiment, such as the start and end dates, experiment class (time-independent or time-dependent), the testing intervals, etc.
3. **Spatial and Magnitude Configuration** (``region_config``): Describes the testing region, such as its geographic bounds, magnitude ranges, and depth ranges.
4. **Seismic Catalog** (``catalog``): Defines the seismicity data source to test the models. It can either link to a seismic network API, or an existing file in the system.
5. **Input Data** (``input_config``): Describes the data handed to the models (e.g., the input catalog of time-dependent models), when it should differ from the testing settings.
6. **Models** (``models``): Configuration of forecasting models. It can direct to an additional configuration file with ``model_config`` for readability. See :ref:`model_config`.
7. **Evaluation Tests** (``tests``): Configuration of the statistical tests to evaluate the models. It can direct to an additional configuration file with ``test_config`` for readability. See :ref:`evaluation_config`.
8. **Postprocessing** (``postprocess``): Instructions on how to process and visualize the experiment's results, such as plotting forecasts or generating reports. See :ref:`postprocess`.

.. note::

    `YAML` (Yet Another Markup Language) is a human-readable format used for configuration files. It uses **key: value** pairs to define settings, and indentation to represent nested structures. Lists are denoted by hyphens (`-`).


**Example Basic Configuration**:

.. code-block:: yaml
   :caption: config.yml

   name: CSEP Experiment
   time_config:
     start_date: 2010-1-1T00:00:00
     end_date: 2020-1-1T00:00:00
   region_config:
     region: region.txt
     mag_min: 4.0
     mag_max: 9.0
     mag_bin: 0.1
     depth_min: 0
     depth_max: 70
   catalog: catalog.csv
   models:
     - Smoothed-Seismicity:
         path: ssm.dat
     - Uniform:
         path: uniform.dat
   tests:
     - Poisson S-test:
         func: poisson_evaluations.spatial_test
         plot_func: plot_consistency_test
   run_mode: parallel
   force_rerun: true
   postprocess:
     plot_forecasts:
       cmap: magma
       catalog: True



Experiment Metadata
-------------------

.. list-table::
   :widths: 20 80

   * - **name**
     - Maximum magnitude to be considered.
   * - **authors**
     - Authors of the experiment
   * - **doi**
     - identifier associated to the experiment
   * - **URL**
     - repository of the experiment (e.g., Github)

The configuration is validated when it is read: a key that **floatCSEP** does not know, or a value of the wrong type, stops the experiment with an error that names the key (e.g., ``Unknown keys in the experiment configuration: 'run_mod' (did you mean 'run_mode'?)``). An optional ``schema: 1`` states the version of the configuration format.


Temporal Definition
-------------------

Configuring the experiment temporal definition is indicated with the ``time_config`` option, followed by an indented block of admissible parameters. The purpose of this configuration section is to set a testing **time-window**, or a sequence of **time-windows**. Each time-window is defined by two ``datetime`` strings representing its lower and upper edges.

Time-windows can be defined from different combination of the following parameters:

.. list-table::
   :widths: 20 80

   * - **start_date**
     - The start date of the experiment in UTC and ISO8601 format (``%Y-%m-%dT%H:%M:%S``)
   * - **end_date**
     - The end date of the experiment  in UTC and ISO8601 format (``%Y-%m-%dT%H:%M:%S``)
   * - **intervals**
     - An integer amount of testing intervals (time windows). If **horizon** is given, each time-window has a length equal to **horizon**. Else, the range between **start_date** and **end_date** is equally divided into the amount of **intervals**.
   * - **horizon**
     - Indicates the time windows `length`. It is written as a number, followed by a hyphen (`-`) and a time unit (``days``, ``weeks``, ``months``, ``years``). e.g.: ``1-days``, ``2.5-years``. A number without unit is taken as years in ``ti`` experiments and days in ``td`` ones. Months and years are calendar lengths counted from ``start_date`` (e.g. monthly windows starting on the 15th).
   * - **growth**
     - How to discretize the time-windows between ``start_date`` and ``end_date``. Options are: **incremental** (The end of a time window matches the beginning of the next) or **cumulative** (All time-windows have a start at the experiment ``start_date``).
   * - **offset**
     - Time between the start of consecutive time-windows, i.e. how often a forecast is issued. If none given or ``offset=horizon``, time-windows are non-overlapping. With ``horizon: 7-days`` and ``offset: 1-days``, a 7-day forecast is issued every day. It is written like **horizon**.
   * - **exp_class**
     - Experiment temporal class. Options are:
       **ti** (default): Time-Independent; **td**: Time-Dependent.

.. note::

    For a Time-Independent (``ti``) experiment class, the following argument combinations are possible:

    - (``start_date``, ``end_date``)
    - (``start_date``, ``end_date``, ``intervals``)
    - (``start_date``, ``end_date``, ``horizon``)
    - (``start_date``, ``intervals``, ``horizon``)

    For a Time-Dependent (``td``) experiment class, the following argument combinations are possible:

    - (``start_date``, ``end_date``, ``intervals``)
    - (``start_date``, ``end_date``, ``horizon``)
    - (``start_date``, ``intervals``, ``horizon``)
    - (``start_date``,  ``end_date``, ``horizon``, ``offset``)
    - (``start_date``,  ``intervals``, ``horizon``, ``offset``)

    Time-windows end at or before ``end_date``: a last window that would end after it is not
    created, and a warning is logged.


Some example of parameter combinations:

+------------------------------------------------+----------------------------------------------------------+
| .. code-block:: yaml                           | Two time-windows of equal size between 2010 and 2020     |
|                                                |                                                          |
|    time_config:                                | - ``2010-01-01T00:00:00`` - ``2015-01-01T00:00:00``      |
|        start_date: 2010-01-01T00:00:00         | - ``2015-01-01T00:00:00`` - ``2020-01-01T00:00:00``      |
|        end_date: 2020-01-01T00:00:00           |                                                          |
|        intervals: 2                            |                                                          |
+------------------------------------------------+----------------------------------------------------------+
| .. code-block:: yaml                           | Two cummulative time-windows between 2010 and 2020       |
|                                                |                                                          |
|    time_config:                                | - ``2010-01-01T00:00:00`` - ``2015-01-01T00:00:00``      |
|        start_date: 2010-01-01T00:00:00         | - ``2010-01-01T00:00:00`` - ``2020-01-01T00:00:00``      |
|        end_date: 2020-01-01T00:00:00           |                                                          |
|        intervals: 2                            |                                                          |
|        growth: cumulative                      |                                                          |
+------------------------------------------------+----------------------------------------------------------+
| .. code-block:: yaml                           | Time-Dependent experiment with three ``1-day`` windows   |
|                                                |                                                          |
|    time_config:                                |                                                          |
|        start_date: 2010-01-01T00:00:00         | - ``2010-01-01T00:00:00`` - ``2010-01-02T00:00:00``      |
|        intervals: 3                            | - ``2010-01-02T00:00:00`` - ``2010-01-03T00:00:00``      |
|        horizon: 1-days                         | - ``2010-01-03T00:00:00`` - ``2010-01-04T00:00:00``      |
|        exp_class: td                           |                                                          |
+------------------------------------------------+----------------------------------------------------------+
| .. code-block:: yaml                           | Two overlapping ``7-days`` time-windows                  |
|                                                |                                                          |
|    time_config:                                | - ``2010-01-01T00:00:00`` - ``2010-01-08T00:00:00``      |
|        start_date: 2010-01-01T00:00:00         | - ``2010-01-02T00:00:00`` - ``2010-01-09T00:00:00``      |
|        intervals: 2                            |                                                          |
|        horizon: 7-days                         |                                                          |
|        offset: 1-day                           |                                                          |
|        exp_class: td                           |                                                          |
+------------------------------------------------+----------------------------------------------------------+

Alternatively, time windows can be defined explicitly as a **list** of time-windows (each of which is a **list** of ``datetimes``):

.. code-block:: yaml

    time_config:
      time_windows:
        - - 2010-01-01T00:00:00
          - 2011-01-01T00:00:00
        - - 2011-01-01T00:00:00
          - 2012-01-01T00:00:00

Spatial and Magnitude Definition
--------------------------------

Configuring the spatial and magnitude definitions is done through the ``region_config`` option, followed by an indented block of admissible parameters. Here, we need to define the spatial region (check the `Region <https://docs.cseptesting.org/concepts/regions.html>`_ documentation from **pyCSEP**), the magnitude `bins` (i.e., discretization) and the `depth` extent.

.. list-table::
   :widths: 20 80

   * - **region**
     - The spatial domain where forecasts will be tested. Either a file or a **CSEP** region.
   * - **mag_min**
     - The minimum magnitude of the experiment.
   * - **mag_max**
     - The maximum magnitude of the experiment.
   * - **mag_bin**
     - The size of the magnitude bin.
   * - **depth_min**
     - The minimum depth (in `km`) of the experiment.
   * - **depth_max**
     - The maximum depth (in `km`) of the experiment.
   * - **last_bin**
     - ``closed`` (default): the last magnitude bin is ``[mag_max, mag_max + mag_bin)``. ``open``: the last bin holds every magnitude above ``mag_max``.
   * - **mc_map**
     - Optional. A text file with ``lon lat m_min`` per line (cell origins): the minimum magnitude tested in each listed cell.
   * - **mask**
     - Optional. A text file with the ``lon lat`` origins of the cells left out of the test.


1. The ``region`` parameter can be defined from:


   * A **CSEP** region: They correspond to pre-established testing regions for seismic areas. This parameter is linked to **pyCSEP** functions, and can be one of the following values:

      * ``italy_csep_region``
      * ``nz_csep_region``
      * ``california_relm_region``
      * ``global_region``.

   * A text file with the spatial cells collection. Each cell is defined by its origin (e.g., the x (lon) and y (lat) of the lower-left corner). For example, for a region consisting of three cells, their origins can be written as:

      .. code-block::

          10.0 40.0
          10.0 40.1
          10.1 40.0

   See the **pyCSEP** `Region documentation <https://docs.cseptesting.org/concepts/regions.html#cartesian-grid>`_, the class :class:`~csep.core.regions.CartesianGrid2D` and its method :meth:`~csep.core.regions.CartesianGrid2D.from_origins` for more info.
2. Magnitude definition: We need to define a magnitude discretization or `bins`. The parameters **mag_min**, **mag_max**, **mag_bin** allows to create an uniformly distributed set of bins. For example, the command:

   .. code-block:: yaml

        mag_min: 4.0
        mag_max: 5.0
        mag_bin: 0.5

   would result in three magnitude bins with lower edges ``4.0``, ``4.5`` and ``5.0``: ``mag_max`` is the lower edge of the last bin. With ``last_bin: closed`` (default) the bins are ``[4.0, 4.5)``, ``[4.5, 5.0)`` and ``[5.0, 5.5)``; with ``last_bin: open`` the last one is ``[5.0, ∞)``. The test catalogs and the catalog-based forecasts are filtered with the same rule. Alternatively, magnitudes can be written explicitly by their bin `left` edge. For example:

   .. code-block:: yaml

      magnitudes:
          - 4.0
          - 4.1
          - 4.2

   resulting in the ``[4.0, 4.1)``, ``[4.1, 4.2)`` and ``[4.2, 4.3)``.

   Gridded forecasts must have a magnitude bin starting at the experiment's first edge, and their other bins must start at experiment edges: coarser bins are accepted, shifted bins (e.g., centred on ``4.0`` instead of starting at it) are an error. Forecast bins below the tested range, and above it when the last bin is closed, are dropped. The forecast cells must be those of the testing region.


3. Depths: The minimum and maximum depths are just required to filter out seismicity outside those ranges. The testing catalogs contain the events with ``depth_min <= depth < depth_max``.

4. Per-cell magnitudes and masks: with ``mc_map``, each listed cell is tested from its own minimum magnitude (e.g., where the catalog is complete), and with ``mask`` the listed cells are left out. Both apply equally to the observed events (test catalogs) and to the forecasts: masked cells and bins below a cell's minimum get zero rate in gridded forecasts, and those synthetic events are dropped from catalog-based forecasts.


Some example of region configurations would be:

+------------------------------------------------+---------------------------------------------------------------------+
| .. code-block:: yaml                           |  - Uses the **CSEP** Italy region, as defined by the function       |
|                                                |    :func:`~csep.core.regions.italy_csep_region`.                    |
|    region_config:                              |  - Discretizes the magnitude range into 40 bins between 4.0 and 9.0 |
|        region: italy_csep_region               |  - Test the models against `crustal` seismicity above 30 km.        |
|        mag_min: 5.0                            |    The -2 is meant in case of shallow events above sea level        |
|        mag_max: 9.0                            |                                                                     |
|        mag_bin: 0.1                            |                                                                     |
|        depth_min: -2                           |                                                                     |
|        depth_max: 30                           |                                                                     |
+------------------------------------------------+---------------------------------------------------------------------+
| .. code-block:: yaml                           | - Loads a file ``region_file.txt`` which contains the cells'        |
|                                                |   origins of the region.                                            |
|    region_config:                              | - Contains two magnitude bins: ``[6.0, 7.0)``, ``[7.0, 8.0)`` and   |
|        region: region_file.txt                 |                                                                     |
|        depth_min: 70                           |                                                                     |
|        depth_max: 150                          |                                                                     |
|        magnitudes:                             |                                                                     |
|            - 6.0                               |                                                                     |
|            - 7.0                               |                                                                     |
|            - 8.0                               |                                                                     |
+------------------------------------------------+---------------------------------------------------------------------+


For a region file, list one lower-left cell origin per row (longitude, latitude
in degrees). Cells must be square and aligned on a regular grid. Include at
least one pair of adjacent longitude or latitude values so that the smallest
coordinate gap gives the cell size. Missing rows and columns are allowed.
For example, longitudes 0, 0.1, 0.3 and 0.5 at a single latitude define
0.1-degree cells, with gaps at 0.2 and 0.4. If every other column and row
is missing, the original finer spacing cannot be recovered from the file alone.


Seismicity Catalog
------------------

The seismicity catalog can be defined with the ``catalog`` parameter. It represents the **main catalog** of the experiment, and will be used to test the forecasts against, or if required, as input catalog for time-dependent models. It can be obtained from:

* **Authorative data source**

  **floatCSEP** can retrieve the catalog from a seismic network API. The possible options are:

  - ``query_gcmt``: Global Centroid Moment Tensor Catalog (https://www.globalcmt.org/)
  - ``query_comcat``: ANSS ComCat (https://earthquake.usgs.gov/data/comcat/)
  - ``query_bsi``: Bollettino Sismico Italiano (https://bsi.ingv.it/)
  - ``query_gns``: GNS GeoNet New Zealand Catalog (https://www.geonet.org.nz/)

* **Catalog file in pyCSEP format**

  A file can be used as **main catalog**. It must be in a **pyCSEP** format, namely in the :meth:`~pycsep.utils.readers.csep_ascii` style (see :doc:`pycsep:concepts/catalogs`) or ``.json`` format. The latter is the default catalog used by **floatCSEP**, as it allows the storage of metadata.

  .. note::
      A catalog can be stored as ``.json`` with :meth:`CSEPCatalog.write_json() <csep.core.catalogs.CSEPCatalog.write_json>` using **pyCSEP**.

.. important::
  The main catalog will be stored, and consecutively filtered to the extent of each testing time-window, as well as to the experiment's spatial domain, and magnitude- and depth- ranges.

**Catalog mode.** The catalog can also be given as ``{source: ..., mode: ...}``:

.. code-block:: yaml

   catalog:
     source: query_bsi
     mode: incremental
   latency: 7days

- ``mode: fixed`` (default) uses one catalog for the whole experiment. A queried catalog is downloaded once and stored as ``catalog.json``; plotting, exporting or reproducing never query the network. If you replace the catalog with a newer one, the results that depend on it become stale and are recomputed with ``--rerun-stale`` (see :ref:`running`).
- ``mode: incremental`` downloads the catalog on every run and keeps each new version as a snapshot in ``results/catalogs``. A run whose download is identical to the last snapshot has nothing new to do. Each time window uses the catalog that was current when it was first forecast and tested, so new downloads only affect new windows and past results never change. Use it for experiments that run periodically as new catalogs appear: set ``end_date`` to the planned end of the experiment once, and each run processes what the catalog covers.

A window is forecast once the catalog covers its start, and tested once it covers its end. The coverage of an incremental catalog is the time of its latest snapshot minus ``latency`` (e.g., ``7days``), the delay until the catalog is complete; a fixed catalog covers everything. Windows not covered yet stay pending.


Input Data
----------

Time-dependent models receive, at each time window, an **input catalog** with the seismicity that occurred *before* the forecast start (see :ref:`model_config`). By default, this catalog is filtered from the main catalog using the testing magnitude range only (``mag_min``, ``mag_max``), without spatial, depth or lower time bounds. The ``input_config`` option allows to set the input data independently from the testing settings, as is usual in forecasting experiments (e.g., models are calibrated with small events in a wider region than the one they are tested in).

.. code-block:: yaml

   input_config:
     catalog:
       region: italy_csep_collection_region
       mag_min: 2.5
       mag_max: 8.0
       depth_min: 0
       depth_max: 30
       start_date: 2005-01-01T00:00:00

The ``catalog`` block admits the following parameters, all optional:

.. list-table::
   :widths: 20 80

   * - **region**
     - Spatial domain of the input catalog, with the same options as the testing ``region`` (a **CSEP** region or a file). Default: no spatial filter.
   * - **mag_min**
     - Minimum magnitude of the input catalog. Default: the testing ``mag_min``.
   * - **mag_max**
     - Maximum magnitude of the input catalog (exclusive). Default: the testing ``mag_max``.
   * - **depth_min**
     - Minimum depth (in `km`) of the input catalog. Default: no filter.
   * - **depth_max**
     - Maximum depth (in `km`, exclusive) of the input catalog. Default: no filter.
   * - **start_date**
     - Earliest event (``datetime``) of the input catalog. Default: no lower bound. The upper bound is always the start of the forecast time window.

.. note::

    When the main catalog is queried from a network API, the query bounds are extended to cover both the testing and the input settings (i.e., the lowest magnitude, the largest depth, the earliest date and the union of the regions' bounding boxes).

The input data configuration is written in the reproducibility configuration file, so an experiment reproduced with ``floatcsep reproduce`` hands the same input catalogs to the models. The ``input_config`` block is meant to be extended with other types of input data in the future.


Run Configuration
-----------------

.. list-table::
   :widths: 20 80

   * - **run_mode**
     - ``sequential`` (default) or ``parallel``. The former is appropriate for staging and testing the experiment, whereas ``parallel`` is optimal for heavy computations.
   * - **executor**
     - In parallel mode, ``processes`` (default) or ``threads``. Processes run the tasks truly in parallel (about 16x faster than threads for the catalog tests of the Italy experiment), at the cost of more memory, since each process loads the experiment once, and a few seconds to start them. Threads share one Python interpreter and the experiment, so they use less memory, but evaluations computed in Python (e.g. catalog-based tests) use about one CPU core in total. The processes are started with ``spawn`` on every platform, so a script that calls ``Experiment.run()`` in parallel mode must do it under ``if __name__ == "__main__":``.
   * - **stage_dir**
     - In parallel mode, where the input of each time-dependent model run (its arguments file and input catalog) is written. A folder, relative to the experiment directory (default ``results``), stores it as ``{stage_dir}/{time_window}/input/{model}/``, kept after the run. ``tmp`` writes it to the system temporary folder instead, as ``{tmp}/floatcsep/{run_id}/{time_window}/input/{model}/``, where ``run_id`` is the experiment name and a hash of its ``run_dir``, so experiments on the same machine do not overwrite each other. In sequential mode it is ignored and the input is written in the model's ``input`` folder, unless the catalog is ``incremental``: its input catalogs are made once per window, so they are always kept per window as in parallel mode, and never in ``tmp``.
   * - **seed**
     - Experiment seed. Each evaluation whose function takes a ``seed``, and each model with ``seed`` in its ``func_kwargs``, gets its own seed derived from this one and its task, so results are the same whatever the run mode or the order of the tasks.
   * - **force_rerun**
     - Recompute every forecast and evaluation, even if the run ledger has them as done and unchanged. Default is ``false``.
   * - **latency**
     - Delay until the catalog is complete (see `Seismicity Catalog`_). Default: none.

In parallel mode, tasks are started as long as the machine has room for them: the CPUs and memory each model run needs are estimated from its earlier runs (relative to the size of its input catalog), and checked against the memory the machine has free at that moment. A model's first run goes alone, and a run killed for lack of memory is retried alone. A model's ``resources`` (see :ref:`model_config`) overrides the estimate.
