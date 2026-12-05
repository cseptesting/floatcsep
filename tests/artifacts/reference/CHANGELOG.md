# Reference outputs

Frozen with `python tests/e2e/reference.py freeze`, checked with
`python tests/e2e/reference.py compare` or `FLOATCSEP_REFERENCE=1 pytest tests/e2e/test_reference.py`.
Log here every diff accepted as a bug fix, then freeze the case again.

## 2026-12-03: first freeze (develop 88faf28, pycsep 0.8.0)

- Scratch copies get `seed: 23` (experiment and model `func_kwargs`), git models pinned to the
  commit in `meta.json`, conda envs rebuilt every run.
- case_d: not runnable. `query_gcmt` uses the IRIS event service, which is retired (404).
  Frozen as failing (exit 1, no outputs).
- case_e: `query_bsi` returns 0 events in pycsep 0.8.0 (INGV now rejects `offset=0`), and
  plotting the empty catalog crashes. Frozen with a BSI catalog fetched with `offset=1`
  (`case_e/catalog.json`, 35 events).

## 2026-12-03: case_d and case_h refrozen (develop 1a7d264, pycsep 0.8.1)

- case_d: runs again with pycsep 0.8.1, whose `query_gcmt` reads the GCMT NDK files. Frozen with
  the queried catalog (`case_d/catalog.json`, 87 events): the 86 events of the old IRIS catalog
  plus C202001070605A (Mw 6.3), which IRIS was missing. Event ids are GCMT names, times keep
  the centroid milliseconds.
- case_h: ETAS pinned to 1c0413b (csep/v1.0.0 was rebuilt, 0de30f9 is no longer on a branch) and
  pymock to a35eb6a. Evaluations, forecasts and figures are identical to the previous freeze.

## 2026-12-03: case_g and case_i refrozen (develop f9c9c00)

- Both tutorials now use pymock v0.2.0 (`mag_compl: 3.5`), so their forecasts and evaluations
  change. Not a bug fix: new model code. Reruns reproduce the new freeze.

## 2026-12-05: b, c, d, e, g, h, i, j refrozen (refactor)

- Each test and model run now gets its own seed from the experiment seed and its task key, so
  stochastic outputs change. Deterministic outputs are identical.
- case_d: `mag_min` 5.95 / `mag_max` 8.95 to match the forecast bins; Matrix T results write
  `test_distribution: []` instead of the letters of "normal".
- case_j: step-python cd55885 (forecasts on the NZ CSEP grid, bins `[m, m+dm)`).
