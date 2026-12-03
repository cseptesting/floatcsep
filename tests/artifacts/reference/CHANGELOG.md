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
