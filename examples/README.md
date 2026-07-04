# Examples

This directory contains v1.0 package examples that match the current CLI surface.

Included:

- `step_case.yaml`: example stochastic fixed-point solve configuration
- `step_case_path_trace.yaml`: example WoB-style path-tracing configuration
- `query_points.csv`: example point set for `bte_query`

Current note:

- `bte_solve` takes the STEP path as a positional CLI argument.
- STEP face selectors currently use generated names like `face_0`, `face_1`, and so on.

Example:

```bash
./build/bte_solve part.step examples/step_case.yaml solution.bte
./build/bte_query solution.bte examples/query_points.csv query_results.csv
./build/bte_visualize solution.bte solution_cache.ply
```
