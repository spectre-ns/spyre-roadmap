# Plan: Stage 10a on a branch off fork main

## What 10a is
- 10a is the design plus the cheap measurements of its section 9; it adds no product
  behaviour.
- The design itself stays in spyre-roadmap#37 (plans stay out of torch-spyre, per your
  rule).
- Everything from 10b on depends on the optimization graph from stages 2–9, so it cannot
  branch off main; 10a's measurements can, because the beam, propagation and restickify
  passes are all on main.

## Branch
- `lx-allocator-10a-measure` in spectre-ns/torch-spyre, off fork `main` (e142b43b, the
  same base as the stack).
- One draft PR into fork `main`, linking the plan, #37 and #7321; not meant to merge
  upstream unless you want the tools kept.

## Commits (each under 1000 lines, signed off, ruff clean)
1. Rebase the design's `file:line` references from the stage-8 tree (83bc8c88) onto main
   where the code exists there (beam, propagation, padding, insert_restickify); push the
   update to #37, not to this branch.
2. `tools/lx_planning/stick_choice/` (next to `allocation_maps/`): a capture hook around
   `propagate_spyre_tensor_layouts` and `optimize_restickify` that records, per graph,
   candidate counts, beam best cost, restickify count, steps per edge, Phase-4 in-place
   promotion hits and the Q10 mutation-layout mismatches (measurements 2, 3, 4, 6, 7).
3. A runner over a fixed workload list: the op suites' LX-planning chunks plus the
   model-ops zoo graphs, with `SPYRE_DUMP_COST=1` and `TORCH_SPYRE_KERNEL_COST_DIR` for
   the restickify share of predicted runtime (measurement 1).
4. The one-flip experiment (measurement 5): for graphs with a restickify and a node with
   k > 1, force each alternative candidate after the beam and compare predicted cost. On
   main there is no `objective_ns` from the joint solve, so the comparison uses the cost
   model's predicted runtime; the stack-top rerun of the same script gives
   `objective_ns`.
5. Unit tests for the parsers only, wired into a shard config (`make
   check-all-configs`).

## Runs
- On the pod, one card job at a time, `--no-build`; zoo graphs frontend-only where
  possible (`TORCH_SPYRE_FRONTEND_ONLY=1`) to keep it fast.
- Run once at main and once at the stack top (d4295eef) to see whether stages 2–9 change
  the answer.

## Output
- One results table per measurement, posted as a comment on #37, with a summary line in
  #7321.
- Apply the design's decision rule: answer Q1, Q2 and Q8 from the numbers; say whether
  10c and 10d go ahead.

## Not in this plan
- No change to product code; 10b-1 waits for your review of #37 and is stacked on 9t,
  not on main.

## Questions for you
- Keep the measurement tools in the repo (merge the PR), or treat the branch as
  throwaway and post only the results?
- Is the zoo list above the right scope, or do you want specific models first?
