# Stage 10a: sticks in the solve, and the passes between stick choice and planning

Status: revised 2026-12-18 after the reviewer's decision (section 0). No product code.
Code read at spectre-ns/torch-spyre
[83bc8c88](https://github.com/spectre-ns/torch-spyre/tree/83bc8c88e5945f2e68ea8399cb82503f5180fecc/torch_spyre)
(branch `lx-allocator-10a-design-base`, stage 8 of the LX allocator stack); `file:line`
refer to that tree. "Unverified" marks what I read but could not run (no card, no pod,
no pytest here).

## 0. Decision (2026-12-18) and what Stage 10 now is

The reviewer decided the scope:

> For stage 10 I want to retain the beam search and inject the decided restickification
> and layouts using the same pinning strategy as directives. I don't want to change
> behavior.

So Stage 10 does not open the stick. The beam search stays and still chooses every op's
layout, and the passes after it still insert restickifies. What changes is how those
decisions reach the passes and the solve. Each decision is recorded once, as a
**directive**. The optimization graph carries the directives as **pinned** choices, the
way 9c carries every division as a pinned one-entry menu (`DivisionMenus(pin_all=True)`,
`DivisionPins`). No plan, layout, restickify or generated kernel changes. Every PR
proves parity.

What follows from that:

- **Directives.**
  - A `LayoutDirective` per op: the layout the beam kept, after the nonstick reorder.
    It is today's `op.layout` once `finalize_layouts` commits it.
  - A `RestickifyDirective` per edge that needs one: the consumer, the argument, the
    source layout and the target layout. It is what `graph.restickify_plan`
    (`RestickifyArgInfo`, `insert_restickify.py:219`) holds today.
  - `finalize_layouts` produces both kinds. `insert_restickify`,
    `validate_no_restickify_on_mutation_targets` and the restickify padding read them
    instead of `restickify_plan`.
- **Pinned in the graph.**
  - The builder reads the directives into the graph. An `OpNode` gets
    `candidates = (kept,)` with `choice = 0` and a pin reason ("beam search"). The
    pin follows the `DivisionPins.reason` pattern, so a later stage could open a class
    of nodes by giving it more than one candidate without changing the structure.
  - A restickify the directive names is a `Restickify` step with `pinned=True`, as
    today.
  - Neither solver family gets a new variable. A one-entry menu is a constant.
- **Checked.** `check_decisions` gains three checks:
  - `_stick_is_a_candidate`: each node's layout is its pinned candidate.
  - `_edge_option_is_taken`: each restickify step matches a directive, and each
    directive has its step.
  - `_no_unplanned_ops`: no op appears that the directives do not explain.

  A lowering that drifts from its directives then fails loudly in CI.
- **Out of scope.** The open region, conditional steps, product menus and growth
  bounds are out (sections 3.1, 3.3, 3.4 and 5.3). So are the stick-cost term,
  10c to 10e, and the measurements of section 9. The pass inventory (section 2), the
  per-pass disposition (section 3, read with every node pinned) and the
  table-correction argument (section 6) still hold. The rest is kept for the record,
  in case a later stage revisits opening the stick.

### 0.1 PRs as decided

Each PR is under 1000 lines, merges alone and changes no behaviour. "Parity" below
means three things on the zoo and in CI:
- the `format_operations` dump after the restickify passes is byte-identical;
- the LX plan is identical;
- `test_frontend_work_bounds` stays within its bounds.

| PR | content | proof | est. lines |
|---|---|---|---|
| 10b-1 | `LayoutDirective` and `RestickifyDirective`; `finalize_layouts` records them next to `restickify_plan`; the builder reads them as pinned `OpNode` candidates and pinned steps; `_stick_is_a_candidate`, `_edge_option_is_taken` | parity; both checks silent on unit, device and zoo graphs | 600 |
| 10b-2 | `insert_restickify`, `validate_no_restickify_on_mutation_targets` and `insert_post_mutation_restickify` read the directives; `graph.restickify_plan` and the `op._restickify_plan` side channel are removed; `_no_unplanned_ops` | parity | 700 |
| 10b-3 | restickify padding as a pure function of (source layout, target layout, read dep), called from the directive; the inline arithmetic in `_pad_restickify_input/output` moves into it | parity: padded layouts identical op by op | 900, split input/output side if over |
| 10b-4 | the other stick-dependent passes in rows 7, 9, 11 and 13 (EA shuffle, indirect-access layout, post-mutation restickify, staggered-EA padding) record what they decided as directives too, so the graph names every pin's reason | parity | 600 |

10b-3 and 10b-4 are optional. They are worth doing only if you want every stick
decision expressed as a directive. Stopping after 10b-2 leaves nothing half-done.

### 0.2 Questions

- D1. Is "directive" the data record above, made by `finalize_layouts` and read by the
  passes and the builder? Or did you mean the solve hands the decisions back and
  `apply_plan` applies them? The second needs restickify insertion after the solve,
  which section 4 shows is a behaviour change at the plan level unless the solve
  already models every restickify as pinned. It does today.
- D2. Do you want 10b-3 (padding as a pure function) and 10b-4 (directives for the
  other stick passes), or stop at 10b-2?
- D3. Section 8 questions Q1, Q2, Q4, Q8 and Q9 are moot. Q5 and Q6 are answered by
  "pinned": outputs are pinned, and there is no open region to fall back from. Q7
  and Q10 still apply: Q10 becomes an assertion in 10b-1.

## 0a. Original summary (open-stick design, out of scope)

Today the stick (the host dim that runs along the 128-byte stick) of every op is chosen
by a beam search over restickify bytes (`optimize_restickify.py:743`, `BEAM_WIDTH = 200`
at `:574`). It sees no work division, no LX residency and no cost model. Eleven passes
then act on that choice, six of them insert ops. The solve plans a graph those passes
have already finished.

Recommendation, in one paragraph. Keep the propagation candidates: export them as data
(`StickChoice` per node, `EdgeOption` per edge) instead of throwing them away in
`finalize_layouts`. Open the stick only on a node that no stick-dependent pass touched,
which I call the open region; everything a pass touched stays pinned to today's choice,
and the passes stay where they are. Model the one thing that varies with an open stick,
the restickify between two nodes, as a conditional step in the graph, with its padding as
a pure function. Run restickify insertion and its padding after `apply_plan` from the
chosen layouts, and make `check_decisions` verify that nothing the passes built is
missing from the plan. Section 3 gives the choice per pass; section 4 the reasoning.

## 1. Vocabulary

| name | meaning |
|---|---|
| stick | the host dim that runs along the device stick (`stick_host_dim`, `optimizer/nodes.py:159`). `OpNode.stick` (`nodes.py:127`) already exists; today the builder always sets it |
| candidate | one full `SpyreTensorLayout` propagation offers an op (`op.layouts`). Several can share a stick and differ in dim order |
| choice | an index into a node's candidates. The stick is its projection on the host dim |
| open node | a node whose choice the solve makes. `stick is None` and `candidates` is not empty |
| pinned node | a node whose choice is today's. It has one candidate |
| open region | the open nodes. By construction no stick-dependent pass touched them or their neighbours |
| edge option | what a read costs for a pair of choices: free, a restickify to a target layout, or infeasible |
| kept | today's choice. It is always among the candidates |
| zoo | the plan's replay corpus |

## 2. The passes between stick choice and planning

All passes in `CustomPreSchedulingPasses.__init__` (`passes.py:531`; the list is
`passes.py:580-686`). Order is the pass order. Kind: C = correctness (a wrong layout is
a wrong result or a backend error), P = performance.

### 2.1 Inventory

| # | pass (list line, def) | reads | changes | depends on the stick how | kind | after planning |
|---|---|---|---|---|---|---|
| 1 | `propagate_spyre_tensor_layouts` (633; `propagate_layouts.py:4051`) | ops, read deps, graph input layouts from the real tensors | `op.layouts` (candidates), `op.restick_cost_fn`, `tb.layouts`, `op._restickify_plan`, alt layouts on mutation targets | it is the generator: candidates come from `compute_layouts` (`:2983`) | C+P | `propagate_mutation_layouts` (row 20) calls the same functions |
| 2 | `validate_ops` (634; `element_arrangement.py:315`) | candidate EAs of multi-arg pointwise | nothing; raises `Unsupported` | EA only, not the stick dim | C | no |
| 3 | `optimize_restickify_locations` (635; `optimize_restickify.py:907`) | candidates, cost fns | `committed_stl` per op and graph input | it is today's stick choice. Objective: sum of `_weighted_device_bytes` of restickifies (`:53`) | P | no |
| 4 | `reorder_nonstick_dims` (636; `nonstick_dim_order.py:1173`) | `committed_stl`, access patterns | `committed_stl` dim order; flat-M collapse (reshapes the layout); `graph.nonstick_deferred`, `nonstick_reorder_log` | positions are relative to the stick dim (`outer_stick+1`, gather/scatter dim at position 0) | C (IA) + P (matmul) | nothing reads `nonstick_reorder_log` (grep) |
| 5 | `finalize_layouts` (637; `insert_restickify.py:520`) | `committed_stl`, `required_input_stls` | `op.layout = FixedTiledLayout`; deletes `layouts`, `restick_cost_fn`, `committed_stl`; stamps `SpyreEmptyFallback` and tiled-reduction `accum_full` layouts; builds `graph.restickify_plan` | restickify wherever `EdgeCostMap.layout(in, target)` is not None | C | `validate_no_restickify_on_mutation_targets` reads the plan |
| 6 | `insert_restickify` (649; `:499`, `:382`) | the plan | inserts `spyre.restickify` ops (`lowering.py:2375`, an identity copy in host coordinates), moves them into consumer loops, patches the consumer `inner_fn`, moves `_read_copy_elision_record` | one op per edge whose stick differs | C | the builder reads them as pinned `Restickify` steps (`builder.py:359`) |
| 7 | `insert_ea_shuffle` (651; `element_arrangement.py:635`) | committed layouts, EA, `_is_broadcast` (`stride_map[-1] <= 0`), `device_size[-1]`, restickify ops | inserts shuffle copies; redirects reads | broadcast-ness, the stick extent (`stick_reduction_reads_padding`, `_copies_into_partial_stick_pair`), whether an op is a restickify (`_mark_mismatched_ea`) | C | normal ops after |
| 8 | `validate_no_restickify_on_mutation_targets` (652; `insert_restickify.py:940`) | `graph.restickify_plan`, mutation layouts | assertion only | reads the plan | C | no |
| 9 | `enforce_indirect_access_layout` (653; `enforce_indirect_access_layout.py:572`) | gather/scatter index and value layouts, `config.sencores` | `_spread_small_gather_index` copies a short int32 index one entry per stick (P); `_materialize_unaligned_scatter_source` copies a source (C); tags the copies `INDIRECT_RELAYOUT_ATTR` | index stick position, partial last stick | C+P | `span_overflow_hint_analysis.py:2189` reads the tag |
| 10 | `reorder_nonstick_dims_mutation` (654; `nonstick_dim_order.py:1314`) | `nonstick_deferred` | rewrites producer layouts; inserts copy-in / copy-back for scatter targets | follows row 4 | C | no |
| 11 | `insert_post_mutation_restickify` (655; `insert_restickify.py:806`) | `op._restickify_plan` | alt-layout buffers, copy-in and copy-back ops, `_emit_set_layout`, `_input_layout_overrides` | the alt stick from row 1 | C | `scheduler.py:417` (codegen) reads `_emit_set_layout`; `work_division.py:3213` and `pass_utils.py:274` read the overrides |
| 12 | `insert_restickify_padding` (656; `padding.py:1602`) | restickify in/out layouts and deps | grows `device_size` of the restickify output, and of the producer's buffer in place (a graph input is cloned first) | pad = f(source layout, target layout, read window) | C (codegen's backGap) | no. It changes LX footprints |
| 13 | `insert_staggered_ea_padding` (657; `padding.py:1893`) | EA, elements per stick | pads typecast and staggered buffers to whole write groups; may clone | `device_size[-1]` of both sides | C | no. It changes footprints |
| 14 | `dedup_and_promote_constants` (659; `dedup_constants.py:192`) | `SpyreConstantFallback` | merges duplicates keyed by `(value, dtype, device)` | none: the key has no layout. Unverified that two constants never differ in layout | P | no |
| 15 | `_maybe_coarse_tile_span_overflow` (665; `passes.py:417`) | device layouts (span arithmetic) | tiles span-overflow groups; a no-op under the solve | read distance depends on the device layout | C | no |
| 16 | `plan_sharded_hbm` (675; `sharded_hbm.py:1442`) | sharded graph input layouts | pins splits | inputs fixed | C | no |
| 17 | `_distribute_work` (676; `passes.py:445`) | layouts, `adjust_it_space_for_padding` (`work_division.py:478`) | defers (`defer_work_division`) or commits divisions | division legality reads the layout | C+P | the solve |
| 18 | `report_output_layouts` (680; `parallel_precompile.py:307`) | graph output layouts | sends them to the parent process | the parent keys its FX-cache entries on them, before planning | C | the parent |
| 19 | `_maybe_scratchpad_planning` (682) | everything | the plan | | | |
| 20 | `propagate_mutation_layouts` (`CustomPreFusionPasses`, `passes.py:353`; `propagate_layouts.py:4683`) | mutation ops whose real layout does not match | `layouts[0]` of `compute_layouts` for a mutation op | a stick choice taken after planning | C | n/a |
| 21 | `elide_proven_read_copies` (685; `read_copy_elision.py:502`) | final layouts and divisions | removes a read copy the final plan proves redundant | proof inspects storage encoding and ownership | P | n/a |
| 22 | `hbm_pool_planning`, `prepare_spyre_kernels`, `validate_op_specs` (`spyre_kernel.py:1909`) | final layouts | sizes, specs; `_check_stick_*` (`op_spec_validation.py:735-1049`) | a third home of the stick rules | C | n/a |

Before the stick choice and independent of it (settled): `fold_shared_indirect_dims`
(582; host-level), `insert_bmm_padding` (606; `padding.py:593`, pads y's K on host
sizes), `split_multi_ops` (609), `apply_loop_carries` (632). The last one ties a carry's
update to its storage, which couples their sticks (see row 1,
`_handle_multi_candidate_cooutput`).

### 2.2 What the plan forgot

The 10a text names restickify insertion, EA shuffle, the indirect-access layout and the
padding inserts. Not named, and each one matters:

1. `reorder_nonstick_dims` and its `_mutation` pass (rows 4, 10). A second layout
   decision after the beam, with deferred copies. Candidates must carry their final dim
   order, so it has to run per candidate, not once per committed layout.
2. `propagate_mutation_layouts` (row 20). It chooses a layout for a mutation writer
   after planning, by taking candidate 0. A node's layout in the plan can differ from
   the one codegen sees. Unverified whether candidate 0 can differ from the target's
   layout; the design pins every mutation writer to its target.
3. `report_output_layouts` (row 18). Output layouts are reported before planning
   (`parallel_precompile.py` header: "before LX planning"). The caller sees them.
   Graph outputs cannot be open without moving that report after planning.
4. `insert_post_mutation_restickify` and the `_input_layout_overrides` /
   `_emit_set_layout` attributes (row 11). The solve does not know them; work division
   and codegen read them.
5. `finalize_layouts` does more than freeze layouts (row 5): `SpyreEmptyFallback` and
   `accum_full` layouts, and the plan that row 8 reads.
6. `insert_restickify_padding` changes the layout of the producer's buffer, not only
   the restickify's (row 12). A consumer's stick therefore changes the producer's
   footprint.
7. `_spread_small_gather_index` reads `config.sencores` (row 9): a division-flavoured
   decision inside a layout pass.
8. LX in-place promotion inside `_multi_arg_pointwise_layouts`
   (`propagate_layouts.py:2613-2650`, Phase 4) reorders the candidates so the beam commits
   an input's layout on a tie. It is a stick choice bent for the allocator, and dead
   weight once the solve chooses.
9. The header comment of `insert_restickify.py:78` says `_read_copy_elision_record` is
   set by propagate. It is set in `wsr/for_each_tile_lowering.py:3264,3746`. The
   elision (row 21) is about coarse-tiled reads, not sticks (see Q7).

### 2.3 How the first build handled the same passes

Evidence of what was tried (`12dd1fd9`, `refs/lxport/old-final`). It pinned by pass
(`optimizer/pinned_sticks.py`): `touched_by_restickify`, `touched_by_ea_shuffle`,
`touched_by_indirect_access_layout`, `touched_by_staggered_ea_padding`,
`coupled_by_mutation`, and the graph outputs. A node in none of those had `stick = None`
and `facts_by_stick`. Menus, residency sizes, relayout views and cost terms were not made
conditional on the stick. With the flag on, `keep_pre_solve_decisions`
(`keep_pre_solve.py`) chose "as the passes did", so the solve never decided a stick. It
re-asked propagation for the layout of a chosen stick (`candidate_for_stick`) and
inserted restickifies in `apply_plan`. So: the pass inventory above was right, the
model was missing, and no benefit was ever measured.

## 3. Disposition of each pass

Three choices: **R** run again after `apply_plan` from each node's choice; **M**
modelled in the solve; **S** settled before the solve because it does not depend on the
stick, or because the stick is pinned where it does.

| # | pass | choice | reason | hazard of the alternatives |
|---|---|---|---|---|
| 1 | propagate | S for generation; its candidates and edge options are exported | the candidate set depends on producers' candidate sets, not on any decision | M by tables: the 5r/5s tables were stricter than this code (section 6). R: nothing to run |
| 2 | `validate_ops` | S | EA only | none |
| 3 | beam | S, and it supplies `kept` | gives today's choice, which the solve must keep feasible | deleting it before the solve is proven to match loses the base for the cost gate |
| 4, 10 | nonstick order | S per candidate: run on every candidate when it is exported; deferred copies stay pinned | order is a function of one candidate's layout plus consumer access patterns | R: the footprint is unchanged by a permutation, but flat-M collapse changes shape; running after the plan changes the consumer's read view the plan already priced |
| 5, 6 | `finalize_layouts` + `insert_restickify` | R, for edges with an open endpoint, with M for what they cost. Edges with both endpoints pinned: unchanged | the ops depend on the pair of choices | S: forces today's restickifies, so an open stick can never remove one (the main gain) |
| 7 | `insert_ea_shuffle` | S: nodes it touches, and their producers and consumers, stay pinned | decision reads broadcast-ness and stick extents; ops it inserts are ordinary compute nodes | R: the shuffle ops have no LX address, division or cost in the plan |
| 8 | `validate_no_restickify_on_mutation_targets` | R, reading the edges instead of `restickify_plan` | assertion | stale plan |
| 9 | `enforce_indirect_access_layout` | S: gather, scatter, their index, value and target nodes pinned | layout dictated by hardware (position 0), copies inserted | M: needs conditional ops with their own divisions; the gain is nil because these layouts are forced |
| 11 | `insert_post_mutation_restickify` | S: mutation writers and targets pinned | alt stick is a graph input property | R: codegen overrides unknown to the solve |
| 12 | `insert_restickify_padding` | M as a pure function of (source layout, target layout, read dep); R for the edit | it changes footprints, which the solve places | R without M: LX offsets assume sizes the pass then grows (overlap) |
| 13 | `insert_staggered_ea_padding` | S: touched nodes pinned | depends on EA and `device_size[-1]` of both sides | as row 7 |
| 14 | `dedup_and_promote_constants` | S | key has no layout | none |
| 15, 16, 17 | span tiling, sharded HBM, division | S for pins; the menus become conditional (below) | read layout | menus built for one layout used for another |
| 18 | `report_output_layouts` | S: graph outputs pinned | reported before planning | R: report moves after planning, serialising the parallel precompile |
| 20 | `propagate_mutation_layouts` | S: writers pinned to the target | takes candidate 0 | an open writer with a different stick than the target |
| 21 | elision | unchanged (R) | see Q7 | |
| 22 | codegen validation | R, unchanged | final layouts | |

### 3.1 The open region, and the check that it is closed

A node is open when all of these hold (a function `open_region(lowering)` replaces
`pinned_stick_ops`, and each pass in rows 7, 9, 11, 13 exports what it touched, as the
first build did):

- it is a compute node of a class opened so far (10d order: pointwise, reduction,
  matmul, indirect-access classes);
- it is not a graph output, not a mutation writer or target, not a loop-carry storage or
  update, no sharded operand, no QFP8WT or staggered-EA port, and no neighbour is
  touched by a pass in rows 7, 9, 11, 13;
- it has more than one candidate after the bound in 3.4.

The weakness is completeness of "touched". The check is behavioural:
**`check_decisions` gets a `_passes_are_quiescent` check**, run after `apply_plan` has
written layouts and inserted the restickifies. It re-asks rows 2, 7, 9 and 13 whether
they would act (they are idempotent: a second `_mark_mismatched_ea`, a second
`write_group_shortfall`, a second dim-order requirement). Any new work is a violation
naming the pass and the op. In CI that fails the test. In production the compile
retries once with every stick pinned, logs a warning and bumps a counter, the same shape
as the CP-SAT to SA fallback; CI fails on the counter. Unverified that all four passes
are cheaply re-askable; if not, the retry is the only net.

### 3.2 Ops created after the solve

Which ops can appear after `apply_plan`, and what the plan holds for them:

| op | when it appears | in the plan as |
|---|---|---|
| restickify on an edge with an open endpoint | `apply_plan`, after layouts are written | a conditional `Restickify` step (below) |
| its padding | same | not an op: the new `device_size` of the step and of its source, in the sizes the solve used |
| anything from rows 7, 9, 11, 13 | before the solve | pinned nodes, as today |
| read-copy removal (row 21) | after | removal only; frees space |

So no op appears after the solve that is not a step. The conditional step carries a
footprint, an offset, a residency, a division menu and a cost term in the plan, exactly as
a pinned `Restickify` does today (`steps.py`, `Restickify.CHOSEN = False`).

`check_decisions` gains:

1. `_stick_is_a_candidate`: each node's chosen layout is in its candidates; its stick is
   the projection.
2. `_edge_option_is_taken`: for each edge, a restickify step is active iff the edge
   option for the chosen pair says so, and its layout is the option's target; an active
   step on an edge with no restickify is a violation (extends
   `_restickify_where_stick_differs`, `check.py:363`).
3. `_sizes_match`: after `apply_plan` writes layouts and runs the shared padding
   function, every entry's footprint recomputed from its real layout equals the plan's.
   Run before `_write_offsets_and_clones`, where `check_decisions` already runs
   (`apply_plan.py:127`).
4. `_no_unplanned_ops`: the set of op names after the restickify insertion minus before
   equals the set of active steps.
5. `_passes_are_quiescent` (3.1).

### 3.3 What becomes conditional on the stick, and where

The existing machinery keys everything on a menu index per node, so the cheapest
encoding makes the menu the product of (choice, division): entry `(c, m)` exists only
when division `m` is legal under candidate `c`. Then each table below is built per entry
and the encoders (`_CoreDivisionBufferWithCpVars`, `ortools_family.py:534`; `AnnealNode.divisions`,
`sa_family.py:989`) read it as they read a menu today.

| thing | file today | conditional on the choice how |
|---|---|---|
| division menu | `division_menus.py:835` (`DivisionMenus.build`; variants capped at `DEFAULT_VARIANT_CAP = 6`, `:450`) | enumerate per candidate; legality rules read the frame's `stick_vars` (`rules.py:89`, `division_frame.py`) |
| split domains | `rules.py` (`splits_while_stuck`) | the frame is built per candidate |
| span floors and tiling menus | `span_overflow_menus`, `_spec_within_read_distance` (`division_menus.py:738`) | per candidate: read distance reads the layout |
| per-core size and residency reason | `BufferFacts` (`solve_facts.py:60`): `size`, `residency_reason`, `in_place_parents` | one `BufferFacts` per choice |
| producer to consumer pair tables | `DivisionPairs.producers` (`solve_facts.py:113`) | indexed over the product menus; pairs of (c_p, c_c) with an infinite edge option are omitted |
| relayout views and options | `RelayoutEdge` (`solve_facts.py:149`), `relayout_edges.py` | views are per-core slices of a layout, so per pair of choices |
| port facts (`QFP8WT`, `OVERLAPPING_READ`, ...) | `InPort.facts` (`graph.py`) | `facts_by_choice` (the first build had `facts_by_stick`) |
| cost terms | `cost_inputs.py`, `cost_features.py` | features recomputed on a copy of the op carrying the candidate layout |
| the step's footprint, and the source's | `Step.footprint`; `BufferFacts.size` | step exists iff the pair needs it; source size = base + max pad over active steps reading it |

### 3.4 Growth, and how it is bounded

Let N be the nodes, k a node's candidates, M its menu size, E the edges.

- Menu entries per open node: up to k x M. Measured k is not known (unverified; no
  count exists). The code bounds it: `_candidate_output_stls` offers aligned dims first,
  falls back to unaligned dims, then size-1 dims, then sparse, and stops at the first tier
  that yields anything (`propagate_layouts.py:398-445`), so k is at most the rank of the
  tensor in the common case.
- Pair-table rows per edge: up to k_p x k_c x M_p x M_c. Table construction (`_per_core_view_on_buf`
  calls) grows by k_p x k_c.
- Conditional steps per edge: up to k_p x k_c, each with a menu. The comment at
  `ortools_family.py:~590` records that hundreds of optional relayout copies made CP-SAT
  presolve super-linear (40 s at 160 copies, over the limit at 312, on the 304-op decode
  graph). Conditional restickifies are the same kind of buffer, so the number of
  virtual steps is the figure to bound.

Bounds, all in `SolveSettings`/builder, none a feature switch:

1. `max_candidates` per open node (start at 3): kept, plus the two with the lowest
   `compute_future_min_cost` bound (`optimize_restickify.py:668`, already computed).
2. A pair with an infinite edge option is dropped, not a row.
3. A node is open only if one of its edges has two candidates with different edge options
   (a junction). A chain of equal-stick pointwise ops has one stick; every node on it
   would otherwise multiply k.
4. A budget on virtual steps (start at N / 2). Past it, nodes are closed from the least
   sensitive up. Closing is always allowed: pinned is today's.
5. Planning time is gated on the zoo (the plan's rule).

Cost of the kept choice: it is always a menu entry, with every pinned neighbour fixed,
so a bound can only remove alternatives, never today's plan. That is what the "no cost
rises at OPTIMAL" gate needs.

## 4. Recommendation and the main alternative

**Recommended: a graph with candidates and conditional restickify steps; pinned
region for everything a pass touched; one new pure function for padding; two new
checks.**

- The solve decides the choice of every open node and, through it, which edges carry a
  restickify and how big the producer and the step are.
- `apply_plan` writes layouts, runs the same `finalize` and `insert_restickify` and
  padding code that runs today (now fed from the graph's edge options instead of
  `graph.restickify_plan`), and then `check_decisions` runs on what was built.
- Every other pass is unmoved and runs before the solve.

Why this and not the other: the cost the stick trades against is the restickify, and
only a model that holds the restickify as a step can see it. The pinned region is the
price of not modelling ops whose decisions read the stick through broadcast-ness and
stick extents (rows 7, 9, 11, 13). It is bounded by a quiescence check, so a mistake in
the region fails loudly in CI.

**Rejected: let the solve choose sticks without modelling, run every pass again after
`apply_plan`, then re-plan placement only** (stage 9b's placement-only solve with every
division pinned). It looks like the least design. It fails on four counts.
(1) The stick choice trades restickify cost against division and residency, and with the
restickifies absent it cannot see the first term; it would pick sticks for free and
create restickifies the objective never priced. That breaks the cost gate. (2) The
residency, tiling and prefetch decisions of the first solve were made for a graph that
no longer exists: padding grows producers, so decisions made at LX capacity may not fit.
(3) Planning time doubles in the worst case (CP-SAT budget, then SA fallback, twice).
(4) The second solve is free to re-decide what the first fixed, so the two disagree on
the thing the check is meant to compare.

## 5. Data model

### 5.1 Graph

```python
@dataclass(frozen=True)
class StickChoice:
    layout: FixedTiledLayout        # candidate, after nonstick reorder
    stick: int | None               # stick_host_dim(layout)
    kept: bool                      # today's choice
    facts: PortFact | None          # layout_facts(layout)

@dataclass(frozen=True)
class EdgeOption:                   # for (src_choice, dst_choice)
    kind: Literal["free", "restickify", "infeasible"]
    target: FixedTiledLayout | None # what the restickify writes
    source_pad: PaddedLayouts | None  # from the shared padding function
    step_pad: PaddedLayouts | None
```

- `OpNode.candidates: tuple[StickChoice, ...]` (empty means pinned) and
  `OpNode.choice: int | None`. `OpNode.stick` stays; after `read_back` it is the
  projection of `candidates[choice]`, and `node.layout` is that layout.
- `DataEdge.options: dict[tuple[int, int], EdgeOption]`.
- `Step.when: tuple[int, int] | None` and `Step.active: bool | None`. A pinned step has
  `when = None`. A conditional `Restickify` has `pinned = False`, `name = None`,
  `source_layout`, `layout = option.target`.
- `DivisionMenu` and `BufferFacts` become per choice (3.3); a pinned node has one.
- `SpyreOptimizationGraph.order` places a conditional step before its consumer, as
  `place_step_before` did in the first build.

### 5.2 Flags

- `Optimization.STICK_CHOICE` ("a node's stick is chosen"). A hardware that omits it
  gets no variables; `check_decisions` rejects a plan that moved a stick.
- `Restriction.MATMUL_STICKS` and `POINTWISE_STICKS` exist as names (`flags.py:28-29`,
  used `nodes.py:513, 584`) with no tables. They stay names. `stick_candidates(node,
  flag)` calls the one function in `propagate_layouts` that produces candidates (6.1).
- No `LX_SOLVE_STICKS`. The settings in 3.4 are the only knobs.
- New `PortFact`: none.

### 5.3 What each family posts

OR-Tools (`ortools_family.py`):
- The node's menu is the product menu; `division` is the product index; `choice` is an
  `AddElement` of it (or a table row), so `stick` is derived, not a second variable.
- Pair tables over product menus: existing code.
- `exists[e, i, j]` literal per conditional step: `choice_p == i and choice_c == j`
  (booleans from the product index). The step's buffer is an optional buffer with
  `exists` as its presence literal; the precedent is `RelayoutCopyBuffer` with `serves`
  (`ortools_family.py:~585`). Unverified how presence is encoded there; read before the
  first PR of 10d.
- Footprint: `size_p = base + sum(exists * pad)` as a linear expression (pads are
  constants per option; a max over steps is rare, but needed when two consumers pad
  different dims: use `AddMaxEquality`).
- Cost: `exists * restickify_ns(division of step)`; a new term (see 5.5).

SA (`sa_family.py`):
- `AnnealNode.divisions` is the product menu, so a state is already one entry per node.
  A move is "another entry"; moving to an entry with another stick triggers the
  recolor flood (`_EdgeRelation.child_for`, `sa_family.py:619`) over the pair tables, as
  a division change does today. The tables are keyed by `_split_key`, which includes
  the choice once the key does.
- Conditional steps are derived nodes: after a move, recompute which steps exist from
  the endpoints' entries. This is the shape of the ripple that 8b already skips when
  nothing changed.
- Sizes of the node and of its producers are recomputed from the entry and the active
  steps; the packer already spills what does not fit.
- The SA seed is the kept entry for every node, so SA, like CP-SAT, never starts from a
  plan worse than today's. Unverified how `NodeSymbols`/`cost_expr` should name the new
  derived terms; sympy symbol per step with a 0/1 value from the state is the least
  change.

### 5.4 `apply_plan` writes

In this order (new lines in bold):

1. **Per open node whose choice is not kept: set `op.layout` to the candidate's layout;
   re-run row 4's deferred rewrites only for pinned nodes (nothing for open ones).**
2. **Build the restickify plan for edges with an open endpoint from `EdgeOption`s; call
   the existing `insert_restickify_on_node_inputs`; call the shared padding functions on
   the new ops.** The ops are made detached-free: they are registered as ops, named, and
   bound to the plan's steps by `step.name`, as `_insert_restickify_steps` did in the
   first build.
3. Existing: tilings, divisions (`_commit_divisions`), views, collective staging.
4. **`read_back` of layouts, then `check_decisions` with the five checks of 3.2.**
5. Existing: offsets and clones, relayout materialisation.

### 5.5 What codegen needs

- Layouts are written before the scheduler is built, so codegen sees ordinary
  `FixedTiledLayout`s. What changes is order inside the pass, and three things that
  assume the old order:
  1. An op created after `_assert_same_ops` (`apply_plan.py:139`) makes it fail; the
     assertion moves to the start and a second one (`_no_unplanned_ops`) compares after.
  2. A restickify's division. The first build marked new restickify ops deferred
     (`deferred_work_division`) so `_commit_divisions` divides them from the solve; the
     same here. `_apply_input_layout_overrides` is untouched (rows 11 only).
  3. The restickify's compute time. The cost model has no term for a restickify of
     non-pinned size today; the first PR of 10d adds it (plan text). It is a plan-
     changing edit even at pinned sticks, because a pinned restickify's division is
     chosen by the solve. It is therefore its own PR (10d-0) with the plan's cost gate.
- `op_spec_validation` (`_check_stick_matmul`, `_check_stick_all_same`) judges the final
  layouts and stays; it is the net behind the checks of 3.2.
- Nothing in codegen reads LX plans of layout, so no codegen change beyond the above is
  identified. Unverified for `hbm_pool_planning` (`:188`), which reads sizes after
  fusion; it sees final layouts, same as today.

## 6. Correcting the stick tables

5r/5s ported hand-written tables (`stick_tables(node, flag)`; one row per output axis,
every input that indexes it stuck on it, the others unstuck) and a check that rejected
what the tables did not list. On the card the check rejected real graphs. From the code,
propagation accepts things a table of that shape does not list (read, not reproduced):

- tiered fallback: aligned dims, then unaligned (padded later), then size-1, then a sparse
  `-1` stick (`_candidate_output_stls`, `_make_sparse_output_stl`, `:398`);
- an expanded input contributing extra output sticks (`_compatible_output_stick_exprs`,
  `:449`);
- `_clone_layout` ignoring the input's stick (`:1359`);
- `generic_layout` for fallbacks and constants (`_all_constant_layouts` offers every
  dim for a `SpyreEmptyFallback`);
- the in-place promotion adding a candidate the other rules would not (`:2613`);
- `_compact_broadcast_device_dims`; EA variants; mutation targets whose alt layouts come
  from `_find_alt_target_stl`.

Design: **do not author the tables first.** In order:

1. (10b-1) Extract the oracle: `layout_candidates(op, read_as)` (the first build has it,
   `propagate_layouts.py` at `12dd1fd9`) becomes the single function behind both
   `finalize_layouts`' view of an op and `StickChoice`. Tables are its projection by
   code, not a second rule set. Nothing can disagree with propagation because it is
   propagation.
2. (10b-1) `check_decisions._stick_is_a_candidate` runs the oracle on every compile in
   every CI shard, so a case propagation accepts and the graph does not list shows up in
   the first shard that produces it. This is the proof that replaces the on-card
   discovery: the check is cheap (one `compute_layouts` per open node) and runs on all
   real graphs, not only the card runs.
3. (10e, optional) Replace the oracle by closed-form tables only if wanted for speed or
   to remove `propagate_layouts`' rule code. Gate: for every op of every zoo graph and
   every combination of its inputs' candidates, set equality of (output stick, required
   input sticks) between the table and the oracle; plus generated cases over rank 1-4,
   sizes aligned/unaligned/1, broadcast, transposed and expanded reads. Unverified
   whether propagation can run without a card in unit tests (`TORCH_SPYRE_FRONTEND_ONLY=1`
   is documented in `AGENTS.md` as "stop before the backend compiler"; I did not check
   whether it needs the device).

The exit line "the stick rules exist once, in the flags" is then met by step 1 for the
duration: they exist once, in propagation, named by the flags. Q3 asks whether that
is enough.

## 7. PRs of the open-stick design (not planned; see 0.1)

Each PR is on when it merges, under 1000 changed lines (added + deleted, tests and
moves), merges alone, keeps today's choice feasible. Line counts are estimates from the
first build's sizes (`12dd1fd9`: 1145 added for sticks plus pins plus tests; the tables
commit `2483283d`), not measured.

| PR | content | deletes | proof | risk | est. lines |
|---|---|---|---|---|---|
| 10b-1 | candidates in the graph: extract `layout_candidates`; builder fills `candidates` (one: kept) and `DataEdge.options` from `AllSameNode`/`FixedInOutNode`/`EdgeCostMap.layout`; `_stick_is_a_candidate`, `_edge_option_is_taken` | nothing | parity (plans identical); both checks silent on unit, device and zoo graphs, which is the table-correction proof | the oracle needs a lowering with `committed_stl` gone: `layout_candidates` re-asks on committed layouts (the first build did, `read_as`) | 700 |
| 10b-2 | restickify padding as a pure function `padded_layouts(source, target, read_dep)`; `_pad_restickify_*` call it; `_sizes_match` check | the inline padding arithmetic in `_pad_restickify_input/output` (`padding.py:1108-1600`), moved | parity: the padded layouts identical on the zoo, op by op; planning time | the moved code is ~500 lines, so the PR is at the limit; split the output side from the input side if over | 900 |
| 10b-3 | edge options drive `finalize_layouts` and `insert_restickify`, `validate_no_restickify_on_mutation_targets`; `graph.restickify_plan` removed | `restickify_plan`, `RestickifyArgInfo` plumbing in `finalize_layouts` (`insert_restickify.py:520-700`) | parity: `format_operations` dump of the lowering after the pass is byte-identical on the zoo; plans identical | the builder now has to run before `insert_restickify`; with every node pinned it is a read-only first build, so planning time grows by one build (measure) | 800 |
| 10c-1 | `position = None`; `Restickify.accepts` order table per edge, encoder posts it | the builder's fixed order; today's "depth" ordering | cost gate on the zoo; no cost rises | few edges have more than one step; if none do in the zoo, the PR proves nothing and is not worth merging (Q2) | 600 |
| 10c-2 | step order in SA | | same | | 400 |
| 10d-0 | restickify compute time in the cost model (pinned steps) | the term the pinned step lacked | cost gate with a re-priced base: base plan evaluated in head's expression, head OPTIMAL no worse | changes plans through the step divisions | 400 |
| 10d-1 | pointwise nodes open: `OpNode.candidates > 1`, product menus, conditional steps, padded footprints, `_no_unplanned_ops`, `_passes_are_quiescent`, the pin-and-retry; codegen order changes of 5.5 | LX in-place promotion in `_multi_arg_pointwise_layouts` (`:2613-2650`) can wait for 10e | gate: no zoo cost higher, re-priced as in 10d-0; planning time within the bound the PR states; fallback counter zero in CI | the largest PR of the stage; if over 1000, split: (a) product menus and facts by choice with all nodes pinned, (b) conditional steps and apply | 1000 each, two PRs |
| 10d-2 | reduction nodes open | | same | padded reductions, sparse sticks | 500 |
| 10d-3 | matmul nodes open | | same | encoded K, y-side transposed reads (#4208 path, `padding.py` header) | 600 |
| 10d-4 | indirect-access nodes open | the pins of rows 9 and 11 for them | same | most constrained; may stay pinned for good | 600 |
| 10e | delete what the solve replaced | the beam (`optimize_restickify.py`) if no pinned node needs it; `propagate_layouts` stick selection; in-place promotion; `_restickify_where_stick_differs` if redundant | CI green; no zoo cost rises | the beam is also today's choice for pinned nodes; it cannot be deleted while any node is pinned (see Q4) | 900 |

Stop points. 10b-1, 10b-2, 10b-3 are each at parity and leave nothing half-done:
stopping after any is fine. 10c can be dropped entirely, and should be if the zoo has
no edge with two steps. 10d is stoppable after any class, because a class not yet open
stays pinned, which is today. 10d-0 is only meaningful with 10d-1. 10e cannot start
until every class that will ever be open is. If 10d-4 never lands, 10e shrinks to
"delete in-place promotion and the first-candidate code for open classes" and the beam
stays, which is acceptable. Note that the beam stays as the producer of `kept`
choices; deleting it needs the solve to choose a kept choice without a beam, which is
not proposed.

## 8. Open questions of the open-stick design (see 0.2, D3)

| # | question | recommended answer |
|---|---|---|
| Q1 | Is the benefit worth it? Evidence today: the beam's objective is restickify bytes only (`optimize_restickify.py:53`), and `docs/source/compiler/layout_optimization.md` says propagation "excludes layouts unlikely to be helpful" and the beam "may discard the optimal path". `_multi_arg_pointwise_layouts` Phase 4 (`:2613`) bends the beam's tie-break for the allocator, so LX already pays for the split. `_spread_small_gather_index` is a perf copy that a division-aware choice might not need. `test_restickify.py` pins the beam's optimum only on its own objective. Against: the first build never solved a stick (`keep_pre_solve`), so there is no evidence of a gain; every unit tests's `optimal_cost` is restickify bytes | Not yet known. Measure first (section 9) and decide before 10c | 
| Q2 | Is 10c worth a PR if no zoo edge carries two steps? | Count first (section 9, item 4); drop 10c if the count is zero |
| Q3 | Is "the stick rules exist once" met if the one place is propagation, named by the flags, and closed-form tables are never built? | Yes. The tables were the risk; the oracle is the rule. Revisit only if propagation is to be deleted |
| Q4 | May the beam stay, as the source of `kept`? | Yes. The cost gate needs a base. 10e deletes the beam only if every node class is open and the pinned region is empty, which is not expected |
| Q5 | Graph outputs: pin them, or move `report_output_layouts` after planning? | Pin. The report exists so the parent's FX-cache key is known before the child's long planning; moving it costs the parallel-precompile gain. Revisit with data on how often an output's stick is the one worth changing |
| Q6 | What to do when `_passes_are_quiescent` fails in production: raise, or retry pinned? | Retry pinned, log, count; CI fails on the counter. A compile error for a layout choice the user never made is worse than today's plan |
| Q7 | Does `elide_proven_read_copies` belong in 10e? | No. It is created by coarse tiling (`wsr/for_each_tile_lowering.py:3264`) and proves safety from final layouts after the plan. It is not a stick pass. Drop it from 10e unless a step kind models "no copy" |
| Q8 | Candidate count k and step budget (3, N / 2) | Start there; set from the measurement. Treat them as settings, not flags |
| Q9 | Detached trial ops for the menus of a not-yet-existing restickify: build an unregistered `ComputedBuffer` (`lower_restickify` registers into `V.graph`, `lowering.py:2375`; `_create_restickify_node`, `insert_restickify.py:241`) | A spike before 10d-1: construct the op without `realize()`, extract read/writes, build the menu. If not possible, restickify steps get a single fixed division (the default from `work_distribution`) in 10d-1 and get menus later. Unverified |
| Q10 | `propagate_mutation_layouts` takes candidate 0 after planning. Can that disagree with the target's layout? | Unverified. Add an assertion in 10b-1 (read-only) and look at CI |

## 9. Cheap measurements before 10c and 10d (not planned)

All use existing switches; the only new code is a throwaway script. None needs a
change to the product.

1. Restickify share of predicted runtime per zoo graph: `SPYRE_DUMP_COST=1` and
   `TORCH_SPYRE_KERNEL_COST_DIR` (AGENTS.md). If restickify time is under about 2% on
   every graph and under 5% on the worst, the upper bound of the benefit is small; stop
   before 10d.
2. Beam optimality on its own objective: run the zoo with `BEAM_WIDTH` raised to 5000
   (a module constant, `optimize_restickify.py:574`) and compare `beam search done: best
   cost` (logged at INFO). Equal costs mean the beam is exact for restickify bytes and
   only the objective is in question.
3. Candidate counts: the distribution of `len(op.layouts)` and of ops with more than one
   candidate, per zoo graph (a counter in a throwaway wrapper around
   `propagate_spyre_tensor_layouts`). This gives k, N_open and the model growth of 3.4
   directly. It also gives the size of the open region once rows 7, 9, 11, 13 and the
   other pins are applied (count nodes touched by the first build's `pinned_stick_ops`).
4. Edges with more than one step, and restickifies per graph: from `Injecting
   restickify` (INFO) and the builder's `edge.steps`.
5. One-flip experiment, for the few graphs with a nonzero restickify count: for a node
   with k > 1, force each alternative candidate through a local hack of `committed_stl`
   after the beam, compile with the solve on, and compare `objective_ns`. Any flip that
   lowers `objective_ns` by more than noise is direct evidence that today's choice is
   suboptimal under the solve's own cost. This is the decisive measurement for Q1.
6. In-place promotion hit rate: count how often Phase 4 (`:2613`) puts a candidate in
   front. A high rate says the allocator already steers the beam.
7. `Q10`: log when `propagate_mutation_layouts` produces a layout that differs from the
   mutation target's.

Decision rule: do 10b-1 regardless (it adds a check and an export, no behaviour). Go to
10d only if measurement 5 finds a flip that improves `objective_ns` on at least one
non-trivial zoo graph, or measurement 1 shows restickify above the threshold.
