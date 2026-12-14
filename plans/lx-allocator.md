# LX allocator: implementation plan

## Goal

Replace the scratchpad planner's several solvers and duplicated rule sets with one
optimizer. The optimizer runs in five steps:

1. build a graph of the program;
2. encode every restriction into one model;
3. solve the model with one solver family;
4. check the decoded plan without a solver;
5. apply the plan to the `GraphLowering`.

That one solve decides work division, sticks, restickify, relayout, copy-out, LX prefetch,
in-place overwrite, coarse tiling and LX placement.

Today the same stick rule can exist in up to three places (`propagate_layouts`,
`optimize_restickify` and `op_spec_validation`), each dispatched differently. Several
solver classes each own part of the problem, with fallbacks between them. When this
plan is done:

- each rule exists once;
- one solver family encodes and solves the problem;
- a single solver-free check judges every plan, however it was produced;
- a new accelerator card is a configuration, not new classes;
- the optimizer is one pre-scheduling pass that plans a `GraphLowering` in place.

## Where each decision is made today

Read from torch-spyre `main` at `2f4e8b5a` (2026-12-02). The pre-scheduling pipeline is
`CustomPreSchedulingPasses` in `passes.py`. Every pass takes the `GraphLowering` and
changes it in place.

| decision | made today by | relative to the solve |
|---|---|---|
| Sticks | `propagate_spyre_tensor_layouts`, then `optimize_restickify_locations`, `reorder_nonstick_dims` and `finalize_layouts`. `op_spec_validation` checks the result again at codegen. | before |
| Restickify | `insert_restickify` and its padding passes insert the ops. `elide_proven_read_copies` removes the read copies the final plan proves unnecessary. | before; the elision runs after |
| Work division | With a joint solve (`solve_decides_work_division`), `defer_work_division` leaves every pointwise and reduction op undivided, the solve chooses, and `commit_divisions` writes the result. Otherwise `cost_model_matmul_division` and `work_distribution` divide up front. `plan_sharded_hbm` and the span floors fix some splits first in both cases. | in it, or before |
| Coarse tiling | Three sources. User loops: `for_each_tile`, spliced by `splice_while_loops` into `LoopNode`s before stickification. Span-overflow tiling: `_maybe_coarse_tile_span_overflow`, after stickification. Tilings the solve picks under `auto_coarse_tiling` (`_tiling_candidates`), applied after the solve by `scratchpad/coarse_tiling.apply_tilings`. | before, or in it |
| Relayout | `anchor_lx_relayout_ownership` collects the `LXRelayoutPlan`s and the solve chooses among them (`_cd_parent_relayouts`, `RelayoutCopyBuffer`). | in it |
| Copy-out | The solve, priced by `_cut_traffic_terms`. | in it |
| LX prefetch | `_eligible_clone_inputs` names the inputs and the solve picks residency and view. `_hoisted_input_clone_entry` moves a clone ahead of its loop. | in it |
| LX deferred write | Output clones; `validated_drain_plans` (a loop carry kept in LX and drained to HBM once, after its loop); `_stage_collective_outputs` (a matmul result staged in spare LX). | before and after, never in it |
| In-place overwrite | `_determine_in_place`, and `_determine_in_place_division_invariant` in the joint solve. A loop-carry update is made in place by `apply_loop_carries`, before stickification. | in it; carries before |
| LX placement | The solve. `_push_allocation` and `commit_lx_views` write it. | in it |

Four things differ from what earlier text of this plan assumed, and the sections below
now follow the code:

- **Work division is already the solve's.** With a joint solve an op reaches planning
  undivided, so the builder fixes only the splits something decided before the solve.
- **Loops are in the graph.** A `for_each_tile` loop is a `LoopNode` in
  `graph.operations` with its body nested in it. Its carries are in-place writes and
  its drains are planned by the allocator. The plan no longer treats loops as opaque.
- **`is_output_stick_aligned_for_entry` is gone.** `indirect_forbidden_split_syms`
  keeps a partial-last-stick entry dim unsplit for gathers and scatters alike, with no
  exception for a padded gather output.
- **`collect_work_division_constraints` runs sixteen constraint functions.** Stage 5
  moves each of them, one PR at a time.

The three places a stick rule can live (`propagate_layouts`, `optimize_restickify` and
`op_spec_validation`) are unchanged, and so are the solver classes Stage 9 deletes.

## Design

The design has three parts.

- **The graph holds no solver types and no card.** It is plain data, so a family can
  encode it, it can be annealed, and it can be tested without a solver, a device or a
  `GraphLowering`.
  - Op nodes are joined by data edges, which carry transform steps. The graph also keeps
    the op order. A decision is an optional field on the node or edge it belongs to:
    `None` for the solve to decide, or set by the builder when it is pinned.
  - Each kind of op is a dataclass subclass of `OpNode` that carries its own ports and the
    fields its restrictions read. Its restrictions are a frozen class attribute. A card
    whose op differs gets its own subclass, such as a V2 matmul.
  - **The node types are not an exhaustive set.** The plan names the ones its rules
    need so far; more are added as subclasses, and no code assumes it has seen them
    all (see "Nodes and ports").
- **The hardware describes the card.** A frozen `Hardware` holds everything that differs
  between accelerator cards: the sizes, the formats, the rules that vary by card, the
  steps the card can perform, the optimizations the solve may use, and the cost model.
  It is chosen from config and handed to the builder, the family and the check. The
  graph does not hold it.
- **The builder makes nodes through an op factory.** The builder owns an `OpFactory`
  parameterized by the hardware, so each op becomes the node class for that card.
- **A family encodes and solves.** One object per solver family, made for one hardware:
  - it applies the rules at every level (op, edge, op-op and graph);
  - it records the boxes to place and consumes the cost expression;
  - it solves the model and reads the plan back onto the graph.

Plain data is a dataclass. Node types subclass `OpNode`, because their ports differ and a
restriction may need data fields only its op carries, such as a matmul's `k` and `n`. A
kind that carries only constants, such as a port fact, is a flag or an enum value.
Steps are classes, like nodes, because each kind has its own fields and metadata. Behaviour lives in functions and in the families.

### Pipeline

The optimizer is a pre-scheduling pass: it takes a `GraphLowering` and plans it in place.
The `SpyreOptimizationGraph` (SOG) exists only inside the pass, and no step but the
first and the last touches the `GraphLowering`.

```mermaid
flowchart LR
    L1["GraphLowering"] -->|"Builder.build"| G1["SOG"]
    G1 -->|"Family.encode"| E["Encoding"]
    E -->|"Family.solve"| S["Solution"]
    S -->|"Family.read_back"| G2["SOG, solved"]
    G2 -->|"check_decisions"| G3["SOG, checked"]
    G3 -->|"apply_plan"| L2["GraphLowering, planned in place"]
```

| step | done by | what selects it |
|---|---|---|
| build | `Builder(hardware).build(lowering)`, which makes each node with `OpFactory(hardware).make(op)` | the hardware: one builder and one op factory per card |
| encode, solve, read back | `family_for(solver, hardware)` | the solver and the hardware |
| check | `check_decisions(graph, hardware)` | the hardware |
| apply | `apply_plan(graph, lowering)` | nothing: one free function, independent of the builder |

With two cards (`SPYRE_V1`, `SPYRE_V2`) and two solver families (CP-SAT through OR-Tools,
and SA) there are two builders and four ways to encode and solve. The SOG type is the
same in all of them.

### Entry point

There is no optimizer class. One function runs the five steps, and it has exactly the
signature of every pre-scheduling pass, so it goes in the pass list where
`_maybe_scratchpad_planning` is today:

```python
def plan_allocation(lowering: GraphLowering) -> None:
    hardware = HARDWARE[config.hardware]
    graph = Builder(hardware).build(lowering)
    optimize(graph, hardware, family_for(config.layout_solver, hardware),
             SolveSettings.from_config())   # raises InfeasiblePlan
    apply_plan(graph, lowering)
```

- `config` is torch-spyre's config module, as in every other pass, so it is not an
  argument.
- **Nothing is returned.** The pass changes the `GraphLowering` in place, as every
  other pass does. "Planned" means what the allocator leaves behind today: the inserted
  step ops, each op's work division, and each `FixedTiledLayout`'s `allocation` and
  `lx_view`.
- **`apply_plan(graph, lowering) -> None` is a free function with no state.** It does
  not know the builder, and the builder does not make it. Its result depends only on its
  two arguments: the solved graph and the `GraphLowering`. Its one effect is writing
  the plan into the `GraphLowering`, and it is the only writer of it.
  - It finds each node's IR op by the node's `name`, the op's buffer name, through the
    `GraphLowering`'s own lookup (`name_to_op` and the flat view of
    `graph.operations`). It keeps no map from the builder.
  - It first asserts that the `GraphLowering`'s leaf op names, in order, equal the
    graph's node names, so a graph built from another lowering, or one a pass changed
    since, is refused.
  - Tests call it on a hand-built graph and a small lowering, with no builder.
- `SolveSettings` is a dataclass holding the time limit, the workers and opt-in
  determinism.

**A solve with no plan.** The two ways a solve ends without a plan are different
things, and are handled differently:

- **Proven infeasible is an error.** Keeping every buffer in HBM is always a choice
  the model allows, so infeasibility never comes from LX capacity. It comes from a
  pinned decision that breaks a rule that holds wherever the data lives, such as a hint
  that splits a padded reduction. No plan, an all-HBM one included, can meet the
  constraints, so `optimize` raises `InfeasiblePlan` and the compile fails. The error
  names the reason and every op that carries a user hint (`spyre_hint(work_div=...)`):
  a conflict among user hints is a request the card cannot meet, and one among pins
  that passes set (`plan_sharded_hbm`, span floors) is a compiler bug.
- **Out of time before any plan is found: SA.** When CP-SAT ends `UNKNOWN`, with no
  plan and no proof, `optimize` solves the same graph with `SAFamily`, logs a warning
  that it did, and goes on. SA always returns a legal plan: it starts from a legal seed
  state and its packer spills what does not fit. Its domains come from the same rules,
  so an SA solve that finds no legal division for an op is the infeasible case and
  raises. Under `SolveSettings(deterministic=True)` the CP-SAT budget is deterministic
  time, so whether the fallback runs is deterministic too. A CP-SAT solve that ends
  `FEASIBLE` keeps its plan; that is not a fallback.
- **Either way the plan goes through `read_back`, `check_decisions` and `apply_plan`**
  like any other. In the test suites the fallback fails the test (see "Coverage of
  real graphs" under "Stages"), so CI never relies on it unnoticed.

There is no all-HBM plan (`plan_nothing`): it would either be unneeded, after a
timeout, or emit a program that breaks the rule the solve proved unmeetable. Today's
greedy re-plan in `scratchpad_planning` goes in Stage 9a.

### Alternative considered: planning directly on the `GraphLowering`

The alternative has no SOG. The encoder reads `graph.operations` and writes its decisions
onto the ops, as `ScratchpadAllocator` does today. This is the case for it, argued as its
advocate would, and then the reply.

**The case for it.**

1. **The SOG is a second IR, and second IRs drift.** Every fact the builder copies has its
   source of truth on the `GraphLowering`: reads and index expressions, layouts, loop
   membership, carry records, drain plans. Many passes run between stickification and
   planning (more than fifteen today), and they change often. `defer_work_division`,
   `apply_loop_carries` and `plan_sharded_hbm` all postdate the commit this plan was
   first written against, and each one would have needed a builder change. A builder that misses one plans a program that no longer exists,
   and nothing fails. Code that reads the `GraphLowering` sees each change for free.
2. **The SOG does not remove the hard half.** Every decision still has to land on the
   `GraphLowering`: inserted ops, `iteration_space_ownership`, `layout.allocation`,
   `layout.lx_view`, tilings that add ops after the solve. That is `_push_allocation`,
   `commit_divisions`, `commit_lx_views`, `apply_tilings` and `GraphEditor` today, and
   `apply_plan` must do all of it again from a different source, with a name lookup on every
   node. The direct approach writes each decision where codegen reads it.
3. **The rules are already written against `ComputedBuffer`.**
   `collect_work_division_constraints` runs sixteen functions over the op, and
   `indirect_forbidden_split_syms`, `overlapping_coordinate_extents` and the residency
   checks read the op too. Porting them to `OpNode` fields is a rewrite with parity risk
   in every one. "Each rule exists once" needs the duplicates deleted, not a new graph.
4. **It is a smaller plan.** The builder in Stage 2 disappears, and so does its test
   surface. Pinned decisions become attributes on ops, as `_spyre_deferred_work_division` is today.
5. **Stage 10 gets harder with a copy.** Once the solve picks sticks, port facts and
   read layouts depend on the solve's own choices. The SOG then has to re-derive what
   `propagate_layouts` computes, or call back into it.

**The reply.**

1. **The direct approach has an intermediate form too; it just has no name.**
   `CoreDivisionBuffer`, `LifetimeBoundBuffer`, `_DivisionMap`, `ResidencyEdge`,
   `TensorDep`, `DivisionConfig` and the SA relations are all built from the
   `GraphLowering` before each solve, inside a 5,900-line `allocator.py`, and each solver
   builds its own subset. An annealer cannot mutate a `GraphLowering` per move and a CP
   model cannot hold one, so some copy is unavoidable. The choice is one typed copy or
   several untyped ones.
2. **The `GraphLowering` stays untouched until a plan is checked.** `scratchpad_planning`
   depends today on a failed solve leaving the graph unchanged, so the greedy re-plan can
   run. With the SOG that holds by construction: only `apply_plan` writes.
3. **A solver-free check needs a plan it can read without the solver.** Decisions written
   onto ops are judged by whoever wrote them. Decisions on the SOG are judged the same way
   whichever family produced them, and tests build a graph by hand with no torch graph.
4. **Op state on the `GraphLowering` is untyped.** `iteration_space_ownership`,
   `_loop_carry_record`, `loop_member` and the deferred set are attributes added with
   `setattr`, and several helpers read `V.graph`. Two cards and two families reading
   that directly means four readers of an informal contract.

**What the plan takes from the alternative.** The drift risk in point 1 is real, so the
SOG is kept thin:

- The builder calls the helpers the passes call (`op_read_writes`,
  `device_coordinates`, `indirect_forbidden_split_syms`) and never re-implements them.
- A node keeps its op's buffer name, and `apply_plan` resolves by name. It first asserts
  that the `GraphLowering`'s op names and order are the graph's.
- Build, solve and apply run inside one pass, so no other pass can run in between.
- Stage 2 is the drift test: `check_decisions` runs over the plans today's allocator
  commits, and a fact the builder copied wrongly shows up as a report.
- A rule is ported only when its family needs it as data. Until then the builder may
  record the old function's result on the node as a split domain.

**Verdict.** Keep the SOG. Revisit if Stage 2 cannot reach zero reports without the
builder mirroring facts that no rule reads, because that is the sign the copy is carrying
the `GraphLowering`'s structure and not the plan's.

### Class diagrams

The classes fall into five groups, one diagram each. A class drawn without members
belongs to another group's diagram.

#### Graph

Op nodes are joined by data edges, which carry steps. The node list is in op order, which
replaces execution edges: `cuts` holds the positions in that order where the solve cut a
nest. Decision fields the builder has already set narrow the solve.

```mermaid
classDiagram
    direction TB

    class SpyreOptimizationGraph {
        +nodes: list~OpNode~
        +data_edges: list~DataEdge~
        +cuts: set~int~
        +add(node) OpNode
        +connect(out, in_port) DataEdge
        +step(node) int
        +lifetime(node) tuple
    }
    class DataEdge {
        <<dataclass>>
        +src: OutPort
        +dst: InPort
        +in_place: bool | None
        +steps: list~Step~
        +read_layout() FixedTiledLayout
        +read_view() PerCoreView | None
    }
    class OpNode
    class InPort
    class OutPort
    class Step

    SpyreOptimizationGraph o-- OpNode : nodes, in op order
    SpyreOptimizationGraph ..> DataEdge : data_edges, a derived list
    OutPort o-- DataEdge : edges
    InPort o-- DataEdge : edge
    DataEdge --> OutPort : src
    DataEdge --> InPort : dst
    DataEdge o-- Step : steps
```

**Edges belong to ports.** An in port holds the one edge that feeds it and an out port
holds the edges that leave it. `connect` sets both ends, then inserts the edge into
`graph.data_edges`, which is a reference list kept in topological order: by the
consumer's position in `nodes`, then by its port order. An encoder that walks edges
uses the list; a rule that asks about one operand uses the port. There is one edge
object either way.

**The graph has no hardware field.** The builder that made it knew the card, and the
family and the check are handed the same `Hardware`. The graph can be built, copied,
annealed and tested without one.

**A pin is a decision field the builder has already set.** Every decision is an
optional field on the node or edge it belongs to, such as `resident: bool | None = None`.
`None` means the solve decides it. When something decided it before the solve, the
builder sets it at construction, as in `resident=True`. There is no pin record, pin kind
or wrapper type.

- The encoder makes a constant for a field that is set and a variable for one that is
  `None`.
- `read_back` writes only the fields that are `None`, so it can never overwrite a pin.
- `check_decisions` judges the final values like any others; a pinned value that breaks
  a rule is reported as the rule it breaks.
- The encoder records in its provenance which fields arrived set, so a later
  explanation can tell pinned decisions from solved ones without the graph keeping
  that record.
- A value the encoder fixes during its own search, such as a greedy residency choice to
  cut the search, stays inside the family's model and is never written to the graph.

| decision field | owner | the builder sets it from |
|---|---|---|
| `stick` | node | graph-input arrival; until Stage 10d opens its class, every op's stick as `propagate_spyre_tensor_layouts` fixed it |
| `work_split` | compute node | `spyre_hint(work_div=...)`, `plan_sharded_hbm`, span floors, and any op divided before the solve |
| `tiling` | compute node | `for_each_tile` loops and span-overflow tiling |
| `resident`, `offset` | node or step | committed-mode replays; no user hint sets them today |
| `deferred_write` | compute node | `validated_drain_plans` |
| `in_place` | edge | `apply_loop_carries`, for a loop-carry update |
| `pinned` | step | `insert_restickify`: the step was already in the graph |

The non-stick dim order `reorder_nonstick_dims` gives a gather table or scatter
destination is not a decision in this plan, so it stays in the node's `layout` and has no
field of its own.

`spyre_hint` accepts `work_div`, `named_dims`, `expected_named_dims` and
`expected_reduction_dims` today, so `work_split` is the only decision a user pins
directly. The other rows record what another pass decided before the solve.

"LX deferred write" is read here as a value that stays in LX and is written to HBM once,
later: an output clone, a carry drained after its loop, a collective's staged operand.
The first implementation decides none of these in the solve. It carries the ones the
allocator plans today by setting `deferred_write`.

#### Nodes and ports

`OpNode` carries only what every node has. It is a dataclass, and it is abstract in the
sense that nothing instantiates it: every node in a graph is an instance of a concrete
subclass. Ports are fields of the concrete types, so a rule reads `matmul.x` and a type
checker knows it is there.

**The node types are not exhaustive.** The six concrete types below are the ones this
plan's rules need so far, not a closed set, and any of them may be subclassed again:

- a narrower op under a broad one, such as a top-k node under `ReductionNode` when its
  rules are ported;
- a card-specific variant, such as `MatmulNodeV2` (see "Hardware, builder and op
  factory").

So no code may assume it has seen every type:

- no exhaustive `match` over node classes and no `assert_never`;
- a rule selects the nodes it applies to by `restrictions(node)`, or by `isinstance`
  against the type whose fields it reads, so a subclass inherits every rule of its
  parent;
- the only list of classes is a card's tuple in the op factory, and it is ordered, not
  complete: an op no class matches is reported.

```python
@dataclass(eq=False, kw_only=True)
class OpNode:                               # never instantiated
    name: str                               # the op's buffer name in the GraphLowering
    layout: FixedTiledLayout | None
    loop_path: tuple[int, ...] = ()
    stick: int | None = None                # None: the solve decides
    resident: bool | None = None
    offset: int | None = None

@dataclass(eq=False, kw_only=True)
class InputNode(OpNode):
    out: OutPort

@dataclass(eq=False, kw_only=True)
class ComputeNode(OpNode):                  # never instantiated
    RESTRICTIONS: ClassVar[Restriction]
    axes: tuple[Axis, ...]
    out: OutPort
    writes_into: OpNode | None = None
    work_split: WorkSplit | None = None
    tiling: TileSpec | None = None
    deferred_write: OpNode | None = None

@dataclass(eq=False, kw_only=True)
class MatmulNode(ComputeNode):
    RESTRICTIONS = (Restriction.WHOLE_STICKS | Restriction.MATMUL_STICKS
                    | Restriction.PADDED_REDUCTION_UNSPLIT | Restriction.ENCODED_K_UNSPLIT)
    x: InPort
    y: InPort
    k: Axis
    n: Axis
```

- `eq=False` keeps identity hashing, so a node can key a dict (`AnnealModel.domains`).
- `kw_only=True` lets a subclass add required fields after the base's defaults.
- The node dataclasses are not frozen, because `read_back` writes decisions onto them.
  `RESTRICTIONS` is a class attribute, so it is the same for every node of a type and
  no instance can change it.
- `TileSpec` is today's dataclass from `scratchpad/plan_solver.py`, moved into the graph
  layer.

```mermaid
classDiagram
    direction TB

    class OpNode {
        <<abstract dataclass>>
        +name: str
        +layout: FixedTiledLayout | None
        +loop_path: tuple~int~
        +stick: int | None
        +resident: bool | None
        +offset: int | None
        +in_ports() tuple~InPort~
    }
    class InputNode {
        +out: OutPort
    }
    class ComputeNode {
        <<abstract dataclass>>
        +RESTRICTIONS: Restriction$
        +axes: tuple~Axis~
        +out: OutPort
        +writes_into: OpNode | None
        +work_split: WorkSplit | None
        +tiling: TileSpec | None
        +deferred_write: OpNode | None
        +padded_reductions() list
        +whole_stick_factors(axis) tuple
        +broadcast_dims(port) list
        +same_index_read(port) bool
        +footprint(splits, tiling) int
    }
    class PointwiseNode {
        +inputs: tuple~InPort~
    }
    class MatmulNode {
        +x: InPort
        +y: InPort
        +k: Axis
        +n: Axis
    }
    class ReductionNode {
        +src: InPort
    }
    class GatherNode {
        +table: InPort
        +index: InPort
    }
    class ScatterNode {
        +dest: InPort
        +index: InPort
        +values: InPort
    }
    class InPort {
        <<dataclass>>
        +name: str
        +node: OpNode
        +operand: int
        +index: sympy.Expr
        +axis_map: dict~Axis, int~
        +facts: PortFact
        +edge: DataEdge | None
    }
    class OutPort {
        <<dataclass>>
        +node: OpNode
        +axis_map: dict~Axis, int~
        +facts: PortFact
        +edges: list~DataEdge~
    }
    class PortFact {
        <<Flag>>
        NONE
        QFP8WT
        STAGGERED_EA
        OVERLAPPING_READ
        DIRECT_READ_SOURCE
    }
    class FixedTiledLayout {
        +size: list
        +stride: list
        +device_layout: SpyreTensorLayout
    }
    class DataEdge

    OpNode <|-- InputNode
    OpNode <|-- ComputeNode
    ComputeNode <|-- PointwiseNode
    ComputeNode <|-- MatmulNode
    ComputeNode <|-- ReductionNode
    ComputeNode <|-- GatherNode
    ComputeNode <|-- ScatterNode
    OpNode o-- FixedTiledLayout : layout
    InputNode *-- OutPort : out
    ComputeNode *-- OutPort : out
    ComputeNode *-- InPort : its named in ports
    OutPort o-- DataEdge : edges
    InPort o-- DataEdge : edge
    InPort ..> PortFact : derived by the builder
    OutPort ..> PortFact : derived by the builder
```

**Which nodes lack inputs or an output.**

- An `InputNode` has no in ports and does not run.
- A loop-carry update has no buffer of its own. After `apply_loop_carries` its layout is
  a `MutationLayoutSHOULDREMOVE` that points at the carry's storage, and every reader
  reads the storage. Its node has `layout = None` and `writes_into` set to the storage's
  node. Its out port still describes the write (the axis map), but it has no edges. The
  builder sets `in_place = True` on its edge into the storage, and placement gives it
  the storage's offset.
- A `LoopNode` is not a node. The builder walks the flat view of `graph.operations` that
  the passes get (`OpsView`), and each body op's node records its `loop_path`.

So no port is common to every node, and `OpNode` declares none. `in_ports()` returns a
node's in ports in operand order for code that walks every operand; it is derived from
the concrete type's fields, and an `InputNode` returns none.

**The layout belongs to the node.** In Inductor an op in `graph.operations` is its own
output buffer: a `ComputedBuffer` has one `layout`. Stickification replaces a pointwise
add's `FixedLayout` with a `FixedTiledLayout`, which is a `FixedLayout` subclass that
adds the `SpyreTensorLayout` (`device_layout`). So yes, a pointwise add is assigned a
`FixedTiledLayout`, and the node holds the same object. `split_multi_ops` runs before
stickification, so one layout per op holds for every op the solve models. An in port has
no layout of its own: `edge.read_layout()` is the last step's layout, or the producer's
when the edge has no steps (see "Steps").

**The concrete types named here.** A subclass adds its ports and only the fields its
restrictions read.

- `MatmulNode.k` and `.n` are the contraction axis and the output-column axis that
  `MATMUL_STICKS` reads (port `x` stuck on K, port `y` and the out port on N). The
  builder finds them once from the reads' index symbols, as `_matmul_layouts` does today
  with `find_reduction_var` and `find_matmul_generated_var`, including the `M = 1` and
  `N = 1` cases where one symbol simplifies away. Ports `x` and `y` bind to operands 0
  and 1 (`identify_matmul_inputs` confirms the positional order).
- `GatherNode` is an indirect read: `table` reads the shared value table and `index` the
  indices. `ScatterNode` is an indirect write: `dest` reads the destination, `index` the
  indices and `values` the source. They are two types so that a gather has no `values`
  port to leave unbound and no rule tests a flag to learn which ports exist. Every core
  reads the table or destination at one base address, so `INDIRECT_ACCESS` keeps its
  data dims unsplit; only the index-entry dims carry the op's parallelism.
- `PointwiseNode.inputs` is a tuple, because a pointwise op's operand count varies.

**Ports.** An in port records how its operand is read: the operand index it is bound to,
the read's index expression and its axis-to-dim map. The out port records the write's
map. The builder works these out once, so a rule reads `node.x` instead of searching the
reads. Both are dataclasses with no shared base, and they are not frozen: `graph.add`
sets each port's `node`, and `connect` attaches the edges.

A port also carries `facts`, a `PortFact` flag set the builder derives once, masked by
the hardware's `facts`, so a card that lacks a format never derives its fact. A fact
describes the tensor or the read behind one operand, not the op. A rule keyed on a fact
therefore applies to every op that touches that tensor, through the port that carries
it, and the port's axis map turns the tensor dims it names into the op's loop axes.
`QFP8WT` on a weight restricts both the op that writes it (its out port) and the matmul
that reads it (port `y`), and no node type mentions QFP8WT.

#### Hardware, builder and op factory

A `Hardware` is one accelerator card: everything about the card that the plan depends
on. It is what earlier drafts called the target. It is plain data: sizes, formats,
rules, steps, optimizations and a cost model.

The builder turns a `GraphLowering` into a SOG for one card. It owns an `OpFactory`
parameterized by that card, and every node it makes comes from the factory, so the
right node classes are produced for the card.

```mermaid
classDiagram
    direction TB

    class Hardware {
        <<frozen dataclass>>
        +name: str
        +cores: int
        +lx_bytes: int
        +alignment: int
        +stick_bytes: int
        +facts: PortFact
        +rules: Rule
        +steps: frozenset~type[Step]~
        +optimizations: Optimization
        +cost_model: Callable~SOG, sympy.Expr~
    }
    class Builder {
        +hardware: Hardware
        +ops: OpFactory
        +build(lowering) SpyreOptimizationGraph
    }
    class OpFactory {
        +hardware: Hardware
        +classes: tuple~type~
        +make(op) OpNode
    }
    class Rule {
        <<Flag>>
    }
    class Optimization {
        <<Flag>>
    }
    class PortFact {
        <<Flag>>
    }
    class OpNode
    class SpyreOptimizationGraph
    class GraphLowering

    Builder --> Hardware : made for
    Builder *-- OpFactory : ops
    Builder ..> GraphLowering : reads
    Builder ..> SpyreOptimizationGraph : makes
    OpFactory --> Hardware : parameterized by
    OpFactory ..> OpNode : makes the card's class for each IR op
    Hardware ..> Rule
    Hardware ..> Optimization
    Hardware ..> PortFact : the formats it has
```

**From an IR op straight to a node type.** There is no op-kind enum between the two.
Each node class says which IR ops it represents and how to read one:

- `matches(op)` is a classmethod that tests an IR op with the predicates codegen uses.
  `MatmulNode.matches` tests for a reduction in `MATMUL_REDUCTION_OPS`,
  `GatherNode.matches` for an indirect read, `InputNode.matches` for an `InputBuffer`,
  and so on.
- `from_ir(op, factory)` is a classmethod that builds the node from the op: its axes,
  layout and ports, with each port's facts masked by `factory.hardware.facts`. A
  subclass reuses its parent's unless it adds a field.

The factory holds the card's classes as a tuple, most specific first, and makes the
first one that matches:

```python
SHARED_NODE_CLASSES = (InputNode, GatherNode, ScatterNode, MatmulNode,
                       ReductionNode, PointwiseNode)

# Illustration only: a V2 matmul that may split an encoded K.
@dataclass(eq=False, kw_only=True)
class MatmulNodeV2(MatmulNode):
    RESTRICTIONS = MatmulNode.RESTRICTIONS & ~Restriction.ENCODED_K_UNSPLIT

NODE_CLASSES = {
    "spyre_v1": SHARED_NODE_CLASSES,
    "spyre_v2": replace_class(SHARED_NODE_CLASSES, MatmulNode, MatmulNodeV2),
}

class OpFactory:
    def __init__(self, hardware: Hardware):
        self.hardware = hardware
        self.classes = NODE_CLASSES[hardware.name]

    def make(self, op: ir.Operation) -> OpNode:
        for cls in self.classes:
            if cls.matches(op):
                return cls.from_ir(op, self)
        raise UnsupportedOp(op)
```

- **Order is the tie-break.** In Inductor's IR a matmul is a `Reduction` and a gather is
  a `Pointwise`, so `ReductionNode.matches` and `PointwiseNode.matches` are broad and
  come last. The tuple order is the one place that says so. An op no class matches is
  reported, not silently made a pointwise node.
- **A card-specific class subclasses the shared one and takes its place.**
  `replace_class` swaps `MatmulNode` for `MatmulNodeV2` at the same position, so the
  order is unchanged. `MatmulNodeV2` inherits `matches` and `from_ir`, and every rule,
  port name and field that works on a matmul works on it. A module test asserts that
  each card's tuple is the shared tuple with some classes replaced by subclasses.
- **A card-specific class may differ in restrictions or in fields.** It overrides
  `RESTRICTIONS` when the card lifts or adds one. It adds a field, and overrides
  `from_ir` to fill it, when a restriction only that card has reads data the shared
  class does not carry.
- **Restrictions are read through one function.** The encoder and `check_decisions`
  call `restrictions(node)`, which today returns `type(node).RESTRICTIONS`. There is no
  per-card waiver table: a card that differs says so in its own class. Nothing else
  reads `RESTRICTIONS`, so the bridge below changes only this function.
- **Whether V1 and V2 classes are needed is open.** The first implementation has only
  `spyre_v1`, which uses the shared classes, so no card-specific class exists yet. The
  factory is the place one goes when a second card's op differs.

**Subclass per card, or a bridge.** Both work. The bridge is the approach for more than
one card; a subclass is enough while there is one.

- **Subclass per card** (above). A card that changes an op gets a subclass of it, such
  as `MatmulNodeV2`. It is the simpler choice while few ops differ: no extra object, and
  the class says everything about the node. Its cost is one class per op per card that
  differs, so it grows as cards × changed ops.
- **Bridge.** The node types stay the same on every card. Each node holds a reference
  to a frozen card-side object for its type, `node.card: OpCard`, that the factory picks
  from the hardware, for example `SPYRE_V2_MATMUL`. The `OpCard` holds `RESTRICTIONS`
  and any card-dependent behaviour (`whole_stick_factors`, `footprint`), and
  `restrictions(node)` returns `node.card.RESTRICTIONS`. A card is then one set of
  `OpCard` values, and the node hierarchy never grows with cards.
- **When to switch.** Start with the shared classes and no card-specific subclass, since
  only `spyre_v1` is built. Move to the bridge when a second card is added: the
  subclasses would otherwise grow as cards × changed ops and repeat each other. Either way the node's ports and IR-derived
  fields stay on the node type, and only what varies by card moves.
- **What makes the switch cheap.** The factory is the only constructor and
  `restrictions(node)` the only reader of `RESTRICTIONS`, so the switch touches the
  factory, that function and the card-dependent methods, and no rule.
- **The factory is the only constructor.** The builder never calls a node class
  directly, so a node's class always matches the card its graph was built for. A test
  that builds a graph by hand, with no IR, constructs node classes directly and passes
  no factory.

The rest of a card is data. A second card that shares most of the first card's rules is
derived from it, so the shared part is defined once and the differences are visible in
one place:

```python
SPYRE_V1 = Hardware(name="spyre_v1", cores=SPYRE_CORES, lx_bytes=SPYRE_LX_BYTES,
                    alignment=SPYRE_ALIGNMENT, stick_bytes=SPYRE_STICK_BYTES,
                    facts=~PortFact.NONE, rules=~Rule.NONE,
                    steps=frozenset({CopyOut, Restickify, Relayout}),
                    optimizations=~Optimization.NONE, cost_model=spyre_v1_cost)

# Illustration only: a card that can transpose. Its matmul class is MatmulNodeV2.
SPYRE_V2 = replace(SPYRE_V1, name="spyre_v2",
                   steps=SPYRE_V1.steps | {Transpose})

HARDWARE = {h.name: h for h in (SPYRE_V1, SPYRE_V2)}
```

- **Chosen from config.** `config.hardware` names an entry in `HARDWARE`, so the card is
  in the FX graph cache key and never comes from the environment at solve time.
- **The builder masks facts by card.** It masks the port facts it derives with
  `hardware.facts`, so a card that lacks a format never derives its fact.
- **One `Hardware` per compile, passed explicitly.** `plan_allocation` hands the same
  value to the builder, the family and `check_decisions`. Nothing else looks one up, so
  the solve and the check cannot see different cards.
- **The cost model is one sympy expression.** The field is typed
  `cost_model: Callable[[SpyreOptimizationGraph], sympy.Expr]`: a plain callable, here
  the function `spyre_v1_cost`. `hardware.cost_model(graph)` returns a single
  `sympy.Expr` over named decision symbols, and that expression is the whole
  interface: there is no cost-model class and no per-term methods for a family to call.
  Spill traffic, copy-out traffic, relayout charges and the core-count tie-break are
  terms inside it, built by helpers private to the cost function. Every family encodes
  that one expression (CP-SAT through `cpsat_expr_printer`, SA through its compiled
  score), so the families cannot price a plan differently.
- **A new card is one `Hardware` value and one `NODE_CLASSES` row**, plus a cost function
  if its numbers differ and a node subclass for each op that differs.
- **Steps follow the node pattern.** A card whose step footprints or constants differ
  gets them the same way a card's op does (see "Steps").

#### Steps

A data edge carries the steps that turn the producer's layout into the one the consumer
reads. Their order is a decision, not a property of the step kinds (see "Step order"). Because the layout belongs to the node that writes it, the
only way a consumer can read a layout other than its producer's is a step on the edge,
so every step records the layout it writes.

A step writes two things, and it records both:

- **`layout`**, the `FixedTiledLayout` the step writes: the host size and stride and the
  `SpyreTensorLayout`. A restickify changes its stick; a transpose would change its dim
  order. It is made with `unallocated_copy`, so it shares no allocation with the
  producer's.
- **`view`**, the `PerCoreView` the step writes: which core owns which slice. A relayout
  changes only this, as an `LXRelayoutPlan` goes from `source_view` to
  `destination_view` today.

A node's own view is the one its `work_split` gives. Today that view is
`FixedTiledLayout.lx_view`; the SOG keeps it in a separate field so that nothing writes
the `GraphLowering`'s layout objects before `apply_plan`, which sets `lx_view` from it.

An edge's read layout and read view are the last step's, or the producer's when the
edge has no steps. The consumer's in-port facts are derived from that read layout, so a
step that changes the layout changes them.

A step that changes nothing is not a step: each step class changes exactly what its
`CHANGES` names and keeps the rest of its input, and `check_decisions` checks that. Each
step also has its own footprint, residency and offset, so placement treats it like a
node. `apply_plan` lowers a step to an op whose layout is the step's `layout`, as
`insert_restickify` gives the restickify op it inserts its own `FixedTiledLayout`
today.

**A step kind is a class.** `Step` is an abstract dataclass with the fields every step
has. Each kind is a subclass that adds its own fields and declares its metadata as
class attributes, and `output(layout, view)` is a method each kind implements: it gives
the layout and view the step writes from the ones it reads. There is no step-kind enum
and no table of kinds.

```python
@dataclass(eq=False, kw_only=True)
class Step:                                   # never instantiated
    CHOSEN: ClassVar[bool]                    # chosen by the solve, or forced
    LOCATIONS: ClassVar[frozenset[Memory]]    # where it may live: LX, HBM
    CHANGES: ClassVar[frozenset[str]]         # what it changes: "layout", "view", "memory"
    resident: bool | None = None
    offset: int | None = None
    footprint: int
    pinned: bool = False
    position: int | None = None               # place on its edge; None: the solve decides
    layout: FixedTiledLayout | None = None    # None: kept from the input
    view: PerCoreView | None = None           # None: kept from the input

    def accepts(self, layout, view, memory) -> bool: ...   # may it read this input?
    def output(self, layout, view) -> tuple[FixedTiledLayout, PerCoreView | None]: ...

@dataclass(eq=False, kw_only=True)
class Relayout(Step):
    CHOSEN = True
    LOCATIONS = frozenset({Memory.LX, Memory.HBM})
    CHANGES = frozenset({"view"})
    reduction_split: int | None = None        # lets a completed-reduction route read
                                              # only the last core of each K group
```

```mermaid
classDiagram
    direction LR

    class Step {
        <<abstract dataclass>>
        +CHOSEN: bool$
        +LOCATIONS: frozenset~Memory~$
        +CHANGES: frozenset~str~$
        +resident: bool | None
        +offset: int | None
        +footprint: int
        +pinned: bool
        +position: int | None
        +layout: FixedTiledLayout | None
        +view: PerCoreView | None
        +accepts(layout, view, memory) bool
        +output(layout, view) tuple
    }
    class CopyOut
    class Restickify
    class Relayout {
        +reduction_split: int | None
    }
    class Transpose {
        <<future work>>
        +permutation: tuple~int~
    }
    class DataEdge
    class FixedTiledLayout
    class PerCoreView

    Step <|-- CopyOut
    Step <|-- Restickify
    Step <|-- Relayout
    Step <|-- Transpose
    DataEdge o-- Step : steps
    Step o-- FixedTiledLayout : layout it writes
    Step o-- PerCoreView : view it writes
```

| class | `CHOSEN` | `LOCATIONS` | `CHANGES` | `accepts` | own fields |
|---|---|---|---|---|---|
| `CopyOut` | no: forced at a cut | HBM | where the data lives | any input | none |
| `Restickify` | no: forced where the read stick differs | LX or HBM | `layout`: the stick, and the view it implies | not a core-sliced resident input (the cross-frame hazard) | none |
| `Relayout` | yes | LX or HBM | `view` | a resident input only | `reduction_split` |
| `Transpose` | yes | LX | `layout`: the device dim order | a resident input only | `permutation` |

A field the step keeps is `None` on the step and read from its input. A step with
`pinned` set was in the graph before the solve; the solve keeps it. Through Stage 10c
every restickify is pinned, so its `layout` is the one `insert_restickify` gave the op.
From Stage 10d a restickify's `layout` follows from the consumer's stick, which the solve
chooses.

**Step order is solved.** No step kind has a fixed place on an edge. Which order is best
depends on the graph: a relayout before a restickify reshuffles fewer bytes when the
stick change widens the tensor, and after it when the stick change narrows it; a
copy-out before a relayout moves data to HBM that a relayout could have kept in LX.

- `position` is a decision field like the others: `None` for the solve to decide, set
  by the builder for a pinned step.
- Legality comes from the steps themselves, not from a fixed order: walking an edge's
  steps by `position`, each step's `accepts` must hold for the layout, view and memory
  the previous one wrote. `check_decisions` walks every edge this way.
- An edge carries at most a few steps, so a family encodes the order as a table of the
  legal permutations per edge, priced by the cost expression like any other choice.
- The cross-frame hazard (a restickify may not read a core-sliced resident source) is
  `Restickify.accepts`, so it is an order constraint rather than a separate rule.
- **Parity.** Until Stage 10c the builder sets every `position` to today's order
  (copy-out, restickify, relayout), so plans stay comparable. Stage 10c leaves `position`
  as `None`, and Stage 10d the stick.

- **The step classes are not exhaustive either.** A new kind of data movement is a new
  subclass with its own metadata; nothing matches over the step classes exhaustively.
- **A card offers step classes, not enum values.** `hardware.steps` is a frozenset of
  step classes, and a family's `STEPS` names the classes it can encode. A card whose
  step differs in footprint or constants follows the node pattern: a subclass now, the
  bridge once there is more than one card.

`Transpose` is listed only to show where it would go: a step that permutes the device
dims of a resident tile, priced like a relayout. It is not built in this plan (see
"Future work").

#### Families

A family is one object that encodes, solves and reads back. The pipeline's encoder and
solver are its `encode` and `solve` methods, and its `read_back` gives the solved SOG;
there is no separate encoder or backend, and the models share only the `Encoding`
protocol. `family_for(solver, hardware)`
makes one for a card, so two cards and two solvers give four families from two classes.
Each family encodes into its own model, and every model is an `Encoding`.

- **`Encoding` is a protocol.** It names only what every model records and what
  `optimize` and `check_decisions` read: the provenance (which rule or pinned field
  each constraint came from), the table entries each rule pruned, the symbols the cost
  expression is encoded over, the boxes to place and the LX capacity. It has no
  implementation, and nothing outside a family looks past it.
- **`OrToolsModel` implements it for OR-Tools.** It holds the CP-SAT `CpModel` (the SAT
  model) with the variables and literals the encoder made, keyed by symbol name.
- **`AnnealModel` implements it for SA.** It is a port of today's `SaCoOptimizingSolver`
  state, because an annealer moves through divisions and a placement order rather than
  through solver variables.
- **A family's `solve` takes its own model type.** `OrToolsFamily.solve` takes an
  `OrToolsModel`; there is no union of model types to narrow.

`CpmpyFamily`, with a `CpmpyModel`, is future work, not part of this plan.

```mermaid
classDiagram
    direction TB

    class Family {
        <<protocol>>
        +ENCODES: Restriction$
        +RULES: Rule$
        +STEPS: frozenset~type[Step]~$
        +OPTIMIZATIONS: Optimization$
        +hardware: Hardware
        +encode(graph) Encoding
        +solve(encoding, settings) Solution
        +read_back(solution, graph)
    }
    class OrToolsFamily {
        +placement: no_overlap | pack
        +post(subject, rule, expr, when)
        +symbol(name, variable)
    }
    class SAFamily {
        +seed: int
        +score(state) int
    }
    class CpmpyFamily {
        <<future work>>
    }
    class Encoding {
        <<protocol>>
        +provenance: list
        +pruned: list
        +symbols: dict
        +boxes: list~PlacementBox~
        +capacity: int
    }
    class OrToolsModel {
        <<dataclass>>
        +model: CpModel
        +variables: dict~str, IntVar~
    }
    class AnnealModel {
        <<dataclass>>
        +domains: dict~OpNode, DivisionSource~
        +relations: dict~DataEdge, EdgeRelation~
        +order: list~PlacementBox~
    }
    class SpyreOptimizationGraph

    Family <|.. OrToolsFamily
    Family <|.. SAFamily
    Family <|.. CpmpyFamily
    Family ..> Encoding : encode returns
    Encoding <|.. OrToolsModel
    Encoding <|.. AnnealModel
    OrToolsFamily ..> OrToolsModel : encode, solve
    SAFamily ..> AnnealModel : encode, solve
    Family ..> SpyreOptimizationGraph : read_back decodes a plan
```

### `optimize`

```mermaid
sequenceDiagram
    participant P as plan_allocation
    participant G as SpyreOptimizationGraph
    participant F as Family
    participant C as hardware.cost_model
    participant IR as GraphLowering

    P->>G: Builder(hardware).build(lowering): nodes through OpFactory(hardware), edges, pinned fields
    P->>F: encode(graph), family from config and hardware
    F->>F: op level: table, residency rules, sticks, each node's flags
    F->>F: edge and op-op level: restickify, relayout, copy-out, cuts, in-place overwrite
    F->>F: graph level: record the boxes to place
    F->>C: hardware.cost_model(graph)
    C-->>F: one sympy expression over named symbols
    F->>F: encode the objective by symbol name
    F-->>P: encoding
    P->>F: solve(encoding, settings)
    F->>F: solve and place (natively or by packing)
    F-->>P: solution: status, objective, offsets
    alt proven infeasible
        P->>P: raise InfeasiblePlan naming the ops with user hints
    else out of time, no plan
        P->>F: warn, then solve the same graph with SAFamily
    end
    P->>F: read_back(solution, graph)
    F->>G: decode splits, layouts, residency, offsets, steps, cuts, in-place overwrite
    P->>P: check_decisions(graph, hardware): every rule, no solver
    P->>IR: apply_plan(graph, lowering): in place, insert steps by position, divisions, offsets
```

### Restrictions

Four flag sets name the rules and choices. A `Restriction` names what is special about an
op kind, a `PortFact` what is special about one operand, a `Rule` what is special about
a card, and an `Optimization` a decision axis the solve may use:

```python
class Restriction(Flag):
    NONE = 0
    WHOLE_STICKS = auto()              # a stuck axis splits in whole sticks
    PADDED_REDUCTION_UNSPLIT = auto()  # a padded reduction stays on one core while stuck
    MATMUL_STICKS = auto()             # port x stuck on K, port y on N, the output on N
    POINTWISE_STICKS = auto()          # inputs that index the output's stick axis stick on it;
                                       # broadcast dims are exempt
    INDIRECT_ACCESS = auto()           # a gather table's or scatter destination's data dims stay
                                       # unsplit; so does an entry dim whose last index stick is
                                       # partial
    ENCODED_K_UNSPLIT = auto()         # K stays unsplit when a port is QFP8WT or STAGGERED_EA

class PortFact(Flag):
    NONE = 0
    QFP8WT = auto()              # the tensor is QFP8WT (a 2x64 stick)
    STAGGERED_EA = auto()        # FP32_TO_DL16 or DL16_TO_FP32: elements reordered in a stick
    OVERLAPPING_READ = auto()    # the read overlaps itself, as in x.unfold
    DIRECT_READ_SOURCE = auto()  # a staged copy whose read may later go straight to a graph input

class Rule(Flag):
    NONE = 0
    ONE_REDUCTION_SPLIT = auto()        # at most one reduction axis is split
    TILES_OFF_STICK = auto()            # tiles are on output axes, never the stick dim
    RESIDENT_TILE_UNREDUCED = auto()    # a copied-out tile that stays resident has no
                                        # reduction split
    COPY_OUT_IN_HBM = auto()            # a copy-out lives in HBM

class Optimization(Flag):
    NONE = 0
    CORE_SPLIT = auto()      # work division across cores
    LX_RESIDENCY = auto()    # keeping a buffer in LX
    IN_PLACE = auto()        # in-place overwrite
    PREFETCH = auto()        # LX prefetch of a graph input
    COARSE_TILING = auto()   # coarse tiles and their nests
```

Each shared node type's `RESTRICTIONS`, and the fields they read. The list grows as
rules are ported: an op whose rules differ gets its own subclass then.

| node type | restrictions | fields the restrictions read |
|---|---|---|
| `PointwiseNode` | `WHOLE_STICKS \| POINTWISE_STICKS` | ports' axis maps |
| `MatmulNode` | `WHOLE_STICKS \| MATMUL_STICKS \| PADDED_REDUCTION_UNSPLIT \| ENCODED_K_UNSPLIT` | `k`, `n`, ports' facts |
| `ReductionNode` | `WHOLE_STICKS \| PADDED_REDUCTION_UNSPLIT` | padded reductions |
| `GatherNode` | `WHOLE_STICKS \| INDIRECT_ACCESS` | ports `table` and `index` |
| `ScatterNode` | `WHOLE_STICKS \| INDIRECT_ACCESS` | ports `dest` and `index` |

An `InputNode` is not a `ComputeNode` and has no restrictions.

- **Flags are a class attribute of the node type.** No node instance holds
  restrictions, so two matmuls in one graph cannot disagree. The encoder and
  `check_decisions` read them through `restrictions(node)`. A card whose op has other
  flags has its own class, made by its op factory (or, with the bridge, its own
  `OpCard`). A test changes flags the same way: it defines a
  subclass and builds through a factory whose table maps the kind to it, so `encode` and
  `check_decisions` take no override argument.
- **A flag only names a rule.** Two functions turn a flag into data from the node's
  facts and the fields its node type adds:
  - `splits_while_stuck(node, flag)` gives split domains that apply while something is
    stuck;
  - `stick_tables(node, flag)` gives tables of legal sticks.

  Each family's `encode` encodes that data, and `check_decisions` evaluates it.
- **Port facts trigger rules a node type cannot.** A rule keyed only on a fact is an
  always-on rule over every port that carries it:
  - `QFP8WT`: the dims indexing the second stick coordinate and the batch dims stay
    unsplit;
  - `OVERLAPPING_READ`: the window variable splits so no core sweeps an overlap;
  - `DIRECT_READ_SOURCE`: the source's stick dim splits in whole sticks.

  An op flag can also require a fact. `ENCODED_K_UNSPLIT` keeps a matmul's K unsplit
  only when one of its ports is `QFP8WT` or `STAGGERED_EA`.
- **An optimization that is off gets no variables.** The encoder creates none for an
  axis outside `hardware.optimizations` (narrowed further by config, as coarse
  tiling is today), and `check_decisions` rejects a plan that uses it anyway.
- **Coverage is checked at config time.** `coverage(family, hardware)` reports every
  restriction (across the node classes the card's op factory makes), rule, step class
  and optimization the card uses that the family's `ENCODES`, `RULES`, `STEPS` or
  `OPTIMIZATIONS` lacks. Tests run over every (family, hardware) pair, and a gap is an
  explicit skip.
- **A new flag needs three things:** its data (a new field on the node types it applies
  to, if the existing ones don't hold it), an encoding in each family that serves a card
  using it, and a check. Cards without the flag never see it: their classes do not
  carry it.

**Always-on rules** hold on every card, so they are not flags. The `ALWAYS` list names
the check functions; the encoder always applies them and `check_decisions` always checks
them, with sizes read from the `Hardware` they are given:

- the split divides the axis;
- the core budget (`hardware.cores`) holds;
- the residency rules hold;
- a restickify appears only where the read stick differs;
- each step changes only what its kind changes, and the consumer reads the edge's read
  layout and read view;
- pinned fields keep their values, and pinned steps stay;
- in-place conditions hold;
- the rules each port fact names hold;
- tiles line up inside a nest;
- resident boxes fit LX (`hardware.lx_bytes`) and never overlap.

The four `Rule` flags describe this hardware rather than arithmetic, so another card may
drop them. Which rules belong in `Rule` and which in `ALWAYS` is provisional and is
confirmed in Stage 2.

Data edges carry no restrictions.

### Decisions

| topic | decision |
|---|---|
| Entry point | `plan_allocation(lowering: GraphLowering) -> None`, a pre-scheduling pass with the usual signature. It builds the SOG, solves, checks and applies in place. Only the builder reads the `GraphLowering`, and only `apply_plan(graph, lowering)`, a free function independent of the builder, writes it. Planning directly on the `GraphLowering` was considered and rejected; see "Alternative considered". |
| Hardware | One frozen `Hardware` per accelerator card: sizes, formats, rules, steps, optimizations, cost model. Chosen from config, so it is in the FX graph cache key. It is passed to the builder, the family and the check, and the graph does not hold it. A card that shares rules with another is derived from it with `dataclasses.replace` and flag arithmetic. Different cards in one program are future work. |
| Builder and op factory | `Builder(hardware)` reads the `GraphLowering` and returns the SOG. It makes each node with `OpFactory(hardware).make(op)`, which goes straight from the IR op to a node class: it tries the card's classes, most specific first, and makes the first whose `matches(op)` holds through its `from_ir`. There is no op-kind enum. A card-specific class (a V2 matmul, say) subclasses the shared one and takes its place in the card's tuple. The first implementation has one card and only the shared classes. |
| Node types | `OpNode` is an abstract dataclass with the fields every node has. `InputNode` and the abstract `ComputeNode` derive from it, and concrete dataclasses derive from `ComputeNode`, adding its ports and only the fields its restrictions read (`MatmulNode.k` and `.n`). A gather and a scatter are separate types. The set of types is open: a narrower op or a card-specific variant is a further subclass, and no code matches over the classes exhaustively. A type's restrictions are its `RESTRICTIONS` class attribute. A card whose op differs gets a subclass, chosen by its op factory, so every class a card uses is visible in one table row. |
| Class count | Plain data is a dataclass. Node types and step kinds are subclasses, because each has its own fields and class-level metadata; neither set is exhaustive. Something that carries only constants, such as a port fact or a rule, is a flag. Only the families carry behaviour beyond a step's `output`. |
| Graph inputs | `InputNode`s with an out port and no in ports. How an input arrives is its `stick`, set by the builder. |
| Ports | Every operand a node reads is an `InPort` and its output an `OutPort`, both dataclasses, held as typed fields of the concrete node type (`matmul.x`, `gather.table`). `OpNode` declares no ports, because an input has no in ports and a loop-carry update writes into another node's storage. A port owns its edges: a data edge runs from an out port to an in port, and `graph.data_edges` is a reference list of the same edges in topological order. Rules name ports, never operand indices. |
| Port facts | A `PortFact` set on each port, derived once by the builder and masked by the hardware's `facts`. Out-port facts come from the layout's element arrangement. In-port facts come from the edge's read layout, so a step that changes the layout changes them, and from the read itself (overlap, direct-read provenance). Rules keyed on a tensor property live here, not on node types. |
| Layout | One `FixedTiledLayout` per node, on the node, as a `ComputedBuffer` holds it today, carrying its `SpyreTensorLayout`. A loop-carry update has none and names the storage it writes into. An in port holds no layout of its own: what a consumer needs is a restriction over its ports, and a mismatch is a step on the edge. Each step records the `FixedTiledLayout` and `PerCoreView` it writes, so an edge's read layout is its last step's. |
| Memory | No `Buffer` class. Nodes and steps carry their own footprint, residency and offset, and placement works over both. |
| Who applies rules | The family's `encode`, at op, edge, op-op and graph level. There is no separate lookup or strategy object. |
| Residency rules | Always on, applied while the table is built. A division is banned together with residency rather than removed. |
| Work division | Enumerated eagerly, as today, and pruned by the rules that hold unconditionally. Conditional rules are posted under their stick literal. |
| Op order | The node list is in op order; there are no execution edges. `graph.cuts` holds the positions where the solve cut a nest. |
| Cuts | Derived wherever adjacent ops' tiles don't match. Two ops share a nest only if every data edge between them lines up tile by tile. A nest is the run of ops between two cuts, not an object. |
| Copy-out | Forced when a cut lies between a data edge's ends. Its buffer lives in HBM, filled tile by tile, and is never placed in LX. There is one per producer, shared by every reader outside the nest, and its traffic is priced by the cost model. |
| Restickify | A step, forced where the read stick differs, so it needs no elision. A restickify inserted before the graph is built is a pinned step. |
| Relayout | A chosen step, keyed by the producer's reduction split as well as the two layouts, so a completed-reduction route can read only the last core of each K group. Only from a resident source: a spilled producer reloads from HBM in the consumer's configuration. Inside a tile it is priced per tile times the trip count. Never across a cut. |
| In-place overwrite | A variable on the edge: the consumer's output overwrites the producer's storage in LX. Allowed only when the read pattern is safe, with adjacent lifetimes, both resident, same layout and footprint, and at most one per op. The pair shares one offset. Safety is a property of the memory read pattern, not of the op kind. The first implementation keeps today's eligibility (`get_op_pointwise_inputs`, a read at the producer's index) so plans stay at parity, and "Future work" widens it. |
| LX prefetch | Loading a graph input into LX once, ahead of its readers, so each reader avoids its own HBM read. The code calls this an input clone. Whether and where to prefetch is an optimization axis, and where that is decided is an implementation detail: the solve or a pre-solve pass. The first implementation decides it as today: `_eligible_clone_inputs` names the inputs read more than once that fit LX, and the solve chooses their residency and view. Output clones copy a value back to HBM, so they are not prefetches and keep their name. |
| Optimizations | `hardware.optimizations` names the decision axes the solve may use. An axis that is off gets no variables, and `check_decisions` rejects a plan that uses it. |
| Objective | One sympy expression, `hardware.cost_model(graph)`, with every term in it: spill and copy-out traffic, relayout charges, and the core count as a tie-break weighted below any traffic term. There is no cost-model class. The family's `encode` encodes the expression into its own variables by symbol name, and an unknown name fails. |
| Placement | A family detail. CP-SAT places natively (offsets under a 2-D no-overlap) or by packing (a cumulative under a roof, then a first-fit packer; on overflow the roof comes down and the model is solved again). Annealing and MIP solvers pack. |
| Families | One object per family encodes, solves and reads back; there is no separate encoder or backend; models share only the `Encoding` protocol. `family_for(solver, hardware)` makes it for a card. The solver is chosen from config, so the choice is in the FX graph cache key, never from the environment. OR-Tools and SA are built here, each encoding into its own model, `OrToolsModel` or `AnnealModel`, which implements the `Encoding` protocol; CPMpy is future work. |
| Pins | A decision is an optional field on its node or edge: `None` for the solve to decide, set by the builder at construction when it is pinned (`resident: bool \| None = None`, `resident=True`). There is no pin record, pin kind or wrapper type. The encoder makes a set field a constant, and `read_back` fills only `None` fields. The encoder's provenance records which fields arrived set. Values the encoder fixes to cut its search stay in the family's model. A value the builder pins must never be infeasible. |
| LX deferred write | A value kept in LX and written to HBM once, later: an output clone, a carry drained after its loop, a collective's staged operand. Not a solve axis in the first implementation. The ones the allocator plans today (`validated_drain_plans`) reach the graph as a `deferred_write` the builder sets, and `_stage_collective_outputs` stays a completion step after the solve. |
| Failure | A model proven infeasible is an error: no plan, all-HBM included, meets the constraints, so the compile fails with `InfeasiblePlan` naming the reason and the ops with user hints. A CP-SAT solve that runs out of time with no plan falls back to `SAFamily` on the same graph, with a warning; SA always returns a legal plan. There is no all-HBM plan (`plan_nothing`). A failed check raises `RuleViolation`, because it means a bug. |
| Decisions | They live in the solution. `read_back` decodes them onto the graph only from a plan, and `apply_plan` lowers from the graph. |
| Determinism | Opt-in. `SolveSettings(deterministic=True)` budgets by deterministic time with a fixed seed and interleaved search. Otherwise speed wins. |
| Loops | A `for_each_tile` loop reaches planning as a `LoopNode`. The builder reads the flat view of its body, and each body node records its `loop_path`. The builder sets each member's `tiling`, `in_place = True` on each carry update's edge into the storage, and `deferred_write` for a planned drain. The solve never re-tiles a loop. |
| After applying | `LxContextSwitchingPass` stays a separate pass. |
| Out of the first implementation | Lazy work division, multi-level tiles, a second card's `Hardware`, and everything under "Future work": the CPMpy family, explanations, SA over CPMpy, axis rotations (with the `TRANSPOSE` step), stick layout optimization and different cards in one program. |

## Stages

The refactor changes the production path one step at a time. There is no second
allocator behind config and no default flip.

**What a stage is.** Every stage, and every lettered or numbered part of one, is one PR
that merges to torch-spyre `main` on its own:

- **It is on the production path when it merges.** LX planning is on by default
  (`LX_PLANNING` defaults to `1`), so code the allocator runs is production code. A PR
  adds no type, function or field that only its tests call: each part of the graph
  lands in the PR whose production code first reads or writes it. A stage that is
  temporary (Stage 2's `read_back` from today's allocation) still runs on every compile
  while it exists.
- **It is on by default.** No stage adds a config flag that is off by default, and no
  stage waits for a later default flip. A stage that changes plans (Stage 10) is split
  until each part is safe to turn on as it merges. Rolling a stage back is reverting its
  PR.
- **It passes CI as it merges.** The `tests` workflow on the PR, including the
  `test_inductor_ops_lx_*` shards and `test_lx_planning_suite`, is green on the PR's own
  head, rebased on `main`, not as part of a stack. Every new test is selected by a shard
  config (`make check-all-configs`), and the xfail and skip rules in `AGENTS.md` hold:
  a stage that fixes a case removes its xfail in the same PR.
- **It stands alone.** A stage depends only on stages already merged. It is never
  reviewed or merged as part of a squash of several stages. (The stages were first
  built as one stack and offered as one PR, torch-spyre#7005 and then #7157; CI failures
  in the combined change could not be traced to one stage, and none of it merged. This
  section is written so that cannot recur.)
- **It deletes what it replaces.** Each stage swaps allocator hooks for their SOG
  counterparts and deletes the old code in the same PR, so old and new code for one job
  never live side by side.

The seams are the ones today's allocator already has. `ScratchpadAllocator.plan_allocation`
is a template method with fixed steps and overridable hooks (`_prepare_buffers`,
`_solve`, `_finalize_lx_relayout_allocation`, `_post_solve`, `_push_allocation`), and
`select_allocator` is the one place that maps config to a solver.

**CI gate and parity evidence.** CI is the merge gate. A stage that should not change
plans also carries parity evidence in its PR description, because the unit and device
suites cover only some of the graphs a plan change would hit:

- The solves on the unit, device and zoo graphs are replayed on the PR's merge base and
  its head, interleaved on one machine: both sides `OPTIMAL` at an equal cost-expression
  value (`objective_ns`). A different plan at an equal cost is a tie and is only
  reported. A solve with no cost expression (placement-only, CP-SAT tiling cells) is
  compared exactly. There is no golden file.
- The plan-pinning unit tests (`test_scratchpad_solver`, `test_sa_cooptimizer`,
  `test_solver_relayout_decision` and the others under "Verification") run in CI, so the
  plans they pin are part of the gate.
- A stage that changes plans (Stage 10) instead shows, on the zoo, that no solve's cost
  rises and that planning time stays within the bound its PR states.

**Coverage of real graphs.** The builder, from Stage 2, runs on every compile, so it must
accept every op CI's suites produce. The test suites run it strictly, through a
`conftest.py` fixture: an op no node class matches, or a report from `check_decisions`,
fails the test, and so does a fallback to SA. In production an unmatched op logs a
warning naming it and becomes an opaque node: kept in HBM, divided by the work-division
pass, every decision pinned, so the rest of the graph is still planned. A node class for
a new op therefore lands with, or before, the first test that produces the op.

### Phase 1: the graph on the production path

**Stage 1. `Axis` and `WorkSplit` on the work-division path** (torch-spyre#7163).
- Add `Axis` and `WorkSplit` to `scratchpad/sog/graph.py`. The graph layer imports no
  solver.
- `op_axes(op)` gives an op's iteration variables as `Axis` values in iteration-space
  order, flagging the reduction axes the op's write does not range over.
  `op_work_split(op, splits)` builds the `WorkSplit` a symbol-keyed split makes of them.
- `apply_splits(op, split)` takes a `WorkSplit`. The default distributor, the user-hint
  path and the cost-model matmul re-pricer build one, and the transport check and the
  ownership commit read `split.by_symbol()`.
- Production: every divided op's split is committed as a `WorkSplit`. The committed
  divisions are unchanged.
- Unit tests: axes in order, reduction flags, a split to `WorkSplit` and back.

**Stage 2. Builder and check: every committed plan is checked.**
- Add the rest of the graph types this stage reads: `SpyreOptimizationGraph`, the
  abstract `OpNode` and `ComputeNode`, the first concrete node types with their ports and
  `RESTRICTIONS` (`InputNode`, `PointwiseNode`, `MatmulNode` with `k` and `n`,
  `ReductionNode`, `GatherNode`, `ScatterNode`, and a class for every further op the CI
  suites produce), `InPort`, `OutPort`, `DataEdge`, the abstract `Step` with `CopyOut`,
  `Restickify` and `Relayout`, and `PortFact`. `TileSpec` moves here from
  `scratchpad/plan_solver.py`. Layouts are torch-spyre's own `FixedTiledLayout` and
  `SpyreTensorLayout`.
- Add `Hardware`, `OpFactory`, `NODE_CLASSES` and the `SPYRE_V1` hardware, whose row is
  the shared classes. `config.hardware` selects it and defaults to `SPYRE_V1`.
  `OpFactory`, `NODE_CLASSES` and `restrictions(node)` each carry a code comment saying
  that the bridge pattern is the approach for more than one card, pointing at "Subclass
  per card, or a bridge" in this plan.
- `Builder(hardware).build(lowering)` makes one node per leaf op of the
  `GraphLowering`, reading the flat view of `graph.operations` so a `LoopNode`'s body
  ops become nodes with a `loop_path`. `OpFactory(hardware).make(op)` picks each op's
  class with the same predicates codegen uses, and the nodes stay in op order. It calls
  the helpers the passes call and re-implements none.
  - A `MutationLayoutSHOULDREMOVE` op that is a declared loop-carry update becomes a
    node with no layout and `writes_into` set. Any other mutation stays out of LX.
  - It binds each operand to its in port, works out each port's axis-to-dim map once
    from the read's index expression, and connects data edges from out port to in port.
  - It derives each port's facts, masked by `hardware.facts`: `QFP8WT` and
    `STAGGERED_EA` from the element arrangement, `OVERLAPPING_READ` from
    `overlapping_coordinate_extents`, `DIRECT_READ_SOURCE` from a staged copy's saved
    direct-read record.
  - It sets the pinned decision fields (see the table under "Graph") and leaves the
    rest `None`: every op's `stick` as `propagate_layouts` fixed it; `pinned` and
    `position` on the restickifies the pre-pass inserted, in today's step order;
    `work_split` for hints, `plan_sharded_hbm` splits, span floors and every op that
    reaches planning divided; `tiling` for `for_each_tile` loops and span-overflow
    tiling; `in_place` for loop-carry updates; `deferred_write` for
    `validated_drain_plans`.
- Add `Restriction`, `Rule`, `Optimization`, `ALWAYS`, the residency rules,
  `splits_while_stuck`, `stick_tables`, `check_decisions(graph, hardware)` and
  `coverage(family, hardware)`. The check holds the always-on rules
  (`WorkDivisionContext.is_legal`, `ResidencyChecks`, `check_in_place_parent_is_read`,
  the core budget, LX fit and overlap); each op rule joins it in Stage 5, when it moves.
  Confirm which always-on rules are card properties (`Rule`) and which are arithmetic
  (`ALWAYS`).
- A temporary `read_back` decodes today's allocation (`LifetimeBoundBuffer`,
  `ChosenRelayout`, the committed divisions) onto the graph. It is deleted in Stage 8,
  when both solvers read back natively.
- Production: `scratchpad_planning` builds the graph and checks the plan today's
  allocator commits, on every compile. In production a report is logged; in the test
  suites it fails the test (see "Coverage of real graphs"). A rule that reports on a CI
  case joins the check in the same PR as the fix for the bug it found, or in a later PR
  once an issue is filed and fixed; it never enters with the reports silenced.
- The pinned sticks and step positions keep every stage before Stage 10 at parity:
  `apply_plan` never changes a layout or a step order until then.
- Unit tests: each IR op shape maps to its class, an unmatched op is reported, a test
  card that swaps one class changes only those nodes, typed ports and `in_ports()`, a
  carry update with no layout, `graph.data_edges` in topological order, lifetimes, an
  edge's read layout after its steps, a pinned field left as it was by `read_back`, and
  each check rule on a hand-built graph that breaks it.
- Proven by: CI green, with the check strict in every suite; build and check time on the
  zoo, measured on base and head.
- **Exit:** across CI, `check_decisions` reports nothing on today's plans. The zoo run in
  the PR description reports nothing, or every report traces to a bug with an issue.

### Phase 2: production moves onto the graph, one hook at a time

**Stage 3. The write side: `apply_plan`.**
- `apply_plan(graph, lowering)` asserts that the `GraphLowering`'s leaf op names, in
  order, equal the graph's node names. It then inserts each edge's steps by `position`
  (pinned steps already exist), and commits divisions, LX views and offsets through
  `GraphEditor`, in place.
- It replaces `_push_allocation`, `commit_divisions` and `commit_lx_views`, which are
  deleted. The allocator's `_push_allocation` hook becomes: Stage 2's `read_back`,
  `check_decisions`, then `apply_plan`.
- `check_decisions` now raises `RuleViolation` in production as well: every plan
  production commits goes through the graph and the check.
- `LxContextSwitchingPass` runs after `apply_plan`, unchanged.
- Proven by: CI green; parity evidence, plus the committed plans (inserted ops,
  divisions, addresses) equal on base and head.

**Stage 4. The read side: solvers fed from the graph.** Four PRs, in order, each
switching one input of the solvers from the `GraphLowering` to the graph and deleting
the old reader:
- **4a.** The placement solver's buffers (`_prepare_buffers`, `CoreDivisionBuffer`).
- **4b.** The co-optimizer's division menus (`_division_map`).
- **4c.** The division pairs, loop carries and input clones.
- **4d.** The relayout candidates (`RelayoutCopyBuffer` and the candidate collection).
- The solvers themselves do not change. After 4d the allocator reads the
  `GraphLowering` only through the builder and writes it only through `apply_plan`.
- Proven by: CI green and parity evidence on each PR.

**Stage 5. The rules, one PR each.**
- Each PR moves one rule from where it lives today into a node class's `RESTRICTIONS`
  (with its data in the node's fields and port facts) or into a port fact, makes the
  enumerator (`enumerate_work_division_candidates`) and the CP-SAT posts read it through
  `splits_while_stuck`, adds it to `check_decisions`, and deletes the old function, all
  in the same PR. A rule is never in the check before production reads it from the
  graph, and never read from two places after its PR merges.
- The rules, each its own PR:
  - `coordinate_mask_blocked_vars` becomes `PADDED_REDUCTION_UNSPLIT`;
  - `indirect_access_split_domains` (`indirect_forbidden_split_syms`) becomes
    `INDIRECT_ACCESS`, reading its shared-table dims from the node's `table` or `dest`
    port and its partial-stick entry dims from its `index` port;
  - `qfp8wt_split_domains`, `overlapping_window_split_domains` and
    `direct_read_source_stick_split_domains` become the `QFP8WT`, `OVERLAPPING_READ`
    and `DIRECT_READ_SOURCE` port-fact rules;
  - `qfp8wt_matmul_k_split_domains` becomes `ENCODED_K_UNSPLIT`, a node flag that reads
    its ports' facts;
  - `plain_reduction_k_split_domains`, `reduction_window_blocked_vars`,
    `conv_spatial_blocked_vars`, `coarse_tile_local_dim_split_domains`,
    `aligned_ownership_split_domains`, `restickify_padding_blocked_vars`,
    `topk_split_domains` and the three `keep_by_index_*` functions, each into the node
    subclass for its op or a port fact. Where no subclass fits yet, as for top-k, the
    PR adds one, matched by the factory ahead of the broad class it narrows.
- A rule whose move finds that today's function was narrower or wider than its
  documented intent (as the padded-reduction rule did, which applied to only some op
  kinds) is moved at parity first. The correction is its own PR, which changes plans
  and is gated like Stage 10: CI green, and no zoo solve's cost rises.
- When the last one moves, `collect_work_division_constraints` is deleted, in that PR.
- The stick rules (`_matmul_layouts`, `_multi_arg_pointwise_layouts`,
  `_check_stick_all_same`) become `MATMUL_STICKS` and `POINTWISE_STICKS` in one PR:
  `propagate_layouts` reads its choice from the same `stick_tables` that
  `check_decisions` uses, and the old functions are deleted. So the stick rules exist
  once from here on, even though `propagate_layouts`, not the solve, still chooses
  sticks until Stage 10.
- Proven by: CI green and parity evidence on each PR.

**Stage 6. The cost from the hardware.**
- `spyre_v1_cost(graph) -> sympy.Expr`, the `SPYRE_V1` hardware's `cost_model`, builds
  today's objective as one expression from the graph. Its terms:
  - spill traffic (today's `spill_cost`), with graph inputs and outputs discounted;
  - copy-out traffic (today's `_cut_traffic_terms`);
  - the co-optimizing cost expression's per-bundle terms and relayout charges;
  - the core count, weighted so it only breaks ties.
- The helpers that build each term are private to the cost function. `Sym` names every
  symbol, and `cpsat_expr_printer` encodes the expression by name.
- `CoOptimizingAllocator` and `SaCoOptimizingSolver` take `hardware.cost_model(graph)`
  in place of the cost assembly they do today, which is deleted in the same PR.
- Proven by: CI green, and the objective equals today's, solve for solve, on the unit,
  device and zoo graphs.

**Stage 7. `OrToolsFamily`, made from today's CP-SAT solver in place.**
- Add the `Family` and `Encoding` protocols, `OrToolsModel`, `OrToolsFamily` and
  `family_for(solver, hardware)`, which looks the class up in `FAMILIES` by the
  `config.layout_solver` value.
- The model building in `ilp_solver_ortools.py` (`CpSatLayoutSolver` and its buffer
  wrappers) moves into `OrToolsFamily.encode`, which reads the graph and returns an
  `OrToolsModel`. It is a move, not a rewrite: the same variables, tables and posts,
  now keyed by node and edge.
  - Op level: today's work-division table, with coarse tilings in it when enabled;
    residency rules applied while it is built; sticks as constants (pinned until
    Stage 10); each node's flags posted, conditional splits under their stick literal.
  - Edge and op-op level: restickify where the read stick differs or pinned; the step
    order as a table of the legal permutations per edge, filtered by each step's
    `accepts` (pinned to today's order until Stage 10); relayout options over source
    layout, producer reduction split and destination layout, including
    completed-reduction routes (`derive_completed_reduction_routes`), inside a tile
    when both ends share a nest and never across a cut; cuts through a running nest id,
    with copy-outs forced at cuts and the partial-reduction cut guard; in-place
    overwrite as an edge variable; LX prefetch reads between the prefetched input's
    view and the consumer's.
  - Every constraint is tagged with its rule in the model's provenance, and the table
    entries each rule pruned are recorded.
- `OrToolsFamily.solve` places natively (2-D no-overlap) or by packing (a cumulative
  under a roof, then first-fit, lowering the roof on overflow), set by its `placement`
  field. An in-place pair packs as one box. `read_back` decodes the solution onto the
  graph.
- The allocator's `_solve` hook calls the family, so production runs it from this PR
  on. `CpSatLayoutSolver` is deleted.
- `SolveSettings` carries the time limit, workers and opt-in determinism.
- Proven by: CI green, parity evidence, and planning time on the zoo within noise of the
  base.

**Stage 8. `SAFamily`, made from today's SA co-optimizer in place.**
- `SaCoOptimizingSolver` becomes `SAFamily`. `encode` builds an `AnnealModel`:
  - per node, a division source over the same work-division table as Stage 7
    (`_MenuDivisions`), or drawn tilings when coarse tiling is on
    (`_GeneratedDivisions`);
  - per data edge, a relation between producer and consumer divisions
    (`_TableRelation`, `_ViewRelation`); an edge with no compatible pair becomes a cut;
  - the boxes to place, in a placement order that the first-fit packer
    (`NativePermutationLayoutSolver`) turns into offsets.
- The rules come from the same data as the OR-Tools encoder (`splits_while_stuck`,
  `stick_tables`, the always-on rules). Unconditional rules prune the domains and edge
  rules live in the relations, so every state the annealer visits is legal; nothing is
  priced as a penalty.
- `score` compiles the cost expression once, by symbol name, into the integer
  fixed-point evaluator `_build_score_fn` makes today. `solve` keeps today's moves, the
  Metropolis test, best-seen from the seed state, and a seeded `Random`.
- The allocator's `_solve` hook calls the family. Stage 2's temporary `read_back` from
  today's allocation types is deleted: both families now read back natively.
- SA is not the default solver, so CI selects it explicitly: the SA unit tests and an
  `LAYOUT_SOLVER=simulated_annealing` run of `test_lx_planning_suite` are in a shard
  config.
- Proven by: CI green; with the same seed, the plans equal today's
  `SaCoOptimizingSolver` plans, and `check_decisions` passes on every one.

### Phase 3: collapse, then sticks in the solve

**Stage 9. Collapse the allocator.** Three PRs, in order:
- **9a. Drop the solvers no family uses, and the greedy re-plan.** Deleted:
  `GreedyLayoutSolver`, `ExhaustiveSearchSolver` and the `SolveError` re-plan in
  `scratchpad_planning`. A model proven infeasible now raises `InfeasiblePlan`, naming
  the reason and the ops with user hints; a CP-SAT solve out of time with no plan falls
  back to `SAFamily` (see "A solve with no plan"). Before the PR, count on the zoo the
  solves that end with no plan today, split into proven infeasible and out of time, and
  put the counts in the PR: every infeasible one needs an issue (a hint the card cannot
  meet, or a bug in a pass's pins) before this PR turns it into a compile error.
- **9b. Placement-only planning is the co-optimizing model with every division
  pinned.** `MemoryPlanSolver`, `CoreDivisionLayoutSolver`, `FirstFitLayoutSolver`,
  `BestFitLayoutSolver` and `SimulatedAnnealingLayoutSolver` are deleted; first-fit
  lives on inside the families that pack.
- **9c. Collapse.** `ScratchpadAllocator` and `CoOptimizingAllocator` reduce to
  `plan_allocation(lowering) -> None`, which replaces `_maybe_scratchpad_planning` in the
  pass list, and `select_allocator` to `family_for`.
- Proven by: CI green and parity evidence on each PR, and HBM traffic and planning time
  on the zoo no worse than before the PR.

**Stage 10. Step order and sticks in the solve.** This stage changes what a plan can
contain, so it cannot be shown at parity. It is not put behind a flag that is off by
default; it is split so that each PR is on when it merges. Every PR here keeps today's
choice feasible in the model, so at `OPTIMAL` no solve's cost can rise; the gate on each
is CI green, no zoo solve's cost higher than on the base, and planning time on the zoo
within the bound its PR states. The `LX_SOLVE_STICKS` switch of the first stacked build
is not carried over.
- **10a. The design for the passes between stick choice and planning**, reviewed
  before any code: restickify insertion, EA shuffle, the indirect-access layout and the
  padding inserts depend on the stick and run before the solve today. Either they run
  again after `apply_plan`, or the solve models what they do. SA chooses sticks as
  CP-SAT does, so the timeout fallback needs no sticks from elsewhere.
- **10b. Those passes driven by the graph, at parity.** The passes the design moves run
  from each node's `stick` instead of from the layout `propagate_layouts` wrote. Sticks
  are still pinned, so this PR is proven by parity like Phase 2.
- **10c. Step order in the solve.** The builder leaves each unpinned step's `position`
  as `None`; the solve orders each edge's steps. Sticks stay pinned.
- **10d. Sticks in the solve, one node class per PR.** Each PR leaves `stick` as `None`
  for one class (first `PointwiseNode`, then `ReductionNode`, then `MatmulNode`, then the
  indirect-access classes), keeps the pre-pass restickifies as pinned steps, and makes
  the port facts that come from that class's layout conditional on the layout the solve
  picks, posted under its literal. The first of these PRs also makes codegen accept a
  layout decided after LX planning and adds a restickify's compute time to the cost
  model, since it is the first to need them. In OR-Tools a stick is a variable; in SA it joins
  each node's domain. Graph inputs keep their arrival stick.
- **10e. Delete what the solve replaced.** When every class is open,
  `elide_proven_read_copies` is deleted, and `propagate_layouts` no longer chooses
  sticks for ops.
- **Exit:** the stick rules exist once, in the flags; the solve decides sticks and step
  order on every compile by default.

**Stage 11. Remove what the collapse leaves behind.** One PR each, all at parity:
- **11a.** One in-place candidate read.
- **11b.** No up-front restickify barrier or relayout plans.
- **11c.** No fixed-division read.
- **11d.** One CP-SAT buffer wrapper.
- **11e.** Drop the family capabilities that are always true.
- **11f.** Name the functions that do each job now, in code and docstrings.
- Each is a cleanup that Stages 9 and 10 make possible; none adds behaviour. Their
  contents are settled when Stage 10 has merged, from what it leaves behind.
- Proven by: CI green and parity evidence on each PR.

## Future work

None of this is staged above. Each item builds on the graph, the flags, the hardware
descriptions and the families without changing them.

- **CPMpy family.** `CpmpyFamily` encodes the same graph and flags
  into a CPMpy model, so any solver CPMpy drives (OR-Tools, Exact, Gurobi and others)
  can solve it. `coverage` names any flag the family cannot encode yet. If it matches
  the OR-Tools family on the corpus, it may replace it.
- **Explanations with `cpmpy.tools.explain`.** For a model proven infeasible, the
  encoder's provenance already tags each constraint with its rule and records which
  fields arrived pinned. Passed to `mus` or `optimal_mus` with the pins as the soft
  constraints and rules
  as the hard ones, they name the smallest set of user hints that conflict, instead of
  the `InfeasiblePlan` error listing every hint. `quickxplain` takes the pins in preference
  order and returns the preferred conflict, the one built from the earliest it can use.
  With pins from user hints listed first and internal ones after, its explanation names user hints
  wherever a conflict made of them exists. `mcs` gives the fewest hints to drop, and
  `marco` enumerates the alternatives.
  Reference: [CP2023, "Explainable Constraint Solving: A Hands-On
  Tutorial"](https://www.youtube.com/watch?v=V9DPHZq0gXk), the Association for Constraint
  Programming's tutorial on these techniques.
- **SA over the CPMpy model.** An annealer that walks assignments of the CPMpy model's
  variables, so SA and the CP families share one encoding instead of SA keeping its own
  `AnnealModel`. The open question is speed: each move evaluates CPMpy expressions
  rather than today's fixed-point score function.
- **Axis rotations (`AxisRotation`).** Dim-order conversions for memory locality, where
  a consumer walks a buffer across its contiguous dim:
  - a transpose step on the edge (`Transpose`), which helps only that
    consumer;
  - a rotated write on the producer, which changes the layout every consumer sees;
  - a rotated read on the consumer (reordered loops), which moves no data but feeds
    back into its work split.

  Each is a choice among the few permutations that make an inner loop contiguous,
  priced by the cost model against the strided-read penalty. The edge relations must
  then be computed under the chosen order.
- **Stick layout optimization.** Stage 10 lets the solve pick each op's stick dim among
  the legal ones. Beyond that, the solve could choose the rest of the
  `SpyreTensorLayout`: dim order and how sticks span the device dims. The cost model
  would then price stick utilization (partial sticks) alongside traffic.
- **Padding.** Today padding is fixed before the solve:
  - `enforce_indirect_access_layout` grows a gather output to whole index sticks so its
    entry dim can split;
  - a padded reduction stays on one core (`PADDED_REDUCTION_UNSPLIT`).

  The solve could instead choose to pad a dim, to a stick multiple or a core-count
  multiple, when the extra footprint and traffic buy a split the unpadded size forbids.
  The logical size stays the same, as with the gather padding today. A padded
  dim's extent becomes a decision on the out port's layout, priced by the cost model.
  Any read of the pad needs the masking padded reductions already get.
- **In-place overwrite beyond pointwise ops.** Pointwise is only the obvious case. A
  matmul `C += A @ B` could overwrite a resident `C`, if the hardware allows it. The check
  should come from the memory read pattern. Say the op's accesses run from index `0` to
  `N - 1`, and at index `i` it writes output position `j`. Overwriting is safe when `j` is
  not in the set of positions it reads later, `arg(n)` for `n` from `i + 1` to `N - 1`.
  The rule replaces the op-kind test behind `In-place overwrite` and changes plans, so it
  is listed as a rule change. It needs confirming that the hardware's actual read order
  matches this model.
- **LX fragmentation as an objective.** There are two ways to minimize it:
  - **A cost term.** The cost model gains a calibrated cost on peak LX use. Depending on
    the calibration, plans may then favour more core divisions and relayouts at the
    expense of some performance. Ideally the term would estimate the cost of filling LX
    incrementally, but that looks hard.
  - **A constraint.** Set a bound and search for the minimum relaxation over some
    criterion. The code base does not use constraint relaxation today, so this is new
    work to build and tune.
- **Different cards in one program.** Partition the FX graph by device before Build.
  Each partition gets its own graph, hardware and solve, and a tensor that crosses cards
  goes through HBM as an ordinary graph input and output of its partition. A solve that
  spans cards, sharing LX or core decisions, would need a hardware per node, which the
  graph does not carry (the family would take a node-to-hardware map), and transfer
  steps between cards. Not built until a workload
  needs it.
- **Soft checks after the scheduler and codegen.** The optimizer runs before both, so the
  final SuperDSC can drift from the plan. `SpyreOptimizationGraph` gives one representation
  of the plan that does not depend on the solving method, which is what such a check can
  compare against. It would report drift in production without failing the
  compile.

## Verification

- **Merge gate, every PR of every stage:** the torch-spyre `tests` workflow green on
  the PR's own head, rebased on `main`. It runs every suite below, because every stage
  is on the production path when it merges. New tests are selected by a shard config
  (`make check-all-configs`).
- **From Stage 2:** the builder and `check_decisions` run on every plan in every suite,
  strictly: an unmatched op or a report fails the test. From Stage 3 a report raises in
  production too.
- **Unit suites:**
  - `test_scratchpad_solver`, `test_solver_relayout_decision`,
    `test_cooptimization_types`, `test_cost_expr_dump`;
  - `test_restickify_cost_model`, `test_sa_cooptimizer`, `test_coarse_tiling`,
    `test_work_division*`;
  - `test_scratchpad_patterns`, `test_perm_layout_solver`, `test_scratchpad_use`,
    `test_solver_auto_coarse_tiling`;
  - the graph-layer tests each stage adds.
- **Device suites:** `test_scratchpad_use`, `test_work_division`,
  `test_solver_relayout_e2e`, `test_solver_auto_coarse_tiling`,
  `test_lx_planning_suite` and the `test_inductor_ops_lx_*` shards; from Stage 8 also
  `test_lx_planning_suite` under `LAYOUT_SOLVER=simulated_annealing`.
- **Evidence in the PR description, not run by CI:**
  - parity (see "Stages") on the unit, device and zoo solves, merge base against head,
    for every stage but 10c, 10d and 10e;
  - for 10c, 10d and 10e: no zoo solve's cost higher than on the base;
  - planning time, for Stages 2, 4, 7, 8, 9 and 10: replay the zoo captures on base and
    head, interleaved on one machine, and flag growth beyond noise.
- **Housekeeping:** `pre-commit run --files <changed>` (ruff, mypy).
