# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Frontier is a **discrete-event simulator (DES)** for LLM inference serving. This `pre-release-v0.2` branch supports **co-location** (single monolithic cluster) and sequential **PDD / `pd-disaggregation`** (prefill + decode in separate clusters with KV cache transfer).

## Read this first

**`AGENTS.md` is the authoritative entry point** (42KB). It is kept more current than other docs and supersedes older narrative files in the repo. When docs disagree with code, AGENTS.md wins, and code wins over prose. Read it before making non-trivial changes. The guides under `docs/{cli,profiling,training}/README.md` cover the corresponding workflows.

## Environment & common commands

All commands run from the repo root. Two things are required for nearly every workflow:

```bash
export PYTHONPATH=$PWD          # the package is imported as `frontier`, not installed-prefixed
export WANDB_DISABLED=true VIDUR_DISABLE_WANDB=1   # example scripts assume W&B is off
```

```bash
# Setup
conda env create -f environment.yml && conda activate frontier
python -m pip install -e ".[test]"          # test = pytest; wandb/profiling are separate extras

# Run a simulation (examples pre-set all required flags)
bash examples/architecture/co-location/offline/dense_model_basic.sh
python -m frontier.main --help               # direct CLI — flag surface is huge, prefer example scripts

# Train sklearn execution-time predictors (standalone; optional, also happens on-demand)
python -m frontier.training.cli -h
```

Simulator E2E runs are **CPU-only** and never need GPU packages. Real GPU **profiling** is a separate workflow requiring the heavier `environment_profiling.yml` (torch/vllm/flashinfer) — do not install those into the regular env.

### Tests

```bash
# Fast unit tests (90 files in tests/unit/)
pytest tests/unit/test_examples_pdd_scripts.py -q -p no:cacheprovider
pytest tests/unit/test_pdd_public_surface_docs.py -q

# Single test
pytest tests/unit/test_metrics_capability_context.py -q
pytest tests/unit/test_kvcache_block_size.py::test_name -q        # node id also works

# Whole unit suite (release sanity)
pytest tests/unit/ -q -p no:cacheprovider

# E2E / debug smoke scripts (bash, dummy predictor mode)
bash tests/debug/e2e-level/monolith_mode/scripts/test_dense_tp2_pp2_dummy.sh
```

Test tree: `tests/unit/` (pytest), `tests/e2e/` (operator parity / attention equivalence), `tests/comparison/` (Frontier vs vLLM alignment), `tests/analysis/` (per-attention-family RCA tools). There is no `pytest.ini` / `[tool.pytest]` — pytest runs from the repo root with defaults.

### CC backend selection

Release examples default to `--cc_backend_config_type analytical` (formula-based, no submodules). `astra_sim_analytical` is a lightweight ASTRA-Sim-style topology model. `collective_sim` is **optional** and requires building the C++ submodule — only build it when you explicitly select that backend:

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim && make -j"$(nproc)"
# verify bin: frontier/cc_backend/backends/collective-sim/sim/datacenter/htsim_ndp
```

## Core architecture

### CLI is generated from dataclasses — don't hand-write argparse

Configuration (`frontier/config/config.py`) is a tree of nested dataclasses. `frontier/config/flat_dataclass.py` reflects that tree into a flat set of `--<path>_<field>` CLI flags (e.g. `--cluster_config_num_replicas`, `--vllm_v1_scheduler_config_enable_chunked_prefill`). Polymorphic configs (request generator, CC backend, schedulers) are selected by an explicit `*_type` field whose value picks a subclass, and subclasses register via `BasePolyConfig` in `frontier/config/base_poly_config.py`.

Practical rules:
- To add a config option, add a field to the relevant dataclass — the flag appears automatically.
- Boolean flags use argparse `BooleanOptionalAction`, so both `--foo` and `--no-foo` exist.
- `main.py` hard-blocks non-release flags before parsing (see Release guards below) — check the prefix lists at its top before wiring disaggregated-only fields.

### Simulation event loop

`frontier/simulator.py` (`Simulator`) runs the DES heap. `frontier/cluster_simulator.py` (`ClusterSimulator`) is the per-cluster event processor used for parallel-cluster mode. The loop is driven by events in `frontier/events/` — notably `RequestArrivalEvent`, `ReplicaScheduleEvent`, `GlobalScheduleEvent`, `ClusterBatchEndEvent`, `GlobalBatchEndEvent`. Events mutate state; schedulers stay layered. Don't put logic that changes results into event logging.

### Four-layer scheduler hierarchy (`frontier/scheduler/`)

1. **Global** (`global_scheduler/base_global_scheduler.py`, `BaseGlobalScheduler`) — receives all `RequestArrivalEvent`s, routes into cluster(s).
2. **Cluster** (`cluster_scheduler/`) — picks a Replica: `RoundRobin`, `LOR` (least-outstanding-requests), `Random`.
3. **Replica** (`replica_scheduler/`) — batching, paging, preemption, prefix-cache admission, spec-decode metadata: `vllm_v1`, `sglang`, `sarathi`, `orca`, `VLLM`.
4. **Replica stage** (`replica_stage_scheduler/`) — TP/PP pipeline, calls `ExecutionTimePredictor` for op latencies.

### Execution-time & communication cost prediction

- `frontier/execution_time_predictor/`: `SklearnExecutionTimePredictor` (Random Forest / Linear Regression) trained on profiling CSVs. **Dummy mode** (`--random_forrest_execution_time_predictor_config_enable_dummy_mode`) skips ML and profiling metadata — runtime plumbing only, not latency fidelity. Use it for smoke tests. Non-dummy runs check the predictor cache (`metrics_config.cache_dir`) and train on the fly from CSVs under `data/profiling/compute/<device>/<model>/` (`linear_op.csv`, `attention.csv`, `moe.csv`) when a model is missing.
- `frontier/cc_backend/`: collective-comms latency backends — `analytical`, `astra_sim_analytical`, `collective_sim`, `vidur`.
- `frontier/profiling/`: the profiling harness (`linear_op`, `attention`, `moe`, plus CPU/overhead modeling). User-facing wrappers are under `examples/profiling/`.

### Metrics output layout

`frontier/metrics/metrics_store.py` writes everything. Path: `<metrics_config_output_dir>/<model_type>/<offline_batch|online_serving>/<run_id>/`. Key artifacts: `request_metrics.csv` (per-request TTFT/TPOT in **ms**), `system_metrics.json` (ttft/tpot/e2e/throughput/spec-decode/preemption/architecture sections). `tpot_statistics` only includes requests with `>1` decode tokens. For strict throughput re-validation enable `metrics_config.enable_metrics_ground_truth_trace` — `request_metrics.csv` alone doesn't carry every wall-clock interval. Plotting imports `plotly` unconditionally, so `plotly` must be installed even when plots are disabled.

## Release guards (important — these fail fast)

This release intentionally restricts the architecture surface. Breaking these is a hard error, not a graceful fallback:

- `pd-af-disaggregation` → aborts in `SimulationConfig.__post_init__` (`DISAGGREGATED_ARCHITECTURE_RELEASE_ERROR`).
- `pd-disaggregation` **with parallel clusters** → aborts (`PD_DISAGGREGATION_PARALLEL_CLUSTER_RELEASE_ERROR`); public PDD scripts pass `--no-enable_parallel_clusters`.
- Historical AFD parser fields (`--cluster_config_decode_attn_*`, `--cluster_config_decode_ffn_*`, `--m2n_transfer_config_*`, `--cluster_config_af_pipeline_*`, aiconfigurator backend) are rejected by `main.py` before parsing.
- `sglang` scheduler is co-location / `MONOLITHIC` only.
- `decode_cuda_graph_mode` exists for co-location + PDD. `use_cuda_graph=True` is NOT released (it belonged to the guarded PD+AF path).
- Speculative decoding requires `decode_cuda_graph_mode='none'` unless a diagnostic opt-in is set (CUDAGraph and spec-decode modeling currently conflict).

When changing these guards, update the corresponding unit tests (`tests/unit/test_*release*`, `test_*arch_guard*`, `test_pdd_public_surface_docs.py`).

## Runtime optimization modeling is behavior, not a speedup factor

CUDA Graph, speculative decoding / MTP, prefix caching, quantization, chunked prefill, and hierarchical caching change batch shape, memory state, and per-request progress. Frontier models them as runtime behavior inside the scheduler-batch-engine loop — not as scalar multipliers. Preserve that when adding/modifying optimizations. Relevant packages: `frontier/spec_decode/`, `frontier/kv_cache/`, scheduler configs.

## Development gates (before any feature/refactor lands)

- Stay modular within existing boundaries; no hard-coded logic or duplicated local reinventions.
- **Preserve behavior & fidelity**: unchanged features must keep results and key intermediate outputs highly consistent with the pre-change baseline; refactors must not change final numeric results unless an explicitly approved fidelity fix justifies the difference.
- Cover a comprehensive matrix (dense/MoE, offline/online, varied lengths/counts/QPS, feature toggles, model configs, ≥50 concrete scenarios).

Run a representative slice of the example suite + `tests/unit/` smoke tests before declaring done.

## Quick mental model of an example script

Example scripts under `examples/architecture/{co-location,pdd}/{offline,online}/` are bash wrappers that set uppercase env-overridable vars and call `python -m frontier.main`. They default to: `--cc_backend_config_type analytical`, dummy predictor mode, chunked prefill on `vllm_v1`, CSV/JSON metrics on, plots/trace off. The fastest way to experiment is to copy the closest example and override only what you need (extra raw flags appended after `--`).
