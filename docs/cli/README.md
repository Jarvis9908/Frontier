# CLI User Guide

## Scope

This guide covers the public CLI surface for the `pre-release-v0.1` branch. The supported runtime architecture is `co-location`, where prefill and decode run in one monolithic cluster.

The parser still exposes older architecture fields for compatibility, but the release guard rejects these paths at startup:

- `pd-disaggregation`
- `pd-af-disaggregation`
- disaggregated cluster-specific CLI fields such as `--cluster_config_prefill_*`
- transfer config fields such as `--kv_cache_transfer_config_*` and `--m2n_transfer_config_*`

Use the examples first. They set the required flags, disable optional services, and write metrics to a predictable location.

## Environment

From the repository root:

```bash
conda env create -f environment.yml
conda activate frontier
python -m pip install -e ".[test]"

export PYTHONPATH=$PWD
export WANDB_DISABLED=true
export VIDUR_DISABLE_WANDB=1
```

If you already have the environment, update the editable install before running new code:

```bash
conda activate frontier
python -m pip install -e ".[test]"
export PYTHONPATH=$PWD
```

The co-location example suite defaults to `--cc_backend_config_type analytical` for one-click smoke runs and does not require the optional `collective_sim` submodule. Build `collective_sim` only when you explicitly select it:

```bash
git submodule update --init --recursive frontier/cc_backend/backends/collective-sim
cd frontier/cc_backend/backends/collective-sim/sim
make -j"$(nproc)"
```

Use `--cc_backend_config_type analytical` for the release co-location smoke examples. Use `--cc_backend_config_type astra_sim_analytical` when you intentionally want the ASTRA-Sim-inspired lightweight topology model.

## Recommended Entry Points

Run the release examples before writing a custom command:

```bash
# Run all five offline cases and all five online cases.
bash examples/architecture/co-location/run_all.sh

# Offline cases.
bash examples/architecture/co-location/offline/dense_model_basic.sh
bash examples/architecture/co-location/offline/moe_model_basic.sh
bash examples/architecture/co-location/offline/thinking_mode_basic.sh
bash examples/architecture/co-location/offline/moe_spec_dec.sh
bash examples/architecture/co-location/offline/moe_prefix_caching.sh

# Ascend 950PR theoretical (no profiling data) recipes for newest model families.
bash examples/architecture/co-location/offline/deepseek_v4_pro_ascend_multinode_layerwise.sh
bash examples/architecture/co-location/offline/deepseek_v4_pro_ascend_gds_ssd.sh
bash examples/architecture/co-location/offline/kimi_k3_ascend_online_basic.sh
bash examples/architecture/co-location/offline/kimi_k3_ascend_state_cache_layerwise.sh
bash examples/architecture/co-location/offline/kimi_k3_ascend_gds_ssd.sh

# Online cases.
bash examples/architecture/co-location/online/dense_model_basic_online.sh
bash examples/architecture/co-location/online/moe_model_basic_online.sh
bash examples/architecture/co-location/online/thinking_mode_basic_online.sh
bash examples/architecture/co-location/online/moe_spec_dec_online.sh
bash examples/architecture/co-location/online/moe_prefix_caching_online.sh
```

The baseline dense, MoE, and Thinking Mode scripts enable these runtime settings by default:

- `--decode_cuda_graph_mode full_decode_only`
- `--vllm_v1_scheduler_config_enable_chunked_prefill`
- CSV/JSON metrics output
- dummy execution-time predictor mode for fast smoke tests

The advanced MoE scripts are available in both `offline/` and `online/`:

- `moe_spec_dec.sh` / `moe_spec_dec_online.sh`: Speculative Decoding / MTP. They use `decode_cuda_graph_mode=none` because Speculative Decoding and decode CUDA Graph modeling currently conflict unless a diagnostic opt-in is used.
- `moe_prefix_caching.sh` / `moe_prefix_caching_online.sh`: Prefix Caching. They replay `examples/fixtures/prefix_cache_shared_session_trace.csv` so repeated prompt blocks produce cache-hit behavior.

## Running `frontier.main` Directly

CLI entry point:

```bash
python -m frontier.main --help
```

A small dense co-location command:

```bash
python -m frontier.main \
  --simulation_mode offline \
  --sys_arch co-location \
  --cluster_config_num_replicas 1 \
  --replica_config_model_name meta-llama/Llama-2-7b-hf \
  --replica_config_attn_tensor_parallel_size 2 \
  --replica_config_num_pipeline_stages 1 \
  --replica_config_attn_data_parallel_size 1 \
  --cc_backend_config_type astra_sim_analytical \
  --replica_scheduler_config_type vllm_v1 \
  --decode_cuda_graph_mode full_decode_only \
  --vllm_v1_scheduler_config_enable_chunked_prefill \
  --request_generator_config_type synthetic \
  --synthetic_request_generator_config_num_requests 4 \
  --length_generator_config_type fixed \
  --fixed_request_length_generator_config_prefill_tokens 128 \
  --fixed_request_length_generator_config_decode_tokens 32 \
  --interval_generator_config_type poisson \
  --poisson_request_interval_generator_config_qps 1.0 \
  --random_forrest_execution_time_predictor_config_enable_dummy_mode \
  --metrics_config_output_dir outputs/examples/co-location \
  --metrics_config_run_id cli_dense_smoke \
  --metrics_config_write_metrics \
  --metrics_config_store_request_metrics \
  --no-metrics_config_store_plots \
  --no-metrics_config_enable_chrome_trace \
  --no-metrics_config_write_json_trace
```

Dummy predictor mode is useful for smoke tests. For latency studies, disable dummy mode and point the predictor at profiling CSVs under `data/profiling/compute/<device>/<model>/`.

## Core CLI Groups

### Simulation mode and architecture

| Option | Use |
|--------|-----|
| `--simulation_mode offline` | Generate or replay requests inside the simulator. |
| `--simulation_mode online` | Run online mode where supported by the selected scheduler path. |
| `--sys_arch co-location` | Release-supported architecture. |

### Model and parallelism

| Option | Use |
|--------|-----|
| `--replica_config_model_name` | Model name used to resolve model config and output taxonomy. |
| `--cluster_config_num_replicas` | Number of monolithic replicas. |
| `--replica_config_attn_tensor_parallel_size` | Attention tensor parallel size. |
| `--replica_config_attn_data_parallel_size` | Attention data parallel size. |
| `--replica_config_num_pipeline_stages` | Pipeline parallel stages. |
| `--replica_config_moe_tensor_parallel_size` | MoE tensor parallel size. |
| `--replica_config_moe_expert_parallel_size` | MoE expert parallel size. |
| `--replica_config_total_expert_num` | Total expert count for MoE models. |
| `--replica_config_router_topk` | Number of routed experts per token. |
| `--replica_config_moe_routing_mode` | MoE routing mode: `simulation`, `uniform_legacy`, or `uniform_random`. |

`--replica_config_model_name` resolves model JSON from `data/config/models/<name>.json`
(e.g. `deepseek-ai/DeepSeek-V4-Pro`, `moonshotai/Kimi-K3`; raw official configs are
kept under `data/models/`). These entries drive architecture binding, attention
family selection, and the theoretical roofline formulas.

### Runtime optimization

| Option | Use |
|--------|-----|
| `--decode_cuda_graph_mode full_decode_only` | Model decode CUDA Graph behavior for decode-only batches. |
| `--decode_cuda_graph_mode none` | Disable decode CUDA Graph modeling. Required by the Speculative Decoding example. |
| `--vllm_v1_scheduler_config_enable_chunked_prefill` | Enable Chunked Prefill on the `vllm_v1` scheduler. |
| `--vllm_v1_scheduler_config_enable_prefix_caching` | Enable Prefix Caching on supported scheduler paths. |
| `--speculative_decoding_config_enabled` | Enable Speculative Decoding / MTP modeling. |

### Multi-level KV cache (CPU/SSD tiers)

Multi-level KV cache extends prefix caching with lower-tier copies on CPU memory
and SSD. When a KV block is produced, write-through copies are stored on every
enabled lower tier; on a prefix miss in GPU, lookups proceed GPU -> CPU -> SSD
and lower-tier hits are loaded back to GPU (SSD hits use a two-stage
SSD -> CPU -> GPU promotion). Transfers share link bandwidth when contention is
enabled.

Requirements (enforced by release guards):

- `--sys_arch co-location` with the `vllm_v1` replica scheduler;
- `--vllm_v1_scheduler_config_enable_prefix_caching`;
- a trace request source with `session_id` and `block_hash_ids` columns.

Key flags (capacity and bandwidth are **per cache domain**; one domain = one
machine's local CPU/SSD):

| Option | Use |
|--------|-----|
| `--multi_level_cache_config_type none\|analytical` | Enable (`analytical`) or disable (`none`, default) the feature. |
| `--analytical_multi_level_cache_config_cpu_capacity_gb` | CPU tier capacity in GiB per domain (0 disables the persistent CPU tier; SSD loads still stage through transient host memory, LMCache-style, so SSD-only tiering is supported). |
| `--analytical_multi_level_cache_config_ssd_capacity_gb` | SSD tier capacity in GiB per domain (0 disables the SSD tier). |
| `--analytical_multi_level_cache_config_enable_async_load` | Async load with a real scheduling wait (default True); False keeps phase-1-style accounting. |
| `--analytical_multi_level_cache_config_enable_layerwise_load` | Load lower-tier KV cache one transformer layer at a time and overlap it with prefill compute (default False; requires `enable_async_load=True`). |
| `--analytical_multi_level_cache_config_load_pipeline_depth` | Number of layers to prefetch ahead of compute (default 2; LMCache double-buffer equivalent). |
| `--analytical_multi_level_cache_config_load_compute_interference_factor` | Simple load/compute interference model: while loads are in flight, per-layer compute time is scaled by `(1 + factor)` (default 0.0 = disabled). |
| `--analytical_multi_level_cache_config_enable_bandwidth_contention` | Share link bandwidth among concurrent transfers (default True). |
| `--analytical_multi_level_cache_config_bandwidth_efficiency` | Theoretical-peak to effective bandwidth factor in (0, 1] (default 0.8). |
| `--analytical_multi_level_cache_config_cache_domains_per_replica` | Node-local cache domains per replica (default 1). |
| `--analytical_multi_level_cache_config_cache_domain_assignment` | Request->domain policy: `replica` (default), `session_hash`, or `round_robin`. |
| `--analytical_multi_level_cache_config_store_threshold` | Minimum lookup count before a block is written through (default 1). |
| `--analytical_multi_level_cache_config_gpu_to_ssd_bandwidth_gbps` | SSD sequential-write theoretical peak. |
| `--analytical_multi_level_cache_config_cpu_to_ssd_bandwidth_gbps` | SSD sequential-read theoretical peak. |
| `--analytical_multi_level_cache_config_ssd_io_mode staged\|gds` | SSD tier I/O transport: `staged` (default; SSD->CPU->GPU two-segment loads) or `gds` (GPUDirect Storage direct single-segment SSD<->GPU DMA; requires `ssd_capacity_gb > 0` and `enable_async_load=True`). |
| `--analytical_multi_level_cache_config_gds_read_bandwidth_gbps` | GDS NVMe->GPU direct-read theoretical peak (default 56.0 Gbps). |
| `--analytical_multi_level_cache_config_gds_write_bandwidth_gbps` | GDS GPU->NVMe direct-write theoretical peak (default 28.0 Gbps). |
| `--analytical_multi_level_cache_config_gds_read_latency_ms` | GDS direct-read fixed latency in ms (default 0.02). |
| `--analytical_multi_level_cache_config_gds_write_latency_ms` | GDS direct-write fixed latency in ms (default 0.05). |
| `--analytical_multi_level_cache_config_gds_alignment_bytes` | O_DIRECT alignment (default 4096; quantizes transfer size for duration only). |
| `--analytical_multi_level_cache_config_gds_buffer_pool_mb` | Per-domain registered GPU pool in MiB (default 128); caps concurrent in-flight GDS bytes, larger transfers are chunked serially. |
| `--analytical_multi_level_cache_config_gds_chunk_size_mb` | Explicit GDS chunk size (default 0 = pool-sized chunking only). |
| `--analytical_multi_level_cache_config_gds_fallback_to_staged` | Fall back to the staged two-segment path when GDS is unsupported (default True). |
| `--analytical_multi_level_cache_config_gds_supported` | Whether the filesystem supports GDS (default True); `--no-...` forces the staged fallback and counts `gds_fallback_count`. |
| `--analytical_multi_level_cache_config_gds_share_pcie_with_cpu` | Share one PCIe bandwidth budget between GDS DMA and GPU<->CPU transfers (default False). |
| `--analytical_multi_level_cache_config_rps_ssds_per_server` | SSDs per storage server; `> 0` enables the RPS tier (0 = disabled, default). |
| `--analytical_multi_level_cache_config_rps_num_servers` | Storage servers in the shared pool (default 1). |
| `--analytical_multi_level_cache_config_rps_per_ssd_capacity_gb` | Per-SSD capacity in GiB (default 65536.0 = 64 TB); server capacity = N x per-SSD capacity. |
| `--analytical_multi_level_cache_config_rps_per_ssd_read_bandwidth_gbps` | Per-SSD theoretical read bandwidth in Gbps (default 320.0 = 40 GB/s; note B, not b). |
| `--analytical_multi_level_cache_config_rps_per_ssd_write_bandwidth_gbps` | Per-SSD theoretical write bandwidth in Gbps (default 160.0 = 20 GB/s). |
| `--analytical_multi_level_cache_config_rps_per_ssd_read_latency_ms` / `_write_` | Per-SSD fixed latencies in ms (default 0.2 / 0.2). |
| `--analytical_multi_level_cache_config_rps_pooling_efficiency` | Aggregated-pool bandwidth factor in (0, 1] (default 1.0 = linear). |
| `--analytical_multi_level_cache_config_rps_io_mode staged\|rdma` | RPS transport: `staged` (default; RPS->CPU->GPU with CPU copy promotion) or `rdma` (single-segment direct; requires `enable_async_load=True`). |
| `--analytical_multi_level_cache_config_rps_server_assignment` | Request->server policy: `domain` (default), `session_hash`, or `round_robin`. |
| `--analytical_multi_level_cache_config_rps_network_latency_ms` | Fixed network latency per network segment in ms (default 0.05). |
| `--analytical_multi_level_cache_config_l1_switch_bandwidth_gbps` | L1 switch aggregate theoretical bandwidth in Gbps (default 30000.0; keep >= server-pool read aggregate for balanced configs). |
| `--analytical_multi_level_cache_config_l1_switch_efficiency` | Switch effective-bandwidth factor in (0, 1] (default 0.8). |
| `--analytical_multi_level_cache_config_rps_buffer_pool_mb` | Per-domain RDMA registered buffer pool in MiB (default 128); caps in-flight bytes, larger transfers are chunked serially. |
| `--analytical_multi_level_cache_config_rps_chunk_size_mb` | Explicit RPS chunk size in MiB (default 0 = pool-sized chunking only). |
| `--analytical_multi_level_cache_config_rps_alignment_bytes` | RDMA alignment (default 4096; quantizes transfer size for duration only). |
| `--analytical_multi_level_cache_config_enable_rps_gc` | Per-server RPS GC long-tail latency model (default False; reuses the `gc_*` parameter family). |

RPS byte accounting (A'): `bytes_per_block` is per-rank; node-side links
charge `ranks_per_node = world_size // (num_replicas * cache_domains_per_replica)`
x per-rank bytes, while server-pool and L1-switch ledgers charge full-replica
bytes (`attn_tp` x per-rank). RPS-only tiering (`cpu_capacity_gb=0` and
`ssd_capacity_gb=0`) is supported; `rdma` requires `enable_async_load=True`.
Design: `docs/roadmap/rps-multi-level-cache-design.md`.

GDS verification workflow (see
`examples/architecture/co-location/offline/dense_gds_prefix_caching.sh` and
`dense_gds_only_prefix_caching.sh`):

```bash
bash examples/architecture/co-location/offline/dense_gds_only_prefix_caching.sh
python -m frontier.trace check  outputs/examples/co-location/offline/dense_gds_only_prefix_caching
python -m frontier.trace export outputs/examples/co-location/offline/dense_gds_only_prefix_caching --format perfetto
# open <run_dir>/export/perfetto_trace.json in https://ui.perfetto.dev
```

Layerwise verification workflow (see
`examples/architecture/co-location/offline/dense_layerwise_prefix_caching.sh`):

```bash
bash examples/architecture/co-location/offline/dense_layerwise_prefix_caching.sh
python -m frontier.trace check  outputs/examples/co-location/offline/dense_layerwise_prefix_caching
python -m frontier.trace export outputs/examples/co-location/offline/dense_layerwise_prefix_caching --format perfetto
# open <run_dir>/export/perfetto_trace.json in https://ui.perfetto.dev
```

RPS verification workflow (see
`examples/architecture/co-location/offline/dense_rps_prefix_caching.sh`,
`moe_rps_prefix_caching.sh`, and the Ascend variants
`deepseek_v4_pro_ascend_rps.sh` / `kimi_k3_ascend_rps.sh` with
`RPS_IO_MODE=staged|rdma`):

```bash
bash examples/architecture/co-location/offline/dense_rps_prefix_caching.sh
python -m frontier.trace check  outputs/examples/co-location/offline/dense_rps_prefix_caching
# RPS-only rdma / MoE CPU+SSD+RPS variants:
RPS_IO_MODE=rdma bash examples/architecture/co-location/offline/dense_rps_prefix_caching.sh
bash examples/architecture/co-location/offline/moe_rps_prefix_caching.sh
```

Deployment mapping: an 8-machine x 8-GPU DP deployment is
`num_replicas=8` with one domain per replica; a single engine spanning machines
is `num_replicas=1` with `cache_domains_per_replica=<nodes>` and
`cache_domain_assignment=session_hash`. Each GPU can only access its own
machine's CPU/SSD pools; cross-domain copies of local tiers are invisible.
The optional RPS tier (`rps_ssds_per_server > 0`) is the cross-domain shared
layer behind the L1 switch.

### DeepSeek-V3 x Ascend 950PR theoretical modeling

The `theoretical` execution-time predictor (`--execution_time_predictor_config_type
theoretical`) computes per-operator roofline times from device SKU specs and
requires no profiling CSVs:

```text
t_op = max(FLOPs / (peak_tflops * compute_efficiency),
           bytes / (hbm_bandwidth * bandwidth_efficiency))
```

Key flags: `--theoretical_execution_time_predictor_config_compute_efficiency`
(default 0.35), `--theoretical_execution_time_predictor_config_bandwidth_efficiency`
(default 0.8), `--theoretical_execution_time_predictor_config_precision`
(`fp8` default / `bf16`). Device SKUs `ascend_950pr` (128 GB HBM, 1.6 TB/s,
FP8 1 PFLOPS, BF16 500 TFLOPS) and node SKU `ascend_950pr_lingqu` (8 NPU/node)
are registered. One-click recipe:

```bash
bash examples/architecture/co-location/offline/deepseek_v3_ascend_multinode_layerwise.sh
python -m frontier.trace check  outputs/examples/co-location/offline/deepseek_v3_ascend_multinode_layerwise
```

### Workload generation

Synthetic fixed-length workload:

```bash
--request_generator_config_type synthetic
--synthetic_request_generator_config_num_requests 16
--length_generator_config_type fixed
--fixed_request_length_generator_config_prefill_tokens 512
--fixed_request_length_generator_config_decode_tokens 128
--interval_generator_config_type poisson
--poisson_request_interval_generator_config_qps 1.0
```

Trace replay workload:

```bash
--request_generator_config_type trace_replay
--trace_request_generator_config_trace_file examples/fixtures/prefix_cache_shared_session_trace.csv
--trace_request_generator_config_max_tokens 128
```

Use trace replay when you need shared-prefix or known-arrival behavior.

### Execution-time predictor

| Option | Use |
|--------|-----|
| `--random_forrest_execution_time_predictor_config_enable_dummy_mode` | Use fixed dummy execution time. Good for smoke tests only. |
| `--no-random_forrest_execution_time_predictor_config_enable_dummy_mode` | Use profiling-backed ML predictors. |
| `--random_forrest_execution_time_predictor_config_linear_op_input_file` | Path to `linear_op.csv`. |
| `--random_forrest_execution_time_predictor_config_atten_input_file` | Path to `attention.csv`. |
| `--random_forrest_execution_time_predictor_config_moe_input_file` | Path to `moe.csv`. Required for MoE non-dummy runs. |
| `--random_forrest_execution_time_predictor_config_skip_cpu_overhead_modeling` | Skip CPU overhead predictor modeling for lightweight CSV smoke runs. |

When dummy mode is disabled, Frontier checks the predictor cache. If a needed model is missing, it trains from the configured CSVs and writes the trained estimator into the cache directory.

### Metrics output

| Option | Use |
|--------|-----|
| `--metrics_config_output_dir` | Metrics output root. The simulator appends `<model>/<workload>/<run_id>/`. |
| `--metrics_config_run_id` | Stable run id. Use this for reproducible output paths. |
| `--metrics_config_write_metrics` | Write metrics artifacts. |
| `--metrics_config_store_request_metrics` | Write request-level CSV metrics. |
| `--metrics_config_store_batch_metrics` | Write batch-level CSV metrics. |
| `--metrics_config_store_token_completion_metrics` | Write token completion metrics. |
| `--metrics_config_store_utilization_metrics` | Write utilization metrics. |
| `--no-metrics_config_store_plots` | Skip optional Plotly plot export. |
| `--metrics_config_store_summary_plots` | Write focused summary plots (combined TTFT/TPOT/E2E CDF, latency by arrival order, op-family breakdown, decode batch scaling) under `<output_dir>/plots/summary/`. Requires `store_plots=True`; enabled by default. |
| `--no-metrics_config_enable_chrome_trace` | Skip Chrome trace output. |
| `--no-metrics_config_write_json_trace` | Skip JSON event trace output. |

Output path format:

```text
<metrics_config_output_dir>/<model_type>/<offline_batch|online_serving>/<run_id>/
```

Common files include:

- `config.json`
- `system_metrics.json`
- `request_metrics.csv` when request metrics are enabled
- `<cluster>_batch_metrics.csv` when batch metrics are enabled
- utilization CSVs when utilization metrics are enabled
- `plots/summary/summary_*.png` when summary plots are enabled (`store_plots=True` by default)

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Release guard exits for `pd-disaggregation` or `pd-af-disaggregation`. | Disaggregated architectures are not included in `pre-release-v0.1`. | Use `--sys_arch co-location`. |
| `htsim_ndp` is missing after selecting `--cc_backend_config_type collective_sim`. | The optional `collective_sim` submodule binary has not been built. | Build `frontier/cc_backend/backends/collective-sim/sim`, or use the default co-location example `analytical` backend. |
| W&B tries to initialize. | Environment variables are not set. | Set `WANDB_DISABLED=true` and `VIDUR_DISABLE_WANDB=1`. |
| Non-dummy run fails on a missing CSV or schema mismatch. | Predictor training needs matching profiling data. | Use the profiling guide and keep CSVs under `data/profiling/compute/<device>/<model>/`. |
| Plot export warns about `kaleido`. | PNG export is optional. | Keep `--no-metrics_config_store_plots` for smoke runs, or install `kaleido` if PNGs are needed. |
