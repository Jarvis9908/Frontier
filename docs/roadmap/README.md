# Frontier Roadmap

## Overview

This roadmap lists the work planned for the next phases of Frontier. It is
organized into three horizons:

- **Near-term** — finish the disaggregation release and harden the public
  surface (docs, CLI, config, examples).
- **Mid-term** — broaden model coverage, accelerate the disaggregated
  simulation workflow, and ship a dedicated use-cases module.
- **Long-term** — deepen the core models for KV-cache scheduling, cross-cluster
  transfer, and analytical compute hardware.

Items within a horizon are not strictly ordered. Scope and timing may shift as
the release stabilizes and community feedback arrives.

## Near-term

We have released the initial version of Frontier, targeting the `co-location`
serving architecture. Disaggregated serving is next on deck.

Goal: make disaggregated serving a first-class, documented part of the public
release and smooth the on-ramp for new users.

- **PDD and AFD release.** Over the next two weeks, we will release the
  Prefill-Decode Disaggregation (PDD) and Attention-FFN Disaggregation (AFD)
  code paths: finalizing, cleaning up, and documenting them, then lifting the
  release guard so these architectures are supported on the public branch
  alongside `co-location`. Stay tuned!
- **Documentation pass.** Expand the docs set (CLI, config, profiling,
  architecture) so every supported architecture and runtime option is covered,
  with consistent terminology across the `Workload/Config`, `Fidelity Plane`,
  `Control Plane`, and `Execution Plane` concepts.
- **CLI and config conventions.** Normalize the CLI surface and config schema:
  align flag naming across architectures, document disaggregated cluster and
  transfer fields, and remove the temporary release guards once the paths are
  validated.
- **More examples.** Add runnable example scripts that cover dense and MoE
  models across co-location, PDD, and AFD, with predictable metrics output and
  the runtime optimizations (CUDA Graph, speculative decoding / MTP, prefix
  caching, chunked prefill) enabled.

## Mid-term

Goal: widen the modeling envelope and turn Frontier into a platform for
repeatable what-if studies.

- **Expanded model support.** Add calibrated support for additional
  state-of-the-art model families, including DeepSeek, Kimi, and MiniMax,
  covering their attention, MoE, and runtime characteristics.
- **Faster disaggregated simulation.** Optimize the simulation workflow for
  disaggregated architectures to reduce wall-clock time per run, so large
  design-space sweeps over PDD and AFD configurations become practical.
- **Use-cases module.** Introduce a dedicated `use-cases` module that packages
  end-to-end study scripts and analysis, including:
  - SLA-aware Pareto frontier search,
  - scheduling-policy validation,
  - heterogeneous disaggregation scenario exploration,
  - dynamic configuration / parallelism switching,
  - and additional reference cases as they mature.

## Long-term

Goal: deepen the core fidelity models so Frontier can study serving
architectures and hardware that do not exist in the current stack.

- **SSD GC long-tail latency simulation.** Model SSD garbage-collection
  stalls in the multi-level KV cache path (design:
  `docs/roadmap/ssd-gc-long-tail-latency-design.md`), with theoretical
  trigger/stall/service models, default-off regression safety, and
  low/base/high parameter sweeps.
- **Serving Engines Integration**: Support for SGLang and TensorRT-LLM frameworks.
- **Advanced KV-cache modeling.** Strengthen the `kv_cache` module so Frontier
  can simulate richer KV-cache scheduling and management policies, including
  architectures such as Dynamo and Mooncake (hierarchical caching, KV-cache
  pooling, and cross-node reuse).
- **Transfer modeling.** Improve the simulation and modeling of PDD and AFD
  transfers (KV cache and activations), capturing topology, contention, and
  scheduling effects on cross-cluster movement with higher fidelity.
- **Analytical compute simulator.** Add an analytical computation simulator
  module that estimates operator runtime from hardware specifications, enabling
  studies of future or hypothetical compute hardware without measured
  profiles.

## Trace Debugging & Visibility (completed)

The dedicated implementation plan
[trace-debug-visibility-plan.md](./trace-debug-visibility-plan.md) is complete:

- **Phase 0 - Unified trace collection**: `frontier_trace.jsonl` with span
  trees (request -> batch -> stage -> operator), DES event causality, and
  request lifecycles.
- **Phase 1 - Standard-format export**: Perfetto / Speedscope / CSV exporters
  and the `python -m frontier.trace export` CLI.
- **Phase 2 - Self-contained HTML report**: implemented, but shelved pending UX
  rework (Perfetto remains the primary viewing surface).
- **Phase 3 - query / check / diff CLI**: SQLite-backed read-only SQL, 15
  invariant checks, run-to-run diffing, plus automatic post-simulation checks
  and pytest integration.

Phase 4 (dynamic replay / step debugging) is a far-term item and has not
started.

## DeepSeek-V4-Pro / Kimi-K3 Numerical Simulation (completed)

The design and acceptance documentation for theoretical Ascend 950PR
simulation of DeepSeek-V4-Pro (CSA/HCA sparse-MLA) and Kimi-K3 (KDA linear
attention + Gated MLA + Latent MoE) is complete:

- [deepseek-v4-kimi-k3-simulation-design.md](./deepseek-v4-kimi-k3-simulation-design.md)
  — architecture, operator/roofline formulas, KV/state cache layouts,
  parallel topologies (V4: 64 NPU; K3: 128 NPU), and P8–P11 phase plan.
- [deepseek-v4-kimi-k3-numerical-acceptance.md](./deepseek-v4-kimi-k3-numerical-acceptance.md)
  — unit/formula acceptance plus end-to-end layerwise and GDS/SSD results.

Phase P8 (V4 roofline), P9 (V4 heterogeneous multi-level cache), P10 (K3 KDA/
MLA numerical model) and P11 (K3 state-cache multi-tiering) are implemented.
