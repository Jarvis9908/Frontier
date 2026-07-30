# DeepSeek-V3 64-NPU parallelism screening

This experiment follows vLLM's parallel-group semantics.

For a normal MoE deployment with expert parallelism enabled:

`world size = PP × TP × DP`

`EP size = TP × DP`

EP is derived by vLLM and is not an independent user-configured dimension.
For `PP=1`, all 64 NPUs therefore belong to one EP group, regardless of how
the 64 ranks are factored into Attention TP and DP.

## Valid PP=1 candidates

| vLLM flags | Attention layout | Derived expert layout |
|---|---|---|
| `--tensor-parallel-size 1 --data-parallel-size 64 --enable-expert-parallel` | TP1 × DP64 | EP64 |
| `--tensor-parallel-size 2 --data-parallel-size 32 --enable-expert-parallel` | TP2 × DP32 | EP64 |
| `--tensor-parallel-size 4 --data-parallel-size 16 --enable-expert-parallel` | TP4 × DP16 | EP64 |
| `--tensor-parallel-size 8 --data-parallel-size 8 --enable-expert-parallel` | TP8 × DP8 | EP64 |

The corresponding Frontier mapping is:

- `attn_tensor_parallel_size = TP`
- `attn_data_parallel_size = DP`
- `moe_tensor_parallel_size = 1`
- `moe_expert_parallel_size = TP × DP`

There is no additional MoE-DP factor.

## Model-specific interpretation

DeepSeek-V3 uses MLA, so vLLM recommends considering low TP with Attention DP
and EP for the experts. TP1 replicates attention weights on every DP rank,
while TP greater than one shards attention weights inside each DP group.

The trade-off is not simply "smaller EP is faster": EP remains 64 in all
PP1 candidates. Lower TP gives more independent Attention-DP lanes and avoids
some TP attention collectives, while higher TP reduces attention weight
replication and gives each DP rank a larger portion of a fixed cluster-wide
batch. Comparisons must hold cluster-wide QPS/token load constant; assigning
the same batch to every DP rank would give low-TP configurations more work and
would not be a fair performance comparison.

The machine-readable screening result is written by:

```powershell
.\.venv\Scripts\python.exe scripts\deepseek_v3_parallel_sweep.py `
  --output outputs\deepseek_v3_ssd_gc\parallel_sweep.csv
```
