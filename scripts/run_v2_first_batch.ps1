# v2 first batch: GC grid (core) then realistic boundary, sequential.
$env:PYTHONPATH = "E:\code\llm_simulator\Frontier"
Set-Location "E:\code\llm_simulator\Frontier"

python scripts/experiment_ssd_gc_longtail_v2.py `
  --phase v2_gc_grid --workers 8 --resume `
  --qps-file outputs/experiments/ssd_gc_longtail_v2/qps_file.json

python scripts/experiment_ssd_gc_longtail_v2.py `
  --phase v2_boundary --workers 8 --resume `
  --qps-file outputs/experiments/ssd_gc_longtail_v2/qps_file.json
