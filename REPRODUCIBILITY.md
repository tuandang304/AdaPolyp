# Reproducibility guide

This file documents the software versions, hardware, run IDs, seeds, commands, expected runtimes, and sources of non-determinism for the AdaPolyp benchmark results. In the code and logs, AdaPolyp is named `dang` or `DANG (R2-b)`.

## 1. Software environment and installation

`pyproject.toml` and `uv.lock` specify `requires-python = ">=3.10"`. CPython patch versions recorded in the run logs (`Using CPython ...`):

| CPython | Runs |
|---|---|
| `3.13.15` | Kaggle T4 runs `842016dd`, `9963f524`, `87b2758d`, `27a7c9d3`, `0afcc5a7`, `fb86a0e1`, `8f89680e`, `28d364fe`, `77e8b315`, `2709562b`, `e733ff21`, `65d742b1`, `0ddfed1b`, `5fa721d1`, `55037939`, `73f86fbe`, `ba33170f`; local CPU eval-only runs `7e80a4ed`, `fd024fb1` |
| `3.13.16` | Kaggle 2×T4 runs `8d12aafd`, `8ec0b1a9`, `bf3d0547`, `cf71ed4a`, `b07ab82e`, `619a3d31`, `dfa84b62`, `68485054`, `7d3530b9`, `fbf0cf6f`, `18d66423`; eval-only runs `eval27a7c9d3`, `eval0afcc5a7` |
| `3.11.11` | Superseded Modal runs `48489f3c`, `7b7d6418`, `e41198e5` |
| `3.13.18` | Superseded Colab run `951d48ef` |

Direct dependencies locked in `uv.lock`:

| Package | Locked version(s) | Notes |
|---|---|---|
| `torch` | `2.14.1` | `2.14.1+cu130` on Linux CUDA T4 hosts |
| `torchvision` | `0.29.1` | Identical across all reported runs |
| `timm` | `1.0.30` | Identical across all reported runs |
| `numpy` | `2.5.4` (`>=3.12`), `2.4.6` (`3.11.*`), `2.2.6` (`<3.11`) | `2.5.4` on Kaggle/Colab/local CPU; `2.4.6` on superseded Modal runs |
| `scipy` | `1.18.1` (`>=3.12`), `1.17.1` (`3.11.*`), `1.15.3` (`<3.11`) | Used by `scripts/aggregate_bench.py` |
| `opencv-python-headless` | `4.14.0.94` | SegDINO commit `f32a54a` (`5fa721d1`) locked `5.0.0.93` (same `torch`/`torchvision`/`timm`/`numpy`) |
| `pillow` | `13.0.0` (`>=3.11`), `12.3.0` (`<3.11`) | Image decoding and mask export |
| `pyarrow` | `26.0.0` (`>=3.11`), `25.0.1` (`<3.11`) | Dataset loading |
| `huggingface-hub` | `2.2.0` | Dataset and pretrained weight downloads |

Install the locked environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

Datasets download on first use (see `README.md`) and are deduplicated against the 1,450 training images on every run. The logs print `BENCH_MANIFEST_SHA256_16`: `c04f65738ec0ce8b` for the 6 cohorts without PolypDB, and `15cccbab5b0ea95f` for all 7 cohorts including PolypDB. Kept frame lists are stored in `results/manifests/`.

## 2. Hardware and provenance per reported result

### Final reported runs

| Result (paper table / row) | Run ID(s) | Hardware & parallelism | Precision | Seeds | Runtime (wall-clock; train) |
|---|---|---|---|---|---|
| AdaPolyp (`dang`, `R2-b`), Tables 2-8 (6 cohorts) | `842016dd` (s42), `9963f524` (s43-46) | Kaggle 2× Tesla T4 (15 GB); `842016dd` on 1 GPU, `9963f524` 1 seed/GPU in parallel (not DDP) | Train fp16 AMP (`v5_vit_fp32=true`); eval fp16 autocast + fp16 weights (`v12_eval_half=true`) | 42 (`842016dd`), 43-46 (`9963f524`) | `54m00s` (`27.6 min` train, `82.6 s/ep`); `1h22m` (`26.4-27.9 min/seed`, `81.3 s/ep`) |
| AdaPolyp (`dang`, `R2-b`), Tables 2, 4 (PolypDB) | `7e80a4ed` | Local CPU (eval-only from `842016dd` + `9963f524` saved `*_fp16.pth`) | CPU fp32 from fp16 weights | 42-46 | `48m48s` (PolypDB + ETIS parity check) |
| Ablation A1: no prototype head (`v12_proto=false`), Table 6 | `87b2758d` (6 cohorts), `fd024fb1` (PolypDB) | `87b2758d`: Kaggle 2× T4 (1 seed/GPU); `fd024fb1`: local CPU (eval-only) | `87b2758d`: fp16 AMP (`v5_vit_fp32=true`); `fd024fb1`: CPU fp32 from fp16 weights | 42-46 | `1h34m` (`26.1-28.9 min/seed`, `81.6 s/ep`); `44m59s` (`2,699 s` CPU eval) |
| Ablation A2: no Conv-LoRA (`v5_lora_blocks=0`), Table 6 | `27a7c9d3` | Kaggle 2× T4 (1 seed/GPU) | fp16 AMP (`v5_vit_fp32=true`) | 42-46 (6 cohorts) | `54m30s` (`12.8-13.3 min/seed`, `39.1 s/ep`) |
| Ablations A2 and A3, Table 6 (PolypDB) | `eval27a7c9d3` (A2), `eval0afcc5a7` (A3) | Kaggle 2× T4 (1 seed/GPU), eval-only from the saved `*_fp16.pth` of `27a7c9d3` and `0afcc5a7` | T4 fp32 from fp16 weights | 42-46 | `11m25s` (A2), `11m57s` (A3), PolypDB + ETIS parity check |
| Ablation A3: pyramid + SAD only, Table 6 | `0afcc5a7` | Kaggle 2× T4 (1 seed/GPU) | fp16 AMP (`v5_vit_fp32=true`) | 42-46 (6 cohorts) | `55m01s` (`11.9-12.7 min/seed`, `37.0 s/ep`) |
| Ablation A4: no Fourier amplitude mixing, Table 6 | `619a3d31` | Kaggle 2× T4 (1 seed/GPU) | fp16 AMP (`v5_vit_fp32=true`) | 42-46 (7 cohorts) | `2h07m` (`7,643 s`; `29.5-31.0 min/seed`, `91.0 s/ep`) |
| Decoder variant `V12-b` (fg/bg + PASSE), Table 7 | `fb86a0e1` (s42), `8f89680e` (s43-46) | Kaggle 2× T4 (`fb86a0e1` 1 GPU; `8f89680e` 1 seed/GPU) | fp16 AMP (`v5_vit_fp32=true`) | 42, 43-46 (6 cohorts) | `39m47s` (`30.3 min`, `90.9 s/ep`); `1h34m` (`32.3-33.4 min/seed`, `98.5 s/ep`) |
| Decoder variant `R2-c` (query decoder), Table 7 | `28d364fe` (s42), `77e8b315` (s43-46) | Kaggle 2× T4 (`28d364fe` 1 GPU; `77e8b315` 1 seed/GPU) | fp16 AMP (`v5_vit_fp32=true`) | 42, 43-46 (6 cohorts) | `53m36s` (`27.8 min`, `83.4 s/ep`); `1h24m` (`27.3-28.3 min/seed`, `83.3 s/ep`) |
| PraNet (`pranet`, 19 epochs), Tables 2-5, 8 | `2709562b` | Kaggle 2× T4 (1 seed/GPU) | fp32 | 42-46 (7 cohorts) | `3h24m` (`62.2-70.1 min/seed`, `206.8 s/ep`) |
| PraNet-V2 (`pranet_v2`, 29 epochs), Tables 2-5, 8 | `e733ff21` (s42-43), `65d742b1` (s44-46), `0ddfed1b` (dup s46) | Kaggle 2× T4 (`e733ff21`, `65d742b1` 1 seed/GPU; `0ddfed1b` 1 GPU) | fp32 | 42-43 (`e733ff21`), 44-46 (`65d742b1`, s46 counted here), dup 46 (`0ddfed1b`) | `e733ff21`: timeout at `21,600 s` (`6h00m`) during s44/45 (`197.3`, `202.4 min`, `414.4 s/ep`); `65d742b1`: `8h23m` (`203.5-206.5 min/seed`, `423.4 s/ep`); `0ddfed1b`: `3h33m` (`203.9 min`, `421.8 s/ep`) |
| SegDINO (`segdino`, 50 epochs, 256×256), Tables 2-5, 8 | `5fa721d1` | Kaggle 2× T4 (1 seed/GPU) | fp32 | 42-46 (7 cohorts) | `1h02m` (`17.2-17.4 min/seed` paired, `11.2 min` solo s46; `19.2 s/ep` mean) |
| Polyp-PVT (`polyp_pvt`, 99 epochs), Tables 2-5, 8 | `8d12aafd` (s42), `8ec0b1a9` (s43), `bf3d0547` (s44), `cf71ed4a` (s45), `b07ab82e` (s46) | Kaggle 2× T4, DDP across both GPUs (`bench_ddp=true`, `SyncBatchNorm`, global batch 16 = 8/GPU) | fp32 (`bench_official_amp=false`) | 42 (`8d12aafd`), 43-46 (`8ec0b1a9`-`b07ab82e`) | `8d12aafd` `21,649 s` (`349.7 min` train); `8ec0b1a9` `21,178 s` (`343.6 min`); `bf3d0547` `21,239 s` (`345.4 min`); `cf71ed4a` `20,684 s` (`335.9 min`); `b07ab82e` `21,143 s` (`343.7 min`) |
| Polyp-PVT with Fourier amplitude mixing (`bench_official_amp_mix=0.5`), Table 6 | `dfa84b62` (s42), `68485054` (s43), `7d3530b9` (s44), `fbf0cf6f` (s45), `18d66423` (s46) | Kaggle 2× T4, DDP as for Polyp-PVT | fp32 | 42-46 (7 cohorts) | `334.8-347.3 min` train per seed |
| One-host latency & compute, Tables 7, 8, Fig. 5 | `55037939`, `73f86fbe`, `ba33170f` | Kaggle 1× T4 (`cuda:0` of 2× T4 kernel, single process) | Eager fp16 autocast, fp16 weights (`half`), CUDA-graph `half` | N/A (50 warm-up + 300 timed × 2 passes) | `22m49s`, `32m21s`, `12m34s` (`ba33170f` adds SegDINO and supplies final timings) |

Notes:
- **Polyp-PVT with amplitude mixing**: the official recipe plus the amplitude mixing of AdaPolyp at the same, untuned probability 0.5. Images are mixed once per batch over the global batch of 16, and the three training scales share the mixed batch. The draws come from a separate generator (seed `1000 * seed + epoch`), so the data order is that of the run without mixing. These runs were scored on PolypDB after the confirmatory test.
- **Polyp-PVT DDP**: Only Polyp-PVT uses `bench_ddp=true` (`DistributedDataParallel` + `SyncBatchNorm` across both T4s, per-GPU batch 8 = official single-GPU batch 16, fp32, 99 epochs), because one seed on a single T4 (`~14 h`) exceeds Kaggle's `12 h` session limit. Rank 0 writes `ckpt_polyp_pvt_seed<N>.pt` after each epoch for resumption via `bench_resume_ckpt=<path>`.
- **PraNet-V2 seed 46**: `scripts/aggregate_bench.py` reads `["e733ff21", "65d742b1", "0ddfed1b"]` in order and keeps the first summary per seed, so seeds 42-43 come from `e733ff21` and seeds 44-46 (including seed 46) come from `65d742b1`.

### Superseded runs

These runs were replaced so that all reported models are trained on Kaggle T4s. Their logs are in `results/logs_superseded/`, their statistics in `results/bench_metrics_original_hw.json`. `results/hardware_compare.csv` compares both versions.

| Result | Run ID(s) | Hardware | Precision | Seeds | Runtime (wall-clock; train) |
|---|---|---|---|---|---|
| Polyp-PVT (Tables 2-5) | `48489f3c` (s42), `7b7d6418` (s43-44), `e41198e5` (s45-46) | Modal, 1 GPU (GPU model unverified in log stdout; inferred NVIDIA A100 from `41.4-41.8 s/ep` and experiment metadata) | fp32 (`bench_official_amp=false`) | 42-46 (7 cohorts) | `1h16m` (`68.3 min`); `2h26m` (`68.6`, `68.4 min`); `2h29m` (`68.9`, `69.0 min`) |
| Ablation A4 (Table 6) | `951d48ef` | Google Colab, 1× Tesla T4 (sequential) | fp16 AMP (`v5_vit_fp32=true`) | 42-46 (7 cohorts) | `3h13m` (`11,588 s`; `30.3-30.4 min/seed`, `91.0 s/ep`) |

## 3. Seeds and dispatch

Every model and ablation uses the five seeds `42, 43, 44, 45, 46`. Both settings below live in `ExperimentConfig` (`src/dang/config.py`) and apply under the default `protocol=bench` (`src/dang/bench/runner.py`):

- `bench_seeds` (`tuple[int, ...]`, default `(42,)`; e.g., `bench_seeds=42,43,44,45,46`): seed list to run. (`seed` and `seeds` in `config.py` belong only to the unused legacy `protocol=dang` path.) Before each seed, `run_one_seed` seeds Python `random`, `numpy`, `torch`, and `torch.cuda` (plus seeded `torch.Generator`s for AdaPolyp `DataLoader`s, or `DistributedSampler(..., seed=seed)` under `bench_ddp=true`). When `>=2` GPUs are visible with `bench_ddp=false` and `len(bench_seeds) > 1`, `main_bench` forks one worker per GPU (`CUDA_VISIBLE_DEVICES=0, 1, ...`) and assigns seeds round-robin (`seeds[i::n_gpu]`).
- `bench_dump_seed` (`int | None`, default `42`; pass `none` to disable): writes binary `352×352` PNG prediction masks (threshold `0.5`) for every evaluated cohort of the matching seed to `$ORX_OUTPUT_DIR/pred_masks_<bench_model>_seed<seed>.zip` (or `outputs/...` when `ORX_OUTPUT_DIR` is unset).

## 4. Exact run commands

All training, evaluation, and latency jobs use `uv run --locked python -m dang.train [key=value ...]` where every key is a field of `ExperimentConfig` (`src/dang/config.py`). Outputs go to `$ORX_OUTPUT_DIR` or `outputs/`.

```bash
S=bench_seeds=42,43,44,45,46

# AdaPolyp main model (defaults: bench_model=dang, v12_decoder=sad, v12_proto=true, v5_lora_blocks=12, amp_mix_prob=0.5)
uv run --locked python -m dang.train $S

# Held-out PolypDB evaluation from saved fp16 weights without retraining (reproduces 7e80a4ed)
# Add ",ETIS-LaribPolypDB" to bench_eval_cohorts to reproduce the ETIS parity check.
uv run --locked python -m dang.train $S bench_polypdb=true bench_eval_cohorts=PolypDB \
    bench_eval_weights=outputs bench_dump_seed=none
# When weights span two run directories (842016dd, 9963f524), pass comma-separated paths:
#   bench_eval_weights=/path/to/s42_dir,/path/to/s43_46_dir

# Component ablations (Table 6)
uv run --locked python -m dang.train $S v12_proto=false                           # A1: no prototype head
uv run --locked python -m dang.train $S v12_proto=false bench_polypdb=true \
    bench_eval_cohorts=PolypDB bench_eval_weights=outputs bench_dump_seed=none   # A1 PolypDB eval-only (fd024fb1)
uv run --locked python -m dang.train $S v5_lora_blocks=0                          # A2: no Conv-LoRA
uv run --locked python -m dang.train $S v12_proto=false v5_lora_blocks=0          # A3: pyramid + SAD only
uv run --locked python -m dang.train $S v5_lora_blocks=0 bench_polypdb=true \
    bench_eval_cohorts=PolypDB bench_eval_weights=outputs bench_dump_seed=none   # A2 PolypDB eval-only (eval27a7c9d3)
uv run --locked python -m dang.train $S v12_proto=false v5_lora_blocks=0 bench_polypdb=true \
    bench_eval_cohorts=PolypDB bench_eval_weights=outputs bench_dump_seed=none   # A3 PolypDB eval-only (eval0afcc5a7)
uv run --locked python -m dang.train $S amp_mix_prob=0 bench_polypdb=true         # A4: no Fourier amplitude mixing

# Decoder comparison (Table 7)
uv run --locked python -m dang.train $S v12_decoder=dual v12_passe=true           # V12-b: fg/bg decoder + PASSE
uv run --locked python -m dang.train $S v12_decoder=query                         # R2-c: fg/bg query decoder

# Retrained baselines, official recipes in fp32 (Tables 2-5)
uv run --locked python -m dang.train $S bench_model=pranet bench_polypdb=true
uv run --locked python -m dang.train bench_seeds=42,43 bench_model=pranet_v2 bench_polypdb=true
uv run --locked python -m dang.train bench_seeds=44,45,46 bench_model=pranet_v2 bench_polypdb=true bench_dump_seed=none
uv run --locked python -m dang.train $S bench_model=segdino bench_polypdb=true

# Polyp-PVT DDP over 2 GPUs (one seed per 2xT4 kernel; bench_ddp requires len(bench_seeds)==1 and n_gpu>=2)
for s in 42 43 44 45 46; do
  uv run --locked python -m dang.train bench_model=polyp_pvt bench_seeds=$s bench_ddp=true bench_polypdb=true
done
# Resume an interrupted Polyp-PVT DDP seed after the last saved epoch:
#   uv run --locked python -m dang.train bench_model=polyp_pvt bench_seeds=42 bench_ddp=true bench_polypdb=true \
#       bench_resume_ckpt=outputs/ckpt_polyp_pvt_seed42.pt

# Polyp-PVT with Fourier amplitude mixing (Table 6, last row)
for s in 42 43 44 45 46; do
  uv run --locked python -m dang.train bench_model=polyp_pvt bench_seeds=$s bench_ddp=true bench_polypdb=true \
      bench_official_amp_mix=0.5 bench_dump_seed=none
done

# One-host latency, GMACs, and parameter benchmark (Tables 7, 8, Fig. 5)
uv run --locked python -m dang.train bench_only=true v12_cache_rope=true
```

### Aggregation, tables, manifests, and figures

`scripts/aggregate_bench.py` parses `BENCH_SEED_SUMMARY_JSON` (identical to `outputs/bench_summary_<model>_seed<s>.json`) and `BENCH_PER_IMAGE` lines from `results/logs/<group>__<run_id>.log.gz` matching its `GROUPS` dict:

```bash
uv run --locked python scripts/aggregate_bench.py                      # -> results/bench_metrics.json
uv run --locked python scripts/bench_tables.py                         # -> results/tables/tab_*_rows.tex (Tables 2-8)
uv run --locked python scripts/robustness_stats.py                     # -> results/robustness_stats.json
uv run --locked python scripts/failure_decomposition.py                # -> printed: gain over Polyp-PVT from failed frames (Section V-A)
uv run --locked python scripts/hardware_compare.py                     # -> results/tables/tab_hw_rows.tex, results/hardware_compare.csv
uv run --locked python scripts/export_manifests.py                     # -> results/manifests/<cohort>.txt
uv run --locked --with matplotlib python scripts/per_centre.py         # -> results/figures/per_centre.pdf (Fig. 4)
uv run --locked --with matplotlib python scripts/accuracy_latency.py   # -> results/figures/accuracy_latency.pdf (Fig. 5)
```

To aggregate your own logs, pass a directory of `<group>__<run_id>.log.gz` files as the first argument to `scripts/aggregate_bench.py` and update `GROUPS` to match your run IDs.

## 5. Expected runtime on Kaggle 2× T4

Measured values come from the Kaggle run logs (`bench_summary` / `trained in` lines and run wall-clock):

| Run / model | Epochs | Global batch | Mean s/epoch | Train time / seed | Wall-clock (5 seeds on 2× T4) |
|---|---|---|---|---|---|
| AdaPolyp (`dang`), 6 cohorts | 20 | 16 | `81.3-82.6 s` | `26.4-27.9 min` | `~1h22m` (s43-46) + `54m` (s42) |
| Ablation A1 (`v12_proto=false`), 6 cohorts | 20 | 16 | `81.6 s` | `26.1-28.9 min` | `1h34m` |
| Ablation A2 (`v5_lora_blocks=0`), 6 cohorts | 20 | 16 | `39.1 s` | `12.8-13.3 min` | `54m30s` |
| Ablation A3 (`v12_proto=false v5_lora_blocks=0`) | 20 | 16 | `37.0 s` | `11.9-12.7 min` | `55m01s` |
| Ablation A4 (`amp_mix_prob=0`), 7 cohorts | 20 | 16 | `91.0 s` | `29.5-31.0 min` | `2h07m` |
| Decoder `V12-b`, 6 cohorts | 20 | 16 | `90.9-98.5 s` | `30.3-33.4 min` | `1h34m` (s43-46) + `40m` (s42) |
| Decoder `R2-c`, 6 cohorts | 20 | 16 | `83.3-83.4 s` | `27.3-28.3 min` | `1h24m` (s43-46) + `54m` (s42) |
| PraNet | 19 | 16 | `206.8 s` | `62.2-70.1 min` | `3h24m` |
| PraNet-V2 | 29 | 8 | `414.4-423.4 s` | `197.3-206.5 min` | Split: `~6h` (s42-43) + `8h23m` (s44-46) |
| SegDINO (`256×256`) | 50 | 4 | `19.2 s` | `17.2-17.4 min` (paired), `11.2 min` (solo) | `1h02m` |
| Polyp-PVT (`bench_ddp=true`, 2 GPUs/seed) | 99 | 16 (8/GPU) | `203-211 s` | `335.9-349.7 min` | `≈6 h` per seed (1 seed per kernel) |
| Polyp-PVT with amplitude mixing (`bench_official_amp_mix=0.5`) | 99 | 16 (8/GPU) | `203-210 s` | `334.8-347.3 min` | `≈6 h` per seed (1 seed per kernel) |
| Eval-only PolypDB + ETIS (5 seeds) | 0 | N/A | N/A | N/A | `45-49 min` on local CPU (`103-132 s/seed` in `619a3d31`; `61-100 s/seed` for baselines on T4) |
| Latency benchmark (`bench_only=true`) | 0 | 1 / 8 | N/A | N/A | `12m34s-32m21s` |

## 6. Known sources of non-determinism

- **Mixed precision vs fp32 across model families**: AdaPolyp and its ablations train on T4 (`sm_75`) with fp16 AMP and `GradScaler`, keeping the frozen DINOv3 ViT-S/16 backbone in fp32 (`v5_vit_fp32=true`, because block-0 attention logits reach `~2.2e6` and overflow fp16). Checkpoints store fp16 tensors (`weights_dang_seed<N>_fp16.pth`). GPU evaluation runs fp16 autocast plus pure-fp16 weights (`v12_eval_half=true`); CPU eval-only runs (`7e80a4ed`, `fd024fb1`) upcast saved fp16 weights to fp32 (`v12_eval_half` applies only when `device.type == "cuda"`). On ETIS-LaribPolypDB, GPU vs CPU parity is within `<=0.0039` Dice percentage points. The PolypDB scores of A2 and A3 (`eval27a7c9d3`, `eval0afcc5a7`) use the same fp32 evaluation on a T4; their ETIS scores match the training runs within `0.014` points, and A2 seeds 42-44 scored on both CPU and T4 agree on PolypDB to four decimals. All retrained baselines (`pranet`, `polyp_pvt`, `pranet_v2`, `segdino`) train and evaluate in fp32 (`bench_official_amp=false`).
- **cuDNN and CUDA non-determinism**: `run_one_seed` (`src/dang/bench/runner.py`) seeds RNGs, but unlike the unused `protocol=dang` path in `src/dang/train.py`, `protocol=bench` does not set `torch.backends.cudnn.deterministic = True` or `torch.use_deterministic_algorithms(True)` (and does not apply PraNet-V2's `cudnn.enabled = False`). Backward passes through `F.interpolate` and cuDNN kernels produce run-to-run variation even on identical hardware: PraNet-V2 seed 46 trained twice on Kaggle T4 scored `76.69` ETIS / `86.12` PolypDB Dice in `65d742b1` vs `77.81` ETIS / `86.36` PolypDB Dice in `0ddfed1b`.
- **Hardware and DDP batch-sharding differences for the same seed**: Different GPU architectures, Python/`numpy` minor versions, and switching from single-GPU `DataLoader(shuffle=True)` to 2-GPU `DistributedSampler` + `SyncBatchNorm` (`bench_ddp=true`, splitting global batch 16 into 2×8 shards) produce different scores for the same seed. For Polyp-PVT seed 42, micro Dice moved from `77.14` (`77.1440`) on Modal single-GPU (`48489f3c`, CPython `3.11.11`, `numpy 2.4.6`) to `74.66` (`74.6636`) on Kaggle 2×T4 DDP (`8d12aafd`, CPython `3.13.16`, `numpy 2.5.4`) on ETIS-LaribPolypDB, from `87.02` to `86.71` on PolypDB, and from `91.85` to `92.20` on Kvasir. The largest shift of a single seed is `7.3` points (seed 46 on ETIS, `70.69` to `77.96`); the five-seed means move by at most `1.4` points. `results/hardware_compare.csv` lists both versions.
