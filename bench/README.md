# MRT3 vs YuE2-MLX Controlled Benchmark Suite (`bench/`)

This directory contains the reproducible, single-GPU-serialized benchmark and telemetry harness comparing **Google Magenta RealTime 3 (MRT3, MLX port)** against **YuE2-MLX (3B native MLX pipeline, read-only reference at `/Users/vanch/yue2-mlx`)**.

## Shared Inputs (`shared_inputs.json`)
All three shared source tracks are read-only inputs from `/Users/vanch/yue2-mlx/inputs/covers/`:
1. `see_tinh_chorus_30s` (`see_tinh_chorus_30s.wav`, 30.00s, 44.1 kHz stereo PCM, -7.5 LUFS) — upbeat dance-pop full mix.
2. `see_tinh_vocals_30s` (`separated/htdemucs/see_tinh_chorus_30s/vocals.wav`, 30.00s, 44.1 kHz stereo PCM, -13.4 LUFS) — isolated dry vocal stem for live accompaniment testing.
3. `tiaolouji_chorus_28s` (`tiaolouji_chorus_orig.mp3`, 28.51s decoded, 44.1 kHz stereo, -9.9 LUFS) — emotional pop ballad mix.

48 kHz PCM WAV reference copies for side-by-side listening and verification are stored in `/Users/vanch/magenta-rt3-mlx/outputs/compare_yue2/inputs/`.

## Benchmark Matrix (16 Output WAVs)
- **YuE2-MLX (6 runs)**:
  - `cover` (`melody-full` / `melody-vocal`), `--steps 8 --precision bf16`, across all 3 shared tracks (`see_tinh_chorus_30s`, `see_tinh_vocals_30s`, `tiaolouji_chorus_28s`).
  - `cover` (`melody-full`), `--steps 32 --precision bf16`, on `see_tinh_chorus_30s`.
  - `generate` (`cot=melody` with `see_tinh_clean_melody.abc`, no transcription overhead), `--steps 8` and `--steps 32`, on `see_tinh_chorus_30s`.
- **MRT3 MLX A2A (10 runs)**:
  - Official `mrt3_base` (`mrt3_base.mlxfn`, 8-bit) across all 3 shared tracks × 3 roles (`bass`, `drums`, `bass+drums+other`) = 9 streaming runs.
  - 4-bit probe `mrt3_base_q4_probe` (`mrt3_base_q4_probe.mlxfn`) on `see_tinh_chorus_30s` (`bass+drums+other`) = 1 low-memory comparison run.

## Scripts
- `telemetry.py`: Unified Darwin `libproc` (`phys_footprint`, `lifetime_max_phys_footprint`, `host_statistics64` swap-outs) + `psutil` RSS + `mlx.core.get_peak_memory()` sampler.
- `audio_metrics.py`: Pure-CPU audio validator (`ffprobe`, `ffmpeg -af ebur128=peak=true` for LUFS / LRA / True Peak dBTP, and FFT spectral centroid / bandwidth / rolloff / flatness / band energy ratios).
- `run_yue2_bench.py`: Runs YuE2-MLX `cover` and `generate` in isolated subprocesses using `/Users/vanch/yue2-mlx/.runtime/bin/python` (never modifying `/Users/vanch/yue2-mlx`), exporting 48 kHz stereo WAVs into `outputs/compare_yue2/` and raw telemetry into `bench/yue2_raw_results.json`.
- `run_mrt3_bench.py`: Runs MRT3 `MagentaRTA2AMlxfn` streaming frame-by-frame (`1920 samples = 40 ms @ 48 kHz` per step) in isolated worker subprocesses using `.venv/bin/python`, measuring cold start, per-frame step latency percentiles vs the `40 ms` (25 Hz) real-time threshold, RTF, memory, and audio quality into `bench/mrt3_raw_results.json`.
- `aggregate_results.py`: Validates all `.wav` outputs (existence, non-silence, CPU-verified audio metrics) and merges `yue2_raw_results.json`, `mrt3_raw_results.json`, and `outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json` into `reports/benchmark_results.json`.

## Usage

> **GPU Mutex Rule**: Never run YuE2-MLX and MRT3 GPU workloads concurrently.

```bash
# 1. Dry-run case lists (CPU-only)
/Users/vanch/yue2-mlx/.runtime/bin/python bench/run_yue2_bench.py --dry-run
/Users/vanch/magenta-rt3-mlx/.venv/bin/python bench/run_mrt3_bench.py --dry-run

# 2. Run YuE2-MLX benchmark suite (writes only under magenta-rt3-mlx)
/Users/vanch/yue2-mlx/.runtime/bin/python bench/run_yue2_bench.py --overwrite

# 3. Run MRT3 A2A streaming benchmark suite
/Users/vanch/magenta-rt3-mlx/.venv/bin/python bench/run_mrt3_bench.py

# 4. Aggregate and verify all WAV metrics into reports/benchmark_results.json (CPU-only)
/Users/vanch/yue2-mlx/.runtime/bin/python bench/aggregate_results.py --reanalyze-audio
```
