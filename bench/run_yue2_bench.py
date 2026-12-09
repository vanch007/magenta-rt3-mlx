#!/usr/bin/env python3
"""Controlled benchmark runner for native YuE2-MLX (/Users/vanch/yue2-mlx, read-only).

Runs YuE2-MLX CLI (`cover` and `generate`) in isolated subprocesses using
/Users/vanch/yue2-mlx/.runtime/bin/python without writing anything inside
/Users/vanch/yue2-mlx/. All intermediate artifacts, exported .wav files, and
telemetry JSONs are written strictly under /Users/vanch/magenta-rt3-mlx/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
YUE2_ROOT = Path("/Users/vanch/yue2-mlx")
YUE2_PYTHON = YUE2_ROOT / ".runtime/bin/python"
YUE2_MODEL = YUE2_ROOT / "models/mlx-Yue2-3B"
YUE2_VAE = YUE2_ROOT / "models/YuE2-Vae"
YUE2_HF_CACHE = YUE2_ROOT / "models/hf-cache"
YUE2_SHAPSHOT_SHEETSAGE = (
    YUE2_HF_CACHE
    / "models--m-a-p--SheetSage2/snapshots/eab522a8168e8b8b8c4856bf8609cd86198f01fe"
)
YUE2_SNAPSHOT_MERT = (
    YUE2_HF_CACHE
    / "models--m-a-p--MERT-v2-FullSong/snapshots/d8ba1c745e733b3908ce6ad16ebeb17ac7600a42"
)

COMPARE_DIR = REPO_ROOT / "outputs/compare_yue2"
RUNS_DIR = COMPARE_DIR / "_yue2_runs"
RAW_RESULTS_PATH = BENCH_DIR / "yue2_raw_results.json"

sys.path.insert(0, str(BENCH_DIR))
from audio_metrics import analyze_audio_file, convert_to_wav  # noqa: E402
from telemetry import GB, GIB  # noqa: E402


def build_cases(shared_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct the controlled YuE2-MLX benchmark matrix from shared_inputs.json."""
    tracks = {t["id"]: t for t in shared_cfg["tracks"]}
    cases: list[dict[str, Any]] = []

    # 1. End-to-end native cover (8-step midpoint fast) across all 3 shared inputs
    for track_id in ("see_tinh_chorus_30s", "see_tinh_vocals_30s", "tiaolouji_chorus_28s"):
        t = tracks[track_id]
        y = t["yue2"]
        cases.append(
            {
                "case_id": f"yue2_{track_id}_cover_8step",
                "track_id": track_id,
                "action": "cover",
                "task": y["cover_task"],
                "steps": 8,
                "solver": "midpoint",
                "precision": "bf16",
                "audio_path": t["source_path"],
                "abc_path": None,
                "request": {
                    "id": f"bench_{track_id}_cover_8step",
                    "style": y["style"],
                    "lyrics": y["lyrics"],
                    "cot": y["cot"],
                    "seed": y["seed"],
                    "generation_config": {
                        "ode_steps": 8,
                        "semantic": {"max_tokens": y["max_tokens"]},
                    },
                },
                "wav_filename": f"yue2_{track_id}_cover_8step.wav",
            }
        )

    # 2. End-to-end native cover (32-step midpoint standard fidelity) on primary 30s chorus
    t0 = tracks["see_tinh_chorus_30s"]
    y0 = t0["yue2"]
    cases.append(
        {
            "case_id": "yue2_see_tinh_chorus_30s_cover_32step",
            "track_id": "see_tinh_chorus_30s",
            "action": "cover",
            "task": y0["cover_task"],
            "steps": 32,
            "solver": "midpoint",
            "precision": "bf16",
            "audio_path": t0["source_path"],
            "abc_path": None,
            "request": {
                "id": "bench_see_tinh_chorus_30s_cover_32step",
                "style": y0["style"],
                "lyrics": y0["lyrics"],
                "cot": y0["cot"],
                "seed": y0["seed"],
                "generation_config": {
                    "ode_steps": 32,
                    "semantic": {"max_tokens": y0["max_tokens"]},
                },
            },
            "wav_filename": "yue2_see_tinh_chorus_30s_cover_32step.wav",
        }
    )

    # 3. Pure score-conditioned generation (no transcription overhead) 8-step vs 32-step
    for steps in (8, 32):
        cases.append(
            {
                "case_id": f"yue2_see_tinh_chorus_30s_generate_{steps}step",
                "track_id": "see_tinh_chorus_30s",
                "action": "generate",
                "task": None,
                "steps": steps,
                "solver": "midpoint",
                "precision": "bf16",
                "audio_path": None,
                "abc_path": y0["reference_abc_path"],
                "request": {
                    "id": f"bench_see_tinh_chorus_30s_gen_{steps}step",
                    "style": y0["style"],
                    "lyrics": y0["lyrics"],
                    "cot": "melody",
                    "seed": y0["seed"],
                    "generation_config": {
                        "ode_steps": steps,
                        "semantic": {"max_tokens": y0["max_tokens"]},
                    },
                },
                "wav_filename": f"yue2_see_tinh_chorus_30s_generate_{steps}step.wav",
            }
        )

    return cases


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_single_case(case: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    """Execute one YuE2-MLX subprocess and extract full timing, memory, and audio metrics."""
    case_id = case["case_id"]
    run_dir = RUNS_DIR / case_id
    req_path = RUNS_DIR / f"{case_id}.request.json"
    res_monitor_json = run_dir.with_name(run_dir.name + ".resources.json")
    res_monitor_jsonl = run_dir.with_name(run_dir.name + ".resources.jsonl")

    if overwrite:
        for p in (run_dir,):
            if p.exists():
                shutil.rmtree(p)
        for p in (req_path, res_monitor_json, res_monitor_jsonl):
            if p.exists():
                p.unlink()

    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Output directory exists (pass --overwrite): {run_dir}")

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    req_path.write_text(
        json.dumps(case["request"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cmd = [
        str(YUE2_PYTHON),
        "-m",
        "lyra.cli",
        case["action"],
        str(req_path),
        "--output",
        str(run_dir),
        "--model",
        str(YUE2_MODEL),
        "--vae",
        str(YUE2_VAE),
        "--converted-dir",
        str(YUE2_MODEL),
        "--precision",
        case["precision"],
        "--steps",
        str(case["steps"]),
        "--offline",
        "--memory-budget-gib",
        "16",
        "--vae-core-frames",
        "256",
        "--require-ac",
    ]
    if case["action"] == "generate" and case["solver"] != "midpoint":
        cmd.extend(["--solver", case["solver"]])
    if case["abc_path"]:
        cmd.extend(["--abc", str(case["abc_path"])])
    if case["action"] == "cover":
        cmd.extend(
            [
                "--audio",
                str(case["audio_path"]),
                "--task",
                case["task"],
                "--transcription-model",
                str(YUE2_SHAPSHOT_SHEETSAGE),
                "--base-model",
                str(YUE2_SNAPSHOT_MERT),
                "--cache-dir",
                str(YUE2_HF_CACHE),
            ]
        )

    env = os.environ.copy()
    env["MLX_ENABLE_TF32"] = "0"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[yue2-bench] Running {case_id} ...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    wall_seconds = time.perf_counter() - t0

    if proc.returncode != 0:
        raise RuntimeError(
            f"YuE2 case {case_id} failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    song_dir = run_dir / "song" if case["action"] == "cover" else run_dir
    song_result = _load_json(song_dir / "result.json")
    trans_result = (
        _load_json(run_dir / "transcription/result.json")
        if case["action"] == "cover"
        else None
    )
    res_data = _load_json(res_monitor_json)
    sampled_max = res_data.get("sampled_maxima", {})

    timing = song_result["timing"]
    load_t = timing["load"]
    abc_t = timing["abc"]
    sem_t = timing["semantic"]

    audio_seconds = float(song_result["audio_seconds"])
    num_frames = int(sem_t["content_tokens"])
    transcription_seconds = float(trans_result["elapsed_seconds"]) if trans_result else 0.0
    model_load_seconds = float(
        load_t.get("resolve_conversion_integrity_seconds", 0.0)
        + load_t.get("ar_load_seconds", 0.0)
        + load_t.get("nar_load_seconds", 0.0)
        + load_t.get("vae_load_seconds", 0.0)
    )
    generation_only_seconds = float(
        abc_t.get("seconds", 0.0)
        + sem_t.get("seconds", 0.0)
        + timing.get("nar_seconds", 0.0)
        + timing.get("vae_seconds", 0.0)
    )
    song_e2e_seconds = float(timing["e2e_seconds"])

    # Export lossless 48kHz stereo PCM WAV into outputs/compare_yue2/
    flac_path = song_dir / "audio.flac"
    wav_path = COMPARE_DIR / case["wav_filename"]
    convert_to_wav(flac_path, wav_path, sample_rate=48000)
    audio_stats = analyze_audio_file(wav_path)

    peak_rss_bytes = int(sampled_max.get("rss_bytes", 0))
    peak_fp_bytes = int(
        sampled_max.get(
            "process_lifetime_peak_footprint_bytes",
            sampled_max.get("physical_footprint_bytes", 0),
        )
    )
    mlx_peak_bytes = int(sampled_max.get("mlx_peak_bytes", 0))
    start_swap = int((res_data.get("start") or {}).get("system_swap_out_bytes", 0))
    end_swap = int((res_data.get("end") or {}).get("system_swap_out_bytes", 0))

    record = {
        "case_id": case_id,
        "engine": "yue2-mlx",
        "track_id": case["track_id"],
        "action": case["action"],
        "task": case["task"],
        "steps": case["steps"],
        "solver": case["solver"],
        "precision": case["precision"],
        "truncated": song_result["truncated"],
        "num_frames_25hz": num_frames,
        "generated_audio_seconds": round(audio_seconds, 4),
        "cold_start": {
            "resolve_integrity_seconds": round(
                float(load_t.get("resolve_conversion_integrity_seconds", 0.0)), 4
            ),
            "ar_load_seconds": round(float(load_t.get("ar_load_seconds", 0.0)), 4),
            "nar_load_seconds": round(float(load_t.get("nar_load_seconds", 0.0)), 4),
            "vae_load_seconds": round(float(load_t.get("vae_load_seconds", 0.0)), 4),
            "generator_model_load_total_seconds": round(model_load_seconds, 4),
            "python_sheetsage_io_overhead_seconds": round(
                max(0.0, wall_seconds - song_e2e_seconds - transcription_seconds), 4
            ),
        },
        "latency": {
            "total_wall_seconds": round(wall_seconds, 4),
            "transcription_seconds": round(transcription_seconds, 4),
            "song_e2e_seconds": round(song_e2e_seconds, 4),
            "generation_only_seconds": round(generation_only_seconds, 4),
            "abc_seconds": round(float(abc_t.get("seconds", 0.0)), 4),
            "semantic_ar_seconds": round(float(sem_t.get("seconds", 0.0)), 4),
            "semantic_ar_ttft_seconds": round(float(sem_t.get("ttft_seconds", 0.0)), 4),
            "semantic_ar_output_tps": round(float(sem_t.get("output_tps", 0.0)), 4),
            "nar_seconds": round(float(timing.get("nar_seconds", 0.0)), 4),
            "vae_seconds": round(float(timing.get("vae_seconds", 0.0)), 4),
            "time_to_first_audio_seconds": round(wall_seconds, 4),
            "ar_ms_per_frame": round(float(sem_t["seconds"]) * 1000.0 / num_frames, 3),
            "nar_ms_per_frame": round(float(timing["nar_seconds"]) * 1000.0 / num_frames, 3),
            "vae_ms_per_frame": round(float(timing["vae_seconds"]) * 1000.0 / num_frames, 3),
            "amortized_gen_ms_per_frame": round(
                generation_only_seconds * 1000.0 / num_frames, 3
            ),
            "amortized_wall_ms_per_frame": round(wall_seconds * 1000.0 / num_frames, 3),
            "streaming_25hz_budget_ms": 40.0,
            "supports_realtime_streaming": False,
            "rtf_generation_only": round(generation_only_seconds / audio_seconds, 4),
            "rtf_song_e2e": round(song_e2e_seconds / audio_seconds, 4),
            "rtf_total_wall": round(wall_seconds / audio_seconds, 4),
            "normalized_30s_generation_seconds": round(
                generation_only_seconds * (30.0 / audio_seconds), 4
            ),
            "normalized_30s_total_wall_seconds": round(
                wall_seconds * (30.0 / audio_seconds), 4
            ),
        },
        "memory": {
            "peak_rss_bytes": peak_rss_bytes,
            "peak_rss_gib": round(peak_rss_bytes / GIB, 4),
            "peak_rss_gb": round(peak_rss_bytes / GB, 4),
            "peak_physical_footprint_bytes": peak_fp_bytes,
            "peak_physical_footprint_gib": round(peak_fp_bytes / GIB, 4),
            "peak_physical_footprint_gb": round(peak_fp_bytes / GB, 4),
            "mlx_peak_bytes": mlx_peak_bytes,
            "mlx_peak_gib": round(mlx_peak_bytes / GIB, 4),
            "mlx_peak_gb": round(mlx_peak_bytes / GB, 4),
            "new_swap_out_bytes": max(0, end_swap - start_swap),
        },
        "artifacts": {
            "run_dir": str(run_dir),
            "source_flac": str(flac_path),
            "wav_path": str(wav_path),
            "resources_json": str(res_monitor_json),
        },
        "audio_metrics": audio_stats,
    }
    print(
        f"[yue2-bench] Done {case_id}: audio={audio_seconds:.2f}s, "
        f"wall={wall_seconds:.2f}s (RTF={record['latency']['rtf_total_wall']:.3f}), "
        f"gen_only={generation_only_seconds:.2f}s (RTF={record['latency']['rtf_generation_only']:.3f}), "
        f"RSS={record['memory']['peak_rss_gib']:.2f} GiB, MLX={record['memory']['mlx_peak_gib']:.2f} GiB, "
        f"LUFS={audio_stats['integrated_lufs']}",
        flush=True,
    )
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="*",
        help="Optional subset of case_ids to run (defaults to all cases)",
    )
    parser.add_argument("--overwrite", action="store_true", help="Replace existing run dirs")
    parser.add_argument("--dry-run", action="store_true", help="List cases without running GPU")
    args = parser.parse_args()

    shared_cfg = _load_json(BENCH_DIR / "shared_inputs.json")
    all_cases = build_cases(shared_cfg)
    selected = (
        [c for c in all_cases if c["case_id"] in set(args.cases)]
        if args.cases
        else all_cases
    )
    if args.dry_run:
        print(json.dumps([c["case_id"] for c in selected], indent=2))
        return 0

    existing: dict[str, Any] = {}
    if RAW_RESULTS_PATH.is_file():
        prev = _load_json(RAW_RESULTS_PATH)
        existing = {r["case_id"]: r for r in prev.get("runs", [])}

    for case in selected:
        rec = run_single_case(case, overwrite=args.overwrite)
        existing[rec["case_id"]] = rec
        payload = {
            "engine": "yue2-mlx",
            "yue2_root": str(YUE2_ROOT),
            "updated_at_epoch": time.time(),
            "runs": [existing[c["case_id"]] for c in all_cases if c["case_id"] in existing],
        }
        RAW_RESULTS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"[yue2-bench] Saved {len(existing)} YuE2 runs to {RAW_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
