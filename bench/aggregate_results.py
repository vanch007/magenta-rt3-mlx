#!/usr/bin/env python3
"""Aggregate YuE2-MLX and MRT3 benchmark results into reports/benchmark_results.json.

Also verifies that every referenced .wav artifact in outputs/compare_yue2/ exists,
is non-silent, and has up-to-date CPU-measured audio/LUFS/spectral telemetry.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
COMPARE_DIR = REPO_ROOT / "outputs/compare_yue2"
REPORTS_DIR = REPO_ROOT / "reports"
OUTPUT_JSON = REPORTS_DIR / "benchmark_results.json"

sys.path.insert(0, str(BENCH_DIR))
from audio_metrics import analyze_audio_file, convert_to_wav  # noqa: E402
from telemetry import GIB  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _hardware_profile() -> dict[str, Any]:
    chip = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    macos_ver = platform.mac_ver()[0]
    macos_build = subprocess.check_output(["sw_vers", "-buildVersion"], text=True).strip()
    mem_bytes = psutil.virtual_memory().total
    return {
        "machine": platform.machine(),
        "chip": chip,
        "os": f"macOS {macos_ver} ({macos_build})",
        "total_unified_memory_gib": round(mem_bytes / GIB, 2),
        "total_unified_memory_bytes": int(mem_bytes),
    }


def _summarize_group(runs: list[dict[str, Any]], engine: str) -> dict[str, Any]:
    if not runs:
        return {}
    if engine == "yue2-mlx":
        rtfs = [r["latency"]["rtf_total_wall"] for r in runs]
        gen_rtfs = [r["latency"]["rtf_generation_only"] for r in runs]
        norm30 = [r["latency"]["normalized_30s_total_wall_seconds"] for r in runs]
        rss = [r["memory"]["peak_rss_gib"] for r in runs]
        fp = [r["memory"]["peak_physical_footprint_gib"] for r in runs]
        mlx_pk = [r["memory"]["mlx_peak_gib"] for r in runs]
        lufs = [r["audio_metrics"]["integrated_lufs"] for r in runs if r["audio_metrics"].get("integrated_lufs") is not None]
        return {
            "count": len(runs),
            "rtf_total_wall_min_max": [round(min(rtfs), 4), round(max(rtfs), 4)],
            "rtf_generation_only_min_max": [round(min(gen_rtfs), 4), round(max(gen_rtfs), 4)],
            "normalized_30s_total_wall_min_max_s": [round(min(norm30), 2), round(max(norm30), 2)],
            "peak_rss_gib_max": round(max(rss), 4),
            "peak_physical_footprint_gib_max": round(max(fp), 4),
            "mlx_peak_gib_max": round(max(mlx_pk), 4),
            "integrated_lufs_range": [min(lufs), max(lufs)] if lufs else None,
            "all_non_silent": all(r["audio_metrics"]["non_silent"] for r in runs),
        }
    else:
        rtfs = [r["latency"]["streaming_rtf"] for r in runs]
        p50s = [r["latency"]["total_frame_ms"]["p50_ms"] for r in runs]
        p95s = [r["latency"]["total_frame_ms"]["p95_ms"] for r in runs]
        within = [r["latency"]["total_frame_ms"]["within_40ms_pct"] for r in runs]
        colds = [r["cold_start"]["cold_start_total_seconds"] for r in runs]
        norm30 = [r["latency"]["normalized_30s_streaming_seconds"] for r in runs]
        rss = [r["memory"]["peak_rss_gib"] for r in runs]
        fp = [r["memory"]["peak_physical_footprint_gib"] for r in runs]
        mlx_pk = [r["memory"]["mlx_peak_gib"] for r in runs]
        lufs = [r["audio_metrics"]["integrated_lufs"] for r in runs if r["audio_metrics"].get("integrated_lufs") is not None]
        return {
            "count": len(runs),
            "cold_start_seconds_min_max": [round(min(colds), 2), round(max(colds), 2)],
            "streaming_rtf_min_max": [round(min(rtfs), 4), round(max(rtfs), 4)],
            "frame_p50_ms_min_max": [round(min(p50s), 3), round(max(p50s), 3)],
            "frame_p95_ms_min_max": [round(min(p95s), 3), round(max(p95s), 3)],
            "within_40ms_pct_min_max": [round(min(within), 2), round(max(within), 2)],
            "normalized_30s_streaming_min_max_s": [round(min(norm30), 2), round(max(norm30), 2)],
            "peak_rss_gib_max": round(max(rss), 4),
            "peak_physical_footprint_gib_max": round(max(fp), 4),
            "mlx_peak_gib_max": round(max(mlx_pk), 4),
            "integrated_lufs_range": [min(lufs), max(lufs)] if lufs else None,
            "all_non_silent": all(r["audio_metrics"]["non_silent"] for r in runs),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reanalyze-audio", action="store_true", help="Re-run CPU audio analysis on all output WAVs")
    args = parser.parse_args()

    shared_cfg = _load_json(BENCH_DIR / "shared_inputs.json")
    yue2_raw = _load_json(BENCH_DIR / "yue2_raw_results.json") if (BENCH_DIR / "yue2_raw_results.json").is_file() else {"runs": []}
    mrt3_raw = _load_json(BENCH_DIR / "mrt3_raw_results.json") if (BENCH_DIR / "mrt3_raw_results.json").is_file() else {"runs": []}

    shared_inputs_report = []
    for t in shared_cfg["tracks"]:
        wav_ref = COMPARE_DIR / "inputs" / f"{t['id']}_48k.wav"
        if not wav_ref.is_file():
            convert_to_wav(t["source_path"], wav_ref, sample_rate=48000)
        src_stats = analyze_audio_file(t["source_path"])
        ref_stats = analyze_audio_file(wav_ref)
        shared_inputs_report.append(
            {
                "id": t["id"],
                "label": t["label"],
                "source_path": t["source_path"],
                "source_sha256": t["source_sha256"],
                "reference_wav_48k": str(wav_ref),
                "source_audio_metrics": src_stats,
                "reference_wav_48k_metrics": ref_stats,
            }
        )

    yue2_runs = yue2_raw.get("runs", [])
    mrt3_runs = mrt3_raw.get("runs", [])

    for run in yue2_runs:
        lat = run.get("latency", {})
        if "python_sheetsage_io_overhead_seconds" not in lat:
            lat["python_sheetsage_io_overhead_seconds"] = round(
                max(
                    0.0,
                    float(lat.get("total_wall_seconds", 0.0))
                    - float(lat.get("song_e2e_seconds", 0.0))
                    - float(lat.get("transcription_seconds", 0.0)),
                ),
                4,
            )

    for run in yue2_runs + mrt3_runs:
        wav_p = Path(run["artifacts"]["wav_path"])
        if not wav_p.is_file():
            raise FileNotFoundError(f"Missing output wav: {wav_p}")
        if args.reanalyze_audio or "audio_metrics" not in run:
            run["audio_metrics"] = analyze_audio_file(wav_p)
        if not run["audio_metrics"]["non_silent"]:
            raise ValueError(f"Silent output wav detected: {wav_p}")

    # Pairwise comparisons on the 3 shared inputs (YuE2 8-step cover vs MRT3 official int8 roles)
    comparisons = []
    mrt3_official_by_track: dict[str, list[dict[str, Any]]] = {}
    for r in mrt3_runs:
        if r.get("quantization") == "official_int8_mlxfn":
            mrt3_official_by_track.setdefault(r["track_id"], []).append(r)

    for yrun in yue2_runs:
        if yrun["action"] != "cover" or yrun["steps"] != 8:
            continue
        tid = yrun["track_id"]
        mruns = mrt3_official_by_track.get(tid, [])
        if not mruns:
            continue
        mean_mrt3_rtf = float(np.mean([m["latency"]["streaming_rtf"] for m in mruns]))
        mean_mrt3_30s = float(np.mean([m["latency"]["normalized_30s_streaming_seconds"] for m in mruns]))
        comparisons.append(
            {
                "track_id": tid,
                "yue2_case_id": yrun["case_id"],
                "yue2_total_wall_seconds": yrun["latency"]["total_wall_seconds"],
                "yue2_generation_only_seconds": yrun["latency"]["generation_only_seconds"],
                "yue2_rtf_total_wall": yrun["latency"]["rtf_total_wall"],
                "yue2_rtf_generation_only": yrun["latency"]["rtf_generation_only"],
                "mrt3_mlxfn_name": "mrt3_base",
                "mrt3_roles": [m["role"] for m in mruns],
                "mrt3_mean_streaming_rtf": round(mean_mrt3_rtf, 4),
                "mrt3_mean_normalized_30s_seconds": round(mean_mrt3_30s, 4),
                "mrt3_vs_yue2_wall_speedup": round(
                    yrun["latency"]["normalized_30s_total_wall_seconds"] / mean_mrt3_30s, 2
                ),
                "mrt3_vs_yue2_gen_speedup": round(
                    yrun["latency"]["normalized_30s_generation_seconds"] / mean_mrt3_30s, 2
                ),
            }
        )

    probe_path = REPO_ROOT / "outputs/mrt3_smoke/mrt3_quant_and_cpp_probe.json"
    mrt3_adapter_probe = _load_json(probe_path) if probe_path.is_file() else None

    final = {
        "schema_version": 1,
        "generated_at_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": _hardware_profile(),
        "shared_inputs": shared_inputs_report,
        "summary": {
            "yue2_all": _summarize_group(yue2_runs, "yue2-mlx"),
            "yue2_cover_8step": _summarize_group(
                [r for r in yue2_runs if r["action"] == "cover" and r["steps"] == 8],
                "yue2-mlx",
            ),
            "yue2_generate_only": _summarize_group(
                [r for r in yue2_runs if r["action"] == "generate"],
                "yue2-mlx",
            ),
            "mrt3_official_int8": _summarize_group(
                [r for r in mrt3_runs if r.get("quantization") == "official_int8_mlxfn"],
                "magenta-rt3-mlx",
            ),
            "mrt3_q4_probe": _summarize_group(
                [r for r in mrt3_runs if r.get("quantization") == "int4_mlxfn_probe"],
                "magenta-rt3-mlx",
            ),
            "mrt3_all": _summarize_group(mrt3_runs, "magenta-rt3-mlx"),
        },
        "pairwise_comparisons": comparisons,
        "yue2_runs": yue2_runs,
        "mrt3_runs": mrt3_runs,
        "mrt3_adapter_probe": mrt3_adapter_probe,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON.write_text(
        json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[aggregate] Wrote {OUTPUT_JSON} ({len(yue2_runs)} YuE2 runs, {len(mrt3_runs)} MRT3 runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
