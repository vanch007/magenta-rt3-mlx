#!/usr/bin/env python3
"""Controlled streaming benchmark runner for Magenta RealTime 3 (MRT3) MLX A2A.

Measures cold start (model + warmup + encoder + style embed), true frame-by-frame
streaming latency (SpectroStream step encode + MRT3 step generation vs 40 ms 25 Hz
real-time budget), RTF, 30s normalized generation time, peak RSS / physical footprint /
MLX peak memory, and output audio quality (sample rate, LUFS, True Peak, spectrum).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
MRT3_PYTHON = REPO_ROOT / ".venv/bin/python"
DEFAULT_MAGENTA_HOME = REPO_ROOT / "assets"
COMPARE_DIR = REPO_ROOT / "outputs/compare_yue2"
INPUTS_DIR = COMPARE_DIR / "inputs"
RAW_RESULTS_PATH = BENCH_DIR / "mrt3_raw_results.json"

sys.path.insert(0, str(BENCH_DIR))
from audio_metrics import analyze_audio_file, convert_to_wav  # noqa: E402
from telemetry import GB, GIB, ProcessTelemetryMonitor  # noqa: E402


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _percentile_stats(values_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(values_ms, dtype=np.float64)
    if len(arr) == 0:
        return {}
    within_40 = float(np.mean(arr <= 40.0) * 100.0)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "std_ms": round(float(np.std(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "within_40ms_pct": round(within_40, 2),
    }


def prepare_mrt3_input_wav(track: dict[str, Any]) -> Path:
    """Ensure a 48 kHz stereo PCM WAV copy exists under outputs/compare_yue2/inputs/."""
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    dst = INPUTS_DIR / f"{track['id']}_48k.wav"
    if not dst.is_file():
        convert_to_wav(track["source_path"], dst, sample_rate=48000)
    return dst


def build_cases(shared_cfg: dict[str, Any], roles_filter: list[str] | None = None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for track in shared_cfg["tracks"]:
        m = track["mrt3"]
        roles = [r for r in m["roles"] if not roles_filter or r in roles_filter]
        for role in roles:
            role_slug = role.replace("+", "_")
            cases.append(
                {
                    "case_id": f"mrt3_{track['id']}_{role_slug}",
                    "track_id": track["id"],
                    "source_path": track["source_path"],
                    "mlxfn_name": "mrt3_base",
                    "quantization": "official_int8_mlxfn",
                    "role": role,
                    "prompt": m["prompt"],
                    "temperature": m["temperature"],
                    "top_k": m["top_k"],
                    "cfg_scales": m["cfg_scales"],
                    "wav_filename": f"mrt3_{track['id']}_{role_slug}.wav",
                }
            )
    # Add controlled 4-bit probe comparison on primary 30s chorus if available
    q4_dir = DEFAULT_MAGENTA_HOME / "magenta-rt-v3/models/mrt3_base_q4_probe"
    if q4_dir.is_dir() and (not roles_filter or "bass+drums+other" in roles_filter):
        t0 = shared_cfg["tracks"][0]
        m0 = t0["mrt3"]
        cases.append(
            {
                "case_id": f"mrt3_{t0['id']}_bass_drums_other_q4",
                "track_id": t0["id"],
                "source_path": t0["source_path"],
                "mlxfn_name": "mrt3_base_q4_probe",
                "quantization": "int4_mlxfn_probe",
                "role": "bass+drums+other",
                "prompt": m0["prompt"],
                "temperature": m0["temperature"],
                "top_k": m0["top_k"],
                "cfg_scales": m0["cfg_scales"],
                "wav_filename": f"mrt3_{t0['id']}_bass_drums_other_q4.wav",
            }
        )
    return cases


def _run_worker(case_json_path: Path, magenta_home: Path, warmup_steps: int, size: str) -> int:
    """Execute one isolated MRT3 streaming benchmark case inside this process."""
    os.environ["MAGENTA_HOME"] = str(magenta_home)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import mlx.core as mx
    from magenta_rt import MagentaRTA2AMlxfn, audio, paths
    from magenta_rt.config import INPUT_SPECTROSTREAM, MUSICCOCA, ROLE, ROLE_NAMES
    from magenta_rt.mlx.spectrostream import encode as ss_encode

    # Ensure paths matches MAGENTA_HOME even if imported earlier
    paths.set_magenta_home(magenta_home / "magenta-rt-v3")

    case = _load_json(case_json_path)
    source_input = Path(case["source_path"])
    out_wav = Path(case["out_wav"])
    out_json = Path(case["worker_result_json"])
    mlxfn_name = case.get("mlxfn_name", "mrt3_base")

    with ProcessTelemetryMonitor(interval=0.2) as mon:
        t_cold_start = time.perf_counter()

        # 1. Load MRT3 A2A model + MusicCoCa + built-in warmup
        t0 = time.perf_counter()
        mrt = MagentaRTA2AMlxfn(
            size=size,
            mlxfn_name=mlxfn_name,
            temperature=case["temperature"],
            top_k=case["top_k"],
            cfg_scales=case["cfg_scales"],
            warmup_steps=warmup_steps,
        )
        model_init_and_warmup_s = time.perf_counter() - t0

        # 2. Load SpectroStream step encoder
        t0 = time.perf_counter()
        encoder_fn, enc_init_state = ss_encode.load_step_encoder()
        encoder_load_s = time.perf_counter() - t0

        # 3. Embed style prompt via MusicCoCa
        t0 = time.perf_counter()
        style = mrt.embed_style(case["prompt"], use_mapper=True)
        style_embed_s = time.perf_counter() - t0

        # 4. Load & resample original shared source audio (44.1 kHz WAV/MP3 -> 48 kHz stereo)
        t0 = time.perf_counter()
        samples_48k = ss_encode.load_audio(source_input)
        audio_prep_s = time.perf_counter() - t0

        # Prime encoder step cache once on silent frame so cold compile is separated
        t0 = time.perf_counter()
        _prime_codes, _ = ss_encode.encode_step(
            np.zeros((ss_encode.FRAME_SAMPLES, 2), dtype=np.float32),
            encoder_fn,
            list(enc_init_state),
        )
        encoder_warmup_s = time.perf_counter() - t0

        cold_start_total_s = time.perf_counter() - t_cold_start

        # 5. Frame-by-frame streaming loop (25 Hz = 1920 samples / 40 ms per frame)
        num_input_frames = samples_48k.shape[0] // ss_encode.FRAME_SAMPLES
        enc_state = list(enc_init_state)
        model_state = list(mrt._initial_state)

        style_tokens = mrt._style_tokens(style, style_rvq_levels=6)
        role_tokens = [-1] if case["role"] is None else [ROLE_NAMES.index(case["role"])]
        audio_rvq = INPUT_SPECTROSTREAM.rvq_truncation_level

        encode_latencies_ms: list[float] = []
        model_latencies_ms: list[float] = []
        total_frame_latencies_ms: list[float] = []
        audio_chunks: list[np.ndarray] = []
        primer_encode_ms = 0.0

        t_stream_start = time.perf_counter()
        t_first_audio: float | None = None

        # Feed num_input_frames + 1 trailing silent frame to flush the 1-frame encoder delay
        for i in range(num_input_frames + 1):
            if i < num_input_frames:
                chunk = samples_48k[i * ss_encode.FRAME_SAMPLES : (i + 1) * ss_encode.FRAME_SAMPLES]
            else:
                chunk = np.zeros((ss_encode.FRAME_SAMPLES, 2), dtype=np.float32)

            tf0 = time.perf_counter()
            codes, enc_state = ss_encode.encode_step(chunk, encoder_fn, enc_state)
            t_enc_done = time.perf_counter()

            if i == 0:
                # Step 0 primes the 1-frame lookahead in SpectroStream step encoder
                primer_encode_ms = (t_enc_done - tf0) * 1000.0
                continue

            conditioning = {
                MUSICCOCA.key: style_tokens,
                ROLE.key: role_tokens,
                INPUT_SPECTROSTREAM.key: [int(t) for t in codes[:audio_rvq]],
            }
            args = mrt._build_mlxfn_args(
                conditioning,
                cfg_scales=case["cfg_scales"],
                temperature=case["temperature"],
                top_k=case["top_k"],
            )
            tm0 = time.perf_counter()
            outputs = mrt._fn(args + model_state)
            mx.eval(outputs)
            frame_i16 = np.array(outputs[0])  # (1, 2, 1920)
            model_state = list(outputs[mrt._num_extra_outputs :])
            t_frame_done = time.perf_counter()

            if t_first_audio is None:
                t_first_audio = t_frame_done - t_stream_start

            enc_ms = (t_enc_done - tf0) * 1000.0
            mdl_ms = (t_frame_done - tm0) * 1000.0
            tot_ms = (t_frame_done - tf0) * 1000.0
            encode_latencies_ms.append(enc_ms)
            model_latencies_ms.append(mdl_ms)
            total_frame_latencies_ms.append(tot_ms)
            audio_chunks.append(frame_i16)

        stream_wall_s = time.perf_counter() - t_stream_start

        # Assemble and write 48kHz stereo WAV
        all_audio = np.concatenate(audio_chunks, axis=-1)[0].T
        waveform = audio.Waveform(
            all_audio.astype(np.float32) / 32768.0,
            sample_rate=48000,
        )
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        waveform.write(str(out_wav))
        total_wall_s = time.perf_counter() - t_cold_start

    mem_summary = mon.summary()
    gen_seconds = float(waveform.seconds)
    num_gen_frames = len(audio_chunks)

    payload = {
        "case_id": case["case_id"],
        "engine": "magenta-rt3-mlx",
        "size": size,
        "mlxfn_name": mlxfn_name,
        "quantization": case.get("quantization", "official_int8_mlxfn"),
        "track_id": case["track_id"],
        "role": case["role"],
        "prompt": case["prompt"],
        "temperature": case["temperature"],
        "top_k": case["top_k"],
        "cfg_scales": case["cfg_scales"],
        "num_frames_25hz": num_gen_frames,
        "generated_audio_seconds": round(gen_seconds, 4),
        "cold_start": {
            "model_init_and_warmup_seconds": round(model_init_and_warmup_s, 4),
            "encoder_load_seconds": round(encoder_load_s, 4),
            "style_embed_seconds": round(style_embed_s, 4),
            "audio_prep_seconds": round(audio_prep_s, 4),
            "encoder_warmup_seconds": round(encoder_warmup_s, 4),
            "cold_start_total_seconds": round(cold_start_total_s, 4),
        },
        "latency": {
            "streaming_wall_seconds": round(stream_wall_s, 4),
            "total_wall_seconds": round(total_wall_s, 4),
            "time_to_first_audio_from_stream_start_ms": round(
                (t_first_audio or 0.0) * 1000.0, 3
            ),
            "time_to_first_audio_including_cold_start_seconds": round(
                cold_start_total_s + (t_first_audio or 0.0), 4
            ),
            "streaming_25hz_budget_ms": 40.0,
            "supports_realtime_streaming": True,
            "primer_encode_ms": round(primer_encode_ms, 3),
            "encode_step_ms": _percentile_stats(encode_latencies_ms),
            "model_step_ms": _percentile_stats(model_latencies_ms),
            "total_frame_ms": _percentile_stats(total_frame_latencies_ms),
            "streaming_rtf": round(stream_wall_s / gen_seconds, 4),
            "e2e_with_cold_start_rtf": round(total_wall_s / gen_seconds, 4),
            "normalized_30s_streaming_seconds": round(
                stream_wall_s * (30.0 / gen_seconds), 4
            ),
            "normalized_30s_total_wall_seconds": round(
                total_wall_s * (30.0 / gen_seconds), 4
            ),
        },
        "memory": mem_summary,
        "artifacts": {
            "source_input": str(source_input),
            "input_wav_48k": str(Path(case["input_wav_48k"])),
            "wav_path": str(out_wav),
        },
    }
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


def run_single_case(
    case: dict[str, Any],
    track: dict[str, Any],
    magenta_home: Path,
    warmup_steps: int,
    size: str,
) -> dict[str, Any]:
    input_wav = prepare_mrt3_input_wav(track)
    runs_dir = COMPARE_DIR / "_mrt3_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    case_cfg = runs_dir / f"{case['case_id']}.case.json"
    worker_res = runs_dir / f"{case['case_id']}.worker.json"
    out_wav = COMPARE_DIR / case["wav_filename"]

    case_payload = {
        **case,
        "input_wav_48k": str(input_wav),
        "out_wav": str(out_wav),
        "worker_result_json": str(worker_res),
    }
    case_cfg.write_text(
        json.dumps(case_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cmd = [
        str(MRT3_PYTHON),
        str(Path(__file__).resolve()),
        "--worker-case",
        str(case_cfg),
        "--magenta-home",
        str(magenta_home),
        "--warmup-steps",
        str(warmup_steps),
        "--size",
        size,
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["MAGENTA_HOME"] = str(magenta_home)

    print(f"[mrt3-bench] Running {case['case_id']} ...", flush=True)
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"MRT3 case {case['case_id']} failed (exit={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    rec = _load_json(worker_res)
    audio_stats = analyze_audio_file(out_wav)
    rec["audio_metrics"] = audio_stats

    lat = rec["latency"]
    mem = rec["memory"]
    print(
        f"[mrt3-bench] Done {case['case_id']}: audio={rec['generated_audio_seconds']:.2f}s, "
        f"cold={rec['cold_start']['cold_start_total_seconds']:.2f}s, "
        f"stream={lat['streaming_wall_seconds']:.2f}s (RTF={lat['streaming_rtf']:.3f}), "
        f"frame p50={lat['total_frame_ms']['p50_ms']:.2f}ms / p95={lat['total_frame_ms']['p95_ms']:.2f}ms "
        f"(<=40ms: {lat['total_frame_ms']['within_40ms_pct']:.1f}%), "
        f"RSS={mem['peak_rss_gib']:.2f} GiB, MLX={mem['mlx_peak_gib']:.2f} GiB, "
        f"LUFS={audio_stats['integrated_lufs']}",
        flush=True,
    )
    return rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-case", type=Path, help=argparse.SUPPRESS)
    parser.add_argument(
        "--magenta-home",
        type=Path,
        default=DEFAULT_MAGENTA_HOME,
        help="Path containing magenta-rt-v3 assets directory",
    )
    parser.add_argument("--size", default="mrt3_base", help="Model registry name")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Warmup steps")
    parser.add_argument("--cases", nargs="*", help="Optional subset of case_ids")
    parser.add_argument("--roles", nargs="*", help="Optional subset of roles")
    parser.add_argument("--dry-run", action="store_true", help="List cases without running GPU")
    args = parser.parse_args()

    if args.worker_case is not None:
        return _run_worker(args.worker_case, args.magenta_home, args.warmup_steps, args.size)

    shared_cfg = _load_json(BENCH_DIR / "shared_inputs.json")
    tracks_by_id = {t["id"]: t for t in shared_cfg["tracks"]}
    all_cases = build_cases(shared_cfg, roles_filter=args.roles)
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
        rec = run_single_case(
            case,
            tracks_by_id[case["track_id"]],
            args.magenta_home,
            args.warmup_steps,
            args.size,
        )
        existing[rec["case_id"]] = rec
        payload = {
            "engine": "magenta-rt3-mlx",
            "repo_root": str(REPO_ROOT),
            "magenta_home": str(args.magenta_home),
            "updated_at_epoch": time.time(),
            "runs": [existing[c["case_id"]] for c in all_cases if c["case_id"] in existing],
        }
        RAW_RESULTS_PATH.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"[mrt3-bench] Saved {len(existing)} MRT3 runs to {RAW_RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
