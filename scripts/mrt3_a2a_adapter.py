#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Standardized MRT3 MLX A2A adapter CLI for isolated local runs and benchmarks.

Automatically isolates MAGENTA_HOME under `<repo>/assets` unless overridden,
accepts WAV/MP3/FLAC/OGG/M4A inputs, supports text or audio style prompts,
supports single-shot or chunked streaming generation, and optionally writes a
mixdown preview alongside the raw accompaniment WAV.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("MAGENTA_HOME", str(REPO_ROOT / "assets"))

import mlx.core as mx
import numpy as np

from magenta_rt import MagentaRTA2AMlxfn, audio, config, paths
from magenta_rt.mlx.spectrostream.encode import FRAME_SAMPLES, SAMPLE_RATE, load_audio


def _parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(
      description="Run Magenta RealTime 3 (MRT3) MLX A2A accompaniment."
  )
  p.add_argument("--input-audio", required=True, help="Path to input WAV/MP3/M4A/FLAC.")
  p.add_argument("--output", "-o", required=True, help="Output accompaniment WAV path.")
  p.add_argument("--mix-output", default=None, help="Optional wet+dry mix WAV path.")
  p.add_argument("--prompt", default="disco funk", help="Text style prompt.")
  p.add_argument("--style-audio", default=None, help="Optional audio file for MusicCoCa style.")
  p.add_argument("--no-mapper", action="store_true", help="Disable MusicCoCa text->audio mapper.")
  p.add_argument(
      "--role",
      default="bass+drums+other",
      choices=list(config.ROLE_NAMES) + ["none"],
      help="Target accompaniment role (or 'none' to mask).",
  )
  p.add_argument("--duration", type=float, default=None, help="Optional input trim in seconds.")
  p.add_argument("--chunk-sec", type=float, default=None, help="Optional streaming chunk length in seconds.")
  p.add_argument("--mlxfn-name", default="mrt3_base", help="Model subdir under assets/magenta-rt-v3/models/.")
  p.add_argument("--temperature", type=float, default=1.0)
  p.add_argument("--top-k", type=int, default=30)
  p.add_argument("--cfg-musiccoca", type=float, default=1.4)
  p.add_argument("--cfg-audio", type=float, default=0.6)
  p.add_argument("--cfg-role", type=float, default=3.6)
  p.add_argument("--style-rvq-levels", type=int, default=6)
  p.add_argument("--warmup-steps", type=int, default=5)
  p.add_argument("--metrics-json", default=None, help="Optional JSON path to dump telemetry.")
  return p.parse_args()


def _write_mix(input_samples: np.ndarray, gen_wav: audio.Waveform, mix_path: Path) -> None:
  """Align 1-frame step encoder delay (1920 samples) and write 50/50 dry+wet mix."""
  gen = gen_wav.samples
  n = min(len(gen), max(0, len(input_samples) - FRAME_SAMPLES))
  if n <= 0:
    return
  dry = input_samples[FRAME_SAMPLES : FRAME_SAMPLES + n]
  wet = gen[:n]
  mix = np.clip(0.5 * dry + 0.5 * wet, -1.0, 1.0).astype(np.float32)
  audio.Waveform(mix, SAMPLE_RATE).write(str(mix_path))


def main() -> None:
  args = _parse_args()
  role = None if args.role == "none" else args.role

  mx.reset_peak_memory()
  t_start = time.perf_counter()
  mrt = MagentaRTA2AMlxfn(
      size="mrt3_base",
      mlxfn_name=args.mlxfn_name,
      temperature=args.temperature,
      top_k=args.top_k,
      cfg_scales={
          "musiccoca": args.cfg_musiccoca,
          "audio": args.cfg_audio,
          "role": args.cfg_role,
      },
      warmup_steps=args.warmup_steps,
  )
  t_init = time.perf_counter() - t_start

  t_style0 = time.perf_counter()
  if args.style_audio:
    style_wf = audio.Waveform.from_file(args.style_audio)
    style = mrt.embed_style(style_wf)
  else:
    style = mrt.embed_style(args.prompt, use_mapper=not args.no_mapper)
  t_style = time.perf_counter() - t_style0

  samples_48k = load_audio(args.input_audio)
  if args.duration is not None:
    max_frames = int(args.duration * SAMPLE_RATE) // FRAME_SAMPLES
    samples_48k = samples_48k[: max_frames * FRAME_SAMPLES]
  track = audio.Waveform(samples_48k, SAMPLE_RATE)

  t_gen0 = time.perf_counter()
  if args.chunk_sec is not None and args.chunk_sec > 0:
    chunk_samples = max(FRAME_SAMPLES, int(round(args.chunk_sec * SAMPLE_RATE)))
    outs = []
    state = None
    for off in range(0, len(track), chunk_samples):
      w_out, state = mrt.generate(
          track[off : off + chunk_samples],
          style=style,
          role=role,
          style_rvq_levels=args.style_rvq_levels,
          state=state,
      )
      if len(w_out) > 0:
        outs.append(w_out)
    out_wav = audio.concatenate(outs) if outs else audio.Waveform(np.zeros((0, 2), np.float32), SAMPLE_RATE)
  else:
    out_wav, state = mrt.generate(
        track,
        style=style,
        role=role,
        style_rvq_levels=args.style_rvq_levels,
    )
  t_gen = time.perf_counter() - t_gen0

  out_path = Path(args.output)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_wav.write(str(out_path))

  if args.mix_output:
    mix_path = Path(args.mix_output)
    mix_path.parent.mkdir(parents=True, exist_ok=True)
    _write_mix(samples_48k, out_wav, mix_path)

  frames = state.frames_generated if state is not None else 0
  ms_per_step = (t_gen / frames * 1000.0) if frames > 0 else 0.0
  rtf = (t_gen / out_wav.seconds) if out_wav.seconds > 0 else 0.0

  summary = {
      "magenta_home": str(paths.magenta_home()),
      "mlxfn_name": args.mlxfn_name,
      "role": role,
      "frames_generated": frames,
      "audio_seconds": round(out_wav.seconds, 4),
      "init_and_warmup_s": round(t_init, 4),
      "style_embed_s": round(t_style, 4),
      "generate_s": round(t_gen, 4),
      "ms_per_step": round(ms_per_step, 3),
      "rtf": round(rtf, 4),
      "mlx_active_gb": round(mx.get_active_memory() / 1e9, 4),
      "mlx_peak_gb": round(mx.get_peak_memory() / 1e9, 4),
      "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 4),
      "output_wav": str(out_path),
  }
  print(json.dumps(summary, ensure_ascii=False, indent=2))
  if args.metrics_json:
    Path(args.metrics_json).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
  main()
