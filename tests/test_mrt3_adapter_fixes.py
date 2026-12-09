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

"""CPU-only unit tests for MRT3 Apple Silicon / Python 3.12 compatibility fixes."""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from magenta_rt import audio
from magenta_rt.cli import mlx_commands
from magenta_rt.mlx import generate as mlx_generate
from magenta_rt.mlx.spectrostream import encode as ss_encode
from magenta_rt.mlx.system import MagentaRTSystemA2AMlxfn


class AudioDecodingFixesTest(unittest.TestCase):
  """Verify load_audio & Waveform.from_file handle WAV, 24-bit, mono, MP3, M4A."""

  def test_load_audio_mono_24bit_44k_and_tiny_wav(self):
    with tempfile.TemporaryDirectory() as tmp:
      tmp_dir = Path(tmp)
      mono_path = tmp_dir / "mono24.wav"
      t = np.linspace(0.0, 0.5, 22050, endpoint=False, dtype=np.float32)
      sf.write(mono_path, 0.25 * np.sin(2 * np.pi * 440 * t), 44100, subtype="PCM_24")
      arr = ss_encode.load_audio(mono_path)
      self.assertEqual(arr.dtype, np.float32)
      self.assertEqual(arr.ndim, 2)
      self.assertEqual(arr.shape[1], 2)
      self.assertEqual(arr.shape[0] % ss_encode.FRAME_SAMPLES, 0)
      self.assertGreater(arr.shape[0], 0)
      np.testing.assert_allclose(arr[:, 0], arr[:, 1], atol=1e-6)

      tiny_path = tmp_dir / "tiny_1sample.wav"
      sf.write(tiny_path, np.zeros((1, 2), dtype=np.float32), 44100, subtype="FLOAT")
      tiny_arr = ss_encode.load_audio(tiny_path)
      self.assertEqual(tiny_arr.shape, (0, 2))

  def test_load_audio_rejects_multichannel_gt2(self):
    with tempfile.TemporaryDirectory() as tmp:
      quad_path = Path(tmp) / "quad.wav"
      sf.write(quad_path, np.zeros((4800, 4), dtype=np.float32), 48000)
      with self.assertRaises(ValueError):
        ss_encode.load_audio(quad_path)

  def test_load_audio_and_waveform_support_m4a_if_present(self):
    demo_m4a = Path(__file__).resolve().parent.parent / "examples/hello_a2a/demo/demo1.m4a"
    if not demo_m4a.exists():
      self.skipTest("demo1.m4a not present")
    wf = audio.Waveform.from_file(demo_m4a)
    self.assertEqual(wf.sample_rate, 48000)
    self.assertEqual(wf.num_channels, 2)
    self.assertGreater(wf.seconds, 10.0)


class CLIA2ADispatchFixesTest(unittest.TestCase):
  """Verify MRT3 CLI auto-detection and zero-frame safety."""

  def test_cli_defaults_to_mrt3_base_when_a2a_or_input_audio_given(self):
    with mock.patch("magenta_rt.mlx.generate.main") as mocked_run:
      with tempfile.NamedTemporaryFile(suffix=".wav") as tf:
        mlx_commands.generate.callback(
            prompt="flute",
            model=None,
            duration=1.0,
            bits=None,
            temperature=None,
            top_k=None,
            cfg_musiccoca=None,
            cfg_notes=0.1,
            cfg_audio=None,
            cfg_role=None,
            checkpoint=None,
            mlxfn=True,
            mlxfn_name=None,
            use_a2a=False,
            input_audio=tf.name,
            role="bass",
            output=None,
        )
      kwargs = mocked_run.call_args.kwargs
      self.assertEqual(kwargs["model_name"], "mrt3_base")
      self.assertTrue(kwargs["use_a2a"])

  def test_generate_auto_enables_a2a_for_mrt3_base_and_handles_zero_frames(self):
    fake_mrt = mock.MagicMock()
    fake_mrt.embed_style.return_value = np.zeros(768, dtype=np.float32)
    fake_mrt.generate.return_value = (
        audio.Waveform(np.zeros((0, 2), dtype=np.float32), 48000),
        mock.MagicMock(frames_generated=0),
    )
    with tempfile.TemporaryDirectory() as tmp:
      out_wav = Path(tmp) / "zero.wav"
      with mock.patch("magenta_rt.mlx.generate.MagentaRTA2AMlxfn", return_value=fake_mrt) as a2a_cls:
        mlx_generate.main(
            model_name="mrt3_base",
            use_a2a=False,
            duration=0.0,
            output=str(out_wav),
        )
      a2a_cls.assert_called_once()
      self.assertTrue(out_wav.exists())

  def test_invalid_role_raises_informative_value_error(self):
    dummy = object.__new__(MagentaRTSystemA2AMlxfn)
    dummy._initial_state = []
    dummy._rvq_depth = 12
    dummy._style_model = mock.MagicMock()
    with self.assertRaises(ValueError) as ctx:
      MagentaRTSystemA2AMlxfn.generate(
          dummy, input_audio=None, style=None, role="invalid_role", frames=1
      )
    self.assertIn("bass+drums+other", str(ctx.exception))


if __name__ == "__main__":
  unittest.main()
