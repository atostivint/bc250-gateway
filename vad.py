"""Lightweight speech detection for the LFM3 Realtime bridge.

Conduit expects server-side VAD. llama.cpp's realtime server does not provide
one, so the gateway runs a detector on the incoming PCM stream. With numpy and
onnxruntime installed, this module loads Silero VAD (16 kHz, 32 ms frames) from
the bundled ONNX model; without them, callers can fall back to a simple RMS
gate in speech.py.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

LOG = logging.getLogger("bc250-gateway")

DEFAULT_MODEL_PATH = Path(__file__).resolve().with_name("models") / "silero_vad.onnx"


class SileroVad:
    """Streaming Silero VAD inference with numpy + onnxruntime only."""

    name = "silero"
    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512  # 32 ms at 16 kHz
    CONTEXT_SAMPLES = 64

    def __init__(self, model_path: str | os.PathLike[str] | None = None) -> None:
        import numpy as np
        import onnxruntime as ort

        self._np = np
        path = Path(model_path or os.environ.get("SILERO_VAD_MODEL") or DEFAULT_MODEL_PATH)
        if not path.is_file():
            raise FileNotFoundError(f"Silero VAD model not found: {path}")
        self.model_path = str(path)
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self._session = ort.InferenceSession(
            self.model_path, providers=["CPUExecutionProvider"], sess_options=opts
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._remainder = np.zeros(0, dtype=np.float32)
        self._last_sr = self.SAMPLE_RATE

    def reset(self) -> None:
        np = self._np
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)
        self._remainder = np.zeros(0, dtype=np.float32)
        self._last_sr = self.SAMPLE_RATE

    def _resample_to_16k(self, samples: Any, sample_rate: int) -> Any:
        np = self._np
        if sample_rate == self.SAMPLE_RATE:
            return samples.astype(np.float32, copy=False)
        n_out = int(round(len(samples) * self.SAMPLE_RATE / float(sample_rate)))
        if n_out < 1:
            return np.zeros(0, dtype=np.float32)
        source = np.arange(len(samples), dtype=np.float64)
        target = np.linspace(0.0, len(samples) - 1.0, n_out, dtype=np.float64)
        return np.interp(target, source, samples).astype(np.float32)

    def feed_int16(self, raw: bytes, sample_rate: int) -> list[tuple[float, float]]:
        """Consume PCM16 mono bytes; return [(duration_s, speech_probability)]."""
        np = self._np
        if sample_rate <= 0:
            sample_rate = self.SAMPLE_RATE
        if sample_rate != self._last_sr:
            self._last_sr = sample_rate
            self.reset()
        n = len(raw) // 2
        if n == 0:
            return []
        samples = np.frombuffer(raw[: n * 2], dtype="<i2").astype(np.float32) / 32768.0
        resampled = self._resample_to_16k(samples, sample_rate)
        if len(resampled) == 0:
            return []
        buffer = (np.concatenate([self._remainder, resampled])
                  if len(self._remainder) else resampled)
        frames: list[tuple[float, float]] = []
        pos = 0
        sr_in = np.array(self.SAMPLE_RATE, dtype=np.int64)
        while len(buffer) - pos >= self.FRAME_SAMPLES:
            chunk = buffer[pos:pos + self.FRAME_SAMPLES].reshape(1, self.FRAME_SAMPLES)
            pos += self.FRAME_SAMPLES
            inp = np.concatenate([self._context, chunk], axis=1).astype(np.float32)
            out, self._state = self._session.run(
                None, {"input": inp, "state": self._state, "sr": sr_in}
            )
            self._context = inp[:, -self.CONTEXT_SAMPLES:]
            frames.append((self.FRAME_SAMPLES / float(self.SAMPLE_RATE), float(out[0][0])))
        self._remainder = (
            buffer[pos:].astype(np.float32, copy=True) if pos < len(buffer)
            else np.zeros(0, dtype=np.float32)
        )
        return frames


_SHARED: SileroVad | None = None
_SHARED_TRIED = False


def get_vad() -> SileroVad | None:
    """Load the shared Silero VAD once; return None if deps/model are missing."""
    global _SHARED, _SHARED_TRIED
    if not _SHARED_TRIED:
        _SHARED_TRIED = True
        try:
            _SHARED = SileroVad()
            LOG.info("lfm3 realtime: Silero VAD loaded from %s", _SHARED.model_path)
        except Exception as exc:
            LOG.warning("lfm3 realtime: Silero VAD unavailable, falling back to RMS: %s", exc)
            _SHARED = None
    return _SHARED
