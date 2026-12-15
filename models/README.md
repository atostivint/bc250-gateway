# Silero VAD model

`silero_vad.onnx` is the ONNX speech-activity model from Silero VAD 6.3,
vendored so the gateway image does not need `torch` at build or run time.

- Upstream: https://github.com/snakers4/silero-vad (tag `v6.3`)
- Path in the upstream sdist: `src/silero_vad/data/silero_vad.onnx`
- SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- License: MIT, see `SILERO_VAD_LICENSE.txt`

Runtime dependencies are `numpy` and `onnxruntime`, pinned in `requirements.txt`.
The model accepts 512-sample frames at 16 kHz (32 ms) plus a 64-sample context
and a `(2, 1, 128)` float32 state. `vad.py` handles resampling and streaming.
