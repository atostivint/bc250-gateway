#!/usr/bin/env python3
"""Realtime bridge: text and binary frames must cross the gateway untouched.

Run from the repo root with the pinned requirements installed:
    python3 tests/test_realtime_bridge.py
"""
import asyncio
import base64
import json
import pathlib
import struct
import sys
import threading

import websockets
from fastapi.testclient import TestClient

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import gateway as gwmod  # noqa: E402
from config import Client  # noqa: E402
from speech import _Lfm3State  # noqa: E402

PORT = 8791
_ready = threading.Event()
_loop = asyncio.new_event_loop()


async def echo(ws):
    async for message in ws:
        await ws.send(message)


class FakeVad:
    name = "fake-test"

    def feed_int16(self, raw, sample_rate):
        n = len(raw) // 2
        if n < 16:
            return []
        samples = struct.unpack(f"<{n}h", raw[:n * 2])
        rms = (sum(s * s for s in samples) / n) ** 0.5
        return [(n / float(sample_rate), 1.0 if rms >= 600.0 else 0.0)]


async def serve():
    server = await websockets.serve(echo, "127.0.0.1", PORT)
    _ready.set()
    await asyncio.Future()


def run_upstream():
    asyncio.set_event_loop(_loop)
    _loop.run_until_complete(serve())


def main():
    threading.Thread(target=run_upstream, daemon=True).start()
    assert _ready.wait(5), "upstream echo server did not start"

    cfg = gwmod.Config()
    cfg.backend_url = "http://127.0.0.1:1"  # dead on purpose: state is forced ready
    cfg.speech_url = f"ws://127.0.0.1:{PORT}"
    cfg.lfm3_realtime_url = f"ws://127.0.0.1:{PORT}"
    cfg.lfm3_realtime_model = "LFM3-Audio-2B-Q4_K_M"
    cfg.models_cache = "/tmp/bc250-gateway-test-models.json"
    gw = gwmod.Gateway(cfg)
    gw.state = "ready"
    app = gwmod.build_app(gw)

    with TestClient(app) as client:
        with client.websocket_connect("/v1/realtime") as ws:
            ws.send_text("session.update")
            assert ws.receive_text() == "session.update"
            ws.send_bytes(b"\x00\x01audio")
            assert ws.receive_bytes() == b"\x00\x01audio"

        with client.websocket_connect("/v1/realtime-lfm3") as ws:
            import json
            ws.send_text(json.dumps({"type": "session.update",
                                     "session": {"output_modalities": ["text"]}}))
            echoed = json.loads(ws.receive_text())
            assert echoed["session"]["output_modalities"] == ["text", "audio"]
            ws.send_text(json.dumps({"type": "response.create"}))
            echoed = json.loads(ws.receive_text())
            assert echoed["response"]["output_modalities"] == ["text", "audio"]
            ws.send_text("lfm3 session.update")
            assert ws.receive_text() == "lfm3 session.update"
            ws.send_bytes(b"\x00\x01lfm3-audio")
            assert ws.receive_bytes() == b"\x00\x01lfm3-audio"

    assert gw.active_requests == 0, "socket leak: active_requests != 0"

    # A named client can reach LFM3 on the historical /v1/realtime endpoint,
    # without changing URL. Other clients keep the Conduit speech bridge.
    cfg.clients = [Client(name="lfm3-test", key="test-key", priority="high")]
    cfg.realtime_lfm3_clients = {"lfm3-test"}
    gw2 = gwmod.Gateway(cfg)
    gw2.state = "ready"
    app2 = gwmod.build_app(gw2)
    with TestClient(app2) as client2:
        with client2.websocket_connect(
                "/v1/realtime", headers={"authorization": "Bearer test-key"}) as ws:
            ws.send_text("routed-by-client")
            assert ws.receive_text() == "routed-by-client"

    assert gw2.active_requests == 0, "socket leak on routed /v1/realtime"

    # LFM3 shim: forced audio output, advertised server_vad, and gateway VAD
    # auto-commit after speech followed by silence.
    state = _Lfm3State(vad=FakeVad())
    state.sample_rate = 16000
    rewritten, follow = state.prepare_client_text(json.dumps({
        "type": "session.update",
        "session": {"output_modalities": ["text"], "audio": {
            "input": {"format": {"rate": 16000},
                      "turn_detection": {"type": "server_vad"}}}}}))
    assert json.loads(rewritten)["session"]["output_modalities"] == ["text", "audio"]
    assert follow == []
    created = state.prepare_upstream_text(json.dumps({
        "type": "session.created",
        "session": {"audio": {"input": {"turn_detection": None}}}}))
    assert json.loads(created)["session"]["audio"]["input"]["turn_detection"] == {"type": "server_vad"}

    def pcm_b64(amplitude, frames):
        return base64.b64encode(struct.pack(
            f"<{frames}h", *([amplitude, -amplitude] * (frames // 2)))).decode()

    _, follow = state.prepare_client_text(json.dumps({
        "type": "input_audio_buffer.append", "audio": pcm_b64(2000, 4800)}))
    assert follow == []
    _, follow = state.prepare_client_text(json.dumps({
        "type": "input_audio_buffer.append", "audio": pcm_b64(0, 9600)}))
    assert len(follow) == 2
    assert json.loads(follow[0])["type"] == "input_audio_buffer.commit"
    assert json.loads(follow[1])["response"]["output_modalities"] == ["text", "audio"]

    print("PASS: both bridges, explicit route, per-client routing, LFM3 audio + VAD")


if __name__ == "__main__":
    main()
