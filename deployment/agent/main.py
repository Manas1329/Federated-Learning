import asyncio
import json
import os
import signal
import urllib.request
from typing import Optional

from deployment.agent.auth import build_auth_headers, build_ws_url
from deployment.agent.heartbeat import HeartbeatReporter
from deployment.agent.log_streamer import LogStreamer
from deployment.agent.process_runner import LocalClientRunner
from deployment.shared.config import AgentConfig
from deployment.shared.protocol import (
    AgentAckMessage,
    AgentCommandMessage,
    AgentRegisterRequest,
    AgentStatus,
    CommandType,
)


def register_with_backend(cfg: AgentConfig) -> dict:
    payload = AgentRegisterRequest(
        agent_name=cfg.agent_name,
        agent_version=cfg.agent_version,
        dataset_version=os.getenv("DATASET_VERSION", "dataset_v001"),
    ).model_dump()
    req = urllib.request.Request(
        f"{cfg.backend_url}/api/agent/register",
        data=json.dumps(payload).encode("utf-8"),
        headers=build_auth_headers(cfg.agent_token),
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def run_agent_loop(cfg: AgentConfig) -> None:
    reg = register_with_backend(cfg)
    hospital_code = reg["hospital_code"]
    session_id = reg["session_id"]
    print(f"[Agent] Registered as {hospital_code} (session={session_id[:8]}...)")

    streamer = LogStreamer(cfg.backend_url, cfg.agent_token, session_id)
    runner = LocalClientRunner(cfg.client_name, cfg.data_path, on_log=streamer.append)

    def current_status() -> AgentStatus:
        return AgentStatus.TRAINING if runner.is_running() else AgentStatus.IDLE

    hb = HeartbeatReporter(
        cfg.backend_url,
        cfg.agent_token,
        session_id,
        interval_sec=cfg.heartbeat_interval_sec,
        status_fn=current_status,
        dataset_version=os.getenv("DATASET_VERSION", "dataset_v001"),
    )
    hb.start()

    ws_url = build_ws_url(cfg.backend_url, hospital_code)
    try:
        import websockets

        while True:
            try:
                async with websockets.connect(
                    ws_url,
                    additional_headers={"X-Agent-Token": cfg.agent_token},
                ) as ws:
                    print(f"[Agent] Connected to control channel: {ws_url}")
                    async for raw in ws:
                        msg = AgentCommandMessage.model_validate_json(raw)
                        if msg.command == CommandType.START_CLIENT and msg.payload:
                            try:
                                streamer.current_run_id = msg.payload.run_id
                                runner.start(msg.payload)
                                ack = AgentAckMessage(
                                    command=CommandType.START_CLIENT,
                                    run_id=msg.payload.run_id,
                                    accepted=True,
                                    state="started",
                                )
                            except Exception as exc:
                                ack = AgentAckMessage(
                                    command=CommandType.START_CLIENT,
                                    run_id=msg.payload.run_id,
                                    accepted=False,
                                    state="failed",
                                    error=str(exc),
                                )
                            await ws.send(ack.model_dump_json())
                        elif msg.command == CommandType.STOP_CLIENT:
                            runner.stop()
                            streamer.flush()
                            ack = AgentAckMessage(
                                command=CommandType.STOP_CLIENT,
                                accepted=True,
                                state="stopped",
                            )
                            await ws.send(ack.model_dump_json())
                        elif msg.command == CommandType.PING:
                            ack = AgentAckMessage(command=CommandType.PING, accepted=True, state="pong")
                            await ws.send(ack.model_dump_json())
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[Agent] WebSocket disconnected ({exc}). Reconnecting in {cfg.reconnect_delay_sec}s...")
                await asyncio.sleep(cfg.reconnect_delay_sec)
    finally:
        hb.stop()
        runner.stop()
        streamer.flush()


def main() -> None:
    cfg = AgentConfig.from_env()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def _shutdown(*_):
        for task in asyncio.all_tasks(loop):
            task.cancel()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        loop.run_until_complete(run_agent_loop(cfg))
    except KeyboardInterrupt:
        pass
    finally:
        loop.close()


if __name__ == "__main__":
    main()
