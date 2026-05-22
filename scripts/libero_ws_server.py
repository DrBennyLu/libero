#!/usr/bin/env python3
"""WebSocket server exposing LIBERO OffScreenRenderEnv for remote policy evaluation."""

import argparse
import asyncio
import base64
import io
import json
import os
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

try:
    import websockets
    from websockets.server import WebSocketServerProtocol
except ImportError as exc:
    raise ImportError(
        "websockets is required. Install in conda libero env: pip install websockets"
    ) from exc

try:
    from PIL import Image
except ImportError:
    Image = None


DEFAULT_SUITE = "libero_object"
DEFAULT_MAX_STEPS = 600
WARMUP_STEPS = 5
ACTION_DIM = 7


def _import_libero():
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    return benchmark, get_libero_path, OffScreenRenderEnv


@dataclass
class EpisodeSession:
    episode_id: str
    task_id: int
    init_id: int
    suite: str
    instruction: str
    task_name: str
    max_steps: int
    env: Any
    step_count: int = 0
    done: bool = False
    success: bool = False
    last_reward: float = 0.0
    last_obs: Optional[Dict[str, Any]] = field(default=None, repr=False)


class LiberoWSServer:
    def __init__(self, default_suite: str = DEFAULT_SUITE, default_max_steps: int = DEFAULT_MAX_STEPS):
        self.default_suite = default_suite
        self.default_max_steps = default_max_steps
        self.sessions: Dict[str, EpisodeSession] = {}
        self._benchmark_cache: Dict[str, Any] = {}

    def _get_task_suite(self, suite: str):
        benchmark, _get_libero_path, _OffScreenRenderEnv = _import_libero()
        if suite not in self._benchmark_cache:
            benchmark_dict = benchmark.get_benchmark_dict()
            if suite not in benchmark_dict:
                raise ValueError(f"Unknown suite: {suite}")
            self._benchmark_cache[suite] = benchmark_dict[suite]()
        return self._benchmark_cache[suite]

    @staticmethod
    def _extract_state(obs: Dict[str, Any]) -> list:
        joint = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(-1)
        gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
        if gripper.size > 1:
            gripper_scalar = np.array([np.mean(gripper)], dtype=np.float32)
        else:
            gripper_scalar = gripper
        state = np.concatenate([joint, gripper_scalar], axis=0)
        return state.tolist()

    @staticmethod
    def _encode_image_b64(image_array: np.ndarray, flip: bool = True) -> str:
        arr = np.asarray(image_array)
        if flip:
            arr = arr[::-1]
        if Image is not None:
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="JPEG", quality=85)
            return base64.b64encode(buf.getvalue()).decode("ascii")
        return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

    def _obs_payload(self, session: EpisodeSession, include_images: bool = True) -> Dict[str, Any]:
        obs = session.last_obs or {}
        payload = {
            "type": "obs",
            "episode_id": session.episode_id,
            "task_id": session.task_id,
            "task_name": session.task_name,
            "instruction": session.instruction,
            "step": session.step_count,
            "done": session.done,
            "success": session.success,
            "reward": session.last_reward,
            "state": self._extract_state(obs) if obs else [],
        }
        if include_images and obs:
            payload["agentview_b64"] = self._encode_image_b64(obs["agentview_image"])
            payload["wrist_b64"] = self._encode_image_b64(obs["robot0_eye_in_hand_image"])
        return payload

    def _create_env(self, suite: str, task_id: int) -> tuple:
        _benchmark, get_libero_path, OffScreenRenderEnv = _import_libero()
        task_suite = self._get_task_suite(suite)
        task = task_suite.get_task(task_id)
        bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=128,
            camera_widths=128,
        )
        return env, task, task_suite

    def create_episode(
        self,
        task_id: int,
        init_id: int = 0,
        suite: Optional[str] = None,
        max_steps: Optional[int] = None,
    ) -> Dict[str, Any]:
        suite = suite or self.default_suite
        max_steps = max_steps or self.default_max_steps
        env, task, task_suite = self._create_env(suite, task_id)
        env.seed(0)
        env.reset()
        init_states = task_suite.get_task_init_states(task_id)
        if init_id < 0 or init_id >= len(init_states):
            init_id = init_id % len(init_states)
        obs = env.set_init_state(init_states[init_id])
        dummy = np.zeros(ACTION_DIM, dtype=np.float32)
        for _ in range(WARMUP_STEPS):
            obs, _, _, _ = env.step(dummy)

        episode_id = str(uuid.uuid4())
        session = EpisodeSession(
            episode_id=episode_id,
            task_id=task_id,
            init_id=init_id,
            suite=suite,
            instruction=task.language,
            task_name=task.name,
            max_steps=max_steps,
            env=env,
            step_count=0,
            last_obs=obs,
        )
        self.sessions[episode_id] = session
        return {
            "type": "episode_created",
            "episode_id": episode_id,
            "task_id": task_id,
            "init_id": init_id,
            "task_name": task.name,
            "instruction": task.language,
            "max_steps": max_steps,
            **self._obs_payload(session),
        }

    def get_obs(self, episode_id: str, include_images: bool = True) -> Dict[str, Any]:
        session = self._require_session(episode_id)
        return self._obs_payload(session, include_images=include_images)

    def step_episode(self, episode_id: str, action: list, include_images: bool = True) -> Dict[str, Any]:
        session = self._require_session(episode_id)
        if session.done:
            return {
                "type": "step_result",
                **self._obs_payload(session, include_images=include_images),
                "message": "episode already done",
            }

        action_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        if action_arr.size != ACTION_DIM:
            raise ValueError(f"Expected {ACTION_DIM}-dim action, got {action_arr.size}")

        obs, reward, done, _info = session.env.step(action_arr.tolist())
        session.step_count += 1
        session.last_obs = obs
        session.last_reward = float(reward)
        session.done = bool(done) or session.step_count >= session.max_steps
        session.success = bool(done)

        return {
            "type": "step_result",
            **self._obs_payload(session, include_images=include_images),
        }

    def close_episode(self, episode_id: str) -> Dict[str, Any]:
        session = self.sessions.pop(episode_id, None)
        if session is None:
            return {"type": "episode_closed", "episode_id": episode_id}
        try:
            session.env.close()
        except Exception:
            pass
        return {
            "type": "episode_closed",
            "episode_id": episode_id,
            "success": session.success,
            "steps": session.step_count,
        }

    def list_tasks(self, suite: Optional[str] = None) -> Dict[str, Any]:
        suite = suite or self.default_suite
        task_suite = self._get_task_suite(suite)
        tasks = []
        for i in range(task_suite.get_num_tasks()):
            task = task_suite.get_task(i)
            tasks.append({"task_id": i, "name": task.name, "instruction": task.language})
        return {"type": "task_list", "suite": suite, "tasks": tasks}

    def _require_session(self, episode_id: str) -> EpisodeSession:
        if episode_id not in self.sessions:
            raise KeyError(f"Unknown episode_id: {episode_id}")
        return self.sessions[episode_id]

    def handle_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        msg_type = message.get("type")
        try:
            if msg_type == "create_episode":
                return self.create_episode(
                    task_id=int(message["task_id"]),
                    init_id=int(message.get("init_id", 0)),
                    suite=message.get("suite"),
                    max_steps=message.get("max_steps"),
                )
            if msg_type == "get_obs":
                return self.get_obs(
                    message["episode_id"],
                    include_images=message.get("include_images", True),
                )
            if msg_type == "step":
                return self.step_episode(
                    message["episode_id"],
                    message["action"],
                    include_images=message.get("include_images", True),
                )
            if msg_type == "close_episode":
                return self.close_episode(message["episode_id"])
            if msg_type == "list_tasks":
                return self.list_tasks(message.get("suite"))
            if msg_type == "ping":
                return {"type": "pong"}
            raise ValueError(f"Unknown message type: {msg_type}")
        except Exception as exc:
            return {"type": "error", "message": str(exc), "traceback": traceback.format_exc()}


async def ws_handler(websocket: WebSocketServerProtocol, server: LiberoWSServer):
    async for raw in websocket:
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            reply = {"type": "error", "message": f"Invalid JSON: {exc}"}
            await websocket.send(json.dumps(reply))
            continue
        reply = server.handle_message(message)
        await websocket.send(json.dumps(reply))


async def main_async(host: str, port: int, suite: str, max_steps: int):
    server = LiberoWSServer(default_suite=suite, default_max_steps=max_steps)
    print(f"[libero_ws_server] listening on ws://{host}:{port} suite={suite}")
    async with websockets.serve(lambda ws: ws_handler(ws, server), host, port):
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description="LIBERO WebSocket environment server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--suite", default=DEFAULT_SUITE)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    args = parser.parse_args()
    asyncio.run(main_async(args.host, args.port, args.suite, args.max_steps))


if __name__ == "__main__":
    main()
