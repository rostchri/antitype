"""Explicit agent dispatch + room guard (fork patch): the agent must never serve a foreign room."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from aiohttp.test_utils import make_mocked_request

from antitype.cli import (
    _SpawnOptions,
    _job_room_name,
    _make_job_request_handler,
    _make_spawn_entrypoint,
)
from antitype.config import load_config
from antitype.web_server import create_web_app

_ENV = {
    "LIVEKIT_URL": "wss://example.invalid",
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret_key_that_is_long_enough_for_hs256_signing",
}


def _load(toml_text: str):
    tmp = tempfile.TemporaryDirectory()
    cfg_path = Path(tmp.name) / "antitype.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    cfg = load_config(cfg_path, dotenv_path=Path(tmp.name) / ".missing_env")
    return tmp, cfg


def _opts(room: str = "eval-antitype-abc123") -> _SpawnOptions:
    return _SpawnOptions(
        task="t", no_hands=True, max_steps=1, greeting="hi", avatar_id="av", room_name=room
    )


def _jwt_claims(tok: str) -> dict:
    payload = tok.split(".")[1]
    payload += "=" * (-len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


class AgentNameConfigTests(unittest.TestCase):
    def test_default_agent_name_is_antitype(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-x"\n')
        with tmp:
            self.assertEqual(cfg.livekit.agent_name, "antitype")

    def test_agent_name_from_toml(self) -> None:
        tmp, cfg = _load('[livekit]\nagent_name = "my-agent"\n')
        with tmp:
            self.assertEqual(cfg.livekit.agent_name, "my-agent")

    def test_empty_agent_name_is_rejected(self) -> None:
        # empty name == automatic dispatch into every room -> must never be configurable
        for raw in ('""', '"   "'):
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                cfg_path = Path(tmp) / "antitype.toml"
                cfg_path.write_text(f"[livekit]\nagent_name = {raw}\n", encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(cfg_path, dotenv_path=Path(tmp) / ".missing_env")

    def test_repo_antitype_toml_sets_agent_name(self) -> None:
        cfg = load_config(Path("antitype.toml"), dotenv_path=Path(".nonexistent_env"))
        self.assertEqual(cfg.livekit.agent_name, "antitype")


class TokenDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def _token_claims(self, agent_name_toml: str, role: str) -> dict:
        tmp, cfg = _load(f'[livekit]\n{agent_name_toml}')
        with tmp:
            app = create_web_app(cfg, default_room="eval-antitype-abc123", auth_token="tok")
            handler = next(
                r for r in app.router.routes() if r.resource and r.resource.canonical == "/api/token"
            ).handler
            with mock.patch.dict(os.environ, _ENV, clear=False):
                resp = await handler(make_mocked_request("GET", f"/api/token?role={role}&k=tok"))
            self.assertEqual(resp.status, 200)
            return _jwt_claims(json.loads(resp.body)["token"])

    async def test_token_dispatches_exactly_the_configured_agent_name(self) -> None:
        for role in ("stage", "phone"):
            with self.subTest(role=role):
                claims = await self._token_claims('agent_name = "antitype-eval"\n', role)
                self.assertEqual(claims["video"]["room"], "eval-antitype-abc123")
                agents = claims["roomConfig"]["agents"]
                self.assertEqual(len(agents), 1)
                self.assertEqual(agents[0]["agentName"], "antitype-eval")

    async def test_token_default_agent_name_is_never_empty(self) -> None:
        claims = await self._token_claims('room_name = "eval-x"\n', "stage")
        self.assertEqual(claims["roomConfig"]["agents"][0]["agentName"], "antitype")


class JobRequestGuardTests(unittest.IsolatedAsyncioTestCase):
    def _req(self, room: str) -> mock.Mock:
        req = mock.Mock()
        req.id = "job-1"
        req.agent_name = "antitype"
        req.room = SimpleNamespace(name=room)
        req.accept = mock.AsyncMock()
        req.reject = mock.AsyncMock()
        return req

    async def test_own_room_is_accepted(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\n')
        with tmp:
            handler = _make_job_request_handler(cfg, _opts("eval-antitype-abc123"))
            req = self._req("eval-antitype-abc123")
            await handler(req)
            req.accept.assert_awaited_once()
            req.reject.assert_not_awaited()

    async def test_foreign_rooms_are_rejected(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\n')
        with tmp:
            handler = _make_job_request_handler(cfg, _opts("eval-antitype-abc123"))
            for room in ("chatroom-main", "eval-antitype", "eval-antitype-zzzzzz", ""):
                with self.subTest(room=room), self.assertLogs("antitype.cli", "WARNING"):
                    req = self._req(room)
                    await handler(req)
                    req.reject.assert_awaited_once()
                    req.accept.assert_not_awaited()

    async def test_falls_back_to_config_room_name_without_spawn_room(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\n')
        with tmp:
            handler = _make_job_request_handler(cfg, _opts(""))
            ok, bad = self._req("eval-antitype"), self._req("other")
            with self.assertLogs("antitype.cli", "WARNING"):
                await handler(ok)
                await handler(bad)
            ok.accept.assert_awaited_once()
            bad.reject.assert_awaited_once()


class EntrypointRoomGuardTests(unittest.IsolatedAsyncioTestCase):
    def _ctx(self, room: str) -> mock.Mock:
        ctx = mock.Mock()
        ctx.job = SimpleNamespace(room=SimpleNamespace(name=room))
        ctx.room = SimpleNamespace(name=room)
        ctx.connect = mock.AsyncMock()
        return ctx

    async def test_foreign_room_starts_nothing(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\n')
        with tmp:
            entry = _make_spawn_entrypoint(cfg, _opts("eval-antitype-abc123"))
            ctx = self._ctx("chatroom-main")
            with (
                mock.patch("antitype.cli.resolve_env") as resolve_env,
                mock.patch("livekit.plugins.anam.AvatarSession") as avatar,
                mock.patch("livekit.api.LiveKitAPI") as lk_api,
                self.assertLogs("antitype.cli", "WARNING") as logs,
            ):
                await entry(ctx)
            self.assertTrue(any("chatroom-main" in line for line in logs.output))
            ctx.connect.assert_not_awaited()
            resolve_env.assert_not_called()  # no Anam key lookup either
            avatar.assert_not_called()
            lk_api.assert_not_called()  # never touches delete_room for a foreign room

    async def test_missing_room_name_fails_closed(self) -> None:
        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\n')
        with tmp:
            entry = _make_spawn_entrypoint(cfg, _opts("eval-antitype-abc123"))
            ctx = self._ctx("")
            with self.assertLogs("antitype.cli", "WARNING"):
                await entry(ctx)
            ctx.connect.assert_not_awaited()

    def test_job_room_name_prefers_job_then_room(self) -> None:
        self.assertEqual(
            _job_room_name(SimpleNamespace(job=SimpleNamespace(room=SimpleNamespace(name="a")))), "a"
        )
        self.assertEqual(_job_room_name(SimpleNamespace(room=SimpleNamespace(name="b"))), "b")
        self.assertEqual(_job_room_name(SimpleNamespace()), "")
        self.assertEqual(_job_room_name(mock.MagicMock()), "")  # non-str -> unknown


class RegistrationTests(unittest.TestCase):
    def test_spawn_registers_with_explicit_agent_name_and_request_guard(self) -> None:
        """AgentServer.rtc_session must be called with agent_name + on_request (no bare decorator)."""
        import antitype.cli as cli

        tmp, cfg = _load('[livekit]\nroom_name = "eval-antitype"\nagent_name = "antitype-eval"\n')
        captured: dict = {}

        class FakeServer:
            def __init__(self, **kwargs) -> None:
                captured["init"] = kwargs

            def rtc_session(self, *args, **kwargs):
                captured["args"], captured["kwargs"] = args, kwargs
                return args[0] if args else None

            async def run(self, devmode: bool = False) -> None:
                return None

            async def aclose(self) -> None:
                return None

        env = {**_ENV, "ANTHROPIC_API_KEY": "k", "ANAM_API_KEY": "k", "ANAM_AVATAR_ID": "av"}
        with (
            tmp,
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch("livekit.agents.AgentServer", FakeServer),
            mock.patch.object(cli, "run_preflight", return_value=([], [])),
        ):
            rc = cli._cmd_spawn(
                "t", no_hands=True, max_steps=1, port=0, no_web=True, no_prewarm=True,
                config_path=cfg.config_path,
            )
        self.assertEqual(rc, 0)
        self.assertEqual(captured["kwargs"]["agent_name"], "antitype-eval")
        self.assertTrue(callable(captured["kwargs"]["on_request"]))
        self.assertTrue(callable(captured["args"][0]))


if __name__ == "__main__":
    unittest.main()
