"""Explicit agent dispatch + room guard (fork patch): the agent must never serve a foreign room."""

from __future__ import annotations

import base64
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest import mock

from aiohttp.test_utils import make_mocked_request
from livekit.agents import AgentServer

import antitype.cli as cli
from antitype.cli import (
    _job_room_name,
    _make_job_request_handler,
    _make_spawn_entrypoint,
    _room_allowed,
)
from antitype.config import LiveKitConfig, load_config
from antitype.web_server import create_web_app

from _helpers import REPO_ROOT, ROOM, TEST_ENV, cfg_from_toml, make_opts

ROOM_PATTERN = re.compile(r"^eval-antitype-[0-9a-f]{6}$")


def _jwt_claims(tok: str) -> dict:
    payload = tok.split(".")[1]
    payload += "=" * (-len(payload) % 4)
    return json.loads(base64.urlsafe_b64decode(payload))


class LockedVersionTests(unittest.TestCase):
    """The suite must run against the livekit-agents version m5 builds from uv.lock."""

    def test_installed_livekit_agents_matches_uv_lock(self) -> None:
        lock = (REPO_ROOT / "uv.lock").read_text(encoding="utf-8")
        match = re.search(r'name = "livekit-agents"\nversion = "([^"]+)"', lock)
        self.assertIsNotNone(match)
        self.assertEqual(importlib.metadata.version("livekit-agents"), match.group(1))

    def test_fork_patchlevel_marker_is_set(self) -> None:
        # bin/antitype.sh (osx-antitype) refuses to start a build without this exact marker
        import antitype

        self.assertEqual(antitype.FORK_PATCHLEVEL, "chatroom-eval-1")

    def test_rtc_session_accepts_agent_name_and_on_request(self) -> None:
        params = inspect.signature(AgentServer.rtc_session).parameters
        self.assertIn("agent_name", params)
        self.assertIn("on_request", params)


class AgentNameConfigTests(unittest.TestCase):
    def test_default_agent_name_is_antitype(self) -> None:
        with cfg_from_toml('[livekit]\nroom_name = "eval-x"\n') as cfg:
            self.assertEqual(cfg.livekit.agent_name, "antitype")

    def test_agent_name_from_toml(self) -> None:
        with cfg_from_toml('[livekit]\nagent_name = "my-agent"\n') as cfg:
            self.assertEqual(cfg.livekit.agent_name, "my-agent")

    def test_empty_agent_name_is_rejected_everywhere(self) -> None:
        # empty name == automatic dispatch into every room -> never configurable
        for raw in ('""', '"   "'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                with cfg_from_toml(f"[livekit]\nagent_name = {raw}\n"):
                    pass
        with self.assertRaises(ValueError):  # direct construction is guarded too
            LiveKitConfig(agent_name="")

    def test_repo_antitype_toml_sets_agent_name(self) -> None:
        cfg = load_config(REPO_ROOT / "antitype.toml", dotenv_path=REPO_ROOT / ".nonexistent_env")
        self.assertEqual(cfg.livekit.agent_name, "antitype")


class TokenDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def _token_claims(self, livekit_toml: str, role: str) -> dict:
        with cfg_from_toml(f"[livekit]\n{livekit_toml}") as cfg:
            app = create_web_app(cfg, default_room=ROOM, auth_token="tok")
            handler = next(
                r for r in app.router.routes() if r.resource and r.resource.canonical == "/api/token"
            ).handler
            with mock.patch.dict(os.environ, TEST_ENV, clear=False):
                resp = await handler(make_mocked_request("GET", f"/api/token?role={role}&k=tok"))
            self.assertEqual(resp.status, 200)
            return _jwt_claims(json.loads(resp.body)["token"])

    async def test_token_dispatches_exactly_the_configured_agent_name(self) -> None:
        for role in ("stage", "phone"):
            with self.subTest(role=role):
                claims = await self._token_claims('agent_name = "antitype-eval"\n', role)
                self.assertEqual(claims["video"]["room"], ROOM)
                agents = claims["roomConfig"]["agents"]
                self.assertEqual(len(agents), 1)
                self.assertEqual(agents[0]["agentName"], "antitype-eval")

    async def test_token_default_agent_name_is_never_empty(self) -> None:
        claims = await self._token_claims('room_name = "eval-x"\n', "stage")
        self.assertEqual(claims["roomConfig"]["agents"][0]["agentName"], "antitype")


class RoomPredicateTests(unittest.TestCase):
    def test_only_the_exact_spawn_room_is_allowed(self) -> None:
        with cfg_from_toml('[livekit]\nroom_name = "eval-antitype"\n') as cfg:
            opts = make_opts(room=ROOM)
            self.assertTrue(_room_allowed(cfg, opts, ROOM))
            for room in ("chatroom-main", "eval-antitype", "eval-antitype-zzzzzz", "", "unknown"):
                self.assertFalse(_room_allowed(cfg, opts, room), room)

    def test_without_spawn_room_falls_back_to_config_room(self) -> None:
        with cfg_from_toml('[livekit]\nroom_name = "eval-antitype"\n') as cfg:
            opts = make_opts(room="")
            self.assertTrue(_room_allowed(cfg, opts, "eval-antitype"))
            self.assertFalse(_room_allowed(cfg, opts, "other"))

    def test_job_room_name_prefers_job_then_room(self) -> None:
        self.assertEqual(
            _job_room_name(SimpleNamespace(job=SimpleNamespace(room=SimpleNamespace(name="a")))), "a"
        )
        self.assertEqual(_job_room_name(SimpleNamespace(room=SimpleNamespace(name="b"))), "b")
        self.assertEqual(_job_room_name(SimpleNamespace()), "")
        self.assertEqual(_job_room_name(mock.MagicMock()), "")  # non-str -> unknown


class JobRequestGuardTests(unittest.IsolatedAsyncioTestCase):
    def _req(self, room: str) -> mock.Mock:
        req = mock.Mock()
        req.id = "job-1"
        req.agent_name = "antitype"
        req.room = SimpleNamespace(name=room)
        req.accept = mock.AsyncMock()
        req.reject = mock.AsyncMock()
        return req

    async def test_own_room_is_accepted_foreign_rooms_rejected(self) -> None:
        with cfg_from_toml('[livekit]\nroom_name = "eval-antitype"\n') as cfg:
            handler = _make_job_request_handler(cfg, make_opts(room=ROOM))
            ok = self._req(ROOM)
            await handler(ok)
            ok.accept.assert_awaited_once()
            ok.reject.assert_not_awaited()
            for room in ("chatroom-main", "eval-antitype", ""):
                with self.subTest(room=room), self.assertLogs("antitype.cli", "WARNING"):
                    bad = self._req(room)
                    await handler(bad)
                    bad.reject.assert_awaited_once()
                    bad.accept.assert_not_awaited()


class EntrypointRoomGuardTests(unittest.IsolatedAsyncioTestCase):
    def _ctx(self, room: str) -> mock.Mock:
        ctx = mock.Mock()
        ctx.job = SimpleNamespace(room=SimpleNamespace(name=room))
        ctx.room = SimpleNamespace(name=room)
        ctx.connect = mock.AsyncMock()
        return ctx

    async def test_foreign_room_starts_nothing(self) -> None:
        with cfg_from_toml('[livekit]\nroom_name = "eval-antitype"\n') as cfg:
            entry = _make_spawn_entrypoint(cfg, make_opts(room=ROOM))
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
        with cfg_from_toml('[livekit]\nroom_name = "eval-antitype"\n') as cfg:
            entry = _make_spawn_entrypoint(cfg, make_opts(room=ROOM))
            ctx = self._ctx("")
            with self.assertLogs("antitype.cli", "WARNING"):
                await entry(ctx)
            ctx.connect.assert_not_awaited()


class RegistrationTests(unittest.TestCase):
    def test_spawn_registers_explicitly_and_serves_one_generated_room(self) -> None:
        """rtc_session gets agent_name + on_request; the room is eval-antitype-<6 hex>, used consistently."""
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

        async def fake_start_web_server(cfg, **kwargs):
            captured["web_room"] = kwargs["default_room"]
            return mock.Mock(cleanup=mock.AsyncMock()), 8787

        env = {**TEST_ENV, "ANTHROPIC_API_KEY": "k", "ANAM_API_KEY": "k", "ANAM_AVATAR_ID": "av"}
        with (
            cfg_from_toml(
                '[livekit]\nroom_name = "eval-antitype"\nagent_name = "antitype-eval"\n'
                "[hands]\nenabled = false\n"
            ) as cfg,
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch("livekit.agents.AgentServer", FakeServer),
            mock.patch("antitype.web_server.start_web_server", fake_start_web_server),
            mock.patch.object(cli, "run_preflight", return_value=([], [])),
            mock.patch("builtins.print"),
        ):
            rc = cli._cmd_spawn(
                "t", no_hands=False, max_steps=1, port=0, no_web=False, no_prewarm=True,
                config_path=cfg.config_path,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(captured["kwargs"]["agent_name"], "antitype-eval")
            self.assertRegex(captured["web_room"], ROOM_PATTERN)
            # the on_request guard serves exactly that room (and not the bare config name)
            import asyncio

            handler = captured["kwargs"]["on_request"]
            ok = SimpleNamespace(
                id="j", agent_name="antitype-eval", room=SimpleNamespace(name=captured["web_room"]),
                accept=mock.AsyncMock(), reject=mock.AsyncMock(),
            )
            bad = SimpleNamespace(
                id="j", agent_name="antitype-eval", room=SimpleNamespace(name="eval-antitype"),
                accept=mock.AsyncMock(), reject=mock.AsyncMock(),
            )
            asyncio.run(handler(ok))
            with self.assertLogs("antitype.cli", "WARNING"):
                asyncio.run(handler(bad))
            ok.accept.assert_awaited_once()
            bad.reject.assert_awaited_once()
            self.assertTrue(callable(captured["args"][0]))


if __name__ == "__main__":
    unittest.main()
