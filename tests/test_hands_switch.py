"""`[hands] enabled` switch (fork patch): false = conversation only, nothing drives the desktop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from livekit import rtc
from livekit.agents import llm

import antitype.cli as cli
from antitype.brain import AntitypeAgent, AntitypeConversationAgent, DEFAULT_CONVERSATION_PERSONA
from antitype.bus import InMemoryTaskBus
from antitype.config import load_config

ROOM = "eval-antitype-abc123"
HANDS_TOOLS = {"look_at_screen", "redirect_task", "pause_task", "resume_task"}


def _load(toml_text: str):
    tmp = tempfile.TemporaryDirectory()
    cfg_path = Path(tmp.name) / "antitype.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    cfg = load_config(cfg_path, dotenv_path=Path(tmp.name) / ".missing_env")
    return tmp, cfg


def _tool_names(agent) -> set[str]:
    return {t.info.name for t in agent.tools if isinstance(t, llm.FunctionTool)}


class HandsConfigTests(unittest.TestCase):
    def test_default_is_enabled_upstream_behaviour(self) -> None:
        tmp, cfg = _load("")
        with tmp:
            self.assertTrue(cfg.hands.enabled)
        self.assertTrue(
            load_config(Path("antitype.toml"), dotenv_path=Path(".nonexistent_env")).hands.enabled
        )

    def test_can_be_disabled(self) -> None:
        tmp, cfg = _load("[hands]\nenabled = false\n")
        with tmp:
            self.assertFalse(cfg.hands.enabled)


class ConversationAgentTests(unittest.TestCase):
    def test_conversation_agent_has_no_tools_but_hands_agent_has(self) -> None:
        convo = AntitypeConversationAgent()
        self.assertEqual(_tool_names(convo), set())
        self.assertEqual(convo.tools, [])
        # positive control: the tool-carrying agent really exposes the hands tools
        self.assertEqual(_tool_names(AntitypeAgent(bus=InMemoryTaskBus(task="t"))), HANDS_TOOLS)

    def test_conversation_persona_does_not_mention_hands_tools_or_internals(self) -> None:
        low = DEFAULT_CONVERSATION_PERSONA.lower()
        for word in ("look_at_screen", "redirect_task", "pause_task", "resume_task", "worker", "queue", "terminal"):
            self.assertNotIn(word, low)
        self.assertEqual(AntitypeConversationAgent().instructions.strip(), DEFAULT_CONVERSATION_PERSONA.strip())

    def test_custom_instructions_are_used(self) -> None:
        self.assertEqual(AntitypeConversationAgent(instructions="be brief").instructions, "be brief")


class RemoteControlWithoutDesktopTests(unittest.TestCase):
    def test_halt_works_without_desktop_controller(self) -> None:
        bus = InMemoryTaskBus(task="", status="idle")
        out = cli.handle_remote_control(
            json.dumps({"action": "halt"}).encode(), sender_identity="phone-1", bus=bus, desktop=None
        )
        self.assertEqual(out, "halted")


class PreflightGreetingTests(unittest.TestCase):
    def test_stock_greeting_is_swapped_only_when_hands_are_off(self) -> None:
        off_tmp, off = _load("[hands]\nenabled = false\n")
        on_tmp, on = _load("")
        with off_tmp, on_tmp:
            self.assertEqual(cli._resolve_greeting(off, cli._DEFAULT_GREETING), cli._CONVERSATION_GREETING)
            self.assertEqual(cli._resolve_greeting(off, "custom"), "custom")
            self.assertEqual(cli._resolve_greeting(on, cli._DEFAULT_GREETING), cli._DEFAULT_GREETING)
        self.assertNotIn("task", cli._CONVERSATION_GREETING.lower())

    def test_spawn_passes_no_hands_to_preflight_when_disabled(self) -> None:
        tmp, cfg = _load('[hands]\nenabled = false\n[livekit]\nroom_name = "eval-x"\n')
        seen: dict = {}

        def fake_preflight(c, *, snap_avatar=False, no_hands=False):
            seen["no_hands"] = no_hands
            return (["stop here"], [])

        with tmp, mock.patch.object(cli, "run_preflight", fake_preflight):
            with mock.patch("sys.stderr"):
                rc = cli._cmd_spawn(
                    "t", no_hands=False, max_steps=1, port=0, no_web=True, config_path=cfg.config_path
                )
        self.assertEqual(rc, 1)
        self.assertTrue(seen["no_hands"])  # no macOS permission probing when hands are off


class FakeRoom:
    def __init__(self, name: str) -> None:
        self.name = name
        self.handlers: dict[str, object] = {}
        self.local_participant = SimpleNamespace(publish_data=mock.AsyncMock())
        anam = SimpleNamespace(
            identity="anam-avatar-agent",
            track_publications={"t": SimpleNamespace(kind=rtc.TrackKind.KIND_VIDEO)},
        )
        self.remote_participants = {"anam": anam}

    def on(self, event: str):
        def deco(fn):
            self.handlers[event] = fn
            return fn

        return deco


class EntrypointHandsSwitchTests(unittest.IsolatedAsyncioTestCase):
    """Drive the real spawn entrypoint with every heavy collaborator replaced by a mock."""

    async def _run_entrypoint(self, hands_enabled: bool) -> SimpleNamespace:
        tmp, cfg = _load(
            f'[livekit]\nroom_name = "eval-antitype"\n[hands]\nenabled = {str(hands_enabled).lower()}\n'
            '[metrics]\njsonl_path = ""\n'
        )
        self.addCleanup(tmp.cleanup)
        opts = cli._SpawnOptions(
            task="open textedit", no_hands=False, max_steps=3, greeting="hi", avatar_id="av",
            prewarmed_synth=mock.MagicMock(), prewarmed_vad=mock.MagicMock(), stt_prewarmed=True,
            room_name=ROOM,
        )
        room = FakeRoom(ROOM)
        ctx = SimpleNamespace(
            job=SimpleNamespace(room=SimpleNamespace(name=ROOM)), room=room, connect=mock.AsyncMock()
        )
        session = mock.MagicMock()
        session.start = mock.AsyncMock()
        session.say = mock.AsyncMock()
        session.aclose = mock.AsyncMock()
        avatar = mock.MagicMock()
        avatar.start = mock.AsyncMock()
        worker = mock.MagicMock()
        worker.run = mock.AsyncMock()
        api_ctx = mock.MagicMock()
        api_ctx.__aenter__ = mock.AsyncMock(return_value=mock.MagicMock(room=mock.MagicMock(delete_room=mock.AsyncMock())))
        api_ctx.__aexit__ = mock.AsyncMock(return_value=False)
        stt_obj = mock.MagicMock()
        stt_obj.warmup = mock.AsyncMock()

        patches = {
            "desktop": mock.patch("antitype.hands.MacDesktopController"),
            "killswitch": mock.patch("antitype.hands.QuartzKillSwitch"),
            "worker": mock.patch("antitype.hands.ComputerUseWorker", return_value=worker),
            "proactive": mock.patch("antitype.brain.run_proactive_updates", new=mock.AsyncMock()),
        }
        started = {k: p.start() for k, p in patches.items()}
        for p in patches.values():
            self.addCleanup(p.stop)
        for p in (
            mock.patch("antitype.cli.resolve_env", return_value="k"),
            mock.patch("antitype.brain.build_brain_llm", return_value=mock.MagicMock()),
            mock.patch("antitype.stt.MlxWhisperSTT.from_config", return_value=stt_obj),
            mock.patch("antitype.voice.QwenLiveKitTTS", return_value=mock.MagicMock()),
            mock.patch("antitype.voice.wrap_livekit_tts", return_value=mock.MagicMock()),
            mock.patch("livekit.agents.AgentSession", return_value=session),
            mock.patch("livekit.agents.stt.StreamAdapter", return_value=mock.MagicMock()),
            mock.patch("livekit.plugins.anam.AvatarSession", return_value=avatar),
            mock.patch("livekit.api.LiveKitAPI", return_value=api_ctx),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(setattr, cli, "_ACTIVE_ROOM", None)

        entry = cli._make_spawn_entrypoint(cfg, opts)
        task = asyncio.create_task(entry(ctx))
        for _ in range(200):  # wait until the entrypoint reached `await done_ev.wait()`
            if "disconnected" in room.handlers and session.say.await_count:
                break
            await asyncio.sleep(0.05)
        else:
            task.cancel()
            self.fail("entrypoint did not reach the main wait")
        await asyncio.sleep(0.05)
        started_flags = SimpleNamespace(
            desktop_ctor=started["desktop"].called,
            killswitch_ctor=started["killswitch"].called,
            worker_ctor=started["worker"].called,
            worker_run=worker.run.called,
            proactive=started["proactive"].called,
            agent=session.start.call_args.kwargs["agent"],
        )
        room.handlers["disconnected"]()
        await asyncio.wait_for(task, timeout=10)
        return started_flags

    async def test_hands_disabled_starts_no_desktop_worker_or_hand_tools(self) -> None:
        r = await self._run_entrypoint(False)
        self.assertFalse(r.desktop_ctor)
        self.assertFalse(r.killswitch_ctor)
        self.assertFalse(r.worker_ctor)
        self.assertFalse(r.worker_run)
        self.assertFalse(r.proactive)
        self.assertIsInstance(r.agent, AntitypeConversationAgent)
        self.assertEqual(_tool_names(r.agent), set())

    async def test_hands_enabled_keeps_upstream_behaviour(self) -> None:
        # positive control: same harness, switch on -> desktop, kill-switch, worker, tools all present
        r = await self._run_entrypoint(True)
        self.assertTrue(r.desktop_ctor)
        self.assertTrue(r.killswitch_ctor)
        self.assertTrue(r.worker_ctor)
        self.assertTrue(r.worker_run)
        self.assertTrue(r.proactive)
        self.assertIsInstance(r.agent, AntitypeAgent)
        self.assertEqual(_tool_names(r.agent), HANDS_TOOLS)


if __name__ == "__main__":
    unittest.main()
