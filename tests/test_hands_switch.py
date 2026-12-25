"""`[hands] enabled` switch (fork patch): false = conversation only, nothing drives the desktop."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from livekit.agents import llm

import antitype.cli as cli
from antitype.brain import AntitypeAgent, AntitypeConversationAgent, DEFAULT_CONVERSATION_PERSONA
from antitype.bus import InMemoryTaskBus
from antitype.config import HandsConfig, load_config

from _helpers import REPO_ROOT, ROOM, cfg_from_toml, make_opts, run_spawn_entrypoint

HANDS_TOOLS = {"look_at_screen", "redirect_task", "pause_task", "resume_task"}


def _tool_names(agent) -> set[str]:
    return {t.info.name for t in agent.tools if isinstance(t, llm.FunctionTool)}


class HandsConfigTests(unittest.TestCase):
    def test_default_is_enabled_upstream_behaviour(self) -> None:
        with cfg_from_toml("") as cfg:
            self.assertTrue(cfg.hands.enabled)
        repo_cfg = load_config(REPO_ROOT / "antitype.toml", dotenv_path=REPO_ROOT / ".nonexistent_env")
        self.assertTrue(repo_cfg.hands.enabled)

    def test_can_be_disabled(self) -> None:
        with cfg_from_toml("[hands]\nenabled = false\n") as cfg:
            self.assertFalse(cfg.hands.enabled)

    def test_fail_closed_on_wrong_type_unknown_key_or_non_table(self) -> None:
        for toml_text in (
            '[hands]\nenabled = "false"\n',  # truthy string would leave computer-use ON
            "[hands]\nenabled = 0\n",
            "[hands]\nenable = false\n",  # typo must be an error, not a warning
            "[hands]\nenabled = false\nextra = 1\n",
            "hands = false\n",
        ):
            with self.subTest(toml=toml_text), self.assertRaises(ValueError):
                with cfg_from_toml(toml_text):
                    pass
        with self.assertRaises(ValueError):
            HandsConfig(enabled=None)  # type: ignore[arg-type]


class ConversationAgentTests(unittest.TestCase):
    def test_conversation_agent_has_no_tools_but_hands_agent_has(self) -> None:
        convo = AntitypeConversationAgent()
        self.assertEqual(_tool_names(convo), set())
        self.assertEqual(convo.tools, [])
        # positive control: the tool-carrying agent really exposes the hands tools
        self.assertEqual(_tool_names(AntitypeAgent(bus=InMemoryTaskBus(task="t"))), HANDS_TOOLS)

    def test_conversation_persona_does_not_mention_hands_tools_or_internals(self) -> None:
        low = DEFAULT_CONVERSATION_PERSONA.lower()
        for word in (*HANDS_TOOLS, "worker", "queue", "terminal"):
            self.assertNotIn(word, low)
        self.assertEqual(AntitypeConversationAgent().instructions.strip(), DEFAULT_CONVERSATION_PERSONA.strip())

    def test_custom_instructions_are_used(self) -> None:
        self.assertEqual(AntitypeConversationAgent(instructions="be brief").instructions, "be brief")


class HelperTests(unittest.TestCase):
    def test_make_brain_agent_follows_hands_switch(self) -> None:
        with cfg_from_toml("") as cfg:
            bus = InMemoryTaskBus(task="t")
            on = cli._make_brain_agent(cfg, bus, desktop=None, hands_on=True)
            off = cli._make_brain_agent(cfg, bus, desktop=None, hands_on=False)
            self.assertIsInstance(on, AntitypeAgent)
            self.assertEqual(_tool_names(on), HANDS_TOOLS)
            self.assertIsInstance(off, AntitypeConversationAgent)
            self.assertEqual(_tool_names(off), set())

    def test_conversation_persona_can_be_overridden_by_file(self) -> None:
        with cfg_from_toml("") as cfg:
            (cfg.base_dir / "data").mkdir()
            (cfg.base_dir / "data" / "persona_conversation.md").write_text("custom talk persona")
            off = cli._make_brain_agent(cfg, InMemoryTaskBus(task="t"), None, hands_on=False)
            self.assertEqual(off.instructions, "custom talk persona")

    def test_start_desktop_builds_controller_and_killswitch(self) -> None:
        with cfg_from_toml('[safety]\nblocked_apps = ["Vault"]\n') as cfg, \
                mock.patch("antitype.hands.MacDesktopController") as desktop_cls, \
                mock.patch("antitype.hands.QuartzKillSwitch") as kill_cls:
            bus = InMemoryTaskBus(task="t")
            desktop, killswitch = cli._start_desktop(cfg, bus)
            desktop_cls.assert_called_once_with(blocked_apps=["Vault"])
            kill_cls.return_value.start.assert_called_once()
            self.assertIs(desktop, desktop_cls.return_value)
            self.assertIs(killswitch, kill_cls.return_value)
            kill_cls.call_args.kwargs["on_trigger"]()  # kill-switch halts desktop and bus
            desktop.halt.assert_called_once()
            self.assertEqual(bus.get_status().status, "halted")

    def test_halt_works_without_desktop_controller(self) -> None:
        bus = InMemoryTaskBus(task="", status="idle")
        out = cli.handle_remote_control(
            json.dumps({"action": "halt"}).encode(), sender_identity="phone-1", bus=bus, desktop=None
        )
        self.assertEqual(out, "halted")

    def test_greeting_resolution(self) -> None:
        self.assertEqual(cli._resolve_greeting(None, hands_on=True), cli._DEFAULT_GREETING)
        self.assertEqual(cli._resolve_greeting(None, hands_on=False), cli._CONVERSATION_GREETING)
        # an explicit greeting always wins, even when it equals the stock text
        self.assertEqual(cli._resolve_greeting(cli._DEFAULT_GREETING, hands_on=False), cli._DEFAULT_GREETING)
        self.assertEqual(cli._resolve_greeting("custom", hands_on=False), "custom")
        self.assertNotIn("task", cli._CONVERSATION_GREETING.lower())

    def test_onboard_skips_permission_probe_when_hands_disabled(self) -> None:
        for enabled, probed in (("false", False), ("true", True)):
            with self.subTest(enabled=enabled), cfg_from_toml(f"[hands]\nenabled = {enabled}\n") as cfg, \
                    mock.patch.object(cli, "_check_macos_permissions") as probe, \
                    contextlib.redirect_stdout(io.StringIO()) as out:
                cli._cmd_onboard(config_path=cfg.config_path)
            self.assertEqual(probe.called, probed)
            self.assertEqual("SKIPPED ([hands] enabled = false)" in out.getvalue(), not probed)


class SingleHandsStateTests(unittest.TestCase):
    """hands_on = cfg.hands.enabled and not --no-hands, computed once and used everywhere."""

    def _spawn(self, toml_text: str, *, flag: bool) -> tuple[dict, cli._SpawnOptions | None]:
        seen: dict = {}
        built: list[cli._SpawnOptions] = []
        real = cli._SpawnOptions

        def fake_preflight(c, *, snap_avatar=False, no_hands=False):
            seen["preflight_no_hands"] = no_hands
            return ([], [])

        def spy_opts(*args, **kwargs):
            built.append(real(*args, **kwargs))
            raise RuntimeError("stop after options")

        with cfg_from_toml(toml_text) as cfg, \
                mock.patch.object(cli, "run_preflight", fake_preflight), \
                mock.patch.object(cli, "_SpawnOptions", spy_opts), \
                contextlib.suppress(RuntimeError):
            cli._cmd_spawn("t", no_hands=flag, max_steps=1, port=0, no_web=True, config_path=cfg.config_path)
        return seen, (built[0] if built else None)

    def test_flag_and_config_collapse_into_one_value(self) -> None:
        for toml_text, flag, expect_no_hands in (
            ("", False, False),
            ("", True, True),
            ("[hands]\nenabled = false\n", False, True),
            ("[hands]\nenabled = false\n", True, True),
        ):
            with self.subTest(toml=toml_text, flag=flag):
                seen, opts = self._spawn(toml_text, flag=flag)
                self.assertEqual(seen["preflight_no_hands"], expect_no_hands)
                self.assertEqual(opts.no_hands, expect_no_hands)
                self.assertEqual(
                    opts.greeting,
                    cli._CONVERSATION_GREETING if expect_no_hands else cli._DEFAULT_GREETING,
                )


class EntrypointSmokeTests(unittest.IsolatedAsyncioTestCase):
    """One thin end-to-end run of the real entrypoint (collaborators mocked), hands off."""

    async def test_hands_off_session_starts_no_hands_and_cleans_up_only_its_own_room(self) -> None:
        with cfg_from_toml(
            '[livekit]\nroom_name = "eval-antitype"\n[hands]\nenabled = false\n[metrics]\njsonl_path = ""\n'
        ) as cfg:
            r = await run_spawn_entrypoint(cfg, make_opts(room=ROOM, no_hands=True))
        self.assertFalse(r.desktop_ctor)
        self.assertFalse(r.killswitch_ctor)
        self.assertFalse(r.worker_ctor)
        self.assertFalse(r.proactive)
        self.assertIsInstance(r.agent, AntitypeConversationAgent)
        self.assertEqual(_tool_names(r.agent), set())
        # T5: leaving the room ends the session, which deletes exactly this room and no other
        r.session.aclose.assert_awaited_once()
        r.delete_room.assert_awaited_once()
        self.assertEqual(r.delete_room.await_args.args[0].room, ROOM)


if __name__ == "__main__":
    unittest.main()
