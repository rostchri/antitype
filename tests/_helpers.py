"""Shared test helpers (imported as `_helpers`; pytest puts tests/ on sys.path)."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest import mock

from livekit import rtc

import antitype.cli as cli
from antitype.config import AntitypeConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
ROOM = "eval-antitype-abc123"
TEST_ENV = {
    "LIVEKIT_URL": "wss://example.invalid",
    "LIVEKIT_API_KEY": "devkey",
    "LIVEKIT_API_SECRET": "secret_key_that_is_long_enough_for_hs256_signing",
}


@contextmanager
def cfg_from_toml(toml_text: str = "") -> Iterator[AntitypeConfig]:
    """Load an antitype.toml written to a temp dir (no .env, cwd-independent)."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "antitype.toml"
        path.write_text(toml_text, encoding="utf-8")
        yield load_config(path, dotenv_path=Path(tmp) / ".missing_env")


def make_opts(*, room: str = ROOM, no_hands: bool = True) -> cli._SpawnOptions:
    return cli._SpawnOptions(
        task="t", no_hands=no_hands, max_steps=1, greeting="hi", avatar_id="av", room_name=room
    )


class FakeRoom:
    """rtc.Room stand-in with a real handler registry and an already-present Anam video track."""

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


async def run_spawn_entrypoint(cfg: AntitypeConfig, opts: cli._SpawnOptions, *, room: str = ROOM):
    """Drive the real spawn entrypoint to the point where the room is left, collaborators mocked.

    Returns a namespace with the mocks, to assert what was (not) started and cleaned up.
    """
    stopped: list[object] = []
    room_obj = FakeRoom(room)
    ctx = SimpleNamespace(
        job=SimpleNamespace(room=SimpleNamespace(name=room)), room=room_obj, connect=mock.AsyncMock()
    )
    session = mock.MagicMock()
    session.start = mock.AsyncMock()
    session.say = mock.AsyncMock()
    session.aclose = mock.AsyncMock()
    avatar = mock.MagicMock()
    avatar.start = mock.AsyncMock()
    delete_room = mock.AsyncMock()
    lk = mock.MagicMock(room=mock.MagicMock(delete_room=delete_room))
    lk_ctx = mock.MagicMock()
    lk_ctx.__aenter__ = mock.AsyncMock(return_value=lk)
    lk_ctx.__aexit__ = mock.AsyncMock(return_value=False)
    stt_obj = mock.MagicMock()
    stt_obj.warmup = mock.AsyncMock()
    opts.prewarmed_synth = mock.MagicMock()
    opts.prewarmed_vad = mock.MagicMock()
    opts.stt_prewarmed = True

    patches = {
        "desktop": mock.patch("antitype.hands.MacDesktopController"),
        "killswitch": mock.patch("antitype.hands.QuartzKillSwitch"),
        "worker": mock.patch("antitype.hands.ComputerUseWorker"),
        "proactive": mock.patch("antitype.brain.run_proactive_updates", new=mock.AsyncMock()),
        "resolve_env": mock.patch("antitype.cli.resolve_env", return_value="k"),
        "llm": mock.patch("antitype.brain.build_brain_llm", return_value=mock.MagicMock()),
        "stt": mock.patch("antitype.stt.MlxWhisperSTT.from_config", return_value=stt_obj),
        "tts": mock.patch("antitype.voice.QwenLiveKitTTS", return_value=mock.MagicMock()),
        "wrap": mock.patch("antitype.voice.wrap_livekit_tts", return_value=mock.MagicMock()),
        "session_cls": mock.patch("livekit.agents.AgentSession", return_value=session),
        "adapter": mock.patch("livekit.agents.stt.StreamAdapter", return_value=mock.MagicMock()),
        "avatar_cls": mock.patch("livekit.plugins.anam.AvatarSession", return_value=avatar),
        "api": mock.patch("livekit.api.LiveKitAPI", return_value=lk_ctx),
    }
    started = {name: p.start() for name, p in patches.items()}
    saved_room = cli._ACTIVE_ROOM
    try:
        task = asyncio.create_task(cli._make_spawn_entrypoint(cfg, opts)(ctx))
        for _ in range(200):  # until the entrypoint reached its main wait
            if "disconnected" in room_obj.handlers and session.say.await_count:
                break
            await asyncio.sleep(0.05)
        else:
            task.cancel()
            raise AssertionError("entrypoint did not reach the main wait")
        await asyncio.sleep(0.05)
        during = SimpleNamespace(
            desktop_ctor=started["desktop"].called,
            killswitch_ctor=started["killswitch"].called,
            worker_ctor=started["worker"].called,
            proactive=started["proactive"].called,
            agent=session.start.call_args.kwargs["agent"],
        )
        room_obj.handlers["disconnected"]()  # T5: room left -> everything must wind down
        await asyncio.wait_for(task, timeout=10)
    finally:
        for p in patches.values():
            p.stop()
        cli._ACTIVE_ROOM = saved_room
    during.delete_room = delete_room
    during.session = session
    during.stopped = stopped
    return during
