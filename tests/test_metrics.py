"""AgentSession metrics -> JSONL (fork patch): timings only, never content."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import typing
import unittest
from unittest import mock

from livekit import rtc
from livekit.agents import llm, metrics
from livekit.agents.inference.interruption import OverlappingSpeechEvent
from livekit.agents.metrics.base import AvatarMetrics
from livekit.agents.voice import events

from antitype.config import load_config
from antitype.metrics_log import MetricsJsonlWriter, attach_session_metrics

SECRET = "SECRET-USER-UTTERANCE-do-not-log"


class FakeSession(rtc.EventEmitter[str]):
    """Stands in for AgentSession: same on()/emit() surface, no audio stack."""


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class MetricsJsonlTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "sub" / "metrics.jsonl"
        self.session = FakeSession()
        attach_session_metrics(self.session, MetricsJsonlWriter(self.path, room="eval-x-1"))

    def _emit_metric(self, m: object) -> None:
        self.session.emit("metrics_collected", events.MetricsCollectedEvent(metrics=m))

    def test_session_events_used_exist_in_installed_livekit_agents(self) -> None:
        valid = set(typing.get_args(events.EventTypes))
        for name in (
            "metrics_collected",
            "conversation_item_added",
            "overlapping_speech",
            "agent_false_interruption",
            "user_state_changed",
            "agent_state_changed",
        ):
            self.assertIn(name, valid)

    def test_core_latency_metrics_are_written(self) -> None:
        self._emit_metric(
            metrics.EOUMetrics(
                timestamp=1000.5,
                end_of_utterance_delay=0.41,
                transcription_delay=0.22,
                on_user_turn_completed_delay=0.01,
                speech_id="sp1",
            )
        )
        self._emit_metric(
            metrics.STTMetrics(
                label="stt", request_id="r", timestamp=1001.0, duration=0.3, audio_duration=2.0, streamed=False
            )
        )
        self._emit_metric(
            metrics.LLMMetrics(
                label="llm", request_id="r", timestamp=1002.0, duration=1.1, ttft=0.62, cancelled=False,
                completion_tokens=20, prompt_tokens=300, prompt_cached_tokens=250, total_tokens=320,
                tokens_per_second=30.0, speech_id="sp1",
            )
        )
        self._emit_metric(
            metrics.TTSMetrics(
                label="tts", request_id="r", timestamp=1003.0, ttfb=0.35, duration=2.0, audio_duration=3.0,
                cancelled=False, characters_count=80, streamed=True, speech_id="sp1",
            )
        )
        rows = _read(self.path)
        self.assertEqual([r["type"] for r in rows], ["eou_metrics", "stt_metrics", "llm_metrics", "tts_metrics"])
        self.assertTrue(all(r["room"] == "eval-x-1" and r["ts"].endswith("Z") for r in rows))
        self.assertEqual(rows[0]["values"]["end_of_utterance_delay"], 0.41)
        self.assertEqual(rows[0]["ts"], "1970-01-01T00:16:40.500Z")  # event timestamp, not write time
        self.assertEqual(rows[1]["values"]["audio_duration"], 2.0)
        self.assertEqual(rows[2]["values"]["ttft"], 0.62)
        self.assertEqual(rows[3]["values"]["ttfb"], 0.35)
        self.assertNotIn("request_id", rows[2]["values"])

    def test_interruption_and_avatar_metrics(self) -> None:
        self._emit_metric(
            metrics.InterruptionMetrics(
                timestamp=1.0, total_duration=0.1, prediction_duration=0.05, detection_delay=0.2,
                num_interruptions=2, num_backchannels=1, num_requests=7,
            )
        )
        self._emit_metric(AvatarMetrics(timestamp=2.0, playback_latency=0.18))
        # not needed for the evaluation -> skipped
        self._emit_metric(
            metrics.VADMetrics(label="v", timestamp=3.0, idle_time=1.0, inference_duration_total=0.1, inference_count=5)
        )
        rows = _read(self.path)
        self.assertEqual([r["type"] for r in rows], ["interruption_metrics", "avatar_metrics"])
        self.assertEqual(rows[0]["values"]["num_interruptions"], 2)
        self.assertEqual(rows[1]["values"]["playback_latency"], 0.18)

    def test_turn_records_carry_timings_but_no_text(self) -> None:
        user = llm.ChatMessage(
            role="user",
            content=[SECRET],
            metrics={"transcription_delay": 0.2, "end_of_turn_delay": 0.4, "started_speaking_at": 10.0},
        )
        agent = llm.ChatMessage(
            role="assistant",
            content=[SECRET + "-reply"],
            interrupted=True,
            metrics={
                "e2e_latency": 1.23, "llm_node_ttft": 0.6, "tts_node_ttfb": 0.3,
                "provider_request_ids": ["req_abc"], "llm_metadata": {"model_name": "m"},
            },
        )
        for item in (user, agent):
            self.session.emit("conversation_item_added", events.ConversationItemAddedEvent(item=item))
        raw = self.path.read_text(encoding="utf-8")
        self.assertNotIn(SECRET, raw)
        rows = _read(self.path)
        self.assertEqual([r["type"] for r in rows], ["turn", "turn"])
        self.assertEqual(rows[0]["values"], {
            "role": "user", "transcription_delay": 0.2, "end_of_turn_delay": 0.4, "started_speaking_at": 10.0,
        })
        self.assertEqual(rows[1]["values"]["interrupted"], True)
        self.assertEqual(rows[1]["values"]["e2e_latency"], 1.23)
        self.assertEqual(rows[1]["values"]["llm_node_ttft"], 0.6)
        self.assertNotIn("provider_request_ids", rows[1]["values"])
        self.assertNotIn("llm_metadata", rows[1]["values"])

    def test_non_message_items_are_ignored(self) -> None:
        handoff = llm.AgentHandoff(old_agent_id=None, new_agent_id=SECRET)
        self.session.emit("conversation_item_added", events.ConversationItemAddedEvent(item=handoff))
        self.assertFalse(self.path.exists())

    def test_interruption_events_and_state_changes(self) -> None:
        self.session.emit(
            "overlapping_speech",
            OverlappingSpeechEvent(is_interruption=True, detected_at=5.0, total_duration=0.12),
        )
        self.session.emit("agent_false_interruption", events.AgentFalseInterruptionEvent(resumed=False))
        self.session.emit(
            "user_state_changed",
            events.UserStateChangedEvent(old_state="listening", new_state="speaking", speech_timestamp=99.5),
        )
        self.session.emit(
            "agent_state_changed", events.AgentStateChangedEvent(old_state="speaking", new_state="listening")
        )
        rows = _read(self.path)
        self.assertEqual(
            [r["type"] for r in rows],
            ["overlapping_speech", "false_interruption", "user_state", "agent_state"],
        )
        self.assertTrue(rows[0]["values"]["is_interruption"])
        self.assertEqual(rows[1]["values"], {"resumed": False})
        self.assertEqual(rows[2]["values"], {"old": "listening", "new": "speaking", "speech_ts": 99.5})
        self.assertEqual(rows[3]["values"], {"old": "speaking", "new": "listening"})

    def test_lines_are_valid_json_and_append(self) -> None:
        for i in range(3):
            self._emit_metric(AvatarMetrics(timestamp=float(i + 1), playback_latency=0.1))
        self.assertEqual(len(_read(self.path)), 3)


class MetricsDisabledAndFailureTests(unittest.TestCase):
    def test_disabled_writer_registers_nothing_and_writes_nothing(self) -> None:
        session = mock.Mock()
        writer = MetricsJsonlWriter(None)
        attach_session_metrics(session, writer)
        session.on.assert_not_called()
        writer.write("x", {"a": 1})  # no-op, no exception

    def test_unwritable_path_never_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "file"
            blocker.write_text("x")
            writer = MetricsJsonlWriter(blocker / "metrics.jsonl")  # parent is a file -> mkdir fails
            self.assertIsNone(writer.path)
            writer.write("x", {"a": 1})
            # write failure after successful init is swallowed too (warning once)
            ok = MetricsJsonlWriter(Path(tmp) / "m.jsonl")
            with mock.patch.object(Path, "open", side_effect=PermissionError("nope")):
                with self.assertLogs("antitype.metrics_log", "WARNING"):
                    ok.write("x", {"a": 1})
                ok.write("x", {"a": 2})  # second failure is silent

    def test_nan_values_do_not_break_the_line_format(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.jsonl"
            writer = MetricsJsonlWriter(path)
            writer.write("x", {"v": float("nan")})  # rejected (allow_nan=False), not written as invalid JSON
            writer.write("x", {"v": 1.0})
            self.assertEqual(len(_read(path)), 1)


class MetricsConfigTests(unittest.TestCase):
    def _cfg(self, toml_text: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        p = Path(tmp.name) / "antitype.toml"
        p.write_text(toml_text, encoding="utf-8")
        return load_config(p, dotenv_path=Path(tmp.name) / ".missing"), Path(tmp.name).resolve()

    def test_default_path_is_under_config_dir(self) -> None:
        cfg, root = self._cfg("")
        self.assertEqual(cfg.resolve_path(cfg.metrics.jsonl_path), root / "data/metrics.jsonl")

    def test_custom_and_disabled(self) -> None:
        cfg, root = self._cfg('[metrics]\njsonl_path = "../logs/m.jsonl"\n')
        self.assertEqual(cfg.metrics.jsonl_path, "../logs/m.jsonl")
        cfg_off, _ = self._cfg('[metrics]\njsonl_path = ""\n')
        self.assertEqual(cfg_off.metrics.jsonl_path, "")


if __name__ == "__main__":
    unittest.main()
