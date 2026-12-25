"""Latency/interruption metrics of an AgentSession as JSON Lines (no audio, no text content).

One JSON object per line::

    {"ts": "2026-12-25T14:03:11.482Z", "room": "eval-antitype-ab12cd", "type": "eou_metrics",
     "values": {"end_of_utterance_delay": 0.41, ...}}

Only numeric/boolean fields from an explicit allow-list per record type are written, so
transcripts, LLM output, tool arguments and screenshots can never end up in the file even if
a future livekit-agents version adds such fields to its metric objects.

Record types
------------
eou_metrics            end-of-utterance delay, transcription delay, on_user_turn_completed delay
stt_metrics            STT request duration / audio duration
llm_metrics            LLM time-to-first-token, duration, token counts
tts_metrics            TTS time-to-first-byte, duration, audio duration, character count
interruption_metrics   adaptive-interruption detector stats (only if the version/model emits them)
avatar_metrics         avatar playback latency
turn                   per conversation message: role, interrupted flag, per-turn MetricsReport
                       (e2e_latency = end of user speech -> agent starts responding, ttft, ttfb, ...)
overlapping_speech     user speech over agent speech: is_interruption + detector timings
false_interruption     user noise that paused the agent and was resumed/not resumed
user_state / agent_state   state transitions with timestamps (measure stop-after-interrupt)
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# type -> allowed field names. Everything else is dropped.
_METRIC_FIELDS: dict[str, tuple[str, ...]] = {
    "eou_metrics": (
        "end_of_utterance_delay",
        "transcription_delay",
        "on_user_turn_completed_delay",
        "speech_id",
    ),
    "stt_metrics": ("duration", "audio_duration", "streamed"),
    "llm_metrics": (
        "ttft",
        "duration",
        "cancelled",
        "prompt_tokens",
        "prompt_cached_tokens",
        "completion_tokens",
        "tokens_per_second",
        "speech_id",
    ),
    "tts_metrics": (
        "ttfb",
        "duration",
        "audio_duration",
        "cancelled",
        "characters_count",
        "streamed",
        "speech_id",
    ),
    "interruption_metrics": (
        "total_duration",
        "prediction_duration",
        "detection_delay",
        "num_interruptions",
        "num_backchannels",
        "num_requests",
    ),
    "avatar_metrics": ("playback_latency",),
}

_TURN_FIELDS: tuple[str, ...] = (
    "started_speaking_at",
    "stopped_speaking_at",
    "transcription_delay",
    "end_of_turn_delay",
    "on_user_turn_completed_delay",
    "llm_node_ttft",
    "llm_node_tps",
    "llm_node_ttfs",
    "tts_node_ttfb",
    "playback_latency",
    "e2e_latency",
)

_OVERLAP_FIELDS: tuple[str, ...] = (
    "is_interruption",
    "agent_ended",
    "total_duration",
    "prediction_duration",
    "detection_delay",
    "num_interruptions",
    "num_backchannels",
)


def _jsonable(value: Any) -> bool:
    return isinstance(value, (bool, int, float)) or (isinstance(value, str) and len(value) <= 64)


def _pick(source: Any, names: tuple[str, ...]) -> dict[str, Any]:
    """Allow-listed, scalar-only fields from a pydantic model, dataclass or dict."""
    out: dict[str, Any] = {}
    for name in names:
        value = source.get(name) if isinstance(source, dict) else getattr(source, name, None)
        if value is not None and _jsonable(value):
            out[name] = round(value, 4) if isinstance(value, float) else value
    return out


class MetricsJsonlWriter:
    """Append-only JSONL writer. Never raises into the voice pipeline."""

    def __init__(self, path: Path, *, room: str = "") -> None:
        self._path = path
        self._room = room
        self._lock = threading.Lock()
        self._warned = False
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._warn_once(f"cannot create {path.parent} ({exc})")

    @property
    def path(self) -> Path:
        return self._path

    def _warn_once(self, reason: str) -> None:
        if not self._warned:
            self._warned = True
            logger.warning("Metrics JSONL %s: %s; further errors suppressed.", self._path, reason)

    def write(self, record_type: str, values: dict[str, Any], *, at: float | None = None) -> None:
        try:
            stamp = datetime.fromtimestamp(at if at is not None else time.time(), tz=timezone.utc)
            record: dict[str, Any] = {"ts": stamp.isoformat(timespec="milliseconds").replace("+00:00", "Z")}
            if self._room:
                record["room"] = self._room
            record["type"] = record_type
            record["values"] = values
            line = json.dumps(record, separators=(",", ":"), allow_nan=False)
            with self._lock, self._path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception as exc:  # noqa: BLE001 - metrics must never break the voice pipeline
            self._warn_once(f"write failed ({exc})")


def _never_raise(handler: Callable[[Any], None]) -> Callable[[Any], None]:
    """The event emitter re-raises TypeError into the session; metrics must not."""

    def _wrapped(ev: Any) -> None:
        try:
            handler(ev)
        except Exception:  # noqa: BLE001
            logger.debug("metrics handler %s failed", getattr(handler, "__name__", "?"), exc_info=True)

    return _wrapped


def attach_session_metrics(session: Any, writer: MetricsJsonlWriter) -> None:
    """Subscribe `writer` to the AgentSession events that carry latency/interruption data."""

    def _on_metrics(ev: Any) -> None:
        metrics = getattr(ev, "metrics", None)
        kind = getattr(metrics, "type", None)
        fields = _METRIC_FIELDS.get(kind) if isinstance(kind, str) else None
        if fields is None:  # vad_metrics, eot_inference_metrics, ... : not needed for the evaluation
            return
        values = _pick(metrics, fields)
        meta = getattr(metrics, "metadata", None)
        if meta is not None:
            for name in ("model_name", "model_provider"):
                if isinstance(getattr(meta, name, None), str):
                    values[name] = getattr(meta, name)
        writer.write(kind, values, at=getattr(metrics, "timestamp", None) or getattr(ev, "created_at", None))

    def _on_item(ev: Any) -> None:
        item = getattr(ev, "item", None)
        if getattr(item, "type", None) != "message":
            return
        values: dict[str, Any] = {"role": str(getattr(item, "role", ""))}
        if getattr(item, "interrupted", False):
            values["interrupted"] = True
        values.update(_pick(getattr(item, "metrics", None) or {}, _TURN_FIELDS))
        writer.write("turn", values, at=getattr(ev, "created_at", None))

    def _on_overlap(ev: Any) -> None:
        writer.write("overlapping_speech", _pick(ev, _OVERLAP_FIELDS), at=getattr(ev, "created_at", None))

    def _on_false_interruption(ev: Any) -> None:
        writer.write("false_interruption", _pick(ev, ("resumed",)), at=getattr(ev, "created_at", None))

    def _state_handler(record_type: str):
        def _on_state(ev: Any) -> None:
            values = {
                "old": str(getattr(ev, "old_state", "")),
                "new": str(getattr(ev, "new_state", "")),
            }
            speech_ts = getattr(ev, "speech_timestamp", None)
            if isinstance(speech_ts, (int, float)):
                values["speech_ts"] = round(float(speech_ts), 4)
            writer.write(record_type, values, at=getattr(ev, "created_at", None))

        return _on_state

    session.on("metrics_collected", _never_raise(_on_metrics))
    session.on("conversation_item_added", _never_raise(_on_item))
    session.on("overlapping_speech", _never_raise(_on_overlap))
    session.on("agent_false_interruption", _never_raise(_on_false_interruption))
    session.on("user_state_changed", _never_raise(_state_handler("user_state")))
    session.on("agent_state_changed", _never_raise(_state_handler("agent_state")))
    logger.info("Writing session metrics (JSONL, no content) to %s", writer.path)


def attach_configured_metrics(session: Any, cfg: Any, room: str) -> MetricsJsonlWriter | None:
    """Attach the JSONL writer when `[metrics].jsonl_path` is set; an empty path means off."""
    raw = cfg.metrics.jsonl_path.strip()
    if not raw:
        return None
    writer = MetricsJsonlWriter(cfg.resolve_path(raw), room=room)
    attach_session_metrics(session, writer)
    return writer
