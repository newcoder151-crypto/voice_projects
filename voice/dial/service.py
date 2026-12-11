"""Project 1: voice dial.

Speech:  "Dial 8783987359 Connect"   ->  UDP message  018783987359   (opcode 01 + number)
         "Disconnect"                ->  UDP message  02             (opcode 02)
"Connect" is optional: a number that is not followed by it is sent after a short silence.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from voice.config import Config
from voice.dial.parser import Lexer
from voice.dial.sender import UdpSender
from voice.dial.session import DialAction, DialSession
from voice.models import Segment, Utterance
from voice.timing import format_timeline

log = logging.getLogger(__name__)


def build_session(cfg: Config) -> DialSession:
    words = cfg.get("dial.words")
    lexer = Lexer(
        dial_words=words["dial"],
        connect_words=words["connect"],
        disconnect_words=words["disconnect"],
        fuzzy_cutoff=float(cfg.get("dial.fuzzy_cutoff", 0.8)),
    )
    send_after = cfg.get("dial.send_after_digits", None)
    fillers = [w for w in (cfg.get("dial.filler_words", []) or []) if isinstance(w, str)]
    if len(fillers) != len(cfg.get("dial.filler_words", []) or []):
        log.warning("dial.filler_words: a word was read as true/false by YAML; put words such as \"on\" in quotes")
    return DialSession(
        lexer,
        min_digits=int(cfg.get("dial.min_digits", 3)),
        max_digits=int(cfg.get("dial.max_digits", 15)),
        number_pattern=cfg.get("dial.number_pattern", None),
        filler_words=fillers,
        number_timeout_seconds=float(cfg.get("dial.number_timeout_seconds", 3)),
        dial_timeout_seconds=float(cfg.get("dial.dial_timeout_seconds", 8)),
        send_after_digits=int(send_after) if send_after else None,
        max_digits_per_second=float(cfg.get("dial.max_digits_per_second", 6)),
        min_confidence=float(cfg.get("dial.min_confidence", 0.5)),
    )


def build_sender(cfg: Config) -> UdpSender:
    return UdpSender(
        host=str(cfg.get("dial.udp.host")),
        port=int(cfg.get("dial.udp.port")),
        encoding=str(cfg.get("dial.udp.encoding", "utf-8")),
        dry_run=bool(cfg.get("dial.udp.dry_run", False)),
        dedupe_seconds=float(cfg.get("dial.dedupe_seconds", 5)),
    )


class UdpMessageOutput:
    """Sends the dial protocol as raw UDP messages: opcode + number, and the disconnect opcode."""

    def __init__(self, cfg: Config, sender: UdpSender | None = None):
        self._sender = sender or build_sender(cfg)
        self._opcode_dial = str(cfg.get("dial.opcodes.dial", "01"))
        self._opcode_disconnect = str(cfg.get("dial.opcodes.disconnect", "02"))
        self._dial_template = str(cfg.get("dial.udp.dial_template", "{opcode}{number}"))
        self._disconnect_template = str(cfg.get("dial.udp.disconnect_template", "{opcode}"))

    def dial(self, number: str, reason: str) -> str | None:
        message = self._dial_template.format(opcode=self._opcode_dial, number=number)
        return message if self._sender.send(message) else None

    def disconnect(self, reason: str) -> str | None:
        message = self._disconnect_template.format(opcode=self._opcode_disconnect)
        sent = self._sender.send(message)
        self._sender.forget_recent()  # the same number may be dialled again right away
        return message if sent else None

    def close(self) -> None:
        self._sender.close()


class DialService:
    """Turns transcribed speech into dial / disconnect actions and hands them to an output.

    The output is UdpMessageOutput by default; the OC server passes one that replies in IRS format.
    """

    PROFILE = "dial"  # selects asr.filters.dial

    def __init__(self, cfg: Config, transcriber, session: DialSession | None = None,
                 sender: UdpSender | None = None, output=None, tag: str = ""):
        self._transcriber = transcriber
        self._session = session or build_session(cfg)
        self._output = output or UdpMessageOutput(cfg, sender)
        self._language = cfg.get("dial.language", None)
        self._prompt = cfg.get("dial.initial_prompt", None)
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._tag = f"{tag} " if tag else ""
        self._show_heard = bool(tag)       # the OC server shows every phrase heard; dial live keeps it for DEBUG
        self.phrases_heard = 0
        # latency timeline (see voice/timing.py): printed every time a number or a disconnect is sent
        self._timing_enabled = bool(cfg.get("timing.enabled", True))
        self._target_ms = cfg.get("timing.target_ms", 1000)
        self._number_timeout = float(cfg.get("dial.number_timeout_seconds", 3))
        self._trace: dict | None = None    # marks and notes of the phrase heard last

    # ---- turning protocol actions into output messages
    def _execute(self, actions: list[DialAction], extra_marks: dict[str, float] | None = None) -> list[str]:
        sent = []
        for action in actions:
            decided = time.monotonic()
            if action.kind == "dial":
                log.info("%sDIAL NUMBER %s  (%s)", self._tag, action.number, action.reason)
                message = self._output.dial(action.number, action.reason)
            else:
                log.info("%sDISCONNECT  (%s)", self._tag, action.reason)
                message = self._output.disconnect(action.reason)
            if message is not None:
                sent.append(message)
                self._log_timeline(action, decided, time.monotonic(), extra_marks)
        return sent

    def _log_timeline(self, action: DialAction, decided: float, sent_at: float, extra_marks: dict[str, float] | None) -> None:
        """Show what happened between the end of the speech and the message leaving, stage by stage."""
        trace = self._trace
        if not self._timing_enabled or trace is None:
            return
        marks = dict(trace["marks"])
        marks.update(extra_marks or {})
        marks["decision"], marks["sent"] = decided, sent_at
        notes = {"asr_done": f'heard "{trace["heard"]}"'}
        if "timer_fired" in marks:
            notes["timer_fired"] = (f"'connect' was not heard, so the number waits dial.number_timeout_seconds "
                                    f"({self._number_timeout:g} s) of silence")
        asr = trace.get("asr") or {}
        if asr.get("audio_seconds") is not None:
            notes["asr_setup"] = (f"{asr['audio_seconds']:.1f} s of audio, beam_size={asr.get('beam_size')}, "
                                  f"device={asr.get('device')}, compute_type={asr.get('compute_type')}")
        if trace.get("backlog_s", 0.0) > 0.1:
            notes["vad_end"] = f"WARNING: {trace['backlog_s'] * 1000:.0f} ms of audio was waiting, processing is behind real time"
        what = f"DIAL {action.number}" if action.kind == "dial" else "DISCONNECT"
        log.info("%s", format_timeline(f"{self._tag}LATENCY  {what}  ({action.reason})", marks, notes,
                                       self._target_ms, prefix=""))

    def handle_segments(self, segments: list[Segment]) -> list[str]:
        """Feed transcribed phrases to the protocol and send what they trigger."""
        with self._lock:
            sent: list[str] = []
            for seg in segments:
                sent += self._execute(self._session.feed(seg.text, seg.end - seg.start, seg.confidence))
            self._arm_timer()
            return sent

    # ---- a number that is not followed by "connect" is finished by silence
    def _arm_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        wait = self._session.seconds_until_timeout()
        if wait is not None:
            self._timer = threading.Timer(wait + 0.05, self._on_timer)
            self._timer.daemon = True
            self._timer.start()

    def _on_timer(self) -> None:
        with self._lock:
            self._execute(self._session.tick(), {"timer_fired": time.monotonic()})
            self._arm_timer()

    # ---- inputs
    def process_file(self, path: Path) -> list[str]:
        segments = self._transcriber.transcribe_file(
            path, language=self._language, initial_prompt=self._prompt, profile=self.PROFILE
        )
        log.info("%s: %s", Path(path).name, " ".join(s.text for s in segments) or "(no speech)")
        with self._lock:
            self._trace = None  # files have no end-of-speech moment to measure from
            sent = self.handle_segments(segments)
            sent += self._execute(self._session.flush())
            self._arm_timer()
        if not sent:
            log.info("%s: no dial or disconnect command found", Path(path).name)
        return sent

    def handle_utterance(self, utterance: Utterance) -> list[str]:
        started = time.monotonic()
        if getattr(utterance, "stream", None) is not None and hasattr(self._transcriber, "finish"):
            # streaming recognition: the phrase was already decoded while it was spoken; only the end is left
            segments = self._transcriber.finish(utterance.stream, offset=utterance.start,
                                                audio_seconds=len(utterance.audio) / 16000)
        else:
            segments = self._transcriber.transcribe_array(
                utterance.audio, offset=utterance.start, language=self._language,
                initial_prompt=self._prompt, profile=self.PROFILE,
            )
        finished = time.monotonic()
        last_timing = getattr(self._transcriber, "last_timing", None)
        asr = last_timing() if callable(last_timing) else None
        marks = dict(utterance.marks)
        marks.update((asr or {}).get("marks", {}))
        detail = self._stage_summary(marks)
        for seg in segments:
            self.phrases_heard += 1
            log.log(logging.INFO if self._show_heard else logging.DEBUG,
                    '%sHeard: "%s"  (confidence %.2f, recognised in %.0f ms%s)',
                    self._tag, seg.text.strip(), seg.confidence or 0.0, (finished - started) * 1000, detail)
        marks.setdefault("asr_done", finished)
        trace = {"marks": marks, "asr": asr, "backlog_s": utterance.backlog_s,
                 "heard": " ".join(s.text.strip() for s in segments)}
        with self._lock:
            self._trace = trace
            return self.handle_segments(segments)

    @staticmethod
    def _stage_summary(marks: dict[str, float]) -> str:
        """': waited in queue 0, model-wait 0, prepare 40, decode 4600' (ms) for the Heard line."""
        parts = []
        for label, first, last in (("waited in queue", "queued", "dequeued"), ("model-wait", "asr_start", "asr_lock"),
                                   ("prepare", "asr_lock", "asr_setup"), ("decode", "asr_setup", "asr_done")):
            if first in marks and last in marks:
                parts.append(f"{label} {(marks[last] - marks[first]) * 1000:.0f}")
        return ": " + ", ".join(parts) if parts else ""

    def cancel_pending(self) -> None:
        """Forget a number that was only partly heard."""
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._session.cancel()

    def close(self) -> None:
        with self._lock:
            if self._timer is not None:
                self._timer.cancel()
            self._session.cancel()  # an unfinished number is not sent when the program stops
        self._output.close()
