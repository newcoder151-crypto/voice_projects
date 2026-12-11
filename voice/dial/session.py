"""The dial protocol as a small state machine.

Spoken protocol:   Dial <digits> [Connect]      -> a number to dial (Connect is optional)
                   Disconnect                    -> hang up

The number may be spoken over several phrases. It ends at "connect", at any other word, when the
speaker stops for `number_timeout_seconds`, or when `send_after_digits` digits were heard.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Callable

from voice.dial.parser import Lexer

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DialAction:
    kind: str                 # "dial" | "disconnect"
    number: str | None = None
    reason: str = ""


class DialSession:
    def __init__(
        self,
        lexer: Lexer,
        min_digits: int = 3,
        max_digits: int = 15,
        number_pattern: str | None = None,
        filler_words=(),
        number_timeout_seconds: float = 3.0,
        dial_timeout_seconds: float = 8.0,
        send_after_digits: int | None = None,
        max_digits_per_second: float | None = 6.0,
        min_confidence: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._lexer = lexer
        self._min, self._max = min_digits, max_digits
        self._pattern = re.compile(number_pattern) if number_pattern else None
        self._fillers = {w.lower() for w in filler_words}
        self._number_timeout = number_timeout_seconds
        self._dial_timeout = dial_timeout_seconds
        self._send_after = send_after_digits
        self._max_rate = max_digits_per_second
        self._min_confidence = min_confidence
        self._clock = clock
        self._reset()

    # ---- state
    def _reset(self) -> None:
        self.collecting = False
        self._digits = ""
        self._seconds = 0.0
        self._time_known = True  # False if some phrase of the number had no duration
        self._started = 0.0
        self._last_activity = 0.0

    @property
    def pending_number(self) -> str:
        return self._digits if self.collecting else ""

    def seconds_until_timeout(self) -> float | None:
        """How long until the pending number would be finished by silence, or None if nothing is pending."""
        if not self.collecting:
            return None
        if self._digits:
            return max(0.0, self._last_activity + self._number_timeout - self._clock())
        return max(0.0, self._started + self._dial_timeout - self._clock())

    # ---- input
    def feed(self, text: str, seconds: float | None = None, confidence: float | None = None) -> list[DialAction]:
        """Process one transcribed phrase. `seconds` is how long it was spoken, `confidence` 0..1."""
        tokens = self._lexer.tokens(text)
        has_command = any(t.kind in ("dial", "connect", "disconnect") for t in tokens)
        has_digits = any(t.kind == "digits" for t in tokens)
        if not has_command and not (self.collecting and has_digits):
            # ordinary talk: it ends a number that was being collected, otherwise it is ignored
            return self._other_words(tokens) if self.collecting else []
        if self._min_confidence is not None and confidence is not None and confidence < self._min_confidence:
            log.info("Ignored a phrase with a dial command: Whisper was only %.2f sure (dial.min_confidence is %.2f): %r",
                     confidence, self._min_confidence, text)
            return []
        actions: list[DialAction] = []
        now = self._clock()
        counted_time = False
        for token in tokens:
            if token.kind == "dial":
                actions += self._finish("a new dial command")
                self.collecting, self._started, self._last_activity = True, now, now
            elif token.kind == "disconnect":
                if self.collecting and self._digits:
                    log.info("Disconnect heard: the unfinished number %s is dropped", self._digits)
                self._reset()
                actions.append(DialAction("disconnect", reason="disconnect spoken"))
            elif token.kind == "connect":
                if self.collecting:
                    actions += self._finish("connect spoken")
            elif token.kind == "digits":
                if not self.collecting:
                    continue  # digits are only meaningful after "dial"
                if not seconds:
                    self._time_known = False
                elif not counted_time:
                    self._seconds += seconds
                    counted_time = True
                self._digits += token.value
                self._last_activity = now
                if len(self._digits) > self._max:
                    log.info("Dropped a number with more than %d digits: %s", self._max, self._digits)
                    self._reset()
                elif self._send_after and len(self._digits) >= self._send_after:
                    actions += self._finish(f"{self._send_after} digits heard")
            elif self.collecting:
                actions += self._word_while_collecting(token.value)
        return actions

    def _word_while_collecting(self, word: str) -> list[DialAction]:
        if word in self._fillers:
            return []
        if self._digits:
            return self._finish("another word was spoken")
        self._reset()  # "dial" followed by ordinary talk: nothing to dial
        return []

    def _other_words(self, tokens) -> list[DialAction]:
        actions: list[DialAction] = []
        for token in tokens:
            if self.collecting:
                actions += self._word_while_collecting(token.value)
        return actions

    def tick(self) -> list[DialAction]:
        """Call when seconds_until_timeout() has passed to finish a number by silence."""
        wait = self.seconds_until_timeout()
        if wait is None or wait > 0:
            return []
        if self._digits:
            return self._finish("no more digits (connect was not spoken)")
        self._reset()
        return []

    def flush(self) -> list[DialAction]:
        """End of the input (a finished audio file): finish a number that is still pending."""
        if self.collecting and self._digits:
            return self._finish("end of audio")
        self._reset()
        return []

    def cancel(self) -> None:
        self._reset()

    # ---- decision
    def _finish(self, reason: str) -> list[DialAction]:
        number, seconds, time_known = self._digits, self._seconds, self._time_known
        self._reset()
        if not number:
            return []
        if not self._min <= len(number) <= self._max:
            log.info("Ignored %r: %d digits is outside %d-%d", number, len(number), self._min, self._max)
            return []
        if self._pattern and not self._pattern.match(number):
            log.info("Ignored %r: does not match the allowed number pattern", number)
            return []
        if self._max_rate and time_known and seconds > 0 and len(number) / seconds > self._max_rate:
            log.info("Ignored %r: %d digits in %.1f s is faster than speech, probably noise", number, len(number), seconds)
            return []
        return [DialAction("dial", number=number, reason=reason)]
