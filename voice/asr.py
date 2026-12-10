"""faster-whisper wrapper. Loads the model from a local folder only (offline)."""
from __future__ import annotations

import gc
import importlib.metadata
import logging
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np

from voice.config import Config
from voice.filters import SegmentFilter
from voice.models import Segment
from voice.progress import FileProgress

log = logging.getLogger(__name__)


def check_av_version() -> None:
    """faster-whisper 1.2.1 decodes audio with PyAV, and PyAV 19 removed an option it needs."""
    try:
        version = importlib.metadata.version("av")
    except importlib.metadata.PackageNotFoundError:
        return
    if int(version.split(".")[0]) >= 19:
        raise ValueError(
            f"PyAV {version} is too new for faster-whisper 1.2.1 (audio decoding would fail). "
            'Fix:  pip install "av==16.1.0"'
        )


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


class Transcriber:
    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._model: Any = None
        self._lock = threading.Lock()
        self._device = str(cfg.get("asr.device", "auto"))
        self._compute_type = str(cfg.get("asr.compute_type", "auto"))
        self._beam_size = int(cfg.get("asr.beam_size", 5))
        # Hypotheses sampled when Whisper retries a doubtful segment at a higher temperature. The
        # library default (5) multiplies decoder memory and can run a small GPU out of memory.
        self._best_of = int(cfg.get("asr.best_of", 1))
        self._filters: dict[str, SegmentFilter] = {}
        # Decoding without random re-sampling gives repeatable text and fewer invented sentences.
        temperature = cfg.get("asr.temperature", [0.0])
        self._temperature = [float(t) for t in temperature] if isinstance(temperature, (list, tuple)) else float(temperature)
        self._no_speech_threshold = float(cfg.get("asr.no_speech_threshold", 0.6))
        self._log_prob_threshold = float(cfg.get("asr.log_prob_threshold", -1.0))
        self._compression_ratio_threshold = float(cfg.get("asr.compression_ratio_threshold", 2.4))
        # Lower-memory settings tried in order if the GPU runs out of memory.
        self._fallbacks: list[dict] = list(cfg.get("asr.oom_fallback", []) or [])

    def load(self, quiet: bool = False) -> None:
        log_level = logging.DEBUG if quiet else logging.INFO
        with self._lock:
            if self._model is not None:
                return
            check_av_version()
            model_path: Path = self._cfg.path("asr.model_path")
            if not model_path.is_dir():
                raise FileNotFoundError(
                    f"ASR model folder not found: {model_path}\n"
                    "  On a machine with internet, download it once:  python scripts/download_models.py\n"
                    "  On an offline machine, copy it from the bundle (bundle/models) into models/ "
                    "(scripts/install_offline.sh does this)."
                )
            log.log(log_level, "Loading ASR model from %s", model_path)
            self._model = self._create_model()
            device = getattr(getattr(self._model, "model", None), "device", "unknown")
            log.log(
                log_level,
                "ASR model ready on device: %s (compute_type=%s, beam_size=%s)",
                device, self._compute_type, self._beam_size,
            )

    def _create_model(self) -> Any:
        from faster_whisper import WhisperModel  # imported lazily so tests need no GPU stack

        path = str(self._cfg.path("asr.model_path"))
        common = dict(
            device=self._device,
            device_index=self._cfg.get("asr.device_index", 0),
            local_files_only=True,
        )
        try:
            return WhisperModel(path, compute_type=self._compute_type, **common)
        except ValueError as exc:
            if "compute type" not in str(exc).lower() or self._compute_type == "auto":
                raise
            log.warning("compute_type %s is not supported here; using auto", self._compute_type)
            self._compute_type = "auto"
            return WhisperModel(path, compute_type="auto", **common)

    def transcribe_file(
        self,
        path: str | Path,
        language: str | None = None,
        initial_prompt: str | None = None,
        show_progress: bool = True,
        profile: str | None = None,
    ) -> list[Segment]:
        """Transcribe a whole audio file. faster-whisper decodes it and applies Silero VAD."""
        vad = dict(self._cfg.get("asr.file_vad", {}) or {})
        label = Path(path).name if show_progress and self._cfg.get("progress.enabled", True) else None
        return self._run(str(path), 0.0, language, initial_prompt, True, vad, label, profile)

    def transcribe_array(
        self,
        audio: np.ndarray,
        offset: float = 0.0,
        language: str | None = None,
        initial_prompt: str | None = None,
        profile: str | None = None,
    ) -> list[Segment]:
        """Transcribe an already-cut phrase (float32, 16 kHz, mono). Times are shifted by offset."""
        return self._run(audio, offset, language, initial_prompt, False, None, None, profile)

    def _run(self, audio, offset, language, initial_prompt, vad_filter, vad_parameters, progress_label, profile=None) -> list[Segment]:
        progress = FileProgress(
            progress_label or "",
            enabled=progress_label is not None,
            min_seconds=float(self._cfg.get("progress.min_audio_seconds", 60)),
        )
        segments: list[Segment] = []
        first_attempt = True
        try:
            while True:
                try:
                    self._attempt(
                        audio, offset, language, initial_prompt, vad_filter, vad_parameters,
                        progress, segments, announce=first_attempt and progress_label is not None,
                        profile=profile,
                    )
                    break
                except RuntimeError as exc:
                    if not _is_oom(exc) or not self._step_down():
                        raise
                    first_attempt = False
        except BaseException:
            progress.close(finished=False)
            raise
        progress.close(finished=True)
        return segments

    def _attempt(
        self, audio, offset, language, initial_prompt, vad_filter, vad_parameters,
        progress: FileProgress, segments: list[Segment], announce: bool, profile: str | None = None,
    ) -> None:
        """One pass over the audio. After a retry, segments already collected are not repeated."""
        self.load(quiet=not announce)
        language = language or self._cfg.get("asr.language", None)
        done_until = segments[-1].end - offset if segments else -1.0
        with self._lock:
            raw_segments, info = self._model.transcribe(
                audio,
                language=language,
                beam_size=self._beam_size,
                best_of=self._best_of,
                temperature=self._temperature,
                no_speech_threshold=self._no_speech_threshold,
                log_prob_threshold=self._log_prob_threshold,
                compression_ratio_threshold=self._compression_ratio_threshold,
                initial_prompt=initial_prompt,
                vad_filter=vad_filter,
                vad_parameters=vad_parameters or None,
                condition_on_previous_text=False,
            )
            progress.begin(getattr(info, "duration", 0.0))
            if announce:
                probability = getattr(info, "language_probability", None)
                log.info(
                    "Language: %s%s", info.language,
                    "" if probability is None else f" ({probability:.0%} sure)",
                )
            for seg in raw_segments:  # the generator does the real work, so keep it under the lock
                progress.update_to(float(seg.end))
                if float(seg.end) <= done_until + 0.25:
                    continue  # already transcribed before the retry
                text = seg.text.strip()
                if not text:
                    continue
                reason = self._segment_filter(profile).reject_reason(
                    text,
                    getattr(seg, "no_speech_prob", None),
                    getattr(seg, "avg_logprob", None),
                    getattr(seg, "compression_ratio", None),
                ) if profile else None
                if reason:
                    log.debug("Dropped %r: %s", text, reason)
                    continue
                segments.append(
                    Segment(
                        start=offset + float(seg.start),
                        end=offset + float(seg.end),
                        text=text,
                        confidence=math.exp(seg.avg_logprob) if seg.avg_logprob is not None else None,
                        language=info.language,
                    )
                )

    def _segment_filter(self, profile: str) -> SegmentFilter:
        if profile not in self._filters:
            self._filters[profile] = SegmentFilter.from_config(self._cfg, profile)
        return self._filters[profile]

    def _step_down(self) -> bool:
        """After a GPU out-of-memory error, reload the model with the next lower-memory settings."""
        if not self._fallbacks:
            return False
        step = self._fallbacks.pop(0)
        self._device = str(step.get("device", self._device))
        self._compute_type = str(step.get("compute_type", self._compute_type))
        self._beam_size = int(step.get("beam_size", self._beam_size))
        with self._lock:
            self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        log.warning(
            "GPU out of memory: continuing with device=%s compute_type=%s beam_size=%s "
            "(a smaller model in config/settings.yaml avoids this)",
            self._device, self._compute_type, self._beam_size,
        )
        return True
