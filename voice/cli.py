"""Command line entry point.

  python -m voice dial file <audio file or folder>
  python -m voice dial watch
  python -m voice dial live
  python -m voice transcribe file|watch|live      (same modes)
  python -m voice server                          OC interface: control server + voice server
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from pathlib import Path

from voice.config import Config, ConfigError
from voice.files import ProcessedState, list_audio_files, watch_directory
from voice.logging_setup import setup_logging

log = logging.getLogger("voice")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="voice", description="Offline voice dial and transcription")
    parser.add_argument("--config", default="config/settings.yaml", help="path to settings.yaml")
    projects = parser.add_subparsers(dest="project", required=True)
    for name, helptext in (("dial", "voice dial: send the spoken number over UDP"),
                           ("transcribe", "speech to text files")):
        sub = projects.add_parser(name, help=helptext).add_subparsers(dest="mode", required=True)
        file_cmd = sub.add_parser("file", help="process one audio file or every audio file in a folder")
        file_cmd.add_argument("path", type=Path)
        sub.add_parser("watch", help="process new files in the input folder as they appear")
        sub.add_parser("live", help="listen to live audio")
    server = projects.add_parser("server", help="OC interface: listen for OC requests, open the voice server, answer in IRS format")
    server.set_defaults(mode=None)
    return parser.parse_args(argv)


def build_service(project: str, cfg: Config, transcriber):
    if project == "dial":
        from voice.dial.service import DialService
        return DialService(cfg, transcriber)
    from voice.transcribe.service import TranscribeService
    return TranscribeService(cfg, transcriber)


def main(argv: list[str] | None = None) -> int:
    # Make sure nothing tries to reach the internet to download a model.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    args = parse_args(argv)
    try:
        return _run(args)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        # Expected set-up problems (missing model, bad config) get a short message, not a traceback.
        print(f"voice: error: {exc}", file=sys.stderr)
        return 1


def _warm_up(cfg: Config, transcriber, project: str) -> None:
    """Run the model once before the first real phrase (asr.warmup) so the first command is not slow."""
    if not cfg.get("asr.warmup.enabled", True):
        return
    dial = project in ("dial", "server")
    language = cfg.get("dial.language" if dial else "transcribe.language", None) or cfg.get("asr.language", None)
    transcriber.warm_up(
        language=language, profile="dial" if dial else "transcribe",
        seconds=float(cfg.get("asr.warmup.seconds", 3)), runs=int(cfg.get("asr.warmup.runs", 2)),
    )


def _run(args: argparse.Namespace) -> int:
    cfg = Config.load(args.config)
    setup_logging(cfg)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())

    if str(cfg.get("asr.backend", "whisper")) == "sherpa" and args.project in ("dial", "server"):
        from voice.asr_sherpa import SherpaTranscriber  # streaming recognition, see asr.sherpa in settings.yaml
        transcriber = SherpaTranscriber(cfg)
    else:  # Whisper (also used by the transcribe project, which needs real sentences and timestamps)
        from voice.asr import Transcriber
        transcriber = Transcriber(cfg)
    transcriber.load()
    if args.project == "server" or args.mode in ("live", "watch"):
        _warm_up(cfg, transcriber, args.project)
    if args.project == "server":
        from voice.server.app import run_server
        run_server(cfg, transcriber, stop)
        return 0
    service = build_service(args.project, cfg, transcriber)
    extensions = list(cfg.get("files.extensions"))

    try:
        if args.mode == "file":
            targets = list_audio_files(args.path, extensions) if args.path.is_dir() else [args.path]
            if not targets:
                log.error("No audio files found at %s", args.path)
                return 1
            for number, target in enumerate(targets, start=1):
                if len(targets) > 1:
                    log.info("[%d/%d] %s", number, len(targets), target.name)
                service.process_file(target)
        elif args.mode == "watch":
            state = ProcessedState(cfg.path("paths.state_dir") / f"{args.project}_processed.json")
            watch_directory(
                directory=cfg.path(f"{args.project}.input_dir"),
                extensions=extensions,
                state=state,
                handler=service.process_file,
                poll_seconds=float(cfg.get("files.poll_seconds", 5)),
                settle_seconds=float(cfg.get("files.settle_seconds", 2)),
                max_retries=int(cfg.get("files.max_retries", 3)),
                stop=stop,
            )
        else:
            from voice.live import run_live_from_config
            run_live_from_config(cfg, service.handle_utterance, stop, args.project,
                                 engine=transcriber if getattr(transcriber, "streaming", False) else None,
                                 on_partial=getattr(service, "handle_partial", None),
                                 interim=service.interim_hook() if hasattr(service, "interim_hook") else None)
    finally:
        service.close()
    return 0
