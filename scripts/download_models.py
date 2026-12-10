"""Run on the STAGING machine (with internet). Downloads the Whisper model into asr.model_path.

    python scripts/download_models.py [--config config/settings.yaml]

Shows a progress bar (large-v3 is about 3 GB). If it is interrupted, run it again: partial
downloads resume. The Silero VAD model needs no download: it ships inside the silero-vad package.
"""
import argparse
import os
import sys
from pathlib import Path

# This script is the one place that needs the internet, so lift any offline switch.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.config import Config  # noqa: E402

# Same files faster-whisper itself fetches for a model.
ALLOW_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    name = str(cfg.get("asr.model_name"))
    target = cfg.path("asr.model_path")
    target.mkdir(parents=True, exist_ok=True)

    import huggingface_hub
    from faster_whisper.utils import _MODELS  # model name -> Hugging Face repo

    repo_id = name if "/" in name else _MODELS.get(name)
    if repo_id is None:
        print(f"ERROR: unknown model '{name}'. Choose one of: {', '.join(_MODELS)}", file=sys.stderr)
        return 1

    print(f"Downloading {repo_id} to {target}")
    print("Progress bars appear below; large-v3 is about 3 GB. Re-run if interrupted (it resumes).")
    huggingface_hub.snapshot_download(repo_id, local_dir=str(target), allow_patterns=ALLOW_PATTERNS)

    files = sorted(p.name for p in target.iterdir() if p.is_file())
    print("Done. Files:", ", ".join(files))
    if "model.bin" not in files:
        print("ERROR: model.bin is missing, the download did not complete. Run the script again.", file=sys.stderr)
        return 1
    print("Next: python scripts/check_offline.py, then ./start.sh --help")
    return 0


if __name__ == "__main__":
    sys.exit(main())
