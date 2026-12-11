"""Run on the STAGING machine (with internet). Downloads the speech model(s) into models/.

    python scripts/download_models.py [--config config/settings.yaml] [--whisper]

asr.backend: sherpa   downloads the sherpa-onnx streaming model (asr.sherpa.model_name, about 300 MB; only the
                      int8 files are needed on the target) and, if the `sentencepiece` package is installed
                      (pip install sentencepiece), creates bpe.vocab for the optional hotwords.
asr.backend: whisper  downloads the faster-whisper model (asr.model_name; large-v3 is about 3 GB).
--whisper             also downloads the Whisper model when the backend is sherpa (needed for `transcribe`).

If it is interrupted, run it again: Whisper downloads resume. The Silero VAD model needs no download: it ships
inside the faster-whisper package.
"""
import argparse
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

# This script is the one place that needs the internet, so lift any offline switch.
os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.pop("TRANSFORMERS_OFFLINE", None)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voice.config import Config  # noqa: E402

# Same files faster-whisper itself fetches for a model.
ALLOW_PATTERNS = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]
SHERPA_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{name}.tar.bz2"


def download_whisper(cfg: Config) -> int:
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
    return 0


def download_sherpa(cfg: Config) -> int:
    name = str(cfg.get("asr.sherpa.model_name"))
    target = cfg.path("asr.sherpa.model_dir")
    url = SHERPA_URL.format(name=name)
    archive = target.parent / f"{name}.tar.bz2"
    target.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {url}")

    def progress(blocks: int, size: int, total: int) -> None:
        if total > 0:
            print(f"\r  {min(blocks * size, total) / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", flush=True)

    urllib.request.urlretrieve(url, archive, progress)
    print()
    with tarfile.open(archive, "r:bz2") as tar:
        if sys.version_info >= (3, 12):
            tar.extractall(target.parent, filter="data")
        else:
            tar.extractall(target.parent)
    archive.unlink()
    extracted = target.parent / name
    if extracted != target and extracted.is_dir():
        if target.exists():
            print(f"ERROR: {target} already exists; remove it and run again", file=sys.stderr)
            return 1
        extracted.rename(target)

    missing = [str(cfg.get(f"asr.sherpa.{key}")) for key in ("tokens", "encoder", "decoder", "joiner")
               if not (target / str(cfg.get(f"asr.sherpa.{key}"))).is_file()]
    if missing:
        print(f"ERROR: missing in {target}: {', '.join(missing)} (check asr.sherpa.* file names)", file=sys.stderr)
        return 1
    for big in target.glob("*.onnx"):   # the target only needs the files named in settings.yaml
        if not big.name.endswith(".int8.onnx") and big.name not in {str(cfg.get(f"asr.sherpa.{k}")) for k in ("encoder", "decoder", "joiner")}:
            big.unlink()

    bpe_model = target / "bpe.model"
    if bpe_model.is_file():
        try:
            import sentencepiece as spm

            sp = spm.SentencePieceProcessor(model_file=str(bpe_model))
            with open(target / str(cfg.get("asr.sherpa.bpe_vocab", "bpe.vocab")), "w", encoding="utf-8") as handle:
                for index in range(sp.get_piece_size()):
                    handle.write(f"{sp.id_to_piece(index)}\t{sp.get_score(index)}\n")
            print("Created bpe.vocab (needed only for asr.sherpa.hotwords)")
        except ImportError:
            print("Note: pip install sentencepiece, then run again, if you want asr.sherpa.hotwords (bpe.vocab)")
    print("Done. Files:", ", ".join(sorted(p.name for p in target.iterdir() if p.is_file())))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--whisper", action="store_true", help="also download the Whisper model")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    sherpa = str(cfg.get("asr.backend", "whisper")) == "sherpa"
    status = download_sherpa(cfg) if sherpa else download_whisper(cfg)
    if status == 0 and sherpa and args.whisper:
        status = download_whisper(cfg)
    if status == 0:
        print("Next: python scripts/check_offline.py, then ./start.sh --help")
    return status


if __name__ == "__main__":
    sys.exit(main())