"""Find the speech models on disk, downloading them the first time.

Every file is pinned to an exact release, so an upstream update can't change
how WingMan behaves without a change here.
"""

import shutil
import urllib.request
from pathlib import Path

import onnxruntime as ort
from huggingface_hub import hf_hub_download, snapshot_download

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

PARAKEET = {
    "v2": ("istupakov/parakeet-tdt-0.6b-v2-onnx", "13288b36e8b7a7e90d46f10cae60d9c5ec7b1d45"),
    "v3": ("istupakov/parakeet-tdt-0.6b-v3-onnx", "14bad591109f9512ad41f964d38c55b3c5d4a67e"),
}
SMART_TURN = ("pipecat-ai/smart-turn-v3", "f766f81d3cfdf7737ac64aad813d91bbfd56bf93")
KOKORO_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
SILERO_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx"
)


def downloaded() -> bool:
    return (
        any(MODELS_DIR.glob("parakeet-*/.complete")) and (MODELS_DIR / "kokoro-v1.0.onnx").exists()
    )


def _download(url: str, name: str) -> Path:
    path = MODELS_DIR / name
    if not path.exists():
        print(f"Downloading {name}...", flush=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as file:
            shutil.copyfileobj(response, file)
        partial.rename(path)  # only a finished download gets the real name
    return path


def parakeet(version: str) -> Path:
    path = MODELS_DIR / f"parakeet-{version}"
    if not (path / ".complete").exists():
        print("Downloading the speech recognition model (2.5 GB, first run only)...", flush=True)
        repo, revision = PARAKEET[version]
        wanted = ["config.json", "vocab.txt", "nemo128.onnx", "encoder-model.onnx*",
                  "decoder_joint-model.onnx"]  # fmt: skip
        snapshot_download(repo, revision=revision, local_dir=path, allow_patterns=wanted)
        (path / ".complete").touch()
    return path


def smart_turn() -> Path:
    name = "smart-turn-v3.2-cpu.onnx"
    path = MODELS_DIR / name
    if not path.exists():
        repo, revision = SMART_TURN
        hf_hub_download(repo, name, revision=revision, local_dir=MODELS_DIR)
    return path


def silero() -> Path:
    return _download(SILERO_URL, "silero-vad-v6.3.onnx")


def kokoro() -> tuple[Path, Path]:
    return (
        _download(KOKORO_URL + "kokoro-v1.0.onnx", "kokoro-v1.0.onnx"),
        _download(KOKORO_URL + "voices-v1.0.bin", "voices-v1.0.bin"),
    )


def gpu_providers() -> list:
    """The GPU if it is there, otherwise the CPU."""
    ort.set_default_logger_severity(3)  # its performance hints are not errors
    ort.preload_dlls()  # makes the CUDA libraries installed by uv visible on Windows
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return ["CPUExecutionProvider"]
    # HEURISTIC matters: with DEFAULT, Parakeet takes 850 ms per sentence instead of 25.
    cuda = ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})
    return [cuda, "CPUExecutionProvider"]


def cpu_session(path: Path) -> ort.InferenceSession:
    """For the tiny models, where a trip to the GPU costs more than the maths."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
