#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Benchmark PODS-AI CPU inference time: PyTorch vs. ONNX Runtime.

Usage:
  python tools/benchmark_podsai_onnx.py --onnx podsai.onnx --wav path/to/sample.wav

Both backends receive the same precomputed spectrogram windows, in the same
batches, with the same number of threads. One run is the model forward pass
over every window of a clip, or over its first windows with --max-windows
(a 60-second clip can take tens of seconds per run on a laptop). Audio loading
and spectrogram computation are shared by both backends, so they are not timed.

The backends alternate in blocks, and the starting backend swaps every block,
so CPU heating or background load does not consistently favor one of them.

ONNX Runtime requires the optional dependencies in requirements-onnx.txt. Use
export_podsai_onnx.py to create the ONNX file, and validate_podsai_onnx.py to
check its accuracy.
"""
import argparse
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import librosa
import numpy as np
import onnxruntime
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.podsai.model_revisions import LATEST_PODSAI_MODEL_REVISION
from models.podsai.podsai_inference import PodsAIInference

DEFAULT_MODEL_ID = "davethaler/whale-call-detector"
SAMPLE_RATE = 16000
SEGMENT_SECONDS = 3
HOP_SECONDS = 2
DEFAULT_RUN_COUNT = 50
DEFAULT_WARMUP_COUNT = 3
DEFAULT_BATCH_SIZE = 8
# Timed runs per backend before switching to the other backend.
RUNS_PER_BLOCK = 10

PYTORCH = "PyTorch"
ONNX = "ONNX"

# Runs the model over all batches of a clip and returns the logits.
Backend = Callable[[], np.ndarray]


@dataclass
class TimingSummary:
    """Summary statistics of run times, in seconds."""

    mean: float
    median: float
    std: float


def positive_int(text: str) -> int:
    """Parse a command-line value as an integer of at least 1."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def summarize(times: list[float]) -> TimingSummary:
    """Return the mean, median, and sample standard deviation of run times."""
    return TimingSummary(
        mean=statistics.mean(times),
        median=statistics.median(times),
        std=statistics.stdev(times) if len(times) > 1 else 0.0,
    )


def compute_batches(
    inference: PodsAIInference,
    wav_path: str,
    batch_size: int,
    max_window_count: Optional[int] = None,
) -> list[np.ndarray]:
    """Compute a clip's model inputs with the production preprocessing.

    This also resizes the PyTorch model's position embeddings to match the
    windows, as PodsAIInference.predict() does.

    Args:
        inference: Loaded PyTorch inference wrapper.
        wav_path: Path to the wav file.
        batch_size: Maximum number of windows per batch.
        max_window_count: Use only this many windows from the start of the clip.

    Returns:
        Batches of shape (windows, frames, mel bins).
    """
    audio, sample_rate = librosa.load(wav_path, sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError("audio is empty")
    duration = len(audio) / sample_rate
    window_count = max(1, int((duration - SEGMENT_SECONDS) // HOP_SECONDS) + 1)
    if max_window_count is not None:
        window_count = min(window_count, max_window_count)
    windows = inference._compute_input_values(
        audio,
        sample_rate,
        window_count,
        HOP_SECONDS * sample_rate,
        SEGMENT_SECONDS * sample_rate,
    ).numpy().astype(np.float32)
    return [
        windows[start:start + batch_size]
        for start in range(0, window_count, batch_size)
    ]


def make_pytorch_backend(model: torch.nn.Module, batches: list[np.ndarray]) -> Backend:
    """Return a function that runs the PyTorch model over all batches."""
    tensors = [torch.from_numpy(batch) for batch in batches]

    def run() -> np.ndarray:
        with torch.inference_mode():
            return np.concatenate(
                [model(input_values=tensor).logits.numpy() for tensor in tensors]
            )

    return run


def make_onnx_backend(
    session: onnxruntime.InferenceSession, batches: list[np.ndarray]
) -> Backend:
    """Return a function that runs the ONNX Runtime session over all batches."""
    input_name = session.get_inputs()[0].name

    def run() -> np.ndarray:
        return np.concatenate(
            [session.run(None, {input_name: batch})[0] for batch in batches]
        )

    return run


def benchmark(
    backends: dict[str, Backend], run_count: int, warmup_count: int
) -> dict[str, list[float]]:
    """Time the backends in alternating blocks.

    Args:
        backends: Backend functions by name.
        run_count: Number of timed runs per backend.
        warmup_count: Number of untimed runs per backend before timing starts.

    Returns:
        Run times in seconds, by backend name.
    """
    for run in backends.values():
        for _ in range(warmup_count):
            run()

    times: dict[str, list[float]] = {name: [] for name in backends}
    order = list(backends)
    for block_start in range(0, run_count, RUNS_PER_BLOCK):
        for name in order:
            run = backends[name]
            # Absorb the cost of switching backends, such as cold caches.
            run()
            for _ in range(min(RUNS_PER_BLOCK, run_count - block_start)):
                start_time = time.perf_counter()
                run()
                times[name].append(time.perf_counter() - start_time)
        order.reverse()
    return times


def print_results(times: dict[str, list[float]]) -> None:
    """Print mean, median, and standard deviation side by side."""
    pytorch = summarize(times[PYTORCH])
    onnx = summarize(times[ONNX])
    print(f"{'seconds per run':<18}{PYTORCH:>10}{ONNX:>10}")
    for statistic in ("mean", "median", "std"):
        print(
            f"{statistic:<18}{getattr(pytorch, statistic):>10.3f}"
            f"{getattr(onnx, statistic):>10.3f}"
        )
    print(f"PyTorch/ONNX median time ratio: {pytorch.median / onnx.median:.2f}x")


def main() -> int:
    """Run the benchmark CLI.

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark PODS-AI CPU inference time: PyTorch vs. ONNX Runtime."
    )
    parser.add_argument("--onnx", default="podsai.onnx", help="ONNX model path")
    parser.add_argument("--wav", required=True, nargs="+", help="Wav file(s) to run")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="HF model id or local path")
    parser.add_argument(
        "--revision",
        default=None,
        help="HF model revision; must match the ONNX export "
        "(default: the pinned revision when using the default model)",
    )
    parser.add_argument(
        "--runs", type=positive_int, default=DEFAULT_RUN_COUNT, help="Timed runs per backend"
    )
    parser.add_argument(
        "--warmup", type=positive_int, default=DEFAULT_WARMUP_COUNT, help="Untimed runs per backend"
    )
    parser.add_argument(
        "--batch-size", type=positive_int, default=DEFAULT_BATCH_SIZE, help="Windows per forward pass"
    )
    parser.add_argument(
        "--max-windows",
        type=positive_int,
        default=None,
        help="Use only the first N windows of each clip (default: all)",
    )
    parser.add_argument(
        "--threads",
        type=positive_int,
        default=None,
        help="CPU threads for each backend (default: PyTorch's default)",
    )
    args = parser.parse_args()

    for path in (args.onnx, *args.wav):
        if not Path(path).is_file():
            print(f"Error: file not found: {path}", file=sys.stderr)
            return 1

    revision: Optional[str] = args.revision
    if revision is None and args.model == DEFAULT_MODEL_ID:
        revision = LATEST_PODSAI_MODEL_REVISION

    thread_count = args.threads or torch.get_num_threads()
    torch.set_num_threads(thread_count)
    session_options = onnxruntime.SessionOptions()
    session_options.intra_op_num_threads = thread_count

    try:
        inference = PodsAIInference(args.model, device="cpu", model_revision=revision)
        session = onnxruntime.InferenceSession(
            args.onnx, sess_options=session_options, providers=["CPUExecutionProvider"]
        )
    except Exception as error:
        print(f"Error loading models: {error}", file=sys.stderr)
        return 1

    print()
    print(f"CPU: {platform.processor() or platform.machine()}")
    print(f"PyTorch {torch.__version__}, ONNX Runtime {onnxruntime.__version__}")
    print(
        f"{thread_count} threads per backend, batch size {args.batch_size}, "
        f"{args.warmup} warm-up runs, {args.runs} timed runs"
    )

    for wav_path in args.wav:
        try:
            batches = compute_batches(
                inference, wav_path, args.batch_size, args.max_windows
            )
            backends = {
                PYTORCH: make_pytorch_backend(inference.model, batches),
                ONNX: make_onnx_backend(session, batches),
            }
            pytorch_logits = backends[PYTORCH]()
            onnx_logits = backends[ONNX]()
            print(f"\n{Path(wav_path).name} ({len(pytorch_logits)} windows per run)", flush=True)
            times = benchmark(backends, args.runs, args.warmup)
        except Exception as error:
            print(f"Error benchmarking {wav_path}: {error}", file=sys.stderr)
            return 1

        print_results(times)
        matching_count = int(
            np.sum(pytorch_logits.argmax(axis=1) == onnx_logits.argmax(axis=1))
        )
        print(
            f"Max logit difference: {np.abs(pytorch_logits - onnx_logits).max():.2e}; "
            f"same top class in {matching_count}/{len(pytorch_logits)} windows"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
