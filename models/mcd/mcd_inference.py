#!/usr/bin/env python3
# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""AST inference backend for the Multispecies Cetacean Detector (MCD).

The checkpoint contains a shared AST backbone and three heads: a known-whale
trigger, a source/species classifier, and a killer-whale ecotype classifier.
This adapter preserves the checkpoint's deterministic preprocessing and turns
the three head outputs into the labels used by ``compare_models.py``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from packaging.version import InvalidVersion, Version
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt
from torch import nn
from transformers import AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification

from models.model_inference import ModelInference


SAMPLE_RATE = 16_000
TRIGGER_LABELS = {"not_whale": 0, "known_whale": 1}
SOURCE_LABELS = {"Abiotic": 0, "KW": 1, "HW": 2, "UndBio": 3}
ECOTYPE_LABELS = {"NRKW": 0, "SRKW": 1, "OKW": 2, "SAR": 3, "TKW": 4}
OUTPUT_LABELS = ("other", "humpback", "resident", "transient")


def _active_rms_normalize(
    audio: np.ndarray,
    target_dbfs: float,
    max_gain_db: float,
    max_attenuation_db: float,
    floor_dbfs: float,
    active_percentile: float,
) -> np.ndarray:
    """Apply the trainer's bounded active-RMS level normalization."""
    frame_samples = round(SAMPLE_RATE * 0.025)
    hop_samples = round(SAMPLE_RATE * 0.010)
    if len(audio) < frame_samples:
        level = (
            float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            if len(audio)
            else 0.0
        )
    else:
        starts = np.arange(0, len(audio) - frame_samples + 1, hop_samples)
        squared = np.square(audio, dtype=np.float64)
        cumulative = np.pad(np.cumsum(squared), (1, 0))
        frame_rms = np.sqrt(
            (cumulative[starts + frame_samples] - cumulative[starts])
            / frame_samples
        )
        threshold = float(np.percentile(frame_rms, active_percentile))
        active = frame_rms[frame_rms >= threshold]
        level = float(np.sqrt(np.mean(np.square(active)))) if active.size else 0.0
    if not math.isfinite(level) or level < 10.0 ** (floor_dbfs / 20.0):
        return np.asarray(audio, dtype=np.float32)
    current_dbfs = 20.0 * math.log10(max(level, np.finfo(np.float32).tiny))
    gain_db = float(
        np.clip(target_dbfs - current_dbfs, -max_attenuation_db, max_gain_db)
    )
    output = np.asarray(audio, dtype=np.float32) * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(output))) if output.size else 0.0
    if peak > 1.0:
        output /= peak
    return np.asarray(output, dtype=np.float32)


@dataclass(frozen=True)
class AggregationConfig:
    """DCLDE-validation-tuned 60-second operating point.

    Checkpoint metadata or an explicit ``aggregation_config`` can override these
    defaults when a different deployment-specific operating point is required.
    """

    trigger_threshold: float = 0.20
    trigger_combination: str = "product"
    ecotype_mode: str = "srkw_tkw_conditional"
    kw_source_threshold: float = 0.00
    hw_source_threshold: float = 0.90
    resident_ecotype_threshold: float = 0.25
    transient_ecotype_threshold: float = 0.60
    humpback_threshold: float = 0.10
    resident_threshold: float = 0.70
    transient_threshold: float = 0.50
    top_k: int = 2
    humpback_min_windows: int = 1
    resident_min_windows: int = 3
    transient_min_windows: int = 1
    smoothing: bool = False
    aggregation_mode: str = "window-count"

    @classmethod
    def from_mapping(cls, values: Optional[Mapping[str, Any]]) -> "AggregationConfig":
        """Build and validate a configuration from optional override values."""
        if values is None:
            source: Mapping[str, Any] = {}
        elif not isinstance(values, Mapping):
            raise ValueError("aggregation configuration must be a mapping")
        else:
            source = values
        # Accept the event-voting settings emitted by the validation tuner.
        if source.get("aggregation_mode") == "event-voting" and "window_score_config" in source:
            event_rules = {
                "max_adjacent_windows_per_event": 2,
                "windows_per_required_event": 10,
                "max_required_events": 2,
            }
            expected_keys = set(event_rules) | {"aggregation_mode", "shared_cutoff", "window_score_config"}
            if set(source) != expected_keys or any(
                type(source[key]) is not int or source[key] != expected
                for key, expected in event_rules.items()
            ):
                raise ValueError("Unsupported event-voting settings exported by tuner")
            window_config = source["window_score_config"]
            if not isinstance(window_config, Mapping):
                raise ValueError("window_score_config must be a mapping")
            cutoff = source["shared_cutoff"]
            source = {
                **window_config,
                "aggregation_mode": "event-voting",
                "humpback_threshold": cutoff,
                "resident_threshold": cutoff,
                "transient_threshold": cutoff,
            }
        known_fields = {item.name for item in fields(cls)}
        unknown_fields = sorted(set(source) - known_fields)
        if unknown_fields:
            formatted = ", ".join(repr(name) for name in unknown_fields)
            raise ValueError(
                f"unknown aggregation configuration key(s): {formatted}"
            )
        result = cls(
            **{
                item.name: source[item.name]
                for item in fields(cls)
                if item.name in source
            }
        )
        result.validate()
        return result

    def validate(self) -> None:
        """Validate thresholds, modes, and minimum-window settings."""
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name.endswith("threshold"):
                if isinstance(value, bool) or not isinstance(value, Real):
                    raise ValueError(f"{item.name} must be a number")
                if not 0 <= value <= 1:
                    raise ValueError(
                        f"{item.name} must be between zero and one"
                    )
        if self.trigger_combination not in {"gate", "product"}:
            raise ValueError("trigger_combination must be gate or product")
        if self.ecotype_mode not in {"srkw_tkw_conditional", "raw"}:
            raise ValueError("ecotype_mode must be srkw_tkw_conditional or raw")
        if self.aggregation_mode not in ("window-count", "event-voting"):
            raise ValueError("aggregation_mode must be window-count or event-voting")
        if self.aggregation_mode == "event-voting" and not (
            self.humpback_threshold == self.resident_threshold == self.transient_threshold
        ):
            raise ValueError("event-voting requires a shared whale-score cutoff")
        if type(self.smoothing) is not bool:
            raise ValueError("smoothing must be a Boolean")
        for name in (
            "top_k",
            "humpback_min_windows",
            "resident_min_windows",
            "transient_min_windows",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")


class MCDModel(nn.Module):
    """AST backbone with trigger, source, and killer-whale ecotype heads."""

    def __init__(self, base_model: nn.Module) -> None:
        """Attach the three deployment heads to a configured AST backbone."""
        super().__init__()
        self.config = base_model.config
        self.ast = base_model.audio_spectrogram_transformer
        hidden_size = int(self.config.hidden_size)
        self.trigger_classifier = nn.Linear(hidden_size, len(TRIGGER_LABELS))
        self.source_classifier = nn.Linear(hidden_size, len(SOURCE_LABELS))
        self.ecotype_classifier = nn.Linear(hidden_size, len(ECOTYPE_LABELS))

    def forward(self, input_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return trigger, source, and ecotype logits for an input batch."""
        sequence = self.ast(
            input_values=input_values, return_dict=True
        ).last_hidden_state
        pooled = (
            (sequence[:, 0] + sequence[:, 1]) / 2
            if sequence.shape[1] >= 2
            else sequence[:, 0]
        )
        return (
            self.trigger_classifier(pooled),
            self.source_classifier(pooled),
            self.ecotype_classifier(pooled),
        )


LEGACY_AST_KEY_REPLACEMENTS = (
    ("ast.encoder.layer.", "ast.encoder.layers."),
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def _read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    """Load a supported checkpoint file into a plain state dictionary."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state: Any = load_file(str(path), device="cpu")
    else:
        try:
            supported = Version(torch.__version__) >= Version("2.10.0")
        except InvalidVersion:
            supported = False
        if not supported:
            raise RuntimeError(
                "Loading pytorch_model.bin requires PyTorch 2.10.0 or "
                "newer. Upgrade PyTorch or provide model.safetensors."
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise TypeError(f"Checkpoint does not contain a state dictionary: {path}")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def _remap_legacy_keys(
    state: Mapping[str, torch.Tensor], expected: set[str]
) -> dict[str, torch.Tensor]:
    """Map legacy Transformers AST parameter names to current names."""
    result: dict[str, torch.Tensor] = {}
    for original, value in state.items():
        output = original
        if output not in expected:
            candidate = output
            for old, new in LEGACY_AST_KEY_REPLACEMENTS:
                candidate = candidate.replace(old, new)
            output = next(
                (
                    possible
                    for possible in (
                        candidate,
                        candidate.replace("ast.encoder.layers.", "ast.layers."),
                    )
                    if possible in expected
                ),
                original,
            )
        if output in result:
            raise ValueError(f"Checkpoint key collision after remap: {output}")
        result[output] = value
    return result


def _materialize_model(model_path: str, revision: Optional[str]) -> Path:
    """Resolve a local checkpoint or download a pinned Hub snapshot."""
    local = Path(model_path).expanduser()
    if local.is_dir():
        return local.resolve()
    try:
        snapshot = snapshot_download(repo_id=model_path, revision=revision)
    except Exception as exc:
        raise RuntimeError(
            f"Unable to download MCD checkpoint {model_path!r}: {exc}"
        ) from exc
    return Path(snapshot).resolve()


def _load_metadata(directory: Path) -> dict[str, Any]:
    """Load and validate MCD checkpoint metadata."""
    path = directory / "multispecies_cetacean_config.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"MCD checkpoints require {path}"
        )
    metadata = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "trigger_labels": TRIGGER_LABELS,
        "source_labels": SOURCE_LABELS,
        "ecotype_labels": ECOTYPE_LABELS,
    }
    for name, labels in expected.items():
        if metadata.get(name) != labels:
            raise ValueError(
                f"Incompatible {name}: {metadata.get(name)!r}; expected {labels!r}"
            )
    return metadata


def _load_checkpoint(
    directory: Path,
) -> tuple[MCDModel, Any, dict[str, Any]]:
    """Load deployment weights, feature extraction, and checkpoint metadata."""
    metadata = _load_metadata(directory)
    try:
        architecture = AutoConfig.from_pretrained(directory, local_files_only=True)
    except Exception as exc:
        raise RuntimeError(
            "The checkpoint is not standalone. config.json must contain a valid "
            "AST model_type and feature-extractor files must be present."
        ) from exc
    model = MCDModel(
        AutoModelForAudioClassification.from_config(architecture)
    )
    weights = next(
        (
            directory / name
            for name in ("model.safetensors", "pytorch_model.bin")
            if (directory / name).is_file()
        ),
        None,
    )
    if weights is None:
        raise FileNotFoundError(f"No supported model weights in {directory}")
    state = _remap_legacy_keys(_read_state_dict(weights), set(model.state_dict()))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Refusing partially loaded deployment weights; "
            f"missing={missing[:12]}, unexpected={unexpected[:12]}"
        )
    extractor = AutoFeatureExtractor.from_pretrained(
        directory, local_files_only=True
    )
    return model, extractor, metadata


def _smooth(values: np.ndarray) -> np.ndarray:
    """Apply the optional adjacent-window smoothing operation."""
    if len(values) < 3:
        return values.copy()
    result = values.copy()
    result[1:-1] = (values[:-2] + values[1:-1]) / 2
    return result


def score_windows(
    probabilities: Mapping[str, np.ndarray], config: AggregationConfig
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Convert three-head probabilities into whale-class scores and gates."""
    trigger = probabilities["trigger"][:, TRIGGER_LABELS["known_whale"]]
    kw = probabilities["source"][:, SOURCE_LABELS["KW"]]
    hw = probabilities["source"][:, SOURCE_LABELS["HW"]]
    srkw = probabilities["ecotype"][:, ECOTYPE_LABELS["SRKW"]]
    tkw = probabilities["ecotype"][:, ECOTYPE_LABELS["TKW"]]
    if config.ecotype_mode == "srkw_tkw_conditional":
        denominator = srkw + tkw + 1e-12
        srkw_component, tkw_component = srkw / denominator, tkw / denominator
    else:
        srkw_component, tkw_component = srkw, tkw
    multiplier = (
        trigger
        if config.trigger_combination == "product"
        else np.ones_like(trigger)
    )
    scores = {
        "humpback": multiplier * hw,
        "resident": multiplier * kw * srkw_component,
        "transient": multiplier * kw * tkw_component,
    }
    gates = {
        "humpback": (trigger >= config.trigger_threshold)
        & (hw >= config.hw_source_threshold),
        "resident": (trigger >= config.trigger_threshold)
        & (kw >= config.kw_source_threshold)
        & (srkw_component >= config.resident_ecotype_threshold),
        "transient": (trigger >= config.trigger_threshold)
        & (kw >= config.kw_source_threshold)
        & (tkw_component >= config.transient_ecotype_threshold),
    }
    if config.smoothing:
        scores = {label: _smooth(values) for label, values in scores.items()}
    return scores, gates


def _event_voting_candidates(
    local_labels: list[str], scores: Mapping[str, np.ndarray],
) -> dict[str, tuple[float, int]]:
    """Give each winning class one vote per pair of adjacent positive windows."""
    events: dict[str, list[list[float]]] = {label: [] for label in scores}
    active: dict[str, list[float]] = {}
    run_length = 0
    for index, label in enumerate(local_labels):
        if label == "other":
            run_length = 0
            continue
        if run_length % 2 == 0:
            active.clear()
        if label not in active:
            active[label] = []
            events[label].append(active[label])
        active[label].append(float(scores[label][index]))
        run_length += 1
    required = min(2, (len(local_labels) + 9) // 10)
    return {
        label: (float(np.mean([np.mean(event) for event in votes])), len(votes))
        for label, votes in events.items()
        if votes and len(votes) >= required
    }


def aggregate_probabilities(
    probabilities: Mapping[str, np.ndarray], config: AggregationConfig
) -> dict[str, Any]:
    """Apply threshold-first local decisions and aggregate qualifying whale labels."""
    scores, gates = score_windows(probabilities, config)
    whale_likelihoods = probabilities["trigger"][:, TRIGGER_LABELS["known_whale"]]
    thresholds = {
        "humpback": config.humpback_threshold,
        "resident": config.resident_threshold,
        "transient": config.transient_threshold,
    }
    minimums = {
        "humpback": config.humpback_min_windows,
        "resident": config.resident_min_windows,
        "transient": config.transient_min_windows,
    }
    local_confidences = [float(value) for value in whale_likelihoods]
    if config.aggregation_mode == "event-voting":
        labels = tuple(thresholds)
        eligible = np.column_stack([np.where(gates[label], scores[label], -np.inf) for label in labels])
        winners = eligible.argmax(axis=1)
        positive = eligible.max(axis=1) >= config.humpback_threshold
        local_labels = [labels[winner] if qualifies else "other"
                        for winner, qualifies in zip(winners, positive)]
        candidates = _event_voting_candidates(local_labels, scores)
        global_labels = sorted(
            candidates, key=lambda label: (-candidates[label][1], -candidates[label][0], label)
        )
    else:
        local_labels = []
        for index in range(len(whale_likelihoods)):
            surviving = {
                label: float(scores[label][index])
                for label in thresholds
                if bool(gates[label][index])
                and float(scores[label][index]) >= thresholds[label]
            }
            local_labels.append(max(surviving, key=surviving.__getitem__, default="other"))
        candidates = {}
        for label, threshold in thresholds.items():
            indices = np.flatnonzero(gates[label] & (scores[label] >= threshold))
            if len(indices) < minimums[label]:
                continue
            selected = indices[np.argsort(scores[label][indices])[::-1]][: config.top_k]
            aggregate = float(np.mean(scores[label][selected]))
            candidates[label] = (aggregate, len(indices))
        global_labels = sorted(candidates, key=lambda label: candidates[label], reverse=True)
    class_aggregates = {label: candidates.get(label, (0.0, 0))[0] for label in thresholds}
    if candidates:
        global_label = global_labels[0]
        global_confidence = candidates[global_label][0]
    else:
        global_label, global_confidence = "other", 0.0
    maximum_whale_score = max(class_aggregates.values(), default=0.0)
    class_aggregates["other"] = float(np.clip(1.0 - maximum_whale_score, 0, 1))
    return {
        "local_labels": local_labels,
        "local_confidences": local_confidences,
        "global_label": global_label,
        "global_labels": global_labels,
        "global_confidence": global_confidence,
        "class_aggregates": class_aggregates,
    }


class MCDInference(ModelInference):
    """Predictor for a standalone MCD checkpoint."""

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        model_revision: Optional[str] = None,
        inference_batch_size: int = 8,
        aggregation_config: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Load a checkpoint and configure deterministic deployment inference."""
        super().__init__(model_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.inference_batch_size = int(inference_batch_size)
        if self.inference_batch_size < 1:
            raise ValueError("inference_batch_size must be positive")
        self.model_directory = _materialize_model(model_path, model_revision)
        self.model, self.feature_extractor, self.metadata = _load_checkpoint(
            self.model_directory
        )
        metadata_aggregation = self.metadata.get(
            "aggregation_config", self.metadata.get("aggregation")
        )
        self.aggregation = AggregationConfig.from_mapping(
            aggregation_config
            if aggregation_config is not None
            else metadata_aggregation
        )
        self.model.to(self.device).eval()
        self.id2label = dict(enumerate(OUTPUT_LABELS))
        self.label2id = {label: index for index, label in self.id2label.items()}
        preprocessing = self.metadata.get("preprocessing", {})
        self.mean_subtract = bool(preprocessing.get("mean_subtract", False))
        self.high_pass_filter = bool(preprocessing.get("high_pass_filter", False))
        self.high_pass_cutoff_hz = float(
            preprocessing.get("high_pass_cutoff_hz", 50)
        )
        self.high_pass_order = int(preprocessing.get("high_pass_order", 4))
        self.level_normalization = bool(
            preprocessing.get("level_normalization", False)
        )
        self.target_active_rms_dbfs = float(
            preprocessing.get("target_active_rms_dbfs", -45.0)
        )
        self.level_normalization_max_gain_db = float(
            preprocessing.get("level_normalization_max_gain_db", 12.0)
        )
        self.level_normalization_max_attenuation_db = float(
            preprocessing.get("level_normalization_max_attenuation_db", 12.0)
        )
        self.level_normalization_floor_dbfs = float(
            preprocessing.get("level_normalization_floor_dbfs", -70.0)
        )
        self.level_normalization_active_percentile = float(
            preprocessing.get("level_normalization_active_percentile", 80.0)
        )

    @staticmethod
    def _read_audio(path: str) -> np.ndarray:
        """Read the first audio channel and resample it to 16 kHz."""
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        audio = np.asarray(audio[:, 0], dtype=np.float32)
        if audio.size == 0:
            raise ValueError(f"Audio file contains no decoded frames: {path}")
        if sample_rate != SAMPLE_RATE:
            divisor = math.gcd(int(sample_rate), SAMPLE_RATE)
            audio = resample_poly(
                audio, SAMPLE_RATE // divisor, int(sample_rate) // divisor
            ).astype(np.float32)
        return audio

    def _windows(
        self, audio: np.ndarray, segment_duration: float, hop_duration: float
    ) -> list[np.ndarray]:
        """Create and deterministically preprocess overlapping audio windows."""
        segment_samples = int(round(segment_duration * SAMPLE_RATE))
        hop_samples = int(round(hop_duration * SAMPLE_RATE))
        if min(segment_samples, hop_samples) < 1:
            raise ValueError("segment_duration and hop_duration must be positive")
        positions = max(1, 1 + (len(audio) - segment_samples) // hop_samples)
        high_pass_sos = (
            butter(
                self.high_pass_order,
                self.high_pass_cutoff_hz,
                btype="highpass",
                fs=SAMPLE_RATE,
                output="sos",
            )
            if self.high_pass_filter
            else None
        )
        windows: list[np.ndarray] = []
        for index in range(positions):
            start = index * hop_samples
            window = audio[start : start + segment_samples]
            if len(window) < segment_samples:
                window = np.pad(window, (0, segment_samples - len(window)))
            window = np.asarray(window, dtype=np.float32)
            if self.mean_subtract:
                window = window - float(window.mean())
            if high_pass_sos is not None:
                try:
                    window = sosfiltfilt(high_pass_sos, window).astype(np.float32)
                except ValueError:
                    window = sosfilt(high_pass_sos, window).astype(np.float32)
            if self.level_normalization:
                window = _active_rms_normalize(
                    window,
                    self.target_active_rms_dbfs,
                    self.level_normalization_max_gain_db,
                    self.level_normalization_max_attenuation_db,
                    self.level_normalization_floor_dbfs,
                    self.level_normalization_active_percentile,
                )
            windows.append(window)
        return windows

    def predict(
        self,
        wav_file_path: str,
        segment_duration: int = 3,
        hop_duration: int = 2,
    ) -> dict[str, Any]:
        """Predict local windows and aggregate them into clip-level labels."""
        windows = self._windows(
            self._read_audio(wav_file_path),
            float(segment_duration),
            float(hop_duration),
        )
        parts: dict[str, list[np.ndarray]] = {
            "trigger": [],
            "source": [],
            "ecotype": [],
        }
        with torch.inference_mode():
            for start in range(0, len(windows), self.inference_batch_size):
                features = self.feature_extractor(
                    windows[start : start + self.inference_batch_size],
                    sampling_rate=SAMPLE_RATE,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self.model(
                    input_values=features["input_values"].to(self.device)
                )
                for name, value in zip(parts, logits):
                    parts[name].append(
                        torch.softmax(value, dim=-1).cpu().numpy()
                    )
        probabilities = {
            name: np.concatenate(values) for name, values in parts.items()
        }
        aggregated = aggregate_probabilities(probabilities, self.aggregation)
        global_label = aggregated["global_label"]
        return {
            "local_predictions": aggregated["local_labels"],
            "local_confidences": aggregated["local_confidences"],
            "global_prediction": self.label2id[global_label],
            "global_prediction_label": global_label,
            "global_prediction_labels": aggregated["global_labels"],
            "global_confidence": aggregated["global_confidence"],
            "per_class_probabilities": aggregated["class_aggregates"],
            "hop_duration": float(hop_duration),
            "segment_duration": float(segment_duration),
        }


def get_mcd_inference(
    model_path: str, **kwargs: Any
) -> MCDInference:
    """Construct an MCD inference backend."""
    return MCDInference(model_path, **kwargs)
