"""Unit tests for MCD inference and score aggregation."""

from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from models.mcd.mcd_inference import (
    AggregationConfig,
    MCDInference,
    _materialize_model,
    _read_state_dict,
    aggregate_probabilities,
)
from models.mcd.mcd_inference_full_spectrogram import (
    FullSpectrogramMCDInference,
    _frame_index_for_sample,
    _pad_audio_to_segment,
)


def _probabilities() -> dict[str, np.ndarray]:
    """Return deterministic probabilities for aggregation tests."""
    return {
        "trigger": np.asarray(
            [[0.01, 0.99], [0.02, 0.98], [0.02, 0.98], [0.99, 0.01]]
        ),
        "source": np.asarray(
            [
                [0.01, 0.95, 0.03, 0.01],
                [0.01, 0.94, 0.04, 0.01],
                [0.01, 0.93, 0.05, 0.01],
                [0.90, 0.03, 0.03, 0.04],
            ]
        ),
        "ecotype": np.asarray(
            [
                [0.01, 0.90, 0.02, 0.02, 0.05],
                [0.01, 0.88, 0.02, 0.02, 0.07],
                [0.01, 0.86, 0.02, 0.02, 0.09],
                [0.80, 0.05, 0.05, 0.05, 0.05],
            ]
        ),
    }


def test_aggregate_probabilities_emits_contract_labels():
    """Emit the prediction labels and class scores required by the contract."""
    result = aggregate_probabilities(_probabilities(), AggregationConfig())

    assert result["global_label"] == "resident"
    assert result["global_labels"] == ["resident"]
    assert result["local_labels"] == ["resident", "resident", "resident", "other"]
    assert set(result["class_aggregates"]) == {
        "other", "humpback", "resident", "transient"
    }
    assert all(0 <= value <= 1 for value in result["class_aggregates"].values())


def test_aggregation_config_rejects_invalid_threshold():
    """Reject aggregation thresholds outside the probability range."""
    with pytest.raises(ValueError, match="between zero and one"):
        AggregationConfig.from_mapping({"trigger_threshold": 1.5})


def test_event_voting_loads_tuner_export_and_returns_multiple_whale_labels():
    """A pair gives one vote per winning class, even when the class changes."""
    settings = {
        "aggregation_mode": "event-voting",
        "shared_cutoff": 0.5,
        "window_score_config": asdict(AggregationConfig(ecotype_mode="raw")),
        "max_adjacent_windows_per_event": 2,
        "windows_per_required_event": 10,
        "max_required_events": 2,
    }
    config = AggregationConfig.from_mapping(settings)
    probabilities = {name: np.tile(values[0], (12, 1))
                     for name, values in _probabilities().items()}
    probabilities["ecotype"][[1, 3]] = [0.01, 0.04, 0.01, 0.01, 0.93]
    probabilities["trigger"][4:] = [0.99, 0.01]

    result = aggregate_probabilities(probabilities, config)
    assert result["local_labels"][:4] == ["resident", "transient", "resident", "transient"]
    assert result["global_labels"] == ["transient", "resident"]
    assert result["global_label"] == "transient"

    probabilities["trigger"][2:4] = [0.99, 0.01]
    result = aggregate_probabilities(probabilities, config)
    assert result["global_labels"] == []
    assert result["global_label"] == "other"

    settings["max_required_events"] = 3
    with pytest.raises(ValueError, match="Unsupported event-voting settings"):
        AggregationConfig.from_mapping(settings)


@pytest.mark.parametrize("invalid_value", ["0.9", True, None])
def test_aggregation_config_rejects_non_numeric_threshold(invalid_value):
    """Reject nonnumeric JSON values for probability thresholds."""
    with pytest.raises(ValueError, match="must be a number"):
        AggregationConfig.from_mapping({"trigger_threshold": invalid_value})


@pytest.mark.parametrize("invalid_value", ["false", 0, 1, None])
def test_aggregation_config_requires_boolean_smoothing(invalid_value):
    """Reject values that are truthy or falsey but are not JSON Booleans."""
    with pytest.raises(ValueError, match="smoothing must be a Boolean"):
        AggregationConfig.from_mapping({"smoothing": invalid_value})


def test_aggregation_config_rejects_unknown_keys():
    """Reject misspelled or otherwise unknown aggregation settings."""
    with pytest.raises(
        ValueError,
        match=r"unknown aggregation configuration key\(s\): 'trigger_threshhold'",
    ):
        AggregationConfig.from_mapping({"trigger_threshhold": 0.9})


@pytest.mark.parametrize("invalid_value", [[], ["trigger_threshold"], "invalid"])
def test_aggregation_config_rejects_non_mapping_values(invalid_value):
    """Reject malformed checkpoint metadata instead of selecting defaults."""
    with pytest.raises(ValueError, match="must be a mapping"):
        AggregationConfig.from_mapping(invalid_value)


@pytest.mark.parametrize(
    "field_name",
    [
        "top_k",
        "humpback_min_windows",
        "resident_min_windows",
        "transient_min_windows",
    ],
)
@pytest.mark.parametrize("invalid_value", [2.5, "2", True, 0, -1])
def test_aggregation_config_requires_positive_integer_window_counts(
    field_name, invalid_value
):
    """Require positive integers for window-count aggregation settings."""
    with pytest.raises(
        ValueError,
        match=rf"{field_name} must be a positive integer",
    ):
        AggregationConfig.from_mapping({field_name: invalid_value})


def test_default_aggregation_uses_dclde_validation_operating_point():
    """Use the tuned DCLDE validation operating point by default."""
    config = AggregationConfig()

    assert config.trigger_threshold == 0.20
    assert config.trigger_combination == "product"
    assert config.kw_source_threshold == 0.00
    assert config.hw_source_threshold == 0.90
    assert config.resident_ecotype_threshold == 0.25
    assert config.transient_ecotype_threshold == 0.60
    assert config.humpback_threshold == 0.10
    assert config.resident_threshold == 0.70
    assert config.transient_threshold == 0.50
    assert config.top_k == 2
    assert config.humpback_min_windows == 1
    assert config.resident_min_windows == 3
    assert config.transient_min_windows == 1
    assert config.smoothing is False


def test_aggregation_returns_all_qualifying_classes_in_score_order():
    """Return every qualifying class ordered by its aggregate score."""
    probabilities = {
        "trigger": np.asarray([[0.1, 0.9], [0.1, 0.9]]),
        "source": np.asarray(
            [
                [0.1, 0.8, 0.05, 0.05],
                [0.1, 0.8, 0.05, 0.05],
            ]
        ),
        "ecotype": np.asarray(
            [
                [0.0, 0.55, 0.0, 0.0, 0.45],
                [0.0, 0.55, 0.0, 0.0, 0.45],
            ]
        ),
    }

    config = AggregationConfig(
        trigger_combination="gate",
        kw_source_threshold=0.50,
        resident_ecotype_threshold=0.00,
        transient_ecotype_threshold=0.40,
        resident_threshold=0.02,
        transient_threshold=0.10,
        top_k=3,
        resident_min_windows=2,
    )
    result = aggregate_probabilities(probabilities, config)

    assert result["global_label"] == "resident"
    assert result["global_labels"] == ["resident", "transient"]
    assert result["class_aggregates"]["resident"] == pytest.approx(0.44)
    assert result["class_aggregates"]["transient"] == pytest.approx(0.36)


def test_aggregation_breaks_score_ties_by_qualifying_window_count():
    """Break equal aggregate scores using the qualifying-window count."""
    probabilities = {
        "trigger": np.asarray(
            [[0.1, 0.9], [0.1, 0.9], [0.1, 0.9]]
        ),
        "source": np.asarray(
            [
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.625, 0.375, 0.0],
            ]
        ),
        "ecotype": np.asarray(
            [
                [0.0, 0.5, 0.0, 0.0, 0.5],
                [0.0, 0.5, 0.0, 0.0, 0.5],
                [0.0, 0.2, 0.0, 0.0, 0.8],
            ]
        ),
    }
    config = AggregationConfig(
        trigger_combination="gate",
        kw_source_threshold=0.50,
        resident_ecotype_threshold=0.30,
        transient_ecotype_threshold=0.40,
        resident_threshold=0.02,
        transient_threshold=0.10,
        top_k=3,
        resident_min_windows=2,
    )

    result = aggregate_probabilities(probabilities, config)

    assert result["class_aggregates"]["resident"] == pytest.approx(0.5)
    assert result["class_aggregates"]["transient"] == pytest.approx(0.5)
    assert result["global_label"] == "transient"
    assert result["global_labels"] == ["transient", "resident"]


def test_rejected_species_keeps_trigger_whale_likelihood():
    """Report trigger confidence independently of the thresholded class label."""
    probabilities = {
        "trigger": np.asarray([[0.10, 0.90]]),
        "source": np.asarray([[0.90, 0.04, 0.03, 0.03]]),
        "ecotype": np.asarray([[0.20, 0.20, 0.20, 0.20, 0.20]]),
    }

    result = aggregate_probabilities(probabilities, AggregationConfig())

    assert result["local_labels"] == ["other"]
    assert result["local_confidences"] == pytest.approx([0.90])


def test_bin_checkpoint_requires_safe_torch_version(tmp_path, monkeypatch):
    """Never fall back to unrestricted pickle loading for binary weights."""
    checkpoint = tmp_path / "pytorch_model.bin"
    checkpoint.write_bytes(b"not loaded")
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    load = Mock()
    monkeypatch.setattr(torch, "load", load)

    with pytest.raises(RuntimeError, match=r"PyTorch 2\.10\.0"):
        _read_state_dict(checkpoint)
    load.assert_not_called()


def test_read_state_dict_accepts_patched_torch(tmp_path, monkeypatch):
    checkpoint = tmp_path / "pytorch_model.bin"
    state = {"weight": object()}
    load = Mock(return_value={"state_dict": state})
    monkeypatch.setattr(torch, "__version__", "2.10.0+cu128")
    monkeypatch.setattr(torch, "load", load)

    assert _read_state_dict(checkpoint) is state
    load.assert_called_once_with(checkpoint, map_location="cpu", weights_only=True)


def test_materialize_model_translates_hub_errors(monkeypatch):
    """Expose Hub failures through the inference loader's error contract."""
    def fail_download(**_kwargs):
        raise LookupError("repository not found")

    monkeypatch.setattr(
        "models.mcd.mcd_inference.snapshot_download", fail_download
    )

    with pytest.raises(RuntimeError, match="Unable to download MCD checkpoint"):
        _materialize_model("missing/repository", revision=None)


def test_read_audio_rejects_header_only_wav(tmp_path):
    """Do not pad and classify a WAV that contains no decoded audio frames."""
    path = tmp_path / "empty.wav"
    import soundfile as sf

    sf.write(path, np.empty(0, dtype=np.float32), 16_000)

    with pytest.raises(ValueError, match="no decoded frames"):
        MCDInference._read_audio(str(path))


def test_full_spectrogram_pads_short_audio_to_one_segment_before_fbank():
    """Pad short audio to a complete segment before fbank extraction."""
    audio = np.ones(160, dtype=np.float32)

    padded = _pad_audio_to_segment(audio, 3 * 16_000)

    assert padded.shape == (3 * 16_000,)
    np.testing.assert_array_equal(padded[:160], audio)
    assert np.count_nonzero(padded[160:]) == 0


def test_full_spectrogram_offsets_use_absolute_waveform_positions():
    """Derive feature offsets from absolute waveform positions."""
    sample_hop = 333
    frame_shift_samples = 160

    starts = [
        _frame_index_for_sample(index * sample_hop, frame_shift_samples)
        for index in range(8)
    ]

    assert starts == [0, 2, 4, 6, 8, 10, 12, 15]
    assert starts[-1] != 7 * round(sample_hop / frame_shift_samples)


def test_full_spectrogram_matches_ast_fbank_settings_and_retains_values(
    monkeypatch,
):
    """Match AST fbank settings without centering extracted feature windows."""
    import torchaudio

    fbank_calls = []

    def fake_fbank(waveform, **kwargs):
        """Return deterministic features while recording fbank arguments."""
        fbank_calls.append(kwargs)
        frame_count = waveform.shape[-1] // 160
        values = torch.arange(
            frame_count * kwargs["num_mel_bins"], dtype=torch.float32
        )
        return values.reshape(frame_count, kwargs["num_mel_bins"])

    monkeypatch.setattr(torchaudio.compliance.kaldi, "fbank", fake_fbank)
    predictor = object.__new__(FullSpectrogramMCDInference)
    predictor.level_normalization = False
    predictor.mean_subtract = False
    predictor.high_pass_filter = False
    predictor.feature_extractor = SimpleNamespace(
        num_mel_bins=2,
        max_length=500,
        mean=0.0,
        std=1.0,
        do_normalize=False,
        hop_length=10.0,
    )
    predictor.compact_ast_frames = False
    predictor.compact_position_embedding_mode = "crop"
    predictor._segment_frame_cache = {}

    input_values, mode = predictor._compute_input_values(
        np.zeros(4 * 16_000, dtype=np.float32),
        segment_duration=3.0,
        hop_duration=2.0,
    )

    assert mode == "full_spectrogram_padded"
    assert len(fbank_calls) == 2
    assert all(call["htk_compat"] is True for call in fbank_calls)
    assert all(call["use_energy"] is False for call in fbank_calls)
    assert input_values.shape == (1, 500, 2)
    expected = torch.arange(600, dtype=torch.float32).reshape(300, 2)
    torch.testing.assert_close(input_values[0, :300], expected)
    assert torch.count_nonzero(input_values[0, 300:]).item() == 0
