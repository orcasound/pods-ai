"""Unit tests for multispecies-cetacean score aggregation."""

import numpy as np
import pytest

from multispecies_cetacean_inference import (
    AggregationConfig,
    aggregate_probabilities,
)


def _probabilities() -> dict[str, np.ndarray]:
    return {
        "trigger": np.asarray([[0.01, 0.99], [0.02, 0.98], [0.99, 0.01]]),
        "source": np.asarray(
            [
                [0.01, 0.95, 0.03, 0.01],
                [0.01, 0.94, 0.04, 0.01],
                [0.90, 0.03, 0.03, 0.04],
            ]
        ),
        "ecotype": np.asarray(
            [
                [0.01, 0.90, 0.02, 0.02, 0.05],
                [0.01, 0.88, 0.02, 0.02, 0.07],
                [0.80, 0.05, 0.05, 0.05, 0.05],
            ]
        ),
    }


def test_aggregate_probabilities_emits_contract_labels():
    result = aggregate_probabilities(_probabilities(), AggregationConfig())

    assert result["global_label"] == "resident"
    assert result["local_labels"] == ["resident", "resident", "other"]
    assert set(result["class_aggregates"]) == {
        "other", "humpback", "resident", "transient"
    }
    assert all(0 <= value <= 1 for value in result["class_aggregates"].values())


def test_aggregation_config_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="between zero and one"):
        AggregationConfig.from_mapping({"trigger_threshold": 1.5})


def test_default_aggregation_uses_dclde_validation_operating_point():
    config = AggregationConfig()

    assert config.trigger_threshold == 0.25
    assert config.trigger_combination == "gate"
    assert config.kw_source_threshold == 0.50
    assert config.hw_source_threshold == 0.75
    assert config.resident_ecotype_threshold == 0.00
    assert config.transient_ecotype_threshold == 0.40
    assert config.humpback_threshold == 0.40
    assert config.resident_threshold == 0.02
    assert config.transient_threshold == 0.10
    assert config.top_k == 3
    assert config.humpback_min_windows == 1
    assert config.resident_min_windows == 2
    assert config.transient_min_windows == 1
    assert config.smoothing is False
