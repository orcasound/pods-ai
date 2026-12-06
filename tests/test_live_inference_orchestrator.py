# Copyright (c) PODS-AI contributors
# SPDX-License-Identifier: MIT
"""Unit tests for PODS-AI LiveInferenceOrchestrator helpers."""

from unittest.mock import Mock, patch

import LiveInferenceOrchestrator as orchestrator
from model.types import DetectorInferenceConfig
from run_inference import build_tags_list
from external.orcahello.InferenceSystem.src.model.types import (
    DetectionMetadata,
    DetectionResult,
    SegmentPrediction,
)


def test_get_model_id_appends_release_version() -> None:
    """The logged model ID should identify the deployed container release."""
    model_id = orchestrator.get_model_id(
        {"model_id": "davethaler/whale-call-detector"},
        release_version="v1.6.0",
    )

    assert model_id == "davethaler/whale-call-detector-v1.6.0"


def test_get_model_id_without_release_version_is_unchanged() -> None:
    """Local and test runs without release metadata should keep the configured ID."""
    model_id = orchestrator.get_model_id(
        {"model_id": "davethaler/whale-call-detector"}
    )

    assert model_id == "davethaler/whale-call-detector"


@patch("LiveInferenceOrchestrator.requests.get")
def test_orcasound_attributes_pulled_from_feed(mock_get) -> None:
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "data": [
            {
                "id": "feed_02u8r4EPgmlYQmh6gzlGIL",
                "attributes": {
                    "name": "Andrews Bay",
                    "node_name": "rpi_andrews_bay",
                    "location_point": {"coordinates": [-123.166408, 48.546653]},
                },
            }
        ]
    }
    mock_get.return_value = mock_response

    result_dict = orchestrator.get_hydro_attributes_from_feed()
    assert result_dict["rpi_andrews_bay"]["name"] == "Andrews Bay"


def test_is_positive_label_uses_multiclass_negative_set() -> None:
    """Negative classes should be non-detections, whale classes should be detections."""
    assert orchestrator.is_positive_label("resident")
    assert orchestrator.is_positive_label("transient")
    assert orchestrator.is_positive_label("humpback")

    assert not orchestrator.is_positive_label("other")
    assert not orchestrator.is_positive_label("abiotic")
    assert not orchestrator.is_positive_label("water")
    assert not orchestrator.is_positive_label("vessel")
    assert not orchestrator.is_positive_label("jingle")
    assert not orchestrator.is_positive_label("human")
    assert not orchestrator.is_positive_label("bird")


def test_build_prediction_list_filters_negative_labels() -> None:
    """Only positive local segment labels should be included in prediction rows."""
    result = {
        "local_predictions": [1, 0, 3, 4],
        "local_confidences": [0.95, 0.10, 0.80, 0.05],
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }
    id2label = {
        0: "water",
        1: "resident",
        2: "transient",
        3: "humpback",
        4: "vessel",
    }

    predictions = orchestrator.build_prediction_list(result, id2label=id2label)

    assert len(predictions) == 2
    assert predictions[0]["label"] == "resident"
    assert predictions[0]["startTime"] == 0.0
    assert predictions[0]["duration"] == 3.0
    assert predictions[1]["label"] == "humpback"
    assert predictions[1]["startTime"] == 4.0


def test_apply_model_config_overrides_deep_merges_nested_values() -> None:
    """Nested model config overrides should override only the targeted keys."""
    base = DetectorInferenceConfig.from_dict(
        {"inference": {"max_batch_size": 16, "window_hop_s": 2.0}, "global_prediction": {"pred_global_threshold": 0.5}}
    )
    overrides = {
        "inference": {"max_batch_size": 8},
        "global_prediction": {"pred_global_threshold": 0.8},
    }

    result = orchestrator.apply_model_config_overrides(base, overrides)

    assert result.inference.max_batch_size == 8
    assert result.inference.window_hop_s == 2.0
    assert result.global_prediction.pred_global_threshold == 0.8


def test_apply_model_config_overrides_skips_unknown_custom_sections() -> None:
    """Only supported DetectorInferenceConfig sections should be accepted."""
    base = DetectorInferenceConfig.from_dict(
        {"inference": {"max_batch_size": 16}, "global_prediction": {"pred_global_threshold": 0.5}}
    )
    overrides = {"custom": {"foo": "bar"}, "inference": {"max_batch_size": 8}}
    logger = Mock()

    result = orchestrator.apply_model_config_overrides(base, overrides, logger)

    assert result.inference.max_batch_size == 8
    logger.warning.assert_any_call("model_config_overrides: unknown section 'custom', skipping")


def test_load_model_uses_yaml_config_loader_and_applies_overrides(tmp_path) -> None:
    """Model config should load through DetectorInferenceConfig.from_yaml before overrides are applied."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
        ## test config
        inference:
          window_s: 3.0
          window_hop_s: 2.0
          max_batch_size: 8
          strict_segments: true
        global_prediction:
          pred_global_threshold: 0.6
        """.strip()
    )
    orch_config = {
        "model_config_path": str(config_path),
        "model_hf_repo_id": "custom/model",
        "model_config_overrides": {
            "inference": {"max_batch_size": 4},
            "global_prediction": {"pred_global_threshold": 0.8},
        },
    }
    logger = Mock()

    class DummyModel:
        _device = "cpu"
        _dtype = "float32"

    with patch(
        "LiveInferenceOrchestrator.OrcaHelloSRKWDetectorV1.from_pretrained",
        return_value=DummyModel(),
    ) as mock_from_pretrained:
        model, model_config = orchestrator.load_model(orch_config, logger)

    assert model._device == "cpu"
    assert model_config.inference.window_s == 3.0
    assert model_config.inference.max_batch_size == 4
    assert model_config.global_prediction.pred_global_threshold == 0.8
    assert mock_from_pretrained.call_args.kwargs["config"]["inference"]["max_batch_size"] == 4
    assert (
        mock_from_pretrained.call_args.kwargs["config"]["global_prediction"]["pred_global_threshold"]
        == 0.8
    )
    assert mock_from_pretrained.call_args.args[0] == "custom/model"
    assert "revision" not in mock_from_pretrained.call_args.kwargs


def test_load_model_uses_default_config_path_when_omitted() -> None:
    """Legacy orch_config should load defaults from the established config path."""
    orch_config = {}
    logger = Mock()

    class DummyModel:
        _device = "cpu"
        _dtype = "float32"

    with (
        patch.object(
            orchestrator,
            "_load_model_config",
            wraps=orchestrator._load_model_config,
        ) as mock_load_config,
        patch(
            "LiveInferenceOrchestrator.OrcaHelloSRKWDetectorV1.from_pretrained",
            return_value=DummyModel(),
        ) as mock_from_pretrained,
    ):
        model, model_config = orchestrator.load_model(orch_config, logger)

    mock_load_config.assert_called_once_with("./model/config.yaml")
    assert model._device == "cpu"
    assert model_config.as_dict() == DetectorInferenceConfig.from_dict({}).as_dict()
    assert mock_from_pretrained.call_args.args[0] == orchestrator.ORCAHELLO_MODEL_ID
    assert (
        mock_from_pretrained.call_args.kwargs["revision"]
        == orchestrator.ORCAHELLO_MODEL_REVISION
    )


def test_load_model_config_returns_defaults_for_missing_file(tmp_path) -> None:
    """A missing model config file should retain DetectorInferenceConfig defaults."""
    model_config = orchestrator._load_model_config(str(tmp_path / "missing.yaml"))

    assert isinstance(model_config, DetectorInferenceConfig)
    assert model_config.inference.max_batch_size == DetectorInferenceConfig.from_dict(
        {}
    ).inference.max_batch_size


def test_load_model_config_returns_detector_config_from_yaml_file(tmp_path) -> None:
    """The YAML loader should produce a DetectorInferenceConfig instance even when file content is indented."""
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
        inference:
          window_s: 5.0
          window_hop_s: 1.0
          max_batch_size: 12
        global_prediction:
          pred_global_threshold: 0.9
        """.strip()
    )

    model_config = orchestrator._load_model_config(str(config_path))

    assert isinstance(model_config, DetectorInferenceConfig)
    assert model_config.inference.window_s == 5.0
    assert model_config.inference.window_hop_s == 1.0
    assert model_config.inference.max_batch_size == 12
    assert model_config.global_prediction.pred_global_threshold == 0.9


def test_process_segment_applies_inference_overrides() -> None:
    """Process segment should pass the configured detector config to model inference."""
    segment = Mock(
        folder_epoch=1,
        start_index=0,
        end_index=1,
        start_iso="2026-01-01T00:00:00Z",
        duration_s=60.0,
    )
    segment.download_as_wav.return_value = "clip.wav"
    model = Mock()
    detector_result = Mock(
        global_prediction=0,
        global_confidence=0.7,
        local_predictions=[0],
    )
    model.detect_srkw_from_file.return_value = detector_result
    model_config = DetectorInferenceConfig.from_dict(
        {
            "inference": {"window_s": 3.0, "window_hop_s": 1.5},
            "global_prediction": {"pred_global_threshold": 0.8},
        }
    )
    config = {
        "hls_hydrophone_id": "test",
        "delete_local_wavs": True,
        "upload_to_azure": False,
        "model_config_overrides": {
            "inference": {"window_hop_s": 1.5},
            "global_prediction": {"pred_global_threshold": 0.8},
        },
    }
    logger = Mock()

    with patch("LiveInferenceOrchestrator.os.remove"):
        orchestrator._process_segment(
            segment, model, model_config, config, None, logger, "model", "."
        )

    model.detect_srkw_from_file.assert_called_once_with("clip.wav", model_config)
    assert model_config.inference.window_hop_s == 1.5
    assert model_config.global_prediction.pred_global_threshold == 0.8
    assert not any(call.args[0].startswith("Whale call detected") for call in logger.info.call_args_list)


def test_build_cosmosdb_metadata_includes_multiclass_fields() -> None:
    """Metadata should include global prediction label, positive segment list, and tags."""
    result = {
        "local_predictions": [2, 0],
        "local_confidences": [0.90, 0.20],
        "global_confidence": 0.9,
        "global_prediction_label": "transient",
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }
    id2label = {0: "water", 2: "transient"}

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="unknown_feed",
        model_id="podsai-model",
        id2label=id2label,
    )

    assert metadata["modelId"] == "podsai-model"
    assert metadata["globalPredictionLabel"] == "transient"
    assert metadata["whaleFoundConfidence"] == 90.0
    assert metadata["location"]["id"] == "unknown_feed"
    assert len(metadata["predictions"]) == 1
    assert metadata["predictions"][0]["label"] == "transient"
    assert metadata["tags"] == "transient;water"


def test_build_cosmosdb_metadata_accepts_orcahello_detection_result() -> None:
    """OrcaHello results should preserve positive segment timing and SRKW metadata."""
    result = DetectionResult(
        local_predictions=[1, 0, 1],
        local_confidences=[0.9, 0.2, 0.8],
        segment_predictions=[
            SegmentPrediction(start_time_s=0.5, duration_s=2.0, confidence=0.9),
            SegmentPrediction(start_time_s=1.5, duration_s=2.0, confidence=0.2),
            SegmentPrediction(start_time_s=3.0, duration_s=1.0, confidence=0.8),
        ],
        global_prediction=1,
        global_confidence=0.85,
        metadata=DetectionMetadata(
            wav_file_path="clip.wav",
            file_duration_s=4.0,
            processing_time_s=0.5,
        ),
    )

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="unknown_feed",
        model_id="orcahello-model",
    )

    assert metadata["globalPredictionLabel"] == "resident"
    assert metadata["whaleFoundConfidence"] == 85.0
    assert metadata["tags"] == "srkw;other"
    assert orchestrator.build_prediction_list(result)[0]["startTime"] == 0.5
    assert build_tags_list(result) == ["srkw", "other"]
    assert metadata["predictions"] == [
        {
            "id": 0,
            "label": "resident",
            "startTime": 0.5,
            "duration": 2.0,
            "confidence": 0.9,
        },
        {
            "id": 2,
            "label": "resident",
            "startTime": 3.0,
            "duration": 1.0,
            "confidence": 0.8,
        },
    ]


def test_build_cosmosdb_metadata_comments_appends_dominant_extra_class() -> None:
    """comments field should append the most common vessel/human/jingle/bird label when it differs from the global prediction."""
    result = {
        "local_predictions": ["resident", "vessel", "vessel"],
        "local_confidences": [0.80, 0.70, 0.65],
        "global_confidence": 0.8,
        "global_prediction_label": "resident",
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="rpi_orcasound_lab",
        model_id="podsai-model",
    )

    # Tags should only include srkw (positive label) and negative local (vessel)

    assert metadata["tags"] == "srkw;vessel"


def test_build_cosmosdb_metadata_tags_include_all_positive_predictions() -> None:
    """tags field should include all unique positive labels from local and global predictions."""
    result = {
        "local_predictions": ["resident", "humpback", "resident"],
        "local_confidences": [0.80, 0.70, 0.65],
        "global_confidence": 0.8,
        "global_prediction_label": "resident",
        "hop_duration": 2.0,
        "segment_duration": 3.0,
    }

    metadata = orchestrator.build_cosmosdb_metadata(
        audio_uri="audio-uri",
        image_uri="image-uri",
        result=result,
        timestamp_in_iso="2026-01-01T00:00:00Z",
        source_guid="rpi_orcasound_lab",
        model_id="podsai-model",
    )

    assert metadata["tags"] == "srkw"


def test_upload_detection_to_azure_skips_existing_blobs(tmp_path) -> None:
    """BlobAlreadyExists upload races should be treated as skip/no-op."""
    clip_path = tmp_path / "existing.wav"
    clip_path.write_bytes(b"clip")
    spectrogram_path = tmp_path / "existing.png"
    spectrogram_path.write_bytes(b"spectrogram")

    result = {
        "local_predictions": [],
        "local_confidences": [],
        "global_confidence": 0.9,
        "global_prediction_label": "resident",
    }

    class BlobAlreadyExistsError(Exception):
        error_code = "BlobAlreadyExists"

    audio_blob_client = Mock()
    audio_blob_client.upload_blob.side_effect = BlobAlreadyExistsError()
    spectrogram_blob_client = Mock()
    spectrogram_blob_client.upload_blob.side_effect = BlobAlreadyExistsError()
    blob_service_client = Mock()
    blob_service_client.get_blob_client.side_effect = [audio_blob_client, spectrogram_blob_client]

    container = Mock()
    database = Mock()
    database.get_container_client.return_value = container
    cosmos_client = Mock()
    cosmos_client.get_database_client.return_value = database
    logger = Mock()

    orchestrator.upload_detection_to_azure(
        clip_path=str(clip_path),
        spectrogram_path=str(spectrogram_path),
        result=result,
        start_timestamp="2026-01-01T00:00:00Z",
        hls_hydrophone_id="rpi_orcasound_lab",
        model_id="podsai-model",
        blob_service_client=blob_service_client,
        cosmos_client=cosmos_client,
        logger=logger,
    )

    audio_blob_client.exists.assert_not_called()
    spectrogram_blob_client.exists.assert_not_called()
    audio_blob_client.upload_blob.assert_called_once()
    spectrogram_blob_client.upload_blob.assert_called_once()
    logger.info.assert_any_call("Blob already exists, skipping upload: existing.wav")
    logger.info.assert_any_call("Blob already exists, skipping upload: existing.png")
