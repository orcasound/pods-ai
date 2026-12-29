# CSV Manifests

The ongoing sample CSVs are:

- `output/csv/training_3s_samples.csv`
- `output/csv/testing_60s_samples.csv`
- `output/csv/dclde_60s_samples.csv`
- `output/csv/dclde_test_60s_samples.csv` (the held-out OrcaSound DCLDE subset for MCD evaluation)

These files can be updated manually by editing rows directly, or via scripts (for example
`add_samples.py`, `process_false_positives.py`, and `process_false_negatives.py`).

The columns are as follows:

* Category: The model category (e.g., resident, transient, humpback, etc.) according to a trained human moderator.
* NodeName: The hydrophone node name (e.g., `rpi_andrews_bay`). Legacy rows in the DCLDE
  manifests may use a composite identifier such as `dclde_orcasound_lab_1562337136_0017`,
  which combines the dataset and source filename stem to distinguish recordings that share a
  nominal start marker.
* StartTimestamp: For `training_3s_samples.csv` and `testing_60s_samples.csv`, the corrected
  start time in the node's time zone, in the form `YYYY_MM_DD_HH_MM_SS_TZ`. For the DCLDE
  manifests, this is a nominal marker derived from the source filename. See
  [Timestamps](../timestamps.md) for the offset rules.
* URI: A link to the audio. Orcasite bouts URIs include the node's site slug (e.g.,
  `andrews-bay`). DCLDE URIs point directly to the source audio objects in Google Cloud Storage
  and identify the recording even when multiple files share a nominal start marker.
* Description: Comments provided by a trained human moderator.
* Notes: fp_machine_only if the sample came from a set of (typically false positives) AI detections, tp_human_only if the sample came from a set of human positives (thus false negatives for AI models), or tp_both if the sample was correctly detected by both humans and AI.
* Confidence: The confidence of an AI model at the time.  A value of 100 can be used in the absence of any other information.
* Tags: Optional. If this column is present, it contains the tags provided by a trained human moderator.

The first three fields identify the audio window; scripts also use URI, Description, and Notes
for validation, matching, and processing decisions.

Dataset version metadata can be placed in the JSON sidecar at
`output/csv/testing_60s_samples.metadata.json`. A sidecar contains a single
`git_tag` in `TestingDataset.vMAJOR.MINOR.PATCH` form, from which the evaluator
derives `dataset_version` as `vMAJOR.MINOR.PATCH`, where MAJOR, MINOR, and PATCH
are as defined by [Semantic Versioning 2.0](https://semver.org/). The PODS-AI
training dataset does not use a dataset version. See
[compare-models.md](compare-models.md) for details.

