# Atomic Implementation Plan

This is a gated sequence. Work on a phase only after its prerequisites are
complete. Each checkbox represents a separately verifiable task; check it only
when its evidence exists. No numerical performance target is assumed here:
define thresholds for a specific model/task with qualified reviewers before
using that task beyond a technical smoke test.

## Phase 0 — Scope, permissions, and machine baseline

- [ ] Write down the intended research-only use and explicit prohibited
  workflows; keep diagnosis, triage, treatment, and patient-management claims
  out of scope.
- [ ] For each model, record the exact upstream project URL, model card,
  checkpoint ID/revision, license/terms, gated-access requirements, and
  permitted data/use conditions.
- [ ] Confirm whether the intended deployment must work offline after
  provisioning, including whether first-run setup may access model hubs.
- [ ] Record Windows build, WSL2 distribution/version, Python versions,
  available GPU(s), driver/runtime versions, VRAM, RAM, free disk, and CPU
  cores.
- [ ] Identify a non-identifiable, legally usable smoke-test sample for each
  modality. Record its source and permitted use.
- [ ] Define whether the UI is limited to 2D images/audio/ECG in v1; defer DICOM,
  3D volumes, video, and patient-record ingestion unless explicitly required.
- [ ] Create a dependency/checkpoint inventory outside Git; confirm model
  weights, private caches, audio, ECG, images, masks, and patient data are
  ignored by Git.
- [ ] Record current baseline commands and outcomes: targeted pytest suite,
  MedGemma startup, BiomedParse health/capability check, and current offline
  workflow.

**Gate 0:** No model download or code integration until checkpoint permissions,
intended-use restrictions, machine constraints, and test-data rights are
documented.

## Phase 1 — Contract, mock adapters, and resource lifecycle

- [ ] Create a versioned JSON Schema for the common request envelope.
- [ ] Create a versioned JSON Schema for the common response envelope and
  enumerate terminal statuses.
- [ ] Define the first task IDs and modality-specific result schemas without
  claiming unsupported outputs.
- [ ] Define request size, response size, image dimensions, audio duration,
  waveform length, timeout, concurrency, and artifact-retention limits.
- [ ] Define a safe artifact ID/path convention; reject traversal, arbitrary
  paths, unknown IDs, and files outside the configured artifact root.
- [ ] Implement a model capability record: model ID, checkpoint revision,
  runtime, task IDs, supported formats, input limits, and license reference.
- [ ] Implement deterministic routing for explicit UI selections; reject
  unsupported task/modality combinations before dispatch.
- [ ] Add fake/mock workers for success, malformed JSON, unsupported input,
  timeout, unavailable service, oversized response, and inference failure.
- [ ] Test that failed or rejected workers never return success-shaped data and
  that failure messages are visible to the caller.
- [ ] Document worker startup/shutdown and readiness without changing the
  current BiomedParse interface.

**Gate 1:** Contract validation and mock-router tests pass; no model packages
are required in the UI environment.

## Phase 2 — MedSigLIP image/text similarity

- [ ] Verify the official checkpoint, license, model card, input format,
  preprocessing, embedding API, and expected score semantics.
- [ ] Pin the upstream source revision and create an isolated inference
  environment; record reproducible setup commands and package versions.
- [ ] Download the checkpoint explicitly; record its revision/hash and keep it
  outside the repository.
- [ ] Implement worker readiness and capability reporting without downloading
  weights on startup.
- [ ] Implement image decode/format checks, dimension/pixel limits, safe
  preprocessing, prompt-count/length limits, and deterministic request
  validation.
- [ ] Implement image/text embedding inference and similarity calculation
  according to the official implementation; do not invent a probability
  interpretation.
- [ ] Test one valid image and several text candidates; record raw values and
  ordering in a reproducible test report.
- [ ] Test malformed image, unsupported encoding, oversized image, empty prompt,
  duplicate prompt, unavailable checkpoint, CPU/GPU behavior, and offline
  restart.
- [ ] Connect the model-specific client to the router and UI with explicit
  **image/text similarity** selection and a visible experimental-result label.
- [ ] Add a test proving similarity results are not described as diagnosis or
  calibrated probabilities.

**Gate 2:** Local, offline smoke test succeeds from the UI; schema and negative
tests pass; no content leaves the machine.

## Phase 3 — MedSAM2 segmentation

- [ ] Verify official MedSAM2 setup, supported input types, interaction/prompt
  requirements, checkpoint terms, memory needs, and expected output geometry.
- [ ] Create a separate pinned environment; do not modify the existing
  BiomedParse or MedGemma dependencies to satisfy it.
- [ ] Record an environment lock/commit and a separate checkpoint revision.
- [ ] Start with the narrowest supported 2D inference path and a non-identifiable
  sample; defer 3D until 2D output and spatial metadata are tested.
- [ ] Implement strict input validation. For any future volume input, specify
  spacing, orientation, axis order, affine/header handling, dimensions, and
  accepted file formats before enabling it.
- [ ] Emit the mask as a local artifact with dimensions, dtype, label semantics,
  source geometry, and checksum; never silently resize or discard geometry.
- [ ] Implement overlay previews as derived artifacts, clearly labeled as
  model-generated and unverified.
- [ ] Test empty masks, all-foreground masks, prompt mismatch, invalid metadata,
  out-of-memory, timeout, response size limit, and artifact cleanup.
- [ ] Measure peak VRAM and runtime for the chosen supported input sizes.
- [ ] Add the adapter and explicit segmentation controls to the UI; require a
  user-confirmed task/prompt and show the original image with the mask.
- [ ] Verify MedGemma receives only a concise summary and artifact metadata,
  not an unsupported interpretation of pixels or mask.

**Gate 3:** Spatially correct output and failure cases are demonstrated on
documented test inputs; 3D remains disabled unless separately gated.

## Phase 4 — HeAR audio embeddings

- [ ] Verify the official HeAR model/checkpoint source, terms, input sample
  requirements, supported audio duration, sample rate, channel handling,
  preprocessing, embedding output, and offline availability.
- [ ] Create an isolated pinned environment and document CPU/GPU/runtime
  behavior.
- [ ] Implement audio MIME/container checks, safe decode, sample-rate/channel
  normalization exactly as the official model expects, duration and size caps,
  and malformed/empty audio rejection.
- [ ] Prove deterministic embedding extraction on a permitted test clip; record
  embedding shape/dtype and preprocessing metadata, not patient-identifying
  audio.
- [ ] Verify the embedding API and output are offline after checkpoint
  provisioning.
- [ ] Add an audio-embedding task to the router/UI; do not add a diagnostic
  acoustic classifier in this phase.
- [ ] Test unsupported codec, clipping, silence, too-short/too-long audio,
  corrupt input, missing checkpoint, timeout, and response size.
- [ ] If a downstream classifier is later proposed, create a separate task,
  checkpoint/version record, label map, dataset protocol, calibration/evaluation
  plan, and approval gate before implementation.

**Gate 4:** Embedding-only path passes validation; no clinical label or
diagnostic interpretation is exposed.

## Phase 5 — ECG-FM embeddings and optional task head

- [ ] Verify the official ECG-FM checkpoint, terms, upstream fairseq-signals
  revision, supported leads, waveform sampling rate, units, sequence length,
  channel order, and preprocessing.
- [ ] Confirm current Python/PyTorch/CUDA requirements and buildability on the
  target platform before choosing Windows or WSL2 for the worker.
- [ ] Pin a compatible fairseq-signals commit and isolated environment; save
  install/build logs and avoid unpinned `main` for reproducible deployments.
- [ ] Define a strict waveform input schema with lead names, sample rate,
  units, length, and quality/metadata flags.
- [ ] Validate/reject missing leads, unexpected lead order, invalid sample rate,
  non-finite values, empty signal, and excessive duration. Do not silently
  resample or infer missing leads.
- [ ] Run a documented ECG embedding smoke test and record shape/dtype,
  preprocessing, latency, memory, and checkpoint revision.
- [ ] Test offline restart, checkpoint failure, invalid waveforms, timeout,
  worker crash, and resource contention with MedGemma.
- [ ] Add an explicit ECG embedding UI task; do not claim classification from
  embeddings.
- [ ] For any downstream classifier, document the exact task/checkpoint,
  patient-level data split, external evaluation, label mapping, threshold
  selection, calibration, and human-review rules before exposing it.

**Gate 5:** Embedding extraction is reproducible and waveform assumptions are
visible; optional classification is still disabled until separately approved.

## Phase 6 — Orchestration and MedGemma handoff

- [ ] Confirm supported MedGemma/LiteRT-LM tool-calling behavior for the
  installed runtime version with a standalone compatibility test.
- [ ] If tool-calling is not supported or stable, use app-side deterministic
  routing from explicit UI selections; do not simulate tool calls through
  unconstrained natural-language parsing.
- [ ] Integrate one adapter at a time behind the common router and keep
  existing BiomedParse endpoints compatible.
- [ ] Define which user-visible fields are sent to MedGemma; exclude raw
  waveform/audio and large mask/embedding data unless a reviewed requirement
  explicitly needs them.
- [ ] Add prompt templates that state tool name, checkpoint revision, result
  semantics, warnings, and experimental status.
- [ ] Verify model errors, timeouts, disabled workers, and invalid outputs stop
  the handoff and display an actionable error.
- [ ] Test sequential routing, conflicting modality/task selection, user
  cancellation, app rerun, concurrent requests, and GPU contention.
- [ ] Present tool output, MedGemma summary, warnings, and artifacts as distinct
  UI sections so generated narrative cannot overwrite raw tool output.

**Gate 6:** End-to-end workflow is traceable and deterministic; each result
retains its originating model and task metadata.

## Phase 7 — Offline, regression, and release readiness

- [ ] Install every dependency and checkpoint using the documented provisioning
  process, then disable network access.
- [ ] Restart all workers and Ordin offline; run one smoke test per model.
- [ ] Verify no request is sent to a remote model API, telemetry service, or
  non-loopback worker endpoint.
- [ ] Run focused tests for the router/adapters plus the existing tests:
  `python -m pytest tests`.
- [ ] Run `python -m pip check` in each relevant environment and capture its
  exact environment/version inventory.
- [ ] Verify logs contain request IDs and safe error metadata only; inspect for
  image/audio/waveform contents, PHI, tokens, and absolute sensitive paths.
- [ ] Verify artifact retention/cleanup, history behavior, and Git ignore rules.
- [ ] Update `README.md`, setup instructions, troubleshooting, model inventory,
  and known limitations after implementation—not before.
- [ ] Require a human-reviewed release checklist, license review, and
  task-specific validation report before enabling any user-facing classifier.

**Gate 7:** All enabled workflows work offline, pass the focused regression
suite, expose limitations, and retain no unintended test artifacts.

## Definition of done for one model

A model is integrated only when all of the following are true:

1. Source, license, checkpoint, and exact revisions are recorded.
2. Its environment is isolated and reproducible.
3. Health/capability APIs work without implicit downloading.
4. Valid, invalid, oversized, unavailable, timeout, and offline cases are
   tested.
5. The adapter validates all inbound and outbound data.
6. UI labels accurately describe the task and score semantics.
7. The result is traceable to a model/checkpoint/task and is clearly
   experimental.
8. The model's evaluation evidence and limitations are documented.
