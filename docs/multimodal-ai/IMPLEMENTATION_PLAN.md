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

- [x] Create a versioned JSON Schema for the common request envelope.
- [x] Create a versioned JSON Schema for the common response envelope and
  enumerate terminal statuses.
- [x] Define the first task IDs and modality-specific result schemas without
  claiming unsupported outputs.
- [x] Define request size, response size, image dimensions, audio duration,
  waveform length, timeout, concurrency, and artifact-retention limits.
- [x] Define a safe artifact ID/path convention; reject traversal, arbitrary
  paths, unknown IDs, and files outside the configured artifact root.
- [x] Implement a model capability record: model ID, checkpoint revision,
  runtime, task IDs, supported formats, input limits, and license reference.
- [x] Implement deterministic routing for explicit UI selections; reject
  unsupported task/modality combinations before dispatch.
- [x] Add fake/mock workers for success, malformed JSON, unsupported input,
  timeout, unavailable service, oversized response, and inference failure.
- [x] Test that failed or rejected workers never return success-shaped data and
  that failure messages are visible to the caller.
- [x] Document worker startup/shutdown and readiness without changing the
  current BiomedParse interface.

**Gate 1:** Contract validation and mock-router tests pass; no model packages
are required in the UI environment.

## Phase 2 — MedSigLIP image/text similarity

- [x] Verify the official checkpoint, license, model card, input format,
  preprocessing, embedding API, and expected score semantics.
- [x] Pin the upstream source revision and create an isolated inference
  environment; record reproducible setup commands and package versions.
- [x] Download the checkpoint explicitly; record its revision/hash and keep it
  outside the repository.
- [x] Implement worker readiness and capability reporting without downloading
  weights on startup.
- [x] Implement image decode/format checks, dimension/pixel limits, safe
  preprocessing, prompt-count/length limits, and deterministic request
  validation.
- [x] Implement image/text embedding inference and similarity calculation
  according to the official implementation; do not invent a probability
  interpretation.
- [x] Run a synthetic image with three text candidates and confirm ranked raw
  similarity output; this is an interface smoke test, not an evaluation.
- [x] Verify CUDA availability in the real image and complete a real CUDA
  inference request on the target machine.
- [ ] Test malformed image, unsupported encoding, oversized image, empty prompt,
  duplicate prompt, unavailable checkpoint, CPU behavior, and offline restart.
- [x] Connect the model-specific client to the router and UI with explicit
  **image/text similarity** selection and a visible experimental-result label.
- [x] Add a test proving similarity results are not described as diagnosis or
  calibrated probabilities.

**Gate 2:** Local, offline smoke test succeeds from the UI; schema and negative
tests pass; no content leaves the machine. The live client smoke test passed,
but a browser UI walkthrough and offline restart have not been verified.

## Phase 3 — MedSAM2 segmentation

- [x] Verify the pinned MedSAM2 source, checkpoint terms, supported image
  types, and one-box prompt contract.
- [x] Create a separate pinned environment; do not modify the existing
  BiomedParse or MedGemma dependencies to satisfy it.
- [x] Record the pinned environment, source commit, checkpoint revision, and
  checkpoint SHA-256.
- [x] Run the narrow one-frame 2D path on a synthetic, non-identifiable image;
  defer 3D until real geometry and memory behavior are validated.
- [x] Implement strict input validation. For any future volume input, specify
  spacing, orientation, axis order, affine/header handling, dimensions, and
  accepted file formats before enabling it.
- [ ] Emit the mask as a local artifact with dimensions, dtype, label semantics,
  source geometry, and checksum; never silently resize or discard geometry.
- [ ] Implement overlay previews as derived artifacts, clearly labeled as
  model-generated and unverified.
- [ ] Test empty masks, all-foreground masks, prompt mismatch, invalid metadata,
  out-of-memory, timeout, response size limit, and artifact cleanup.
- [ ] Measure peak VRAM and runtime for the chosen supported input sizes.
- [x] Add the adapter and explicit segmentation controls to the UI; require a
  user-confirmed task/prompt and show the original image with the mask.
- [x] Keep the mask separate from MedGemma's response and chat context; no
  pixel-level interpretation is handed off.

**Gate 3:** Spatially correct output and failure cases are demonstrated on
representative documented inputs; 3D remains disabled unless separately gated.
This gate is not passed: synthetic smoke tests do not establish spatial
accuracy, peak memory, or clinical utility.

## Phase 4 — Path Foundation embeddings

- [x] Pin the official Path Foundation source revision and create a separate
  TensorFlow/Keras Docker worker.
- [x] Define exact 224 x 224 H&E patch input, 384-dimensional float32 output,
  local artifact references, and no downstream classifier.
- [x] Verify the exact Hugging Face checkpoint revision/hash.
- [x] Record HAI-DEF terms as accepted by the target operator.
- [x] Provision the checkpoint explicitly outside Git and verify local-only load.
- [x] Run valid and wrong-size interface tests; [ ] run full malformed,
  unavailable, timeout, and offline tests.
- [ ] Record checkpoint revision, runtime, CPU/GPU behavior, memory, and latency.
- [ ] Add no diagnostic head until a separate task, validation, and approval gate.

**Gate 4:** Embedding extraction is reproducible and H&E patch assumptions are
visible; no tissue diagnosis or downstream classifier is exposed.

## HeAR and ECG-FM

HeAR and ECG-FM integration are explicitly out of scope for this project and
are not implemented or enabled.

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
