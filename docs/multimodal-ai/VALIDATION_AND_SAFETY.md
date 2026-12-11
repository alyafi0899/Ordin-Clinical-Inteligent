# Validation, Privacy, and Operations

## 1. Evidence levels

Keep these distinct in code, UI, and documentation:

1. **Runtime smoke test:** proves the checkpoint loads and produces a
   structurally valid output.
2. **Technical validation:** tests the implementation, preprocessing,
   serialization, geometry, and repeatability.
3. **Task evaluation:** measures performance for a defined population and
   task, using a justified dataset and protocol.
4. **Clinical validation/authorization:** a separate governance process; it is
   not established by the first three levels.

Passing a smoke test is not evidence of clinical accuracy. Do not use
benchmark values from a paper as a guarantee for this deployment.

## 2. Test layers

### Unit tests

- Request/schema validation and version compatibility.
- Modality-specific input validation and preprocessing metadata.
- Response schema, status, error, and artifact-handle validation.
- Router selection/rejection rules.
- Safe error rendering and log redaction.

### Worker integration tests

- Worker startup, readiness, capabilities, inference, shutdown, and restart.
- Model unavailable, checkpoint corrupt, timeout, malformed output, and worker
  crash.
- Size/dimension/duration limits and memory pressure.
- Offline inference after model provisioning.
- Artifact retrieval, integrity, bounds, and cleanup.

### End-to-end tests

- User explicitly selects a task and supported input.
- Router selects only the declared capability.
- Worker returns a validated result.
- UI shows raw output, source metadata, warnings, and artifacts distinctly.
- Optional MedGemma summary accurately preserves limitations and does not
  invent missing information.
- Tool failure prevents a success-shaped response.

Use synthetic media for boundary/shape tests where possible. Use only
appropriately licensed and non-identifiable samples for model behavior tests.
Do not commit clinical samples or generated masks to the repository.

## 3. Task-specific evaluation record

For every classifier or task beyond embedding/similarity smoke tests, create a
reviewed evaluation record containing:

- task definition, intended population, exclusions, and intended use;
- dataset source, license/permissions, de-identification, sample counts, and
  label provenance;
- patient-level splitting and leakage checks;
- preprocessing and missing-data behavior;
- metrics appropriate to the task, uncertainty intervals, threshold selection,
  calibration, and subgroup analysis;
- failure/abstention criteria and known out-of-distribution cases;
- external validation where available;
- reviewer, date, code revision, checkpoint revision, and reproducibility
  instructions.

Do not invent a universal threshold. A qualified reviewer must choose
task-specific acceptance criteria before evaluating results.

## 4. Privacy and data handling

- Keep worker endpoints on `127.0.0.1`. Do not expose them on LAN or public
  interfaces.
- Do not log, print, serialize into telemetry, or include in exceptions:
  prompts containing identifiers, image/audio/waveform bytes, DICOM headers,
  patient IDs, access tokens, or raw embeddings.
- Use opaque request IDs and redact absolute user-data paths.
- Keep artifacts in a dedicated local directory with strict size bounds,
  random IDs, access checks, and documented cleanup/retention.
- Do not persist test artifacts in conversation history by default. If a
  workflow needs retention, define user consent, access controls, retention,
  deletion, and backup behavior before implementation.
- Do not mistake encryption at rest for de-identification or regulatory
  compliance.
- Test offline behavior with network access disabled; do not rely only on
  configuration flags to claim that data stays local.

## 5. Operational safety and failure behavior

- Missing worker: show unavailable state and startup guidance.
- Unsupported modality/task: reject before sending bytes to a worker.
- Invalid or oversized input: show a clear validation error.
- Timeout/OOM/crash: report failure with request ID; do not return empty
  success, stale output, or a guessed result.
- Invalid response or schema mismatch: reject the response and preserve a safe
  diagnostic log.
- GPU contention: queue, serialize, or reject according to a documented policy;
  never let resource exhaustion silently corrupt another result.
- Docker GPU passthrough was verified on the current host with the MedSigLIP
  CUDA image. With MedSigLIP and MedSAM2 loaded, sequential synthetic smoke
  tests observed about 4.3 GiB GPU memory in use. This point-in-time check is
  not a capacity guarantee for larger inputs or concurrent workloads. Verify
  WSL2/NVIDIA passthrough, RAM/VRAM/disk capacity, checkpoint access, and terms
  on every other target. Mock workers are never GPU-ready or clinically
  validated.
- Cancellation: stop waiting and clean temporary artifacts where possible.
- Model update: require a new version record and rerun regression/evaluation
  gates; do not silently replace checkpoint files.

## 6. Required UI disclosures

For every model result, show:

- model/task and checkpoint version when available;
- raw output and its correct semantics;
- input/preprocessing summary;
- warnings, failure, or unsupported status;
- artifact links/previews labeled as generated output;
- the experimental, non-diagnostic nature of the feature.

MedGemma-generated prose must remain visually separate from direct worker
outputs. Do not hide tool warnings behind a fluent summary.

## 7. Offline release checklist

- [ ] Provisioned packages and checkpoints are recorded with versions/hashes.
- [ ] Startup and inference succeed with network disconnected.
- [ ] All service endpoints are loopback-only.
- [ ] No cloud model API, remote telemetry, or automatic fallback is invoked.
- [ ] Logs and artifacts contain no prohibited raw inputs or identifiers.
- [ ] Worker failures are visible and do not produce success-shaped results.
- [ ] User data/artifact cleanup and retention are documented and tested.
- [ ] Existing BiomedParse and MedGemma behavior remains covered by regression
  tests.

These controls reduce engineering risk; they do not establish clinical
suitability, regulatory compliance, or permission to process identifiable
health data.
