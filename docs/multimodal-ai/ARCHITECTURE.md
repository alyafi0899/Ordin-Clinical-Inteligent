# Architecture and Interface Contract

## 1. Current application shape

Today, Ordin is a Windows Streamlit application. `app.py` initializes the
MedGemma LiteRT-LM engine. Its optional BiomedParse path sends one supported
2D image to a Docker/CPU worker at a loopback HTTP endpoint and then presents the
result with the chat context. The current BiomedParse client is a
model-specific adapter; it is not a general model router.

Do not assume the installed LiteRT-LM version exposes a tool-calling API
compatible with the desired workflow. Verify this explicitly. Keep orchestration
in application code unless a supported MedGemma tool-calling interface is
proved by a focused test.

## 2. Proposed local-first topology

```text
Browser
  |
  | 127.0.0.1
  v
Streamlit / Ordin (Windows)
  |-- MedGemma via existing LiteRT-LM integration
  |-- deterministic local tool router
  |      |-- existing BiomedParse adapter -> Docker CPU worker
  |      |-- MedSigLIP worker
  |      |-- MedSAM2 worker
  |      |-- HeAR worker
  |      `-- ECG-FM worker
  `-- bounded local artifact store

Worker ports are exposed only on host loopback; a container listener may bind
to its container interfaces. Each worker owns its model-specific runtime.
```

The router can initially be a small Python module in the Streamlit process that
calls the existing BiomedParse client and new model-specific clients. Use
separate worker processes/environments for incompatible framework stacks.
Introduce a standalone router service only if process isolation, lifecycle
management, or multiple UI clients require it.

### Routing responsibility

The router must:

1. Inspect the declared task and validated input modality.
2. Check the selected model's advertised capability and readiness.
3. Apply input limits and call the model-specific adapter.
4. Validate the response against that adapter's schema.
5. Return the result and artifact references to the UI.
6. Pass a bounded, human-readable summary to MedGemma only when the user has
   selected that workflow and the model has completed successfully.

The router must not infer clinical intent from arbitrary text and silently run
models. During the initial release, prefer explicit UI task selection and
modality checks. If automatic selection is later added, it must be
deterministic, explain its selection, and have a test for every routing rule.

## 3. Service boundaries

Every model adapter should expose the same conceptual operations:

| Operation | Purpose |
|---|---|
| `health` | Report `ready`, `starting`, or `unavailable`, plus a safe reason |
| `capabilities` | Report supported task IDs, input formats, limits, and model metadata |
| `infer` | Run one explicitly named task and return a versioned result |

Suggested loopback API shape for new workers:

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Readiness check; must not trigger model download |
| `GET` | `/v1/capabilities` | Supported tasks and safe runtime metadata |
| `POST` | `/v1/infer/{task}` | One bounded inference request |

The exact transport is an implementation choice. Keep the existing
BiomedParse endpoints working; adapt them rather than renaming or breaking them.
Do not expose a worker on `0.0.0.0`, a LAN interface, or a public tunnel.

### Request envelope

```json
{
  "schema_version": "1.0",
  "request_id": "opaque-random-id",
  "task": "image_text_similarity",
  "input": {
    "media_type": "image/png",
    "data_base64": "..."
  },
  "parameters": {
    "texts": ["example phrase"]
  }
}
```

Use an opaque request ID, not a patient name or identifier. For larger inputs,
the adapter may accept a validated local artifact handle instead of Base64.
Never accept arbitrary file paths from a request.

### Response envelope

```json
{
  "schema_version": "1.0",
  "request_id": "opaque-random-id",
  "status": "succeeded",
  "model": {
    "id": "medsiglip",
    "checkpoint_revision": "recorded-revision",
    "runtime": "recorded-runtime"
  },
  "task": "image_text_similarity",
  "result": {},
  "artifacts": [],
  "warnings": [],
  "timing_ms": 0
}
```

Allowed terminal statuses: `succeeded`, `rejected`, `failed`, `timed_out`,
`unavailable`. Errors must not be encoded as empty successful results. Include
human-readable safe error details and log a request ID for diagnosis; do not log
input contents, audio, image pixels, waveforms, identifiers, or secrets.

### Modality-specific result shapes

The common envelope is shared; `result` remains task-specific:

- **MedSigLIP:** ordered candidate text IDs/labels and raw similarity scores,
  the score semantics, and preprocessing description. Do not call these
  probabilities or diagnoses unless the exact model card and calibration
  establish that interpretation.
- **MedSAM2:** segmentation metadata, image/volume dimensions, spatial
  metadata status, prompt/input description, and artifact references for masks
  and previews. Preserve the source geometry where the format supports it.
- **HeAR:** embedding metadata (dimensions, dtype, model/checkpoint), audio
  preprocessing, and optional downstream task output only when a separately
  validated classifier exists.
- **ECG-FM:** embedding metadata, waveform/lead/sample-rate metadata, and
  optional downstream task output only when its task checkpoint and label
  mapping are documented and validated.

Do not place large embeddings or masks inline in chat history. Store outputs in
a bounded local artifact directory, return an opaque artifact ID, and make the
UI retrieve only artifacts belonging to the current local request/session.
Specify cleanup, maximum size, and retention before enabling artifact
persistence.

## 4. Environment and resource isolation

- Keep the existing Windows UI/MedGemma environment stable.
- Create a separate, reproducible environment for each model family unless a
  tested compatibility matrix proves that sharing is safe.
- Pin upstream repository commits, Python/runtime versions, and model
  checkpoint revisions after smoke tests pass. Record GPU driver and CUDA
  requirements where applicable.
- Do not install model dependencies into `requirements-ui.txt` merely to make
  an isolated worker importable.
- Use a worker supervisor or documented separate terminal startup initially.
  Add automatic lifecycle management only with explicit start, readiness,
  shutdown, and error reporting.
- Serialize GPU-heavy tasks or enforce a documented VRAM budget. MedGemma and a
  segmentation model may compete for the same GPU.
- Do not download checkpoints during application startup. Installation and
  runtime startup are separate steps.

## 5. MedGemma handoff

Initially pass only a concise, schema-validated summary and artifact
descriptions to MedGemma. Keep raw model output available for inspection in the
UI. The prompt/context must state:

- which tool produced the result and its checkpoint revision;
- what the result does and does not mean;
- whether the tool reported warnings or rejected the input;
- that the result is experimental and needs independent review.

MedGemma must not be asked to invent missing values, turn a similarity score
into a diagnosis, or present a mask/embedding as a confirmed finding. A tool
failure must stop that tool's workflow; do not fabricate a successful summary.
