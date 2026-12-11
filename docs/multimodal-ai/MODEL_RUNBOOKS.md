# Model-Specific Runbooks

These are implementation checklists, not copy/paste installation recipes.
Upstream dependencies and checkpoint access can change. At implementation time,
follow the linked official source, pin a tested revision, and record exact
commands in the environment-specific setup guide. Never install a model
environment into the Windows UI environment just for convenience.

## Shared worker checklist

For each model:

1. Record official source, checkpoint ID/revision, license, and access date.
2. Pin the source commit and runtime dependencies after testing.
3. Keep weights and caches outside Git and outside chat-history storage.
4. Start workers only after explicit provisioning; do not download on startup.
5. Bind HTTP only to `127.0.0.1`, or bind inside a container while publishing
   the host port only on `127.0.0.1`; disable proxy use for loopback calls.
6. Expose `/health` and `/v1/capabilities`.
7. Validate MIME/content, payload length, dimensions/sequence length, task,
   parameters, and response size.
8. Return the shared envelope from [ARCHITECTURE.md](ARCHITECTURE.md).
9. Log request IDs and safe operational metadata only.
10. Test shutdown/restart and offline operation after provisioning.

## MedSigLIP — image/text similarity

**Official starting point:** [Google-Health/medsiglip](https://github.com/Google-Health/medsiglip)

### Intended first task

Rank a user-provided, bounded list of text candidates against one supported
image using the official MedSigLIP preprocessing and similarity method. This is
an image/text similarity task, not a diagnosis or open-ended report generator.

### Implement

- Verify the specific model variant/checkpoint and its terms; do not assume the
  repository name uniquely identifies an approved checkpoint.
- Use the upstream processor/model API as documented at the pinned revision.
- Validate decoded image type, pixel count, dimensions, and number/length of
  candidate strings.
- Return candidate IDs, original text, raw score, rank, preprocessing, model
  revision, and score semantics.
- Keep the raw score visible. Do not convert it to a probability or clinical
  confidence.
- Record inference device, dtype, latency, and memory.

### Smoke and negative tests

- One supported image plus at least two candidates produces finite scores and
  stable output structure.
- Reordering candidates reorders output consistently while preserving
  candidate-to-score association.
- Reject invalid image bytes, unsupported formats, oversized images, empty
  candidate lists, excessive prompt count, non-text prompts, and missing
  checkpoint.
- Restart and repeat with network disabled.

### UI wording

Use "image/text similarity" or equivalent. Do not label the top candidate as
the finding, diagnosis, or probability of disease.

## MedSAM2 — prompted image/video/volume segmentation

**Official starting point:** [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2)

### Intended first task

Begin with the narrowest upstream-supported 2D task, if the pinned upstream
revision supports it. Treat 3D and video as separate later capabilities; do not
enable them merely because the project describes them.

### Implement

- Verify environment, GPU/CUDA, checkpoint, license, and exact supported
  inference entry point from the pinned repository revision.
- Define the accepted prompt type and coordinate system for the first task.
- Validate image dimensions and pixel count before model inference.
- Return masks and overlays as artifacts, not huge inline JSON/Base64 responses.
- Store artifact dimensions, dtype, labels, generation time, and source
  geometry. Label any preview as model-generated and unverified.
- For any future 3D format, preserve and test spacing, orientation, affine,
  origin, axis order, and label semantics. Define accepted native formats before
  coding.
- Measure peak VRAM and wall-clock time; set safe concurrency and timeout
  limits.

### Smoke and negative tests

- Validate shape and geometry on a controlled synthetic image/volume with a
  known prompt.
- Test empty output, full-field output, malformed prompt, invalid coordinates,
  unsupported shape, missing metadata, OOM, timeout, and corrupted artifact.
- Confirm saved artifact can be reloaded and its geometry agrees with the
  input; do not verify only the overlay's visual appearance.
- Run a MedGemma workload concurrently and verify the chosen resource policy
  (queue, reject, or serialize) behaves as documented.

### UI wording

Call outputs "candidate segmentation" or "unverified mask". Do not imply that
the segmented anatomy/pathology is correct.

## HeAR — audio embeddings

**Official starting point:** [Google-Health/hear](https://github.com/Google-Health/hear)

### Intended first task

Extract an audio representation/embedding only. Do not expose a health
classification or symptom interpretation unless a separately sourced and
validated downstream head is added in a later project phase.

### Implement

- Verify the released checkpoint, supported task, audio duration, sample rate,
  channel count, codec, preprocessing, runtime, license, and download path from
  upstream materials.
- Keep decoding and embedding in the isolated worker environment.
- Validate container/codec, decoded sample count, finite values, duration, and
  channel handling. Resample only if the official preprocessing requires it,
  and report the operation.
- Return embedding dimension/dtype and preprocessing/model metadata. Store the
  vector as a bounded local artifact when necessary.
- Minimize audio retention and never put clips or sample data in logs/history
  without an explicit, reviewed requirement.

### Smoke and negative tests

- A permitted test clip produces a finite embedding of the expected shape.
- Test silent, clipped, too-short, too-long, corrupt, unsupported-codec, and
  wrong-sample-rate inputs.
- Verify no hidden network access after provisioning.

### Downstream classifier gate

Before adding a classifier, specify the clinical/research task, intended
population, label provenance, patient-level train/validation/test split,
external validation, operating threshold, calibration, subgroup analysis,
failure/abstention behavior, and governance approval. Embeddings alone are not
classification outputs.

## ECG-FM — ECG embeddings

**Official starting point:** [bowang-lab/ecg-fm](https://github.com/bowang-lab/ecg-fm)
and [fairseq-signals](https://github.com/Jwoo5/fairseq-signals)

### Intended first task

Extract an ECG representation using the official checkpoint and preprocessing.
Treat each ECG classifier as a separate task requiring its own model head,
label semantics, and validation.

### Implement

- Verify the official checkpoint, source commit, license, Python/PyTorch/CUDA
  compatibility, preprocessing, task heads, and exact input conventions.
- Record lead names/order, sample rate, units, duration, value scaling,
  channel order, and missing-lead behavior.
- Reject missing/extra leads, non-finite values, invalid sample rate, empty or
  excessive sequences, and unsupported units. Never silently infer lead order,
  fill missing leads, or resample.
- Return embedding shape/dtype plus waveform metadata and preprocessing
  description. Keep the raw waveform out of logs and chat history.
- Test the inference environment in isolation because older fairseq-based
  dependencies may constrain supported Python/PyTorch versions.

### Smoke and negative tests

- Use a synthetic waveform only for interface and shape tests; use a
  legally-permitted sample for model behavior smoke testing.
- Validate output shape, finite values, lead order, and reproducibility within
  the documented runtime tolerance.
- Test wrong lead count/order, wrong units, invalid frequency, NaN/Inf, short
  sequence, timeout, missing checkpoint, and offline restart.

### Downstream classifier gate

Document and validate a specific output task separately. Use patient-level
splits to prevent ECGs from the same person crossing evaluation partitions.
Record label mapping, cohort provenance, prevalence, thresholds, calibration,
external validation, subgroup performance, and abstention policy before UI
exposure.
