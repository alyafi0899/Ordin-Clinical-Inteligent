# Ordin Multimodal Model Integration

This documentation package is the implementation blueprint for adding
MedSigLIP, MedSAM2, HeAR, and ECG-FM to Ordin alongside MedGemma and the
existing BiomedParse integration.

It describes a staged, local-first research prototype. It is not evidence that
the models are installed, validated, clinically safe, or ready for patient
care. Nothing in this plan makes Ordin a medical device.

## Read in this order

1. [Architecture and interface contract](ARCHITECTURE.md)
2. [Atomic implementation plan and acceptance gates](IMPLEMENTATION_PLAN.md)
3. [Model-specific runbooks](MODEL_RUNBOOKS.md)
4. [Validation, privacy, and operations](VALIDATION_AND_SAFETY.md)

## Repository baseline

- `app.py` is the Windows Streamlit UI and directly initializes the
  MedGemma LiteRT-LM engine.
- `biomedparse_client.py` calls a separate loopback HTTP service.
- `biomedparse_worker.py` runs the existing BiomedParse v1 inference worker in
  Docker with CPU inference.
- `BIOMEDPARSE_SETUP.md` documents Docker setup and the integration's current
  2D image limits.
- `MEDGEMMA_OFFLINE_SETUP.md` documents the current MedGemma runtime and
  offline setup.
- `tests/` contains the existing focused Python tests.

The new integrations should extend this boundary rather than merge all model
dependencies into Ordin's UI environment. Preserve the existing BiomedParse
path until a separately tested migration is approved.

## Target outcome

- Keep MedGemma as the user-facing language model.
- Run modality-specific models as local tools with explicit capabilities.
- Route inputs only to models that declare support for the requested task.
- Return validated, versioned, modality-aware JSON and references to local
  artifacts.
- Keep inference offline after setup, with no silent cloud fallback.
- Make unsupported inputs, missing models, and inference errors visible.
- Treat all outputs as experimental and require independent human review.

## Non-goals for the first implementation

- Diagnosing, triaging, recommending treatment, or managing patients.
- Training or fine-tuning any model.
- Automatically combining model scores into a clinical conclusion.
- Replacing BiomedParse or changing the MedGemma runtime before a compatibility
  test proves it is necessary.
- Accepting native DICOM/3D data in the UI until the volume-preservation,
  privacy, storage, and evaluation requirements in the runbook are met.

## Status

This is a plan, not an implementation tracker. The checkboxes in the plan are
intentionally unchecked. Record completed work only after the acceptance
evidence is produced and reviewed.

## Official starting points

Use the upstream project and model documentation as the source of truth for
checkpoint access, supported APIs, dependency versions, terms, and intended
use. Verify the exact checkpoint/revision before downloading it.

- [Google Health MedSigLIP repository](https://github.com/Google-Health/medsiglip)
- [MedSAM2 repository](https://github.com/bowang-lab/MedSAM2)
- [Google Health HeAR repository](https://github.com/Google-Health/hear)
- [ECG-FM repository](https://github.com/bowang-lab/ecg-fm)
- [fairseq-signals repository](https://github.com/Jwoo5/fairseq-signals)
- [MedGemma setup in this repository](../../MEDGEMMA_OFFLINE_SETUP.md)
- [Existing BiomedParse setup in this repository](../../BIOMEDPARSE_SETUP.md)

Upstream URLs, model cards, gated access, license terms, and command examples
can change. Review them at implementation time; do not treat a repository URL
as evidence that a particular checkpoint is accessible or suitable.
