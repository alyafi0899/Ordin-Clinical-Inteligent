# Model Runbooks

These runbooks record current worker status and the limits of the checks
performed. A healthy endpoint proves a checkpoint loaded; synthetic smoke
tests do not establish clinical validity or accuracy.

## Shared worker checklist

- Record official source, exact checkpoint revision/hash, license, and access date.
- Pin source and dependency versions.
- Keep weights and caches outside Git and chat-history storage.
- Never download checkpoints during image builds or ordinary startup.
- Publish HTTP only on `127.0.0.1`.
- Expose `/health` and `/v1/capabilities`.
- Reject unsupported media/task combinations before dispatch.
- Return the common versioned envelope.
- Log request IDs and safe operational metadata only.
- Serialize GPU-heavy work or reject when capacity is unavailable.
- Never silently fall back from GPU to CPU.
- Keep 3D MedSAM2 disabled until separately verified.

## MedSigLIP

Source: https://github.com/Google-Health/medsiglip

- Upstream reference commit: `56b1447e925bb2307a680c1f82d3e34655627208`
- Task: `image_text_similarity`
- Checkpoint: `google/medsiglip-448`, revision
  `9cea28a1a1195f665105faa6e8544c112fd960a4`
- `model.safetensors` SHA-256:
  `3e1722b8100cca8b87cfe16e42140737aa6d312854e9e6bc24dff6db70e21d72`
- Return raw similarity scores only.
- Do not describe scores as probabilities or diagnoses.
- Checkpoint access was verified; the operator confirmed HAI-DEF terms were
  accepted. The CUDA worker passed a synthetic three-candidate smoke test.
- CPU inference, offline restart, accuracy, and clinical suitability are not
  verified.

## MedSAM2

Source: https://github.com/bowang-lab/MedSAM2

- Pinned source: `332f30d420f1d1b08e2a79b3ae6a602458808383`
- Checkpoint: `wanglab/MedSAM2`, revision
  `e4a6f35edd7e091619cbc0750f462f1574e23955`
- `MedSAM2_latest.pt` SHA-256:
  `c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060`
- Supported scope: a verified 2D box-prompt path.
- 3D volumes and video remain disabled.
- Artifact masks and previews are unverified outputs.
- The model card restricts weights to research and education. A synthetic CUDA
  box-prompt smoke test returned and retrieved a 256 x 256 mask artifact.
- Mask quality, representative geometry, peak VRAM, and clinical suitability
  are not verified.

## Path Foundation

Source: https://github.com/Google-Health/path-foundation

- Pinned source: `8d414244d17b9fd524b834a5abd4db5f28b59ed3`
- Task: `pathology_embedding`
- Input: exact 224 x 224 H&E pathology patch.
- Output: 384 float32 embedding values stored behind a bounded artifact ID.
- No tumor, grade, biomarker, tissue, quality, or other downstream classifier is enabled.
- The current worker reports ready on CPU with checkpoint revision
  `b50f2be6f055ea6ea8719f467ab44b38f37e2142`; a synthetic patch smoke test
  succeeded.
- The operator confirmed HAI-DEF terms were accepted. Broader accuracy and
  clinical suitability are not verified.

## Current GPU resource observation

MedSigLIP and MedSAM2 were both loaded on the RTX 4060 Laptop GPU. Sequential
synthetic smoke tests observed about 4.3 GiB used and 3.6 GiB free afterward.
This is not a quota or guarantee for larger inputs or other GPU workloads.

## Out of scope

HeAR and ECG-FM are not being integrated in this project.
