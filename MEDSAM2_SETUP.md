# MedSAM2 2D Docker Worker

Ordin adapts the pinned upstream NPZ video predictor to one 2D image frame with
a box prompt. The UI supplies a box spanning the full image, so users do not
enter pixel coordinates; it does not select or detect a region for them. This
is experimental single-frame segmentation, not upstream clinical validation.
3D volumes, video, and native DICOM/NIfTI remain disabled.

## Prerequisites

Before enabling 2D inference, verify:

- The exact upstream source commit and MedSAM2 checkpoint revision.
- The checkpoint's research-and-education-only usage terms.
- The one-frame 2D adapter and mask geometry against a permitted test image.
- Prompt semantics and mask geometry for a PNG/JPEG/WebP image.
- Docker Desktop/WSL2/NVIDIA passthrough.
- RAM, VRAM, disk capacity, and peak end-to-end memory behavior.
- A permitted, de-identified 2D smoke-test image.

The source is pinned to commit
`332f30d420f1d1b08e2a79b3ae6a602458808383`; the checkpoint repository
`wanglab/MedSAM2` is pinned to revision
`e4a6f35edd7e091619cbc0750f462f1574e23955`. Its model card states that weights
are for research and education only. Do not use the weights or output for
clinical decisions or patient care.

The checkpoint staged on this host has SHA-256
`c92743b99f00d078bf32a3afcc38aaa9faf1c1692dffe3eaa7a90938c1991060`.
Verify a staged copy with:

```powershell
Get-FileHash "data\models\medsam2\MedSAM2_latest.pt" -Algorithm SHA256
```

## Safe defaults

The worker is unavailable until all of the following are set:

- `MEDSAM2_CHECKPOINT_REVISION` to the reviewed Hugging Face revision
- `MEDSAM2_2D_ENABLED=true`
- `MEDSAM2_DEVICE=cuda` or an explicitly tested CPU configuration
- `MedSAM2_latest.pt` staged under `data/models/medsam2`

The worker does not download checkpoints during startup or image builds.

```powershell
$env:MEDSAM2_CHECKPOINT_REVISION = "e4a6f35edd7e091619cbc0750f462f1574e23955"
$env:MEDSAM2_2D_ENABLED = "true"
$env:MEDSAM2_DEVICE = "cuda"
docker compose --profile medsam2 up -d --build medsam2
```

CUDA selection does not silently fall back to CPU. If CUDA is unavailable,
startup reports unavailable. The 2D model uses the upstream
`sam2.1_hiera_t512.yaml` predictor with one resized frame. CPU operation is not
performance-validated. The 3D and video entry points remain disabled until
end-to-end memory behavior is verified.

## Request contract

- One PNG, JPEG, or WebP image.
- Maximum 20 MB encoded request.
- Maximum 8192 pixels per side and 16 megapixels.
- One box prompt.
- Coordinates are image pixels, top-left origin.
- The UI automatically supplies a box spanning the full image.
- One frame resized to 512 x 512 for inference; the returned mask is mapped
  back to the original image dimensions.
- 3D and native volume formats are rejected.

## Readiness

```powershell
Invoke-RestMethod "http://127.0.0.1:8782/health"
Invoke-RestMethod "http://127.0.0.1:8782/v1/capabilities"
```

If the 2D implementation flag is false, the worker reports unavailable and
the `/v1/infer/2d_segmentation` endpoint returns no success-shaped result.

On this host, the real CUDA worker loaded the pinned checkpoint and returned a
2D mask artifact with the original dimensions for a synthetic box-prompt smoke
test. This confirms request, inference, and artifact retrieval plumbing; it is
not a mask-quality or clinical evaluation.

## UI use

Set the loopback URL and start Ordin:

```powershell
$env:ORDIN_MEDSAM2_URL = "http://127.0.0.1:8782"
python -m streamlit run app.py
```

Choose **Create a 2D mask** from the composer's plus menu and confirm the image
is de-identified when prompted. Ordin uses the full image as the box; no
coordinates or region selection are required. The mask is an unverified
candidate retained through an opaque artifact ID. The UI displays and can
download it; it is not inserted into the MedGemma prompt or chat history.

## Shutdown

```powershell
docker compose stop medsam2
docker compose rm -f medsam2
```
