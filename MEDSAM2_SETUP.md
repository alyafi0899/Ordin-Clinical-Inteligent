# MedSAM2 2D Docker Worker

Ordin adapts the pinned upstream NPZ video predictor to one 2D image frame with
a box prompt. Users mark an area on the image canvas; MedSAM2 outlines only that
selected area. This is experimental single-frame segmentation, not upstream
clinical validation.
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

The worker is unavailable until the following are true:

- The reviewed Hugging Face checkpoint revision is used (the Compose default)
- `MedSAM2_latest.pt` staged under `data/models/medsam2`
- `MEDSAM2_2D_ENABLED=true` (the Compose default)

The worker does not download checkpoints during startup or image builds.
The default profile explicitly selects CPU and does not request GPU access:

```powershell
docker compose --profile medsam2 up -d --build medsam2
```

The optional GPU profile selects CUDA explicitly and shares the same port, so
stop the CPU worker first. It does not silently fall back to CPU:

```powershell
docker compose stop medsam2
docker compose --profile medsam2-gpu up -d medsam2-gpu
```

The 2D model uses the upstream `sam2.1_hiera_t512.yaml` predictor with one
resized frame. A small synthetic 224 x 224 CPU smoke test completed in about
0.3 seconds; this does not characterize larger inputs or mask quality. The 3D
and video entry points remain disabled until end-to-end memory behavior is
verified. Do not run this GPU profile alongside other GPU-heavy workers on
this host without confirming available capacity.

## Request contract

- One PNG, JPEG, or WebP image.
- Maximum 20 MB encoded request.
- Maximum 8192 pixels per side and 16 megapixels.
- One user-selected box prompt. A freehand mark is converted to its bounding box.
- Coordinates are image pixels, top-left origin.
- The UI maps the selected canvas area to source-image pixel coordinates.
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

On this host, the real CPU worker loaded the pinned checkpoint and returned a
2D mask artifact with the original dimensions for a synthetic box-prompt smoke
test. This confirms request, inference, and artifact retrieval plumbing; it is
not a mask-quality or clinical evaluation. Upstream's optional small-hole
post-processing may log an ABI warning and be skipped; inference still returns
a candidate mask, but its quality is not verified.

## UI use

Set the loopback URL and start Ordin:

```powershell
$env:ORDIN_MEDSAM2_URL = "http://127.0.0.1:8782"
python -m streamlit run app.py
```

From the composer's plus menu, attach one image and choose **Select an area for
MedGemma to explain**. Draw a box or freehand mark. Optionally choose **Outline
selected area (MedSAM2)**; confirm the image is de-identified when prompted.
MedSAM2 returns an unverified candidate outline for that user-selected area.
The UI displays and can download it; chat history retains the selection and
mask so they remain available after reruns and when reopening the conversation.

## Shutdown

```powershell
docker compose stop medsam2 medsam2-gpu
docker compose rm -f medsam2 medsam2-gpu
```
