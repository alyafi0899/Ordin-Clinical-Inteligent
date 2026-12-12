# Path Foundation Docker Worker

Path Foundation produces 384-dimensional embeddings from a 224 x 224 H&E
whole-slide-image patch. It does not perform diagnosis or expose a downstream
classifier.

## Source and prerequisites

- Official source: https://github.com/Google-Health/path-foundation
- Pinned source commit: `8d414244d17b9fd524b834a5abd4db5f28b59ed3`
- Hugging Face checkpoint: `google/path-foundation`
- HAI-DEF terms: https://developers.google.com/health-ai-developer-foundations/terms
- Input: exact 224 x 224 RGB H&E patch
- Output: 384 float32 embedding values

Before startup, review and accept the applicable HAI-DEF terms. Downloading or
using the checkpoint requires the target account to have checkpoint access.
No checkpoint is downloaded during image build or ordinary startup.

## Provision checkpoint

Place the reviewed Keras/SavedModel checkpoint under the persistent Docker
volume. Set the exact checkpoint revision and optional local device mode:

```powershell
$env:PATH_FOUNDATION_CHECKPOINT_REVISION = "b50f2be6f055ea6ea8719f467ab44b38f37e2142"
$env:PATH_FOUNDATION_DEVICE = "cpu"
docker compose --profile path-foundation up -d --build path-foundation
```

The worker attempts to load only `PATH_FOUNDATION_CHECKPOINT_PATH` with
`local_files_only=True` behavior. It reports unavailable if the revision,
checkpoint, or runtime device is missing. It does not silently download or
fall back from a requested GPU.

CPU operation is supported by the TensorFlow serving design only after
checkpoint compatibility and performance are verified. GPU support requires
Docker Desktop/WSL2/NVIDIA passthrough and TensorFlow GPU runtime verification.
Docker does not guarantee VRAM or RAM capacity.

## Verified smoke result

On this target, revision `b50f2be6f055ea6ea8719f467ab44b38f37e2142` loaded
through TensorFlow 2.18.0 in Docker CPU mode. Cropping the official
`Test.png` to 224 x 224 and sending it through `/v1/infer/pathology_embedding`
returned `succeeded`, 384 float32 values, and an opaque artifact ID. This proves
the interface, checkpoint load, preprocessing, serialization, and CPU embedding
path for the smoke patch. It does not prove clinical accuracy or generalization.

## Health and capabilities

```powershell
Invoke-RestMethod "http://127.0.0.1:8785/health"
Invoke-RestMethod "http://127.0.0.1:8785/v1/capabilities"
```

The worker publishes only to `127.0.0.1`. It uses 20 MB request and 48 MB
response limits.

## Ordin UI

```powershell
$env:ORDIN_PATH_FOUNDATION_URL = "http://127.0.0.1:8785"
python -m streamlit run app.py
```

Attach one de-identified H&E pathology image and enable the Path Foundation
embedding control. Ordin applies EXIF orientation, center-crops the image to a
square, and resizes that crop to 224 x 224 with Lanczos interpolation before
sending it to the worker. If the image is not square, content near its edges
may be excluded; small images are upscaled and do not gain detail. This is a
fixed input transform, not magnification-aware patch extraction. Confirm that
the image is suitable for this transform before submitting.

The resulting 384-value embedding is available as a JSON download using its
opaque artifact ID. It is separate from MedGemma's response and is not
interpreted as a diagnosis.

## Safety

The output embedding has no direct diagnosis semantics. No treatment,
classification, grading, biomarker, or tissue-finding head is implemented.
Keep embeddings in the bounded artifact directory and do not place raw vectors
in chat history.

## Shutdown

```powershell
docker compose stop path-foundation
docker compose rm -f path-foundation
```
