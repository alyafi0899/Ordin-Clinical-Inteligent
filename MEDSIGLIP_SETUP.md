# Optional MedSigLIP 448 Docker Worker

MedSigLIP is an image/text encoder. It is not a diagnostic classifier and
its raw similarity scores are not probabilities or disease findings.

The repository includes a real MedSigLIP worker profile and a separate
phase-1 mock profile. Neither profile downloads model weights during image
build or container startup. The real worker refuses to start inference unless
an exact local checkpoint revision is configured.

## Prerequisites

Before provisioning:

- Review and accept the applicable HAI-DEF MedSigLIP terms.
- Confirm the target account and Hugging Face account can access
  `google/medsiglip-448`.
- Record the exact upstream source commit and Hugging Face checkpoint revision.
- Verify Docker Desktop is using Linux containers with WSL2/NVIDIA passthrough
  if CUDA is required.
- Measure RAM, VRAM, free disk, and Docker Desktop resource limits.
- Prepare a permitted, de-identified test image and reviewed text candidates.

The upstream reference commit is
`56b1447e925bb2307a680c1f82d3e34655627208`. The worker itself uses the pinned
Transformers `AutoProcessor`/`AutoModel` implementation in
`docker/medsiglip/model_requirements.txt`; the upstream repository is not cloned
into the image.

## Provision a checkpoint

Do not copy weights into the image or commit them. Place the checkpoint files
in the host directory `data/models/medsiglip` (or set
`MEDSIGLIP_HOST_CHECKPOINT` to another host directory). Compose mounts this
directory read-only into the worker. The directory must contain the files accepted by
`AutoProcessor.from_pretrained(..., local_files_only=True)` and
`AutoModel.from_pretrained(..., local_files_only=True)`.

The provisioned checkpoint on this host is revision
`9cea28a1a1195f665105faa6e8544c112fd960a4`. Its `model.safetensors` file is
3,513,309,984 bytes with SHA-256
`3e1722b8100cca8b87cfe16e42140737aa6d312854e9e6bc24dff6db70e21d72`.
Check a staged copy with:

```powershell
Get-FileHash "data\models\medsiglip\model.safetensors" -Algorithm SHA256
```

Set the exact reviewed checkpoint revision when starting the service:

```powershell
$env:MEDSIGLIP_CHECKPOINT_REVISION = "9cea28a1a1195f665105faa6e8544c112fd960a4"
$env:MEDSIGLIP_DEVICE = "cuda"
docker compose --profile medsiglip up -d --build medsiglip
```

CPU-only operation requires an explicit override:

```powershell
$env:MEDSIGLIP_DEVICE = "cpu"
docker compose --profile medsiglip up -d medsiglip
```

The worker does not silently fall back from CUDA to CPU. If CUDA is selected
and unavailable, or if the checkpoint is missing, the worker reports
`unavailable`.

Do not claim GPU support until Docker Desktop and WSL2/NVIDIA passthrough are
verified on the target machine. Do not assume Docker solves VRAM, RAM, or disk
capacity limits.

## Check readiness

```powershell
Invoke-RestMethod "http://127.0.0.1:8781/health"
Invoke-RestMethod "http://127.0.0.1:8781/v1/capabilities"
```

The service publishes only to `127.0.0.1`. It has one task:
`image_text_similarity`. It accepts PNG, JPEG, or WebP, with bounded dimensions
and no more than 32 candidate strings.

On this host, the real CUDA worker loaded the pinned checkpoint and returned
ranked raw scores for a three-candidate synthetic-image smoke test. This verifies
the local inference path only; it is not an accuracy or clinical evaluation.

## UI use

Set the worker URL only in the current process:

```powershell
$env:ORDIN_MEDSIGLIP_URL = "http://127.0.0.1:8781"
python -m streamlit run app.py
```

Enable the MedSigLIP experimental control, confirm the image is
de-identified, enter one candidate per line, and run the prompt. The UI shows
raw scores separately and instructs the model handoff not to interpret them as
diagnoses or calibrated probabilities.

## Stop and cleanup

```powershell
docker compose stop medsiglip
docker compose rm -f medsiglip
```

To remove the persistent MedSigLIP checkpoint and cache volumes:

```powershell
docker compose down --volumes
```

This project-wide volume deletion also removes volumes for profiled services.
Run it only when deleting all project volumes is intended.
