# Optional MedSigLIP 448 Docker Worker

MedSigLIP is an image/text encoder. It is not a diagnostic classifier and
its raw similarity scores are not probabilities or disease findings.

The repository includes a real MedSigLIP worker profile and a separate
phase-1 mock profile. Neither profile downloads model weights during image
build or container startup. The real worker uses the pinned checkpoint
revision by default and requires the staged local checkpoint.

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

The default `medsiglip` profile runs on CPU to leave GPU memory available for
MedGemma:

```powershell
docker compose --profile medsiglip up -d medsiglip
```

For an explicitly GPU-accelerated run, stop the CPU service first, then use
the separate GPU profile. Both profiles publish port 8781, so do not run them
at the same time:

```powershell
docker compose stop medsiglip
docker compose --profile medsiglip-gpu up -d medsiglip-gpu
```

The GPU profile selects CUDA explicitly and does not silently fall back to
CPU. The CPU profile selects CPU explicitly. If the checkpoint is missing,
the worker reports `unavailable`.

On this host, CPU inference for two candidates on a small synthetic image
completed in about 20 seconds. This is one timing sample, not a benchmark or
quality evaluation. Docker does not provide a VRAM quota.

## Check readiness

```powershell
Invoke-RestMethod "http://127.0.0.1:8781/health"
Invoke-RestMethod "http://127.0.0.1:8781/v1/capabilities"
```

The service publishes only to `127.0.0.1`. It has one task:
`image_text_similarity`. It accepts PNG, JPEG, or WebP, with bounded dimensions
and no more than 32 candidate strings.

On this host, both the CUDA profile and CPU profile loaded the pinned
checkpoint and returned ranked raw scores for synthetic-image smoke tests.
The GPU profile uses substantial VRAM alongside MedGemma; prefer the CPU
profile for normal use on this 8 GB GPU. These checks do not establish accuracy
or clinical suitability.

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
docker compose stop medsiglip medsiglip-gpu
docker compose rm -f medsiglip medsiglip-gpu
```

To remove the persistent MedSigLIP checkpoint and cache volumes:

```powershell
docker compose down --volumes
```

This project-wide volume deletion also removes volumes for profiled services.
Run it only when deleting all project volumes is intended.
