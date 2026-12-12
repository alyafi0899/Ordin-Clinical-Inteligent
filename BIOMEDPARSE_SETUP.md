# Optional BiomedParse Docker Setup

This guide runs Ordin's optional BiomedParse v1 worker in Docker Desktop on
Windows. The Windows Streamlit application calls the worker over a local HTTP
endpoint; the worker uses CPU inference so it does not compete with MedGemma
for GPU memory.

This is an experimental 2D image integration, not a medical device or
diagnostic tool. Do not use its output for diagnosis, triage, treatment, or
patient management. Use de-identified images and independently verify every
output.

## What is included

- `compose.yaml` and `docker/Dockerfile` build the worker without depending on
  files outside this repository.
- The upstream BiomedParse source is checked out at the revision pinned in the
  Dockerfile.
- Model weights and the Hugging Face cache live in persistent Docker volumes;
  neither is stored in this repository or committed to Git.
- The HTTP port is published only on `127.0.0.1`.
- The worker accepts one PNG, JPEG, or WebP image per request. Native DICOM,
  NIfTI, 3D, and video inference are not supported by this integration.

BiomedParse may download its checkpoint and target-distribution data on its
first start. This requires network access and enough local disk space. Read the
upstream source, checkpoint terms, and access conditions before use:
[BiomedParse](https://github.com/microsoft/BiomedParse) and its
[Hugging Face model](https://huggingface.co/microsoft/BiomedParse).

## Requirements

- Windows 10/11 with Docker Desktop using Linux containers.
- Docker Compose v2 (`docker compose`).
- Ordin's Python environment and a configured MedGemma LiteRT-LM model.
- Internet access for the initial image build and model/cache downloads.

CPU inference can be slow. The Compose service defaults to eight CPU threads;
adjust `BIOMEDPARSE_CPU_THREADS` in `compose.yaml` to suit the host.

## Build and start the worker

Open PowerShell in the cloned Ordin repository:

```powershell
docker compose --profile biomedparse build biomedparse
docker compose --profile biomedparse up -d biomedparse
docker compose logs -f biomedparse
```

The first build installs the pinned Python dependencies and can take a while.
The first container start downloads model assets if they are not already
cached. Keep the log command open until the worker reports that it is listening
and its health check becomes healthy.

If Hugging Face requires authenticated access, log in through the worker's
interactive CLI. This stores the token in the persistent local
`biomedparse-huggingface` volume rather than in Compose environment settings:

```powershell
docker compose --profile biomedparse run --rm --no-deps --entrypoint huggingface-cli biomedparse login
docker compose --profile biomedparse up -d --force-recreate biomedparse
```

The Compose configuration leaves Hugging Face token variables unset so the
client can read the cached token from `HF_HOME`. Previously, an empty
`HUGGING_FACE_HUB_TOKEN` environment value could override that token file and
cause an avoidable 401. Never paste a token into chat, source code, or a
committed `.env` file. Revoke any credential that has been disclosed.

If authentication or gated-model access is rejected, the worker stays running
but reports `status: unavailable`; it does not pretend the model is ready or
exit with a dropped connection. Confirm the Hugging Face account has approved
access to `microsoft/BiomedParse` and that the locally cached token belongs to
that account, then recreate the worker using the command above.

Check the worker:

```powershell
Invoke-RestMethod "http://127.0.0.1:8765/health"
Invoke-RestMethod "http://127.0.0.1:8765/v1/capabilities"
```

The health endpoint reports `status: ready` after the model has loaded. The
capabilities endpoint returns the datasets and targets supported by the
installed checkpoint and its detection statistics.

## Run Ordin

In another PowerShell terminal:

```powershell
$env:ORDIN_MODEL_PATH = "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
$env:ORDIN_BIOMEDPARSE_URL = "http://127.0.0.1:8765"
.\.venv-clean\Scripts\python.exe -m streamlit run app.py
```

In the app, enable **Use BiomedParse 2D analysis**, choose a matching dataset,
confirm the image is de-identified, and attach exactly one supported image.
Unsupported prompts, rejected masks, and unavailable worker errors are surfaced
without silently falling back to MedGemma. Remaining masks are still
unverified candidates, not clinical evidence.

## Stop, update, and remove

Stop the service while keeping its cached model data:

```powershell
docker compose stop biomedparse
```

Rebuild after changing the worker or Docker configuration:

```powershell
docker compose --profile biomedparse up -d --build --force-recreate biomedparse
```

To delete the model checkpoint and Hugging Face cache as well as stop the
service, remove its named volumes explicitly:

```powershell
docker compose down --volumes
```

This removes this Compose project's model and Hugging Face cache volumes.

## Troubleshooting

- **Docker cannot build:** Check Docker Desktop is running with Linux
  containers enabled and that the host can access GitHub and Python package
  indexes.
- **Hugging Face returns 401/403:** Review the model's access terms, request
  access if required, run the interactive login command above, and recreate
  the worker. Check `/health` and `/v1/capabilities` for the actionable
  unavailable status.
- **Worker is unhealthy or still starting:** Run
  `docker compose logs --tail 200 biomedparse`; initial model setup may take
  several minutes and require additional disk space.
- **Ordin cannot connect:** Confirm the container is healthy and the URL is
  `http://127.0.0.1:8765`. The service is intentionally not exposed to the LAN.
- **Need a different upstream revision:** Update `BIOMEDPARSE_REVISION` in
  `docker/Dockerfile` to a reviewed commit, then rebuild. Keep the dependency
  and model compatibility under test when changing revisions.
