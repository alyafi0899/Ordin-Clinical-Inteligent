# Ordin Clinical Chat

**Ordin Clinical Chat** is an open-source Streamlit interface for running
MedGemma LiteRT-LM locally on Windows. One chat workspace handles clinical
questions, medical images, and document attachments.

After the model and dependencies are downloaded, inference can run locally
without a cloud model API.

> [!WARNING]
> This is experimental software, not a medical device or a substitute for
> professional healthcare judgment. Verify every output independently. Do not
> use it for diagnosis, triage, treatment decisions, or patient management
> without qualified clinical supervision.

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [System Requirements](#system-requirements)
- [Recommended Hardware](#recommended-hardware)
- [1. Download the Project](#1-download-the-project)
- [2. Create the Python Environment](#2-create-the-python-environment)
- [3. Install Hugging Face and LiteRT-LM](#3-install-hugging-face-and-litert-lm)
- [4. Accept the MedGemma License](#4-accept-the-medgemma-license)
- [5. Download the MedGemma Model](#5-download-the-medgemma-model)
- [6. Configure the Model Path](#6-configure-the-model-path)
- [7. Run the Interface](#7-run-the-interface)
- [8. Run the Local API](#8-run-the-local-api)
- [9. Use the Interface](#9-use-the-interface)
- [10. Run Completely Offline](#10-run-completely-offline)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [Licensing, Privacy, and Safety](#licensing-privacy-and-safety)

## Features

- Local clinical text chat with streaming responses.
- PNG, JPG/JPEG, and WebP image attachments, plus PDF, DOCX, TXT, and Markdown
  documents. Attach up to five files per message (20 MB each, 40 MB total).
- PDF, DOCX, TXT, and Markdown text is extracted locally. Scanned PDFs that
  require OCR are not supported.
- A single composer automatically handles text, images, and documents; use the
  **+** button at the left of the chat input to attach files.
- Persistent conversation history encrypted with Windows DPAPI for the current
  Windows user, including uploaded attachments.
- GPU inference through LiteRT-LM.
- Optional experimental BiomedParse v1 CPU 2D analysis (Docker) across the
  worker's
  supported CT, MRI, X-ray, pathology, ultrasound, endoscopy, dermoscopy,
  fundus, and OCT datasets. Outputs are experimental and not diagnoses.
- The multimodal contract/router and mock Docker profiles remain available for
  isolated tests. Real MedSigLIP, MedSAM2 2D, and Path Foundation workers run in
  separate optional Docker profiles. Mock profiles do not perform inference.
- Streamlit server bound to `127.0.0.1`.
- No external model API required after setup.

## How It Works

```text
Browser
  |
  | Local HTTP
  v
Streamlit Interface (app.py) ------ LiteRT-LM ------> MedGemma .litertlm
          |                                             |
          | optional loopback request                   v
          v                                          Local GPU
BiomedParse v1 2D worker (Docker CPU)
          |
          v
Dataset-aware masks and detection statistics
```

The interface requires a `.litertlm` model file. Standard Hugging Face
`.safetensors`, `.gguf`, or Transformers model files cannot be opened directly
by the current `app.py` without changing the runtime implementation.

## System Requirements

- Windows 10 or Windows 11
- Python 3.10 or newer
- A LiteRT-LM-compatible GPU and driver
- Hugging Face account for gated model access
- SSD or NVMe storage
- Internet access for login and the initial model download

The project was tested with:

| Component | Version |
|---|---:|
| LiteRT-LM | 0.20.1 |
| Streamlit | 1.68.0 |
| Python | 3.10+ |

## Recommended Hardware

These values are estimates for quantized MedGemma 2 E4B LiteRT-LM inference.
They do not guarantee GPU or runtime compatibility.

| Level | CPU | RAM | GPU VRAM | Free Storage |
|---|---|---|---|---|
| Minimum testing | 6-core modern CPU | 16 GB | 8 GB | 20 GB SSD |
| Recommended | 8-core modern CPU | 32 GB | 12-16 GB | 30 GB NVMe |
| Intensive use | 8-core or better | 64 GB | 24 GB or more | 50 GB NVMe |

For limited budgets, prioritize GPU VRAM first, followed by SSD/NVMe speed,
system RAM, and CPU core count.

VRAM availability alone does not guarantee support. LiteRT-LM, the GPU backend,
driver, runtime, and operating system must all be compatible.

## 1. Download the Project

Clone the repository:

```powershell
git clone https://github.com/alyafi0899/Ordin-Clinical-Inteligent.git
cd Ordin-Clinical-Inteligent
```

Alternatively, download the repository as a ZIP file, extract it, and open
PowerShell or VS Code in the extracted folder.

Generic example project path:

```text
D:\Projects\OrdinClinicalChat
```

## 2. Create the Python Environment

Open PowerShell in the project directory:

```powershell
cd "D:\Projects\OrdinClinicalChat"
python -m venv .venv
```

If PowerShell blocks the activation script:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Activate the environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

The prompt should begin with `(.venv)`.

Upgrade pip and install the interface dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements-ui.txt
```

Verify the Python dependencies:

```powershell
python -m pip check
```

## 3. Install Hugging Face and LiteRT-LM

Install the Hugging Face CLI and LiteRT-LM:

```powershell
pip install -U huggingface_hub litert-lm
```

Verify both commands:

```powershell
hf --help
litert-lm --help
```

LiteRT-LM provides these important commands:

```text
litert-lm import
litert-lm list
litert-lm describe
litert-lm run
litert-lm benchmark
litert-lm serve
```

## 4. Accept the MedGemma License

MedGemma 2 E4B LiteRT-LM is a gated Hugging Face repository. Before downloading,
review and accept the applicable Health AI Developer Foundations terms.

### Model Links

- **LiteRT-LM model:** https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
- **Repository API metadata:** https://huggingface.co/api/models/litert-community/medgemma-2-e4b-it-litert-lm
- **Main MedGemma model card:** https://huggingface.co/google/medgemma-2-E4B-it
- **Terms of use:** https://developers.google.com/health-ai-developer-foundations/terms
- **Prohibited use policy:** https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy

### Log in to Hugging Face

Run:

```powershell
hf auth login
```

Select **Log in with browser**, open the displayed URL, sign in to Hugging
Face, and enter the device code if requested.

Confirm the active account:

```powershell
hf auth whoami
```

### Accept Repository Access

1. Open the LiteRT-LM model page.
2. Confirm that you are logged in with the account used in the terminal.
3. Read the Health AI Developer Foundations Terms of Use.
4. Select **Acknowledge license** or **Agree and access repository**.
5. Wait until repository access is granted.

HTTP 401 may occur if:

- License approval is missing.
- The terminal and repository accounts differ.
- The login or token has expired.
- The token does not have the required access.

Never place an access token in source code, screenshots, README files, issues,
or Git commits.

## 5. Download the MedGemma Model

### Option A: Download a File Directly

This example downloads the model into a generic local directory:

```powershell
hf download `
  litert-community/medgemma-2-e4b-it-litert-lm `
  medgemma-2-e4b-it.litertlm `
  --local-dir "D:\Models\MedGemma"
```

Find the downloaded file:

```powershell
Get-ChildItem "D:\Models\MedGemma" -Filter "*.litertlm" -Recurse
```

Expected example path:

```text
D:\Models\MedGemma\medgemma-2-e4b-it.litertlm
```

### Option B: Import through LiteRT-LM

Load the active Hugging Face login token into the current process:

```powershell
$env:HF_TOKEN = (hf auth token)
```

Import the repository model:

```powershell
litert-lm import `
  --from-huggingface-repo litert-community/medgemma-2-e4b-it-litert-lm `
  medgemma-2-e4b-it.litertlm `
  medgemma-2-e4b
```

Inspect and test the imported model:

```powershell
litert-lm list
litert-lm describe medgemma-2-e4b
litert-lm run medgemma-2-e4b --prompt "Explain sensitivity and specificity."
litert-lm benchmark medgemma-2-e4b
```

Do not expose the token in terminal recordings or documentation.

## 6. Configure the Model Path

Set `ORDIN_MODEL_PATH` to the full `.litertlm` file path before starting
Streamlit:

```powershell
$env:ORDIN_MODEL_PATH = "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
```

To persist the variable for the current Windows user:

```powershell
[Environment]::SetEnvironmentVariable(
  "ORDIN_MODEL_PATH",
  "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm",
  "User"
)
```

Close and reopen PowerShell after setting a persistent variable.

To verify the path:

```powershell
Test-Path $env:ORDIN_MODEL_PATH
```

A valid file path should return `True`.

If `ORDIN_MODEL_PATH` is not set, the interface looks for:

```text
models\medgemma-2-e4b-it.litertlm
```

`ORDIN_MODEL_PATH` must point to a model file, not a folder.

## 7. Run the Interface

Activate the virtual environment and start Streamlit:

```powershell
cd "D:\Projects\OrdinClinicalChat"
.\.venv\Scripts\Activate.ps1
$env:ORDIN_MODEL_PATH = "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
python -m streamlit run app.py
```

Open:

```text
http://127.0.0.1:8501
```

After initialization, enter a prompt or attach files with the **+** button at
the left of the chat input. The assistant processes images and supported
documents automatically in the same workspace.

## 8. Run the Local API

LiteRT-LM can expose an OpenAI-compatible API:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/v1/models` | List available models |
| POST | `/v1/chat/completions` | Generate chat responses |
| POST | `/v1/embeddings` | Create embeddings |

Start the API server:

```powershell
litert-lm serve --host 127.0.0.1 --port 9379
```

List models:

```powershell
Invoke-RestMethod "http://127.0.0.1:9379/v1/models"
```

Send a chat request:

```powershell
$body = @{
  model = "medgemma-2-e4b"
  messages = @(
    @{
      role = "user"
      content = "Explain sensitivity and specificity."
    }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod `
  "http://127.0.0.1:9379/v1/chat/completions" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

When using `127.0.0.1`, the API is only reachable from the local computer.

## 9. Use the Interface

1. Open `http://127.0.0.1:8501`.
2. Enter a prompt in the chat box.
3. Select the **+** button at the left of the input to attach up to five images
   or documents.
4. Supported files: PNG, JPG/JPEG, WebP, PDF, DOCX, TXT, and Markdown. Each
   file can be up to 20 MB; the total per message is limited to 40 MB.
5. Wait for the streaming response. Documents are parsed locally; scanned PDFs
   requiring OCR are not supported.
6. Select **New chat** to start a fresh model context.

The active conversation remains in the current Streamlit session. Completed
conversations are also stored locally in
`data\conversations\ordin_history.sqlite3`; conversation titles, messages, and
uploaded attachments are encrypted with Windows DPAPI and can only be
decrypted by the same Windows user account. The database is excluded from Git.

Select an item under **Riwayat chat** to view a saved conversation. Saved
conversations are read-only: the LiteRT-LM runtime does not expose a way to
restore its internal conversation state. **New chat** starts a fresh model
context. You can delete one saved
conversation or all saved history from the sidebar.

The optional BiomedParse v1 integration runs as a separate CPU service in Docker.
It exposes the 2D dataset/target sets available in the upstream worker and
applies the model's mask-statistics rejection check. It accepts one PNG, JPEG,
or WebP image at a time; it does not yet process native DICOM/NIfTI volumes or
3D studies. See [BIOMEDPARSE_SETUP.md](./BIOMEDPARSE_SETUP.md) for setup.
Outputs are experimental and not validated diagnoses.

The stdlib-only mock workers have separate profiles for testing:

```powershell
docker compose --profile medsiglip-mock up -d medsiglip-mock
docker compose --profile medsam2-mock up -d medsam2-mock
```

Each mock publishes only to `127.0.0.1`, uses a separate build context, and
performs no model download or inference. Stop it with
`docker compose stop medsiglip-mock` or `docker compose stop medsam2-mock`.
Do not use `down --volumes` unless deleting every project volume is intended.

## Real model workers

```powershell
docker compose --profile medsiglip up -d medsiglip
```

MedSigLIP runs `image_text_similarity` from a host-staged checkpoint and does
not download weights at startup. Its CPU profile is the default to preserve
GPU memory for MedGemma. The separate `medsiglip-gpu` profile is opt-in and
uses the same loopback port; stop the CPU worker before starting it. CPU
inference took about 20 seconds for a small synthetic two-candidate comparison
in one run. The checkpoint revision and SHA-256 are recorded in
[MEDSIGLIP_SETUP.md](./MEDSIGLIP_SETUP.md). Scores are raw similarities, not
probabilities or diagnoses.

The MedSAM2 2D mask action uses one image and supplies a box spanning the full
image automatically; users do not enter pixel coordinates. The worker contract
remains one 2D box prompt:

```powershell
docker compose --profile medsam2 up -d medsam2
```

The CPU profile and 2D action are enabled by default; the worker does not
download weights at startup. The separate `medsam2-gpu` profile is opt-in and
uses the same loopback port. A small synthetic CPU smoke test returned a mask
artifact. The weights are restricted to research and education; do not use
them for clinical decisions or patient care. 3D and video remain disabled. See
[MEDSAM2_SETUP.md](./MEDSAM2_SETUP.md).

Path Foundation is available as a separate embedding-only Docker worker:

```powershell
docker compose --profile path-foundation up -d path-foundation
```

The UI center-crops one de-identified H&E pathology image to a square and
resizes it to 224 x 224 before sending it to the worker; image edges may be
excluded. The worker returns a bounded 384-dimensional embedding artifact.
The current worker is healthy on CPU with checkpoint revision
`b50f2be6f055ea6ea8719f467ab44b38f37e2142`. It does not create tissue
diagnoses or downstream classifiers.

MedSigLIP, MedSAM2, and Path Foundation passed health and synthetic CPU smoke
tests on this host. MedSigLIP's optional CUDA profile also passed a smoke test,
but running it with MedGemma left about 171 MiB of the observed GPU memory
free, so CPU operation is the default. Path Foundation uses CPU. Health and
synthetic smoke tests do not establish model accuracy, clinical validity, or
suitability for patient care. See the
[multimodal model integration blueprint](./docs/multimodal-ai/README.md).

This encryption does not replace device access controls or clinical privacy
requirements. Do not use identifiable patient information; use de-identified
test data and follow your organization's retention policy.

Use de-identified images and non-sensitive test prompts whenever possible.

## 10. Run Completely Offline

After the model and Python dependencies are available locally:

1. Close the application.
2. Disconnect from the internet or use a restricted network.
3. Activate the virtual environment.
4. Set `ORDIN_MODEL_PATH`.
5. Run `python -m streamlit run app.py`.
6. Disable browser extensions or logging tools that could transmit prompts
   or uploaded attachments outside the local environment.

Internet access is required for the initial login and download, but not for
subsequent local inference.

## Project Structure

```text
ordin-clinical-chat/
|-- app.py
|-- biomedparse_client.py
|-- biomedparse_worker.py
|-- history_store.py
|-- document_parser.py
|-- requirements-ui.txt
|-- README.md
|-- BIOMEDPARSE_SETUP.md
|-- MEDGEMMA_OFFLINE_SETUP.md
|-- docs/
|   `-- multimodal-ai/   (planned model integration blueprint)
|-- .streamlit/
|   `-- config.toml
|-- assets/
|-- data/
|   `-- conversations/   (local encrypted chat history; not committed)
|-- tests/
|-- chest_xray.png
`-- .venv/
```

Do not commit:

- `.venv/`
- `.litertlm` model files
- Hugging Face tokens
- Patient data
- Private cache directories
- Uploaded clinical attachments

## Troubleshooting

### Model Not Found

Check:

```powershell
Test-Path "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
```

The result must be `True`. Verify the file name and ensure
`ORDIN_MODEL_PATH` points to a file rather than a directory.

### HTTP 401 Download Error

- Run `hf auth login` again.
- Confirm that repository access was acknowledged.
- Run `hf auth whoami`.
- Confirm the active account accepted the license.
- Recreate the environment variable if a manual token is expired.

### Unable to Initialize Ordin

- Confirm that the model path is correct.
- Check GPU drivers and LiteRT-LM GPU support.
- Close applications that consume VRAM.
- Test the model with `litert-lm run`.
- Separate a LiteRT-LM issue from a Streamlit issue by testing the CLI first.

### `litert_lm` Is Not Found

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-ui.txt
pip install litert-lm
```

### `No module named 'docx'` or a document dependency is missing

Install the requirements into the same virtual environment used to launch
Streamlit:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### `hf` Is Not Found

```powershell
pip install -U huggingface_hub
hf --help
```

### GPU Is Not Detected

- Update GPU drivers.
- Confirm LiteRT-LM supports the GPU backend.
- Restart Windows or the terminal.
- Close applications consuming GPU memory.
- Run `litert-lm benchmark`.

### Image Upload Fails

- Use PNG, JPG/JPEG, or WebP.
- Confirm the file is readable.
- Reduce unusually large image dimensions.
- Remove patient identifiers and metadata.

### Slow Inference

- Use shorter prompts.
- Upload smaller images.
- Close GPU-intensive applications.
- Store the model on local SSD/NVMe storage.
- Lower concurrent workload and browser/server activity.

## Licensing, Privacy, and Safety

### Licensing

The interface is open-source under the license included with this repository.
The model, LiteRT-LM runtime, assets, and dependencies may have separate
licenses or terms.

MedGemma is governed by the Health AI Developer Foundations Terms of Use.
MedGemma availability does not imply permission for unrestricted clinical use.

### Privacy

- Run the interface on a controlled workstation.
- Use disk encryption and access controls.
- Do not upload patient identifiers or unnecessary medical records.
- Remove temporary files and attachments according to organizational policy.
- Follow applicable clinical privacy and data-retention requirements.

### Clinical Safety

MedGemma may produce inaccurate, incomplete, fabricated, or unsafe output.
Do not use it for:

- Diagnosis
- Emergency triage
- Treatment recommendations
- Patient management decisions
- Radiology interpretation without professional verification

All responses must be treated as experimental and require independent clinical
correlation and verification.
