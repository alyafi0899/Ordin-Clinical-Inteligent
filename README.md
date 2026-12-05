# Ordin Clinical Chat

**Ordin Clinical Chat** is an open-source Streamlit interface for running
MedGemma LiteRT-LM locally on Windows. It provides a clinical chat workspace
and a Radiology Lab workspace for medical images.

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
- PNG, JPG/JPEG, and WebP image attachments.
- **Clinical Assistant** and **Radiology Lab** workspaces.
- Conversation history stored in the current Streamlit browser session.
- GPU inference through LiteRT-LM.
- Streamlit server bound to `127.0.0.1`.
- No external model API required after setup.

## How It Works

```text
Browser
  |
  | Local HTTP
  v
Streamlit Interface (app.py)
  |
  | LiteRT-LM Python API
  v
MedGemma .litertlm model
  |
  v
Local GPU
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
git clone https://github.com/your-user/your-repository.git
cd your-repository
```

Replace the example URL and directory name with the actual open-source
repository URL and your local project directory.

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
streamlit run app.py
```

Open:

```text
http://127.0.0.1:8501
```

The sidebar should display **MODEL READY** after initialization.

Choose:

- **Clinical Assistant** for text.
- **Radiology Lab** for image attachments and text prompts.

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
2. Select a workspace.
3. Enter a prompt in the chat box.
4. Optionally attach a PNG, JPG/JPEG, or WebP image.
5. Wait for the streaming response.
6. Select **New conversation** to clear the current session history.

Conversation history exists only in Streamlit session state. It is cleared
when the session closes, the browser refreshes, the application restarts, or
**New conversation** is selected.

Use de-identified images and non-sensitive test prompts whenever possible.

## 10. Run Completely Offline

After the model and Python dependencies are available locally:

1. Close the application.
2. Disconnect from the internet or use a restricted network.
3. Activate the virtual environment.
4. Set `ORDIN_MODEL_PATH`.
5. Run `streamlit run app.py`.
6. Disable browser extensions or logging tools that could transmit prompts
   or uploaded images outside the local environment.

Internet access is required for the initial login and download, but not for
subsequent local inference.

## Project Structure

```text
ordin-clinical-chat/
|-- app.py
|-- requirements-ui.txt
|-- README.md
|-- MEDGEMMA_OFFLINE_SETUP.md
|-- .streamlit/
|   `-- config.toml
|-- assets/
|-- data/
|-- chest_xray.png
`-- .venv/
```

Do not commit:

- `.venv/`
- `.litertlm` model files
- Hugging Face tokens
- Patient data
- Private cache directories
- Uploaded clinical images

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
