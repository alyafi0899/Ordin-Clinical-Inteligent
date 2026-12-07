# MedGemma and Ordin Offline Installation Guide

This guide explains how to prepare Google MedGemma 2 E4B and LiteRT-LM to run
through Ordin on Windows. After the model and Python dependencies are
downloaded, the application can run inference without an internet connection.

## MedGemma and Ordin are not the same thing

- **MedGemma** is Google's family of multimodal models for medical text and
  image understanding.
- **Google MedGemma 2 E4B** is the AI model used by the interface.
- **Ordin** is the application and user interface; it is not a model.
- Both can be packaged in `.litertlm` format for LiteRT-LM.
- Downloading a LiteRT-LM build is not an automatic conversion of every
  MedGemma variant. Use a build compatible with the application and review its
  license before use.

The application calls `litert_lm.Engine()` directly. Therefore, `.safetensors`,
`.gguf`, and standard Hugging Face model files cannot be loaded directly unless
`app.py` is changed to use a different runtime.

## License and Access Requirements

MedGemma is governed by the Health AI Developer Foundations terms rather than a
standard open-source software license.

Before downloading:

1. Read the [HAI-DEF Terms of Use](https://developers.google.com/health-ai-developer-foundations/terms).
2. Sign in to Hugging Face.
3. Review and accept the license on the selected model repository.
4. Use a Hugging Face token for gated or private repository access.
5. Confirm that the model's terms permit the intended environment and use case.

LiteRT-LM and the application interface have separate licenses and terms.

## Recommended Hardware

The following values are estimates for quantized 4B LiteRT-LM inference on a
local GPU. They do not guarantee compatibility.

| Level | CPU | RAM | GPU VRAM | Storage |
|---|---|---|---|---|
| Minimum testing | 6-core modern CPU | 16 GB | 8 GB | 20 GB free SSD |
| Recommended | 8-core modern CPU | 32 GB | 12-16 GB | 30 GB free NVMe |
| Intensive use | 8-core or better | 64 GB | 24 GB or more | 50 GB free NVMe |

Additional considerations:

- `app.py` uses `litert_lm.Backend.GPU()` for both text and vision inference.
- VRAM is not the only requirement. GPU drivers and LiteRT-LM support must match
  the installed hardware.
- Medical image processing requires additional memory.
- NVMe storage improves model loading speed. Avoid network drives and unreliable
  cloud-sync folders.
- Reserve at least 10-20 GB of free space for the model, cache, Python packages,
  and temporary files.

For limited hardware, prioritize GPU VRAM before system RAM or CPU core count.

## Install the Application and Runtime

1. Install Python 3.10 or newer.
2. Open PowerShell in the project directory.
3. Create a virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-ui.txt
pip install -U huggingface_hub litert-lm
```

4. Update GPU drivers.
5. Confirm that Windows detects the GPU.
6. Do not commit model files or the virtual environment to Git.

Verify the command-line tools:

```powershell
hf --help
litert-lm --help
python -m pip check
```

## Official MedGemma LiteRT-LM Links

- **LiteRT-LM model repository:** https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
- **Repository API metadata:** https://huggingface.co/api/models/litert-community/medgemma-2-e4b-it-litert-lm
- **Main MedGemma model card:** https://huggingface.co/google/medgemma-2-E4B-it
- **Terms of use:** https://developers.google.com/health-ai-developer-foundations/terms
- **Prohibited use policy:** https://developers.google.com/health-ai-developer-foundations/prohibited-use-policy

## Step 1: Log in to Hugging Face

Run:

```powershell
hf auth login
```

Select **Log in with browser**. The CLI will display a URL and a device code.
Open the URL, sign in to Hugging Face, and enter the code if requested.

Confirm the login:

```powershell
hf auth whoami
```

If browser login is unavailable, create or review a Personal Access Token at:

https://huggingface.co/settings/tokens

Never store a token in `app.py`, a README, a screenshot, an issue, or a Git
commit.

## Step 2: Accept the Model License

1. Open https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
2. Sign in with the account used by `hf auth login`.
3. Read the Health AI Developer Foundations Terms of Use.
4. Select **Acknowledge license** or **Agree and access repository**.
5. Wait until access is granted.

License approval is required because this repository is gated. HTTP 401 may
remain in effect until the same account accepts the license.

## Step 3: Download the Model

### Option A: Download the `.litertlm` File Directly

Use a generic local directory such as `D:\Models\MedGemma`:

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

Example result:

```text
D:\Models\MedGemma\medgemma-2-e4b-it.litertlm
```

### Option B: Import through LiteRT-LM

Load the active Hugging Face login token into the current process:

```powershell
$env:HF_TOKEN = (hf auth token)
```

Import the model:

```powershell
litert-lm import `
  --from-huggingface-repo litert-community/medgemma-2-e4b-it-litert-lm `
  medgemma-2-e4b-it.litertlm `
  medgemma-2-e4b
```

View registered models:

```powershell
litert-lm list
litert-lm describe medgemma-2-e4b
```

Run a short CLI test:

```powershell
litert-lm run medgemma-2-e4b --prompt "Explain sensitivity and specificity."
```

Run a benchmark:

```powershell
litert-lm benchmark medgemma-2-e4b
```

Do not expose the token in terminal recordings or documentation.

## Step 4: Configure the Model Path

Set the path for the current terminal session:

```powershell
$env:ORDIN_MODEL_PATH = "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
```

Verify the file:

```powershell
Test-Path $env:ORDIN_MODEL_PATH
```

The result must be `True`.

Persist the variable for the current Windows user:

```powershell
[Environment]::SetEnvironmentVariable(
  "ORDIN_MODEL_PATH",
  "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm",
  "User"
)
```

Close and reopen PowerShell after setting a persistent variable.

The application also has a generic relative fallback:

```text
models\medgemma-2-e4b-it.litertlm
```

Using `ORDIN_MODEL_PATH` is recommended because it keeps machine-specific paths
out of source code.

## Step 5: Test the Model with LiteRT-LM

Before starting Streamlit, confirm that LiteRT-LM can load the model:

```powershell
litert-lm describe medgemma-2-e4b
litert-lm run medgemma-2-e4b --prompt "Explain the SOAP note structure."
```

If the CLI fails, troubleshoot LiteRT-LM, GPU support, license access, or the
model file before changing `app.py`.

## Step 6: Start the Streamlit Interface

Activate the virtual environment:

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

Confirm that:

1. A text prompt produces a streaming response.
2. The **+** button at the left of the chat input accepts supported image and
   document attachments.
3. An image or selectable-text document and prompt produce a response without
   inference errors.

Supported attachments are PNG, JPG/JPEG, WebP, PDF, DOCX, TXT, and Markdown.
PDF, DOCX, TXT, and Markdown are parsed locally; scanned PDFs requiring OCR are
not supported.

## Running the Local API

LiteRT-LM includes an OpenAI-compatible server.

Supported endpoints:

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/v1/models` | List available models |
| POST | `/v1/chat/completions` | Generate chat responses |
| POST | `/v1/embeddings` | Create embeddings |

Start the server:

```powershell
litert-lm serve --host 127.0.0.1 --port 9379
```

List models:

```powershell
Invoke-RestMethod "http://127.0.0.1:9379/v1/models"
```

Example chat request:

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

The Hugging Face repository API metadata URL is:

https://huggingface.co/api/models/litert-community/medgemma-2-e4b-it-litert-lm

Using `127.0.0.1` keeps the API local to the current computer.

## Run Completely Offline

After the model and dependencies are installed:

1. Close the application.
2. Disconnect from the internet or use a restricted network.
3. Activate the virtual environment.
4. Set `ORDIN_MODEL_PATH`.
5. Run `python -m streamlit run app.py`.
6. Confirm that browser extensions or logging tools are not transmitting
   prompts or images externally.

The initial login and download require internet access. Subsequent local
inference does not.

The Streamlit server is configured for local access by default:

```text
http://127.0.0.1:8501
```

Saved chat history is stored locally in `data\conversations` and encrypted
with Windows DPAPI for the current Windows user account. Saved conversations
are read-only because the runtime's internal model context cannot be restored.
The history database is excluded from Git. Do not use identifiable patient
information, and follow your organization's data-retention requirements.

## Using the Original MedGemma Weights

The original `google/medgemma-2-E4B-it` weights use a standard model format
and can be run through Transformers or another compatible runtime. They cannot
be loaded directly by `app.py` in the current implementation.

Install the original-model environment separately:

```powershell
python -m venv .venv-medgemma
.\.venv-medgemma\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install "transformers>=4.50" accelerate safetensors pillow huggingface_hub
hf auth login
```

Transformers, GPU drivers, PyTorch, and the CUDA/runtime stack must be mutually
compatible.

Official references:

- https://huggingface.co/google/medgemma-2-E4B-it
- https://huggingface.co/litert-community/medgemma-2-e4b-it-litert-lm
- https://developers.google.com/health-ai-developer-foundations/medgemma

To run original MedGemma weights inside this interface, `app.py` must be changed
from `litert_lm.Engine` to a Transformers, ONNX, or another text-and-vision
runtime. Changing the model filename alone is not sufficient.

## Troubleshooting

### Model Not Found

Check:

```powershell
Test-Path "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
```

The result must be `True`. `ORDIN_MODEL_PATH` must point to a file, not a folder.

### HTTP 401 or HTTP 403

- Sign in again with `hf auth login`.
- Confirm license approval on the model repository.
- Run `hf auth whoami`.
- Confirm that the active account is the account that accepted the license.
- Recreate a valid token if using manual access.

### GPU Initialization Fails

- Update GPU drivers.
- Verify LiteRT-LM support for the GPU.
- Close applications that consume VRAM.
- Restart Windows and PowerShell.
- Run `litert-lm run` or `litert-lm benchmark` before testing Streamlit.

### Slow Inference

- Use shorter prompts.
- Upload smaller images.
- Close GPU-intensive applications.
- Store the model on local SSD/NVMe storage.
- Do not expect 4B models to provide guaranteed clinical decisions.

### Download Completes but the Interface Fails

Confirm:

- The downloaded file has a `.litertlm` extension.
- The file is not partially downloaded or named `.part` or `.tmp`.
- The file is a LiteRT-LM-compatible build.
- `ORDIN_MODEL_PATH` points directly to the file.
- LiteRT-LM supports the model and GPU backend.

### `hf` Is Not Recognized

Activate the environment and reinstall the Hugging Face package:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -U huggingface_hub
hf --help
```

Open a new terminal if the command remains unavailable.

### Image Upload Fails

- Use PNG, JPG/JPEG, or WebP.
- Confirm the file is readable.
- Reduce unusually large dimensions.
- Do not upload identifiable patient data.

### Document Attachment Fails

- Use PDF, DOCX, TXT, or Markdown, up to 20 MB per file.
- Attach no more than five files and keep their total size under 40 MB.
- Use UTF-8 encoding for TXT and Markdown files.
- Scanned or password-protected PDFs are not supported.

## Clinical Privacy and Safety

MedGemma and Ordin can generate incorrect, incomplete, fabricated, or unsafe
output. They must not be used for diagnosis, emergency triage, treatment
recommendations, patient management, or unsupervised radiology interpretation.

Before using clinical or patient data:

- Use a controlled workstation.
- Enable disk encryption and access controls.
- Follow applicable privacy and data-retention policies.
- Remove temporary files and uploaded attachments according to policy.
- Do not upload unnecessary identifiers or medical records.
- Document that model output is experimental support, not a final diagnosis.

All model results require independent verification, clinical correlation, and
review by qualified healthcare professionals.
