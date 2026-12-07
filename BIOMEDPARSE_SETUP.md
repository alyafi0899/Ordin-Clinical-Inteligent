# Optional BiomedParse v1 2D analysis

This experimental integration exposes BiomedParse v1's configured 2D datasets
across CT, MRI, X-ray, pathology, ultrasound, endoscopy, dermoscopy, fundus, and
OCT. The available dataset and target lists come from the upstream checkout and
are shown in the app. Only targets with the model's target-distribution
statistics are offered.

The worker uses BiomedParse's documented mask-statistics check and rejects
candidate masks with adjusted p-values below 0.05. This is a detection filter,
not a confidence score, and passing it does not validate a localization.
Unsupported prompts are withheld rather than mapped to the nearest mask.
BiomedParse does not provide a validated diagnosis; do not treat any output as
clinical evidence.

The model worker runs in WSL2 on CPU so it does not compete with MedGemma for
GPU memory. CPU inference can be slow. This integration accepts 2D PNG, JPEG,
or WebP images and handles one image per request. It does not yet read native
DICOM/NIfTI volumes or run 3D inference. Empty, rejected, and identical
repeated masks are not shown as localizations. A unique-looking candidate may
still be wrong, and an unrelated image may pass the experimental UI screening.

## 1. Install BiomedParse in WSL2

Use the official BiomedParse v1 source and environment. The upstream
`environment.yml` pins Python 3.9 and the model dependencies. Install Miniforge
in WSL2 if Conda is not already available:

```bash
cd "$HOME"
curl -L -o Miniforge3.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3.sh -b -p "$HOME/miniforge3"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
```

Clone the upstream repository and create its environment:

```bash
git clone --branch main https://github.com/microsoft/BiomedParse.git "$HOME/BiomedParse"
cd "$HOME/BiomedParse"
sed -e '/      - deepspeed==0.10.3/d' \
    -e '/      - mpi4py==3.1.5/d' \
    environment.yml > /tmp/biomedparse-cpu.yml
conda env create -f /tmp/biomedparse-cpu.yml
conda activate biomedparse
python -m pip install mpi4py-mpich==3.1.5
```

The upstream environment includes DeepSpeed for training; its setup expects a
local CUDA toolkit. This CPU inference worker does not use DeepSpeed, so the
temporary environment file omits it. The upstream `mpi4py` pin is installed
from the `mpi4py-mpich` wheel, which bundles MPICH and avoids a source build.

Review the model and dataset terms before downloading or using the checkpoint.
The worker downloads the upstream `microsoft/BiomedParse` checkpoint on first
startup into `$HOME/BiomedParse/pretrained/biomedparse_v1.pt`.
It also fetches the upstream target-distribution data used by the documented
mask-detection check.
If Hugging Face requires access approval, request it on the model page and log
in from WSL with `huggingface-cli login`. Never put an access token in source,
PowerShell history, or chat messages.

## 2. Start the local CPU worker

In a WSL2 terminal:

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate biomedparse
export BIOMEDPARSE_HOME="$HOME/BiomedParse"
export CUDA_VISIBLE_DEVICES=""
python "/mnt/d/Code/Ordin Clinical Inteligent/biomedparse_worker.py"
```

If the model checkpoint requires Hugging Face access, authenticate in this
environment first with `huggingface-cli login`. Enter credentials only into
the CLI prompt.

The worker binds only to `127.0.0.1:8765`. Keep this terminal open while using
the feature. Check readiness from PowerShell:

```powershell
Invoke-RestMethod "http://127.0.0.1:8765/health"
```

Expected response:

```text
status version         dataset_count
------ -------         -------------
ready  BiomedParse v1  <count>
```

The worker also exposes the selected checkpoint's dataset and target names at
`http://127.0.0.1:8765/v1/capabilities`.
The count depends on which targets have compatible upstream detection
statistics in the installed checkout.

The worker processes image bytes in memory and does not save uploaded images.
In Ordin, select the dataset matching the 2D image and choose one or more
targets from its displayed list. Unsupported prompts are reported without
generating masks. The interface applies the upstream mask-statistics rejection
filter and suppresses empty or identical repeated masks; this does not
establish that a remaining candidate is correct.

## 3. Start Ordin

In a second PowerShell terminal:

```powershell
Set-Location "D:\Code\Ordin Clinical Inteligent"
$env:ORDIN_MODEL_PATH = "D:\Models\MedGemma\medgemma-2-e4b-it.litertlm"
$env:ORDIN_BIOMEDPARSE_URL = "http://127.0.0.1:8765"
.\.venv-clean\Scripts\python.exe -m streamlit run app.py
```

In Ordin, enable **Use BiomedParse 2D analysis**, select the dataset matching
the image, confirm it is de-identified, and attach exactly one PNG, JPEG, or
WebP image. If the local worker is unavailable or rejects the request, the
message is not sent to MedGemma. Nonempty, nonduplicate outputs that pass the
mask-statistics filter appear as unverified candidate previews. Unsupported,
rejected, duplicate, and empty outputs are described without showing them as
localizations.
