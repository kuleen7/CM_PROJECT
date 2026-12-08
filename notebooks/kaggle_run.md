# Running the heavy systems on a free Kaggle T4

Your PC (GTX 1650, 4 GB) runs the Indic Whisper medium models fine. The T4 (16 GB) adds the **stronger or gated systems**:
Whisper large-v3, IndicConformer, pyannote 3.1. Same code, same mixes.

## One-time setup (5 min)
1. kaggle.com → New Notebook → right panel: **Accelerator = GPU T4 x2** (one is enough), **Internet = On**.
2. Add-ons → Secrets → add `HF_TOKEN` (a Hugging Face *read* token). On Hugging Face, open and click **Agree** on:
   `pyannote/speaker-diarization-3.1`, `pyannote/segmentation-3.0`, `ai4bharat/indic-conformer-600m-multilingual`.
3. Easiest way to get identical mixes: zip `C:\Users\jayak\cm_data\mixes\test_v1` on your PC (about 160 MB), upload it as a
   Kaggle **Dataset** named `clinicmix-test-v1`, and attach it to the notebook. (Regenerating from the seed also works.)

## Cells
```python
!git clone https://github.com/kuleen7/CM_PROJECT.git && cd CM_PROJECT && pip -q install -r requirements.txt
import os, shutil
from kaggle_secrets import UserSecretsClient
os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
os.environ["CM_DATA"] = "/kaggle/working/cm_data"
os.makedirs(f"{os.environ['CM_DATA']}/mixes", exist_ok=True)
shutil.copytree("/kaggle/input/clinicmix-test-v1/test_v1", f"{os.environ['CM_DATA']}/mixes/test_v1")
```
```python
%cd /kaggle/working/CM_PROJECT
# A. generic Whisper large-v3 (shows generic Whisper fails on Kannada)
!python -m clinicmix.evaluate --mix test_v1 --asr whisper-large-v3 --tag test_v1_large-v3
# B. IndicConformer for Kannada/Hindi
!python -m clinicmix.evaluate --mix test_v1 --asr indic-conformer --tag test_v1_conformer
# C. pyannote 3.1 as the splitter (2x2 again)
!python -m clinicmix.evaluate --mix test_v1 --asr indic-open --tag test_v1_pyannote \
    --systems pyannote__raw__raw pyannote__clean__raw pyannote__raw__clean pyannote__clean__clean
```
Download `results/` (File → Download output). These runs are **exploratory** (not pre-registered); label them that way.
Kaggle limit: sessions are 12 h and the GPU quota is about 30 h a week, plenty for this.
