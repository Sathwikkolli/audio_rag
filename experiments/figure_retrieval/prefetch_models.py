"""
prefetch_models.py  -  download all embedding models into the Hugging Face cache.

Run this once on a machine WITH internet access (e.g. a Great Lakes login node)
before submitting the GPU job, in case compute nodes cannot reach the internet.

    python prefetch_models.py
"""

from huggingface_hub import snapshot_download

import settings

for name in [settings.TEXT_MODEL, settings.CLIP_MODEL, settings.SIGLIP_MODEL]:
    print(f"downloading {name} ...")
    snapshot_download(name)
print("done - models are in the Hugging Face cache ($HF_HOME)")
