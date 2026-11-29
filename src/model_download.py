"""Make sure the exported model (model.onnx + meta.json) is on disk, downloading it if it is not.

For hosts that start from a fresh git clone without the (git-ignored) model/ folder: upload the two files
as assets of a GitHub release and point `base_url` at the release's download folder.
"""

import urllib.request
from pathlib import Path

FILES = ("model.onnx", "meta.json")


def ensure_model(model_dir, base_url=None):
    """Return model_dir with both files in it. Downloads from base_url/<file> when something is missing."""
    model_dir = Path(model_dir)
    missing = [f for f in FILES if not (model_dir / f).exists()]
    if not missing:
        return model_dir
    if not base_url:
        raise FileNotFoundError(
            f"{model_dir}/ has no {', '.join(missing)} and no download address is set. "
            "Put the exported model there, or set MODEL_URL_BASE to the folder that holds the files "
            "(for example a GitHub release's download URL).")
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in missing:
        tmp = model_dir / (name + ".part")
        urllib.request.urlretrieve(f"{base_url.rstrip('/')}/{name}", tmp)   # raises on HTTP errors
        tmp.replace(model_dir / name)                                        # never leave a half file
    return model_dir
