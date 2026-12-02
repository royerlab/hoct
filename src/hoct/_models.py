"""Pre-trained HOCT model weights: registry and on-demand download.

Weights are distributed as GitHub release assets rather than bundled in the
wheel. The first time a model is requested it is downloaded and cached (with
SHA256 verification) into the OS cache directory; later runs reuse the cache.

Set ``HOCT_CACHE_DIR`` to override the cache location.
"""

from __future__ import annotations

import os
from pathlib import Path

import pooch
import torch

from hoct._logging import LOG

# Base URL for release assets. Each model URL includes its weights release tag.
_RELEASES_BASE = "https://github.com/royerlab/hoct/releases/download"

# Registry of distributed models: name -> {url, sha256}.
MODELS: dict[str, dict[str, str]] = {
    "general_v1": {
        "url": f"{_RELEASES_BASE}/weights-v1/general_v1.pt",
        "sha256": "5bd836dfcb15ad796ea79a9595841a3e73b650a71c4acba3fc66aac65d745b33",
    },
    "ctc_v0": {
        "url": f"{_RELEASES_BASE}/weights-v0/ctc_v0.pt",
        "sha256": "b9be3d976e2d51ae946128ded99142a81b5ba99fb87a0da67c38de2934944000",
    },
    "general_v0": {
        "url": f"{_RELEASES_BASE}/weights-v0/general_v0.pt",
        "sha256": "024c2e4606275c96667907abfc9e0c27487b543480caf99d9ebd1d267cef8e4a",
    },
}

#: Model used when none is specified.
DEFAULT_MODEL = "general_v1"


def available_models() -> list[str]:
    """Return the names of the registered pre-trained models."""
    return list(MODELS)


def _cache_dir() -> Path:
    """Return the directory used to cache downloaded weights."""
    override = os.environ.get("HOCT_CACHE_DIR")
    return Path(override) if override else Path(pooch.os_cache("hoct"))


def resolve_model(model: str | os.PathLike[str] | None = None) -> Path:
    """Resolve a model specification to a local checkpoint path.

    Parameters
    ----------
    model : str | os.PathLike | None
        One of:

        - ``None`` — the default pre-trained model (:data:`DEFAULT_MODEL`),
          downloaded and cached on first use.
        - a registered model name (see :func:`available_models`) — downloaded
          and cached on first use.
        - a path to an existing ``.pt`` checkpoint — returned unchanged.

    Returns
    -------
    Path
        Path to a local checkpoint file.
    """
    if model is None:
        model = DEFAULT_MODEL

    path = Path(model)
    if path.exists():
        return path

    name = str(model)
    if name not in MODELS:
        known = ", ".join(MODELS) or "(none)"
        if path.suffix:  # looked like a file path, but it does not exist
            raise FileNotFoundError(f"Model checkpoint not found: {name}")
        raise ValueError(f"Unknown model {name!r}. Use a path to a .pt file or one of: {known}.")

    entry = MODELS[name]
    cached = pooch.retrieve(
        url=entry["url"],
        known_hash=f"sha256:{entry['sha256']}",
        fname=f"{name}.pt",
        path=_cache_dir(),
        progressbar=True,
    )
    return Path(cached)


def resolve_device(device: str = "auto") -> str:
    """Return a usable torch device name.

    Parameters
    ----------
    device : str
        ``"auto"`` picks the fastest available device (CUDA, then Apple MPS,
        then CPU). ``"cuda"`` and ``"mps"`` fall back to ``"cpu"`` with a
        warning when unavailable. Any other value is returned unchanged.

    Returns
    -------
    str
        Device name accepted by :func:`torch.device`.
    """
    cuda_ok = torch.cuda.is_available()
    mps_ok = torch.backends.mps.is_available()
    if device == "auto":
        return "cuda" if cuda_ok else "mps" if mps_ok else "cpu"
    if (device == "cuda" and not cuda_ok) or (device == "mps" and not mps_ok):
        LOG.warning("Device %r is not available, falling back to 'cpu'", device)
        return "cpu"
    return device


def load_model(
    model: str | os.PathLike[str] | None = None,
    *,
    device: str = "auto",
) -> torch.jit.ScriptModule:
    """Load a JIT-compiled HOCT model, downloading it on demand.

    Parameters
    ----------
    model : str | os.PathLike | None
        ``None`` for the default pre-trained model, a registered name (see
        :func:`available_models`), or a path to a ``.pt`` checkpoint.
    device : str
        ``"auto"`` (default) picks CUDA, then Apple MPS, then CPU. Pass
        ``"cuda"``, ``"mps"`` or ``"cpu"`` to choose explicitly.

    Returns
    -------
    torch.jit.ScriptModule
        The model in eval mode on the resolved device.

    Examples
    --------
    >>> from hoct import load_model
    >>> model = load_model()  # default model, best available device
    >>> model = load_model("ctc_v0", device="cpu")
    """
    path = resolve_model(model)
    device = resolve_device(device)
    # Load on CPU first: MPS cannot hold float64 tensors, so cast before moving.
    module = torch.jit.load(path, map_location="cpu")
    if device == "mps":
        module = module.float()
    module = module.to(device)
    module.eval()
    return module
