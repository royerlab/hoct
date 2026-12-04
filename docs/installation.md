# Installation

HOCT requires Python 3.11 or later.

## Command line

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed,
run the CLI in an isolated environment:

```bash
uvx --from 'hoct[bioio]' hoct track images.tif segmentation.tif -o tracks.geff
```

For an existing Python environment:

```bash
pip install 'hoct[bioio]'
hoct --help
```

## Python and optional dependencies

```bash
pip install hoct
```

| Extra | Purpose |
| --- | --- |
| `bioio` | Image-file support for the tracking CLI |
| `correction` | Sparse-label fine tuning |
| `demo` | Correction dependencies, Napari with Qt, and Click for the demo |
| `dev` | Tests, linting, and development dependencies |

The demo script lives in the repository; use a checkout to run it. See the
[incremental correction guide](correction.md).

## Tracking solver

HOCT uses tracksdata's ILP solver, which uses the open-source SCIP backend.
Gurobi is usually faster on large problems; install it with
`pip install "hoct[gurobi]"`. It needs a licence, which is free for academic
use. When Gurobi is installed, it is tried first; without a licence, each run logs
`Solver failed with Gurobi, trying Scip ... Gurobi license is not available`
and solves with SCIP. The result is valid; Gurobi is usually faster on large
problems.

To use SCIP directly and skip the warning, set `solver_preference` in a solver
configuration:

```bash
hoct init-config -o solver.yaml
# edit solver.yaml: solver_preference: scip
hoct track images.tif segmentation.tif -o tracks.geff --config solver.yaml
```

```python
from hoct.tracking import ILPSolverConfig

config = ILPSolverConfig.default().model_copy(update={"solver_preference": "scip"})
```

## Models and devices

`load_model()` downloads `general_v1` by default, verifies its SHA256, and caches
it. Available names include `general_v1`, `ctc_v0`, and `general_v0`; use
`hoct.available_models()` to query the registry. A local TorchScript `.pt` path
also works. Set `HOCT_CACHE_DIR` to choose the download directory.

The CLI (`--device`), `load_model(device=...)`, and `predict(device=...)` default
to `auto`, which uses CUDA, then Apple MPS, then CPU. Pass `cuda`, `mps`, or
`cpu` to choose explicitly; an unavailable GPU falls back to CPU with a warning.
