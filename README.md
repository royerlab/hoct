<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/royerlab/hoct/main/docs/assets/logo-dark.svg">
    <img alt="HOCT" src="https://raw.githubusercontent.com/royerlab/hoct/main/docs/assets/logo-light.svg" width="480">
  </picture>
</p>

Inference and tracking for the Higher-Order Cell Tracking Transformer (HOCT)
model with JIT-compiled models.

## Documentation

Read the [documentation site](https://royerlab.github.io/hoct/) for installation,
tracking workflows, incremental correction, and the Python API reference.
The [documentation source](docs/index.md) and
[incremental correction guide](examples/README.md) are also available in this repository.

---

## Quick start (for biologists)

If all you want is to track cells from images and segmentation masks, you do
not need to write any Python. The steps below take you from "nothing
installed" to "a tracking result on disk" in about a minute.

### 1. Install `uv` (one-time)

`uv` is a small Python launcher. It downloads everything else automatically.

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen your terminal so `uv` is on your `PATH`. Verify:

```bash
uv --version
```

### 2. Run tracking

`uvx` runs the CLI in a temporary, isolated environment — nothing is
installed permanently and there is no virtual environment to manage:

```bash
uvx --from "hoct[bioio]" hoct track \
    <IMAGES> <SEGMENTATION> \
    -o <OUTPUT.geff>
```

* `<IMAGES>`: a single image file (whole time series) **or** a folder of
  single-frame files sorted alphabetically.
* `<SEGMENTATION>`: same format as `<IMAGES>` (file with file, folder with
  folder), with one integer label per object.
* `<OUTPUT.geff>`: where to write the result. Default is a folder in the
  [GEFF](https://github.com/live-image-tracking-tools/geff) format. Pass
  `-f ctc` to instead write a [Cell Tracking Challenge][ctc] folder of
  per-frame label TIFFs plus `res_track.txt`.

[ctc]: https://celltrackingchallenge.net/datasets/

No model is specified above, so HOCT downloads the default pre-trained model
(`general_v1`) and caches it; later runs reuse the cache. To use the model
trained for Cell Tracking Challenge data, pass `-m ctc_v0`; to use your own
checkpoint, pass `-m /path/to/model.pt`. Set `HOCT_CACHE_DIR` to change where
downloads are cached.

The first run also downloads the Python dependencies; later runs start almost
instantly.

If you have no [Gurobi](https://www.gurobi.com/) licence, each run logs
`Solver failed with Gurobi, trying Scip` and solves with the open-source SCIP
solver instead. The result is valid. See the
[tracking guide](https://royerlab.github.io/hoct/tracking/#expected-log-messages)
for this and other expected warnings.

### Example: a CTC dataset

```bash
uvx --from "hoct[bioio]" hoct track \
    /data/Fluo-C3DL-MDA231/01 \
    /data/Fluo-C3DL-MDA231/01_ERR_SEG \
    -o tracks.geff
```

This loads 12 frames of 3D images and segmentation masks, builds the
candidate graph, runs the model on the GPU (falling back to CPU if none is
available), solves the tracking ILP, and writes `tracks.geff/`.

To benchmark against the Cell Tracking Challenge ground truth, write the
result directly in CTC format:

```bash
uvx --from "hoct[bioio]" hoct track \
    /data/Fluo-C3DL-MDA231/01 \
    /data/Fluo-C3DL-MDA231/01_ERR_SEG \
    -o /data/Fluo-C3DL-MDA231/01_RES \
    -f ctc
```

This produces the standard CTC layout (`maskNNN.tif` per timepoint plus
`res_track.txt`).

### Useful flags

| Flag | Default | What it does |
|---|---|---|
| `-o, --output` | *required* | Output GEFF directory, or CTC folder with `-f ctc` |
| `-m, --model` | `general_v1` | Checkpoint path or registered model name (for example, `ctc_v0`); the default is downloaded on first use |
| `-f, --format` | `geff` | `geff` or `ctc` (Cell Tracking Challenge folder) |
| `-d, --device` | `auto` | `auto` (CUDA, then MPS, then CPU), `cuda`, `mps`, or `cpu` |
| `--tile` | `auto` | `auto`/`on`/`off`. Tiled inference for large data; auto-enables when the candidate graph has more than 2500 edges per timepoint. Tile shape `(t, z, y, x) = (1, 64, 256, 256)`, overlap `(2, 24, 64, 64)`. |
| `-ow, --overwrite` | off | Overwrite an existing output directory |
| `--full-graph` | off | Save the full candidate graph (with predicted scores) instead of just the solution |
| `--scale` | none | Physical voxel size, one flag per axis: `--scale 1 --scale 0.5 --scale 0.5` for 2D+t (`t y x`), four values for 3D+t (`t z y x`) |
| `--max-distance` | `300.0` | Largest spatial distance to consider as a candidate edge |
| `--neighbors` | `5` | Maximum candidate neighbors per cell |
| `--max-dt` | `3` | Maximum temporal gap (in frames) for candidate edges; cells missing for longer start a new track |
| `--window, -w` | `5` | Temporal window size used by the model |
| `--config, -c` | none | Path to an ILP solver config YAML (see `init-config`) |

Run `uvx --from "hoct[bioio]" hoct track --help` for
the full list.

### Customising the solver

Generate a template config you can edit and pass with `-c`:

```bash
uvx --from hoct hoct init-config -o solver_config.yaml
# ...edit the file...
uvx --from "hoct[bioio]" hoct track ... -c solver_config.yaml
```

### Tracking from an existing GEFF

If you already have a candidate graph in GEFF form (e.g. produced by
`hoct.features.create_graph`), use `predict` instead of `track`. Pass `-s` to
write just the tracking solution; omit it to keep the full candidate graph with
predicted scores:

```bash
uvx --from hoct hoct predict candidate.geff -s -o tracks.geff
```

---

## Installation

```bash
pip install "hoct[bioio]"
```

The `bioio` extra is needed for the `track` CLI (reading image/label files).
HOCT uses the open-source SCIP backend by default. To make Gurobi available as
an alternative solver, install the optional extra and configure its license:

```bash
pip install "hoct[gurobi]"
```

## Installation (for developers)

```bash
git clone https://github.com/royerlab/hoct
cd hoct
uv sync --extra dev --extra bioio
```

### Test data

Most of the suite runs on tiny synthetic inputs. The data/tracking tests need
candidate-graph GEFF fixtures built from two small Cell Tracking Challenge
training sets; they are skipped until you build them:

```bash
uv run python scripts/prepare_test_data.py
```

This downloads the datasets into `.test-data/` (gitignored) and writes the GEFF
fixtures. To use existing graphs instead, point `HOCT_TEST_GEFF_2D` /
`HOCT_TEST_GEFF_3D` at them.

## Python API

```python
import hoct

# A folder of frames, a multi-page TIFF, or a Zarr store -> (T, [Z,] Y, X) array.
images = hoct.load_array("/data/PhC-C2DH-U373/01")
labels = hoct.load_array("/data/PhC-C2DH-U373/01_ERR_SEG")

# Downloads the default model on first use and picks CUDA, MPS, or CPU.
solution = hoct.predict(images=images, labels=labels)

# One row per tracked cell and frame.
print(solution.node_attrs(attr_keys=["t", "y", "x", "tracklet_id"]))

solution.to_geff("tracks.geff")
hoct.save_ctc(solution, "01_RES")  # Cell Tracking Challenge format
```

Pass a model from `hoct.load_model("ctc_v0", device="cpu")` as the first
argument to choose the model or device. See the
[tracking guide](https://royerlab.github.io/hoct/tracking/) for inspecting
results, solver settings, and the full `hoct.predict` options.

### Fiji and array-based integrations

For Fiji, Appose, or other array-based integrations, convert the solution to a
label-stable result. Endpoints are identified by the original segmentation
label together with its frame, never by HOCT's internal graph node ID:

```python
from hoct import solution_to_tracking_result

result = solution_to_tracking_result(solution)
result.detections  # int64 (N, 2): [t, label_id]
result.links  # int64 (M, 4): [source_t, source_label, target_t, target_label]
result.similarities  # float64 (M,): model confidence for each link
link_table = result.link_table()  # float64 (M, 5) convenience representation
```

The arrays owned by `result` are defensive, read-only copies and remain valid
independently of the graph. Label values may be sparse and may be reused in
different frames. If no candidate link exists, prediction returns all input
detections as isolated objects with exact empty link and similarity arrays.

### Incremental correction demo

Review candidate links, fine-tune a linear head on frozen HOCT embeddings,
and refresh tracking after each annotation batch:

```bash
uv run --extra demo python examples/incremental_fine_tuning.py /data/Fluo-C2DL-Huh7
```

The demo loads a local CTC sequence lazily with Dask and provides a Napari
viewer for tracks and interactive link correction.

Read the [incremental correction and fine-tuning documentation](examples/README.md)
for installation, CTC data preparation, Napari keyboard controls, GEFF outputs,
and examples of adapting the correction session to your own interface and UI
loop. The guide also explains how the demo relates to the paper's correction
protocol.

## Pre-trained models

`load_model()` (and the CLI without `-m`) fetch a JIT-compiled checkpoint from
the project's GitHub releases, verify its SHA256, and cache it under the OS
cache directory (override with `HOCT_CACHE_DIR`). List the available names with
`hoct.available_models()`. The registered models are:

- `general_v1` — the default model for general datasets;
- `ctc_v0` — the model trained for Cell Tracking Challenge datasets;
- `general_v0` — the previous general model, retained for reproducibility.

Select one by passing its name to `load_model()` or to the CLI's `--model` /
`-m` option. The registry lives in `src/hoct/_models.py`.

### Publishing new weights (maintainers)

1. Create a GitHub release with a new weights tag (e.g. `weights-v2`) and
   upload the `.pt` asset.
2. Compute its hash: `shasum -a 256 model.pt`.
3. Add an entry to `MODELS` in `src/hoct/_models.py` with the tagged release
   asset URL and hash, and bump `DEFAULT_MODEL` if it should become the default.

## Development

```bash
# Run tests
pytest

# Run linting
ruff check .

# Format code
ruff format .

# Preview or build the documentation (no tracking dependencies needed)
uv run --only-group docs mkdocs serve
uv run --only-group docs mkdocs build --strict
```

## Citing

```bib
@article{bragantini2026higher,
  title={Higher-Order Cell Tracking Transformer},
  author={Bragantini, Jord{\~a}o and Theodoro, Ilan and Royer, Lo{\"\i}c A},
  journal={arXiv preprint arXiv:2607.11754},
  year={2026}
}
```
