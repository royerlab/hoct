# Tracking

## From images and segmentation

```bash
hoct track images.tif segmentation.tif -o tracks.geff
```

Both inputs may be a whole-time-series TIFF, a Zarr/OME-Zarr store, or a folder
of frame files sorted alphabetically. Use the same layout for both inputs.
Images and segmentation must have matching shapes. Python arrays use
`(T, Y, X)` or `(T, Z, Y, X)`; segmentation values are integer instance IDs,
with zero as background.

For a CTC sequence with your own segmentation:

```bash
hoct track /data/Fluo-C2DL-Huh7/01 /data/segmentation/01 -o tracks.geff
```

Use masks for every frame. Sparse CTC SEG annotations do not provide a complete
segmentation time series.

## Useful options

| Option | Purpose |
| --- | --- |
| `--model ctc_v0` | Select registered weights, or pass a local `.pt` path |
| `--device cpu` | Select the inference device |
| `--max-distance 300 --neighbors 5 --max-dt 3` | Control candidate links |
| `--window 5` | Set the temporal inference window |
| `--tile auto` | Automatically tile large candidate graphs; `on` and `off` also work |
| `--full-graph` | Keep all candidates and predicted attributes for later correction |
| `--config solver.yaml` | Use a custom solver configuration |
| `--overwrite` | Replace an existing output directory |

Generate an editable configuration from the current solver defaults:

```bash
hoct init-config -o solver.yaml
hoct track images.tif segmentation.tif -o tracks.geff --config solver.yaml
```

For physical voxel sizes, repeat `--scale` once per axis, in the order
`t, [z,] y, x`. 2D+t data takes three values and 3D+t data takes four:

```bash
# 2D+t: t, y, x
hoct track images.tif segmentation.tif -o tracks.geff \
    --scale 1 --scale 0.5 --scale 0.5

# 3D+t: t, z, y, x
hoct track images.tif segmentation.tif -o tracks.geff \
    --scale 1 --scale 2 --scale 0.5 --scale 0.5
```

The maximum candidate distance then uses physical spatial units. See
`hoct track --help` for all options.

`--device` defaults to `auto`, which uses CUDA, then Apple MPS, then CPU.

### Choosing candidate parameters

| CLI option | Python (`hoct.predict`) | Default | Meaning |
| --- | --- | --- | --- |
| `--max-distance` | `distance_threshold` | `300` | Largest distance between linked cells, in pixels (physical units with `--scale`) |
| `--neighbors` | `n_neighbors` | `5` | Candidate links per cell and frame |
| `--max-dt` | `max_delta_t` | `3` | Largest number of frames a link may span |
| `--scale` | `scale` | none | Physical spacing per axis |
| `--window` | `window_size` | `5` | Frames the model sees at once |

`hoct.features.create_graph` calls `max_delta_t` `delta_t`.

If a cell disappears for more frames than `--max-dt`, for example because
segmentation missed it, HOCT cannot reconnect it and starts a new track. Raise
`--max-dt` for data with long segmentation gaps.

## Outputs and existing graphs

GEFF is the default output. CTC export writes per-frame `maskNNN.tif` files
and `res_track.txt`:

```bash
hoct track images.tif segmentation.tif -o 01_RES --format ctc
```

To score and solve a full candidate GEFF with HOCT features:

```bash
hoct predict candidates.geff -o scored.geff
hoct predict candidates.geff --solution -o tracks.geff
```

A candidate graph contains all plausible links; a solution graph contains only
selected tracks. Preserve the candidate graph for
[incremental correction](correction.md).

## Python

```python
import hoct

# A folder of frames, a multi-page TIFF, or a Zarr/OME-Zarr store.
images = hoct.load_array("/data/PhC-C2DH-U373/01")
labels = hoct.load_array("/data/PhC-C2DH-U373/01_ERR_SEG")

solution = hoct.predict(images=images, labels=labels)

solution.to_geff("tracks.geff")       # GEFF graph
hoct.save_ctc(solution, "01_RES")     # CTC folder: maskNNN.tif + res_track.txt
```

`hoct.predict` downloads the default model on first use and selects CUDA, MPS,
or CPU automatically. To choose them yourself, pass a loaded model:

```python
model = hoct.load_model("ctc_v0", device="cpu")
solution = hoct.predict(model, images=images, labels=labels)
```

`hoct.load_array` returns NumPy or lazy Dask arrays of shape `(T, Y, X)` or
`(T, Z, Y, X)`; any NumPy or Dask array of that shape works. Pass raw images:
`predict` normalizes them internally.

### Inspecting results

`predict` returns a [tracksdata](https://github.com/royerlab/tracksdata) graph
that contains only the selected detections and links. Node and edge attributes
are [Polars](https://pola.rs) data frames:

```python
# One row per tracked cell and frame.
table = solution.node_attrs(attr_keys=["t", "y", "x", "tracklet_id"])

n_tracks = table["tracklet_id"].n_unique()
n_divisions = len(solution.dividing_nodes())

# Links as (source_id, target_id) pairs.
links = solution.edge_attrs(attr_keys=[])
```

`tracklet_id` identifies a track segment between divisions, matching the
track ids in CTC's `res_track.txt`. 2D+t inputs have `z = 0`. Other attributes,
such as `mask`, `bbox`, and the region properties used by the model, are listed
by `solution.node_attr_keys()`.

To view the tracks in [napari](https://napari.org):

```python
import napari
import tracksdata as td

tracks, track_graph, track_labels = td.functional.to_napari_format(solution, mask_key="mask")
viewer = napari.Viewer()
viewer.add_image(images)
viewer.add_labels(track_labels)
viewer.add_tracks(tracks, graph=track_graph)
napari.run()
```

To read a saved GEFF back:

```python
import tracksdata as td

graph, metadata = td.graph.InMemoryGraph.from_geff("tracks.geff")
```

### Keeping the candidate graph

To keep the candidates and their updated scores, create the graph explicitly:

```python
from hoct.features import create_graph

graph = create_graph(labels, images=images, distance_threshold=300, n_neighbors=5, delta_t=3)
solution = hoct.predict(graph=graph)
graph.to_geff("candidates.geff")
```

### Solver settings

```python
from hoct.tracking import ILPSolverConfig

config = ILPSolverConfig.default().model_copy(update={"division_weight": 1e6})  # discourage divisions
solution = hoct.predict(images=images, labels=labels, solver_config=config)
```

See the [API reference](api.md) for tiling, test-time augmentation, and solver
parameters, or the
[basic Napari example](https://github.com/royerlab/hoct/blob/main/examples/basic_tracking.py).

## Expected log messages

A normal run prints a few warnings you can ignore:

- `Solver failed with Gurobi, trying Scip ... Gurobi license is not available`:
  HOCT tried Gurobi, found no licence, and solved with SCIP instead. The result
  is valid. To skip Gurobi, set `solver_preference: scip` in a config file from
  `hoct init-config`, or pass `ILPSolverConfig.default().model_copy(update={"solver_preference": "scip"})`
  in Python. See [Tracking solver](installation.md#tracking-solver).
- `No nodes found for time point -1` (also `-2`, `-3`) and
  `No valid edges found for time point 0`: the first frames have no earlier
  frames to link to.
- `Use _jit_set_fusion_strategy, bailout depth is deprecated`: a PyTorch
  deprecation notice.
- `Model is on CPU, use cuda or mps to speed up inference`: inference runs on
  the CPU. This is slower but gives correct results.
