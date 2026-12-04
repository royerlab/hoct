"""High-level prediction API for HOCT inference from raw images and labels."""

import os

import polars as pl
import tracksdata as td
from numpy.typing import ArrayLike
from tracksdata.functional import TilingScheme

from hoct._logging import LOG
from hoct._models import load_model
from hoct.data import FrameDataset, GraphConcatDataset, TiledRoiDataset
from hoct.data._transforms import Affine, Flip, Standardize
from hoct.features import REGIONPROPS, create_graph
from hoct.inference import EdgeModel, model_predict
from hoct.tracking import ILPSolverConfig

__all__ = ["create_graph_from_points", "predict"]


_MEAN = [
    4.6326e02,
    2.9380e00,
    3.5649e02,
    3.4491e02,
    1.1521e01,
    2.7600e-01,
    9.6600e-01,
    5.7400e-01,
    1.6200e-01,
    1.6781e02,
    -2.7000e-02,
    5.0000e-02,
    -2.7000e-02,
    8.7012e01,
    -1.4010e00,
    5.0000e-02,
    -1.4010e00,
    8.3695e01,
    9.0000e-03,
]

_STD = [
    5.5578e02,
    7.6000e00,
    1.9588e02,
    2.2610e02,
    8.1990e00,
    2.1600e-01,
    2.8100e-01,
    1.9300e-01,
    6.9000e-02,
    6.7845e02,
    3.1670e00,
    2.8750e00,
    3.1670e00,
    5.1292e02,
    1.8274e02,
    2.8750e00,
    1.8274e02,
    3.0608e02,
    7.8000e-02,
]


def create_graph_from_points(
    points: pl.DataFrame,
    distance_threshold: float = 200.0,
    n_neighbors: int = 5,
    max_delta_t: int = 3,
    scale: tuple[float, ...] | None = None,
    shape: tuple[int, ...] | None = None,
) -> td.graph.InMemoryGraph:
    """
    Create a candidate tracking graph from point coordinates only.

    This function creates a minimal graph with only spatial and temporal coordinates,
    without computing regionprops or intensity features. It's useful for tracking
    pre-detected points from other detection methods.

    Parameters
    ----------
    points : pl.DataFrame
        DataFrame with columns: 't', 'z', 'y', 'x' (and optionally 'node_id').
        For 2D data, 'z' column can be omitted or set to 0.
    distance_threshold : float, default=200.0
        Maximum distance for creating candidate edges.
    n_neighbors : int, default=5
        Maximum number of neighbors to connect per node.
    max_delta_t : int, default=3
        Maximum temporal gap for edges.
    scale : tuple[float, ...] | None, default=None
        Physical spacing (t, [z,] y, x). If None, uses isotropic spacing.
    shape : tuple[int, ...] | None, default=None
        Shape of the volume (T, [Z,] Y, X) for border distance calculation.
        If None, border distances are not computed.

    Returns
    -------
    td.graph.InMemoryGraph
        Candidate tracking graph with nodes and edges.

    Examples
    --------
    >>> import polars as pl
    >>> from hoct import create_graph_from_points
    >>>
    >>> # Create 2D points
    >>> points = pl.DataFrame(
    ...     {
    ...         "t": [0, 0, 1, 1],
    ...         "y": [10, 20, 15, 25],
    ...         "x": [10, 20, 12, 22],
    ...     }
    ... )
    >>> graph = create_graph_from_points(points)
    >>>
    >>> # Create 3D points with node_id
    >>> points = pl.DataFrame(
    ...     {
    ...         "node_id": [1, 2, 3, 4],
    ...         "t": [0, 0, 1, 1],
    ...         "z": [5, 5, 6, 6],
    ...         "y": [10, 20, 15, 25],
    ...         "x": [10, 20, 12, 22],
    ...     }
    ... )
    >>> graph = create_graph_from_points(points, scale=(1, 0.5, 1, 1))

    Notes
    -----
    - Automatically detects 2D vs 3D based on presence of 'z' column
    - If 'node_id' column exists, it's used as the node identifier
    - Only adds t, z, y, x coordinates - no regionprops or intensity features
    """
    # TODO: Implement using tracksdata - waiting for user guidance
    pass


def _create_dataset(
    graph: td.graph.BaseGraph,
    tiling_scheme: TilingScheme | None = None,
    window_size: int = 5,
    test_time_augs: int = 0,
    scale: tuple[float, ...] | None = None,
) -> FrameDataset | TiledRoiDataset | GraphConcatDataset:
    """
    Create a dataset from a graph.

    Parameters
    ----------
    graph : td.graph.BaseGraph
        The graph to create the dataset from.
    tiling_scheme : TilingScheme | None, default=None
        The tiling scheme to use for the dataset.
    window_size : int, default=5
        The window size to use for the dataset.
    test_time_augs : int, default=0
        The number of test time augmentations to use for the dataset.
    scale : tuple[float, ...] | None, default=None
        Physical spacing (t, [z,] y, x) to apply to dataset spatial features.
        The scaling is deterministic; ``t`` is used for graph construction and
        is not applied to spatial dataframe features.

    Returns
    -------
    FrameDataset | TiledRoiDataset | GraphConcatDataset
        The created dataset.
    """
    df_transforms = []
    if scale is not None:
        spatial_scale: tuple[float, ...] = scale[1:]
        if len(spatial_scale) == 2:
            # 2D+t inputs have a singleton z axis in the graph.
            spatial_scale = (1.0, *spatial_scale)
        elif len(spatial_scale) != 3:
            raise ValueError(f"Scale must have 3 or 4 elements (t, [z,] y, x), got {len(scale)}")

        # Scaling is a data transform rather than just an edge-construction
        # parameter.  Use fixed ranges so every dataset item receives the same
        # physical scaling before any optional random test-time augmentation.
        df_transforms.append(
            Affine(
                degree_range=(0, 0),
                scale_range=[(value, value) for value in spatial_scale],
                shear_range=((0, 0), (0, 0)),
            )
        )

    if test_time_augs > 0:
        df_transforms.extend(
            [
                Flip(columns=["z", "y", "x"], p=0.5),
                Affine(
                    degree_range=(-180, 180),
                    scale_range=[(1, 1), (1, 1), (1, 1)],
                    shear_range=((0, 0), (0, 0)),
                ),
            ]
        )

    if tiling_scheme is not None:
        LOG.info("Creating tiled ROI dataset")
        dataset = TiledRoiDataset(
            graph=graph,
            properties=REGIONPROPS,
            tiling_scheme=tiling_scheme,
            df_transforms=df_transforms,
            dict_transforms=[Standardize(mean=_MEAN, std=_STD)],
        )
    else:
        LOG.info("Creating frame dataset with window_size=%d", window_size)
        dataset = FrameDataset(
            graph=graph,
            min_window_size=window_size,
            properties=REGIONPROPS,
            df_transforms=df_transforms,
            dict_transforms=[Standardize(mean=_MEAN, std=_STD)],
        )

    if test_time_augs > 0:
        dataset = GraphConcatDataset([dataset] * test_time_augs)

    return dataset


def predict(
    model: EdgeModel | str | os.PathLike[str] | None = None,
    *,
    graph: td.graph.BaseGraph | None = None,
    labels: ArrayLike | None = None,
    images: ArrayLike | None = None,
    solver_config: ILPSolverConfig | None = None,
    distance_threshold: float = 300.0,
    n_neighbors: int = 5,
    max_delta_t: int = 3,
    scale: tuple[float, ...] | None = None,
    window_size: int = 5,
    tiling_scheme: TilingScheme | None = None,
    test_time_augs: int = 0,
    return_solution: bool = True,
    device: str = "auto",
) -> td.graph.BaseGraph | None:
    """
    Track cells from a segmentation time series (or a candidate graph).

    This is the main high-level API for HOCT inference. It builds a candidate
    tracking graph from the segmentation labels (and optional intensity
    images), runs the neural network to score candidate links, and solves the
    tracking problem with an ILP solver.

    Parameters
    ----------
    model : EdgeModel | str | os.PathLike | None
        A model returned by :func:`hoct.load_model`, a registered model name
        (see :func:`hoct.available_models`), or a path to a ``.pt``
        checkpoint. ``None`` (default) loads the default pre-trained model,
        downloading it on first use.
    graph : td.graph.BaseGraph | None
        Candidate graph from :func:`hoct.features.create_graph`. When given,
        ``labels``, ``images`` and the graph-construction parameters are
        ignored. The graph is updated in place with the predicted
        ``similarity`` (edges) and ``orphan_prob`` (nodes) attributes.
    labels : ArrayLike | None
        Segmentation of shape ``(T, Y, X)`` or ``(T, Z, Y, X)``: one integer
        id per object and frame, ``0`` for background. NumPy or Dask arrays,
        e.g. from :func:`hoct.load_array`. Required when ``graph`` is None.
    images : ArrayLike | None
        Optional raw intensity images with the same shape as ``labels``. They
        are normalized internally; do not normalize them beforehand.
    solver_config : ILPSolverConfig | None
        ILP solver configuration. ``None`` uses ``ILPSolverConfig.default()``.
    distance_threshold : float
        Maximum distance between linked objects, in pixels (or physical units
        when ``scale`` is given). CLI: ``--max-distance``.
    n_neighbors : int
        Maximum number of candidate links per object and frame. CLI: ``--neighbors``.
    max_delta_t : int
        Maximum number of frames a link may skip. A cell missing for more
        frames than this starts a new track. CLI: ``--max-dt``.
    scale : tuple[float, ...] | None
        Physical spacing, one value per axis of ``labels``: ``(t, y, x)`` for
        2D+t or ``(t, z, y, x)`` for 3D+t. ``None`` means isotropic unit
        spacing. CLI: ``--scale``.
    window_size : int
        Temporal window size for the frame dataset. Only used if
        ``tiling_scheme`` is None.
    tiling_scheme : TilingScheme | None
        Optional tiling scheme for spatially tiled inference, for candidate
        graphs too large to fit in GPU memory at once.
    test_time_augs : int
        Number of random test-time augmentations averaged together. ``0``
        disables them; larger values are slower but can be more accurate.
    return_solution : bool
        Return the solution graph. If False, only update ``graph`` in place
        and return None.
    device : str
        Device used when ``model`` is not an already loaded model. ``"auto"``
        picks CUDA, then Apple MPS, then CPU.

    Returns
    -------
    td.graph.BaseGraph | None
        Solution graph (a tracksdata graph view) holding only the selected
        detections and links. Each node has a ``tracklet_id`` attribute (one
        id per track segment between divisions), plus ``t``, ``z``, ``y``,
        ``x`` and the segmentation ``mask``. 2D+t inputs get ``z = 0``.

    Examples
    --------
    >>> import hoct
    >>> images = hoct.load_array("01")  # folder of frames, or a TIFF/Zarr file
    >>> labels = hoct.load_array("01_ERR_SEG")
    >>> solution = hoct.predict(images=images, labels=labels)
    >>>
    >>> # One row per tracked detection
    >>> solution.node_attrs(attr_keys=["t", "y", "x", "tracklet_id"])
    >>>
    >>> # Save as GEFF or as a CTC result folder
    >>> solution.to_geff("tracks.geff")
    >>> hoct.save_ctc(solution, "01_RES")
    >>>
    >>> # Change a solver parameter, keeping the other defaults
    >>> from hoct.tracking import ILPSolverConfig
    >>>
    >>> config = ILPSolverConfig.default().model_copy(update={"division_weight": 1e6})
    >>> solution = hoct.predict(images=images, labels=labels, solver_config=config)

    Notes
    -----
    This function performs the following steps:

    1. Creates the candidate graph with :func:`hoct.features.create_graph`.
    2. Creates a dataset (FrameDataset or TiledRoiDataset, depending on ``tiling_scheme``).
    3. Runs model inference to predict link similarities and orphan probabilities.
    4. Solves tracking with ILP optimization.
    """
    if solver_config is None:
        solver_config = ILPSolverConfig.default()

    LOG.info("Starting HOCT prediction pipeline")

    if graph is None:
        if labels is None:
            raise ValueError("Pass either `labels` (segmentation time series) or a candidate `graph`.")
        LOG.info("Creating candidate tracking graph")
        graph = create_graph(
            labels=labels,
            images=images,
            gt_graph=None,  # Inference mode - no ground truth
            distance_threshold=distance_threshold,
            n_neighbors=n_neighbors,
            delta_t=max_delta_t,
            scale=scale,
        )
    else:
        if labels is not None:
            LOG.warning("`graph` and `labels` are not `None`, `labels` are ignored")
        if images is not None:
            LOG.warning("`graph` and `images` are not `None`, `images` are ignored")

    LOG.info(f"Created graph with {graph.num_nodes()} nodes and {graph.num_edges()} edges")

    if graph.num_edges() == 0:
        LOG.warning("Candidate graph has no edges; returning detections without links")
        if not return_solution:
            return None
        if graph.num_nodes() > 0:  # tracksdata rejects empty graphs
            graph.assign_tracklet_ids()
        return graph

    # Loaded after graph creation so inputs without candidate links never need the model.
    if model is None or isinstance(model, str | os.PathLike):
        model = load_model(model, device=device)

    dataset = _create_dataset(graph, tiling_scheme, window_size, test_time_augs, scale)

    LOG.info("Running model inference and solving tracking")
    solution_graph = model_predict(model, dataset, solver_config=solver_config, return_solution=return_solution)

    if solution_graph is not None:
        solution_graph.assign_tracklet_ids()
        LOG.info(f"Solution: {solution_graph.num_nodes()} nodes, {solution_graph.num_edges()} edges")

    return solution_graph
