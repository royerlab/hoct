from functools import partial
from typing import Any

import dask.array as da
import numpy as np
import polars as pl
import tracksdata as td
from numpy.typing import ArrayLike
from tracksdata.nodes._mask import Mask
from tracksdata.utils._multiprocessing import multiprocessing_apply

from hoct.features.constants import EDGE_GT_KEY, REGIONPROPS
from hoct.features.features import add_border_dist, add_delta_t, add_is_div, normalize_image

LABEL_ID_KEY = "label_id"
_SPATIAL_KEYS = ("z", "y", "x")
_POSITION_KEYS = (td.DEFAULT_ATTR_KEYS.T, *_SPATIAL_KEYS)
_SCALED_POSITION_KEYS = tuple(f"scaled_{key}" for key in _POSITION_KEYS)


def label_id(region: Any) -> int:
    """Return the original integer label for a segmented region."""
    return int(region.label)


def convert_to_3d(graph: td.graph.RustWorkXGraph) -> None:
    """
    Converts a 2D graph to a 3D graph in place.

    Parameters
    ----------
    graph : td.graph.RustWorkXGraph
        The graph to convert.
    """
    # unsafe private api interaction
    graph.add_node_attr_key("z", pl.Float32, 0.0)

    # unsafe private api interaction
    for node_attr in graph.rx_graph.nodes():
        # updating bbox
        bbox = node_attr[td.DEFAULT_ATTR_KEYS.BBOX]
        bbox = np.asarray([0, *bbox[:2], 1, *bbox[2:]])
        node_attr[td.DEFAULT_ATTR_KEYS.BBOX] = bbox

        # mask updated by reference
        mask = node_attr[td.DEFAULT_ATTR_KEYS.MASK]
        node_attr[td.DEFAULT_ATTR_KEYS.MASK] = Mask(mask.mask[None, ...], bbox)

    shape = graph.metadata["shape"]
    graph.metadata.update(shape=(shape[0], 1, *shape[1:]), was_2d=True)


def convert_to_2d(graph: td.graph.RustWorkXGraph) -> None:
    """
    Converts a 3D graph to a 2D graph in place.

    Parameters
    ----------
    graph : td.graph.RustWorkXGraph
        The graph to convert.
    """
    # unsafe private api interaction
    graph._node_attr_keys.remove("z")

    # unsafe private api interaction
    for node_attr in graph.rx_graph.nodes():
        del node_attr["z"]
        mask = node_attr[td.DEFAULT_ATTR_KEYS.MASK]
        bbox = mask.bbox
        bbox = np.asarray([bbox[1], bbox[2], bbox[4], bbox[5]])
        node_attr[td.DEFAULT_ATTR_KEYS.BBOX] = bbox
        node_attr[td.DEFAULT_ATTR_KEYS.MASK] = Mask(mask.mask[0, ...], bbox)


def create_graph(
    labels: ArrayLike,
    *,
    distance_threshold: float,
    n_neighbors: int,
    delta_t: int,
    scale: tuple[float, ...] | None = None,
    images: ArrayLike | None = None,
    normalize_images: bool = True,
    normalize_kwargs: dict[str, Any] | None = None,
    gt_graph: td.graph.BaseGraph | None = None,
    out_graph: td.graph.BaseGraph | None = None,
) -> td.graph.InMemoryGraph:
    """
    Creates a candidate tracking graph from segmentation labels and optional intensity images.

    This function supports both training (with ground truth) and inference (without ground truth) modes.

    Parameters
    ----------
    labels : ArrayLike
        Segmentation labels of shape (T, [Z,] Y, X) where T is time.
    distance_threshold : float
        Maximum distance between candidate links, in pixels (or physical units
        when ``scale`` is given). :func:`hoct.predict` uses 300.
    n_neighbors : int
        Number of nearest neighbors to connect per node and frame.
        :func:`hoct.predict` uses 5.
    delta_t : int
        Maximum number of frames a candidate link may span (``max_delta_t``
        in :func:`hoct.predict`, ``--max-dt`` in the CLI). :func:`hoct.predict` uses 3.
    scale : tuple[float, ...] | None
        Physical spacing, one value per axis of ``labels``: ``(t, y, x)`` for
        2D+t or ``(t, z, y, x)`` for 3D+t. If None, unit spacing is used.
    images : ArrayLike | None
        Optional intensity images of shape (T, [Z,] Y, X).
        If None, only geometric features are computed.
    normalize_images : bool, default=True
        If True and ``images`` is provided, normalize each time point with
        :func:`hoct.features.normalize_image` before extracting intensity
        features. Has no effect when ``images`` is None.
    normalize_kwargs : dict[str, Any] | None
        Keyword arguments forwarded to :func:`hoct.features.normalize_image`
        (e.g. ``clip``, ``uq``). Defaults to an empty dict.
    gt_graph : td.graph.BaseGraph | None
        Optional ground truth graph for training. If provided, adds ground truth edge labels.
        If None (inference mode), skips ground truth-related features.
    out_graph : td.graph.BaseGraph | None
        Optional output graph to write to, modified in place if provided.
        If None, a new in-memory graph is created.

    Returns
    -------
    td.graph.InMemoryGraph
        The candidate tracking graph with nodes and edges.
        If gt_graph provided, includes ground truth edge labels.

    Notes
    -----
    - For 2D+t data (T, Y, X), a singleton Z dimension is added internally,
      so nodes always have a ``z`` attribute (``0`` for 2D inputs).
    - Ground truth features are only added if gt_graph is provided.

    Examples
    --------
    >>> from hoct.features import create_graph
    >>> graph = create_graph(labels, images=images, distance_threshold=300, n_neighbors=5, delta_t=3)
    """
    if out_graph is None:
        graph = td.graph.InMemoryGraph()
    else:
        graph = out_graph

    # Convert to dask arrays if needed
    if not isinstance(labels, da.Array):
        labels = da.from_array(labels)

    if images is not None and not isinstance(images, da.Array):
        images = da.from_array(images)

    if images is not None and normalize_images:
        images = images.rechunk((1, *images.shape[1:]))
        if normalize_kwargs is None:
            normalize_kwargs = {}
        images = images.map_blocks(normalize_image, **normalize_kwargs)

    original_ndim = labels.ndim
    if original_ndim not in (3, 4):
        raise ValueError(f"Labels must be 3D (T, Y, X) or 4D (T, Z, Y, X), got shape: {labels.shape}")

    if scale is None:
        scale = (1.0,) * original_ndim
    elif len(scale) != original_ndim:
        axes = "(t, y, x)" if original_ndim == 3 else "(t, z, y, x)"
        raise ValueError(
            f"`scale` must have one value per axis of the {original_ndim}D labels {axes}, "
            f"got {len(scale)}: {tuple(scale)}"
        )

    # Handle 2D vs 3D data
    if original_ndim == 3:
        labels = da.expand_dims(labels, axis=1)
        was_2d = True
        # 2D+t case
        if images is not None:
            images = da.expand_dims(images, axis=1)

        scale = (scale[0], 1.0, *scale[1:])

    else:
        # 3D+t case
        was_2d = False

    # Add nodes from regionprops
    # Only request intensity properties if images are provided
    if images is not None:
        extra_properties = REGIONPROPS.copy()
    else:
        # Filter out intensity-requiring properties when no images provided
        extra_properties = [prop for prop in REGIONPROPS if not prop.startswith("intensity_")]

    if "border_dist" in extra_properties:
        extra_properties.remove("border_dist")

    td.nodes.RegionPropsNodes(
        extra_properties=[*extra_properties, label_id],
    ).add_nodes(graph, labels=labels, intensity_image=images)

    # RegionPropsNodes cannot infer a schema when every frame is empty.
    empty_graph_schema = {
        td.DEFAULT_ATTR_KEYS.T: (pl.Int32, 0),
        LABEL_ID_KEY: (pl.Int64, 0),
        **dict.fromkeys(_SPATIAL_KEYS, (pl.Float64, 0.0)),
    }
    for key, (dtype, default) in empty_graph_schema.items():
        if key not in graph.node_attr_keys():
            graph.add_node_attr_key(key, dtype, default)

    # Persist scaled positions for candidate generation without altering
    # the raw coordinates consumed by the model.
    node_attrs = graph.node_attrs(attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, *_POSITION_KEYS])
    for key in _SCALED_POSITION_KEYS:
        if key not in graph.node_attr_keys():
            graph.add_node_attr_key(key, pl.Float32, 0.0)
    graph.update_node_attrs(
        attrs={
            scaled_key: (node_attrs[key] * scale[i]).to_list()
            for i, (key, scaled_key) in enumerate(zip(_POSITION_KEYS, _SCALED_POSITION_KEYS, strict=True))
        },
        node_ids=node_attrs[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list(),
    )

    if images is None:
        for prop in REGIONPROPS:
            if "intensity" in prop:
                graph.add_node_attr_key(prop, pl.Float32, 0.0)

    # Add candidate edges
    with td.options.Options(n_workers=1):
        td.edges.DistanceEdges(
            distance_threshold=distance_threshold,
            n_neighbors=n_neighbors,
            delta_t=delta_t,
            neighbors_per_frame=True,
            attr_keys=list(_SCALED_POSITION_KEYS),
        ).add_edges(graph)

        # Add required features
        add_delta_t(graph)
        add_border_dist(graph, labels.shape, was_2d=was_2d)

    # Add ground truth features if GT graph provided
    if gt_graph is not None:
        graph.match(gt_graph)
        add_is_div(graph, gt_graph)

        gt_edge_ids = td.functional.ancestral_connected_edges(graph, gt_graph, match=False)
        graph.add_edge_attr_key(EDGE_GT_KEY, pl.Boolean, False)
        graph.update_edge_attrs(attrs={EDGE_GT_KEY: True}, edge_ids=gt_edge_ids)

    # Store metadata
    graph.metadata.update(
        distance_threshold=distance_threshold,
        n_neighbors=n_neighbors,
        delta_t=delta_t,
        scale=scale,
        was_2d=was_2d,
    )

    return graph


def _features_from_single_frame(
    t: int,
    graph: td.graph.BaseGraph,
    missing_features: list[str],
    images: ArrayLike | None,
) -> dict[str, list[float]]:
    new_attrs = {f: [] for f in missing_features}

    if images is not None:
        frame = np.asarray(images[t])
    else:
        frame = None

    node_attrs = graph.filter(td.NodeAttr(td.DEFAULT_ATTR_KEYS.T) == t).node_attrs(
        attr_keys=[td.DEFAULT_ATTR_KEYS.NODE_ID, td.DEFAULT_ATTR_KEYS.MASK]
    )

    for mask in node_attrs[td.DEFAULT_ATTR_KEYS.MASK]:
        if frame is not None:
            crop = mask.crop(frame)
        else:
            crop = None
        prop = mask.regionprops(intensity_image=crop)
        for f in missing_features:
            value = getattr(prop, f)
            new_attrs[f].append(value)

    new_attrs[td.DEFAULT_ATTR_KEYS.NODE_ID] = node_attrs[td.DEFAULT_ATTR_KEYS.NODE_ID].to_list()

    return new_attrs


def add_features(
    graph: td.graph.BaseGraph,
    images: ArrayLike | None = None,
    shape: tuple[int, ...] | None = None,
) -> None:
    """
    Adds features to a graph with existing nodes.

    Parameters
    ----------
    graph : td.graph.BaseGraph
        The graph with existing nodes.
    images : ArrayLike
        The images to add to the graph.
    shape : tuple[int, ...] | None
        The shape of the images.
    """
    missing_features = set(REGIONPROPS) - set(graph.node_attr_keys())

    add_delta_t(graph)

    if "border_dist" in missing_features:
        shape = images.shape if images is not None else shape
        if shape is None:
            raise ValueError("`shape` is required when `images` are not provided")
        add_border_dist(graph, shape, was_2d=False)
        missing_features.remove("border_dist")

    for feature in list(missing_features):
        if feature == "inertia_tensor":
            graph.add_node_attr_key(feature, pl.Array(pl.Float32, (3, 3)), np.zeros((3, 3), dtype=np.float32))
        else:
            graph.add_node_attr_key(feature, pl.Float32, 0.0)

        if "intensity" in feature and images is None:
            missing_features.remove(feature)

    for new_node_attrs in multiprocessing_apply(
        func=partial(
            _features_from_single_frame,
            graph=graph,
            missing_features=missing_features,
            images=images,
        ),
        sequence=graph.time_points(),
        desc="Processing frames",
    ):
        indices = new_node_attrs.pop(td.DEFAULT_ATTR_KEYS.NODE_ID)
        graph.update_node_attrs(
            attrs=new_node_attrs,
            node_ids=indices,
        )
