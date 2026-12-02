"""Basic example of cell tracking with HOCT, visualized in napari.

Usage::

    uv run --extra demo python examples/basic_tracking.py IMAGES SEGMENTATION

``IMAGES`` and ``SEGMENTATION`` are a folder of frames, a multi-page TIFF, or a
Zarr store, e.g. a Cell Tracking Challenge sequence::

    uv run --extra demo python examples/basic_tracking.py \\
        /data/PhC-C2DH-U373/01 /data/PhC-C2DH-U373/01_ERR_SEG

Works with 2D+t and 3D+t data.
"""

import sys

import napari
import tracksdata as td

import hoct


def main(image_path: str, segmentation_path: str) -> None:
    # (T, [Z,] Y, X) arrays; folders of TIFFs and Zarr stores are loaded lazily.
    # Pass raw images: ``predict`` normalizes them internally.
    images = hoct.load_array(image_path)
    labels = hoct.load_array(segmentation_path)

    # Downloads the default model on first use and picks CUDA, MPS, or CPU.
    solution = hoct.predict(
        images=images,
        labels=labels,
        distance_threshold=300.0,  # max link distance in pixels
        n_neighbors=5,  # candidate links per cell and frame
        max_delta_t=3,  # max frames a link may skip
        # For large 3D volumes that do not fit in GPU memory, tile the inference:
        # tiling_scheme=td.functional.TilingScheme(
        #     tile_shape=(1, 32, 256, 256), overlap_shape=(2, 16, 120, 120)
        # ),
        # test_time_augs=5,  # optional: slower, but can improve accuracy
    )

    table = solution.node_attrs(attr_keys=["tracklet_id"])
    print(f"{table['tracklet_id'].n_unique()} tracks, {len(solution.dividing_nodes())} divisions")

    tracks_df, track_graph, track_labels = td.functional.to_napari_format(solution, mask_key="mask")
    viewer = napari.Viewer()
    viewer.add_image(images, name="images")
    viewer.add_labels(track_labels, name="labels")
    viewer.add_tracks(tracks_df, graph=track_graph, name="tracks")
    napari.run()


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
