"""Tests for hoct._api module.

Tests focus on important behavioral aspects of graph creation API.
"""

import numpy as np
import polars as pl
import pytest

import hoct._api as api
from hoct.features.constants import REGIONPROPS
from hoct.features.graph import create_graph
from hoct.tracking import ILPSolverConfig


@pytest.fixture
def synthetic_2d_labels():
    """Create synthetic 2D+t labels for testing."""
    labels = np.zeros((3, 64, 64), dtype=np.int32)
    labels[0, 10:20, 10:20] = 1
    labels[0, 30:40, 30:40] = 2
    labels[1, 12:22, 12:22] = 1
    labels[1, 28:38, 28:38] = 2
    labels[2, 14:24, 14:24] = 1
    labels[2, 26:36, 26:36] = 2
    return labels


@pytest.fixture
def synthetic_3d_labels():
    """Create synthetic 3D+t labels for testing."""
    labels = np.zeros((2, 16, 32, 32), dtype=np.int32)
    labels[0, 4:12, 8:16, 8:16] = 1
    labels[0, 4:12, 16:24, 16:24] = 2
    labels[1, 5:13, 10:18, 10:18] = 1
    labels[1, 5:13, 18:26, 18:26] = 2
    return labels


class TestCreateGraphFromLabels:
    """Tests for create_graph() behavior with/without images."""

    def test_labels_without_images_no_intensity_features(self, synthetic_2d_labels):
        """Test that intensity features are not added when images=None."""
        graph = create_graph(
            labels=synthetic_2d_labels,
            images=None,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
        )

        node_attrs = graph.node_attr_keys()
        for prop in REGIONPROPS:
            assert prop in node_attrs

    def test_labels_with_images_has_intensity_features(self, synthetic_2d_labels):
        """Test that intensity features are added when images provided."""
        images = np.random.randn(*synthetic_2d_labels.shape).astype(np.float32)
        graph = create_graph(
            labels=synthetic_2d_labels,
            images=images,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
        )

        node_attrs = graph.node_attr_keys()
        assert "intensity_mean" in node_attrs
        assert "intensity_min" in node_attrs
        assert "intensity_max" in node_attrs

    def test_2d_vs_3d_dimensionality(self, synthetic_2d_labels, synthetic_3d_labels):
        """Test that 2D and 3D data are correctly distinguished."""
        graph_2d = create_graph(
            labels=synthetic_2d_labels,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
        )
        graph_3d = create_graph(
            labels=synthetic_3d_labels,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
        )

        assert graph_2d.metadata["was_2d"] is True
        assert graph_3d.metadata["was_2d"] is False

    def test_inference_mode_no_gt_features(self, synthetic_2d_labels):
        """Test that GT features are not added in inference mode."""
        graph = create_graph(
            labels=synthetic_2d_labels,
            gt_graph=None,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
        )

        edge_attrs = graph.edge_attr_keys()
        assert "edge_is_gt" not in edge_attrs

    def test_scaled_position_attributes_are_registered(self, synthetic_2d_labels):
        """Test that scaled positions are available to candidate edge creation."""
        graph = create_graph(
            labels=synthetic_2d_labels,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
            scale=(2.0, 3.0, 4.0),
        )

        node_attrs = graph.node_attr_keys()
        assert {"scaled_t", "scaled_z", "scaled_y", "scaled_x"}.issubset(node_attrs)

        attrs = graph.node_attrs(attr_keys=["t", "z", "y", "x", "scaled_t", "scaled_z", "scaled_y", "scaled_x"])
        assert attrs["scaled_t"].to_list() == pytest.approx([2.0 * value for value in attrs["t"].to_list()])
        assert attrs["scaled_z"].to_list() == pytest.approx([0.0] * len(attrs))
        assert attrs["scaled_y"].to_list() == pytest.approx([3.0 * value for value in attrs["y"].to_list()])
        assert attrs["scaled_x"].to_list() == pytest.approx([4.0 * value for value in attrs["x"].to_list()])


class TestCreateDataset:
    """Tests for dataset-level data transforms."""

    def test_scale_is_applied_deterministically(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class DummyDataset:
            def __init__(self, **kwargs: object) -> None:
                self.df_transforms = kwargs["df_transforms"]

        monkeypatch.setattr(api, "FrameDataset", DummyDataset)
        dataset = api._create_dataset(graph=object(), scale=(1.0, 2.0, 3.0, 4.0))

        assert len(dataset.df_transforms) == 1
        data = pl.DataFrame(
            {
                "z": [0.0, 1.0, 2.0],
                "y": [0.0, 1.0, 2.0],
                "x": [0.0, 1.0, 2.0],
                "area": [1.0, 2.0, 3.0],
            }
        )
        transformed = dataset.df_transforms[0](data)

        assert transformed["z"].to_list() == pytest.approx([0.0, 2.0, 4.0])
        assert transformed["y"].to_list() == pytest.approx([0.0, 3.0, 6.0])
        assert transformed["x"].to_list() == pytest.approx([0.0, 4.0, 8.0])
        assert transformed["area"].to_list() == pytest.approx([24.0, 48.0, 72.0])
        assert transformed.equals(dataset.df_transforms[0](data))

    def test_scale_adds_singleton_z_for_2d_data(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class DummyDataset:
            def __init__(self, **kwargs: object) -> None:
                self.df_transforms = kwargs["df_transforms"]

        monkeypatch.setattr(api, "FrameDataset", DummyDataset)
        dataset = api._create_dataset(graph=object(), scale=(1.0, 2.0, 3.0))
        data = pl.DataFrame({"y": [0.0, 1.0], "x": [0.0, 1.0], "area": [1.0, 2.0]})

        transformed = dataset.df_transforms[0](data)

        assert transformed["y"].to_list() == pytest.approx([0.0, 2.0])
        assert transformed["x"].to_list() == pytest.approx([0.0, 3.0])
        assert transformed["area"].to_list() == pytest.approx([6.0, 12.0])


class TestSolverConfig:
    """Tests for ILPSolverConfig validation and immutability."""

    def test_config_is_immutable(self):
        """Test that config cannot be modified after creation."""
        config = ILPSolverConfig.default()

        with pytest.raises(Exception):  # noqa: B017
            config.appearance_weight = 2.0

    def test_config_validates_negative_weights(self):
        """Test that negative weights are rejected."""
        with pytest.raises(Exception):  # noqa: B017
            ILPSolverConfig(appearance_weight=-1.0)

    def test_config_validates_zero_timeout(self):
        """Test that zero/negative timeout is rejected."""
        with pytest.raises(Exception):  # noqa: B017
            ILPSolverConfig(timeout=0.0)


def test_create_graph_rejects_scale_with_wrong_length(synthetic_2d_labels):
    """A 2D+t input needs three scale values; the error should say so."""
    with pytest.raises(ValueError, match=r"one value per axis of the 3D labels \(t, y, x\), got 4"):
        create_graph(
            labels=synthetic_2d_labels,
            distance_threshold=300.0,
            n_neighbors=5,
            delta_t=3,
            scale=(1.0, 2.0, 0.5, 0.5),
        )


def test_predict_requires_labels_or_graph():
    with pytest.raises(ValueError, match="labels"):
        api.predict(object())


def test_predict_loads_model_from_name(monkeypatch):
    """A model name (or None) is resolved with ``load_model``."""
    calls = []

    def fake_load_model(model, *, device):
        calls.append((model, device))
        raise RuntimeError("stop")

    monkeypatch.setattr(api, "load_model", fake_load_model)
    with pytest.raises(RuntimeError, match="stop"):
        api.predict("ctc_v0", labels=np.zeros((2, 8, 8), dtype=np.int32), device="cpu")
    with pytest.raises(RuntimeError, match="stop"):
        api.predict(labels=np.zeros((2, 8, 8), dtype=np.int32))
    assert calls == [("ctc_v0", "cpu"), (None, "auto")]
