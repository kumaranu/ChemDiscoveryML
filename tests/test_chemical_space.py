import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chemical_space_analysis.space import DimensionalityReduction


def test_umap_uses_optional_package(monkeypatch):
    class FakeUMAP:
        def __init__(self, **kwargs):
            self.options = kwargs

        def fit_transform(self, values):
            return values[:, :1]

    monkeypatch.setitem(sys.modules, "umap", SimpleNamespace(UMAP=FakeUMAP))
    transformed, reducer = DimensionalityReduction.umap(
        np.array([[1.0, 3.0], [3.0, 5.0]]), n_components=1, n_neighbors=2
    )
    np.testing.assert_allclose(transformed, [[-1.0], [1.0]])
    assert reducer.options == {"n_components": 1, "n_neighbors": 2, "random_state": 42}


def test_umap_falls_back_when_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "umap", None)
    expected = (np.array([[1.0]]), object())
    monkeypatch.setattr(DimensionalityReduction, "tsne", lambda *args, **kwargs: expected)
    with pytest.warns(UserWarning, match="UMAP not installed"):
        assert DimensionalityReduction.umap(np.array([[1.0]])) is expected
