"""runtime._packed.PackedRows: a ``[rows, width]`` table that indexes and compares like ``list[list]``."""

from __future__ import annotations

from array import array

import numpy as np
import pytest

from mint_cookbook.runtime._packed import PackedRows


def dense() -> PackedRows:
    return PackedRows("q", 3, 2, array("q", [1, 2, 3, 4, 5, 6]))


def sparse() -> PackedRows:
    """Five rows; rows 1-2 and 4 are stored, the rest resolve to the pad row."""
    return PackedRows("d", 5, 2, array("d", [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6]), array("d", [0.0, -9.0]),
                      spans=((1, 3, 0), (4, 5, 2)))


def test_a_dense_table_indexes_iterates_and_compares_like_nested_lists():
    rows = dense()
    assert len(rows) == 3 and rows[0] == [1, 2] and rows[-1] == [5, 6]
    assert list(rows) == [[1, 2], [3, 4], [5, 6]] and rows == [[1, 2], [3, 4], [5, 6]]
    assert rows != [[1, 2], [3, 4]] and rows != [[1, 2], [3, 4], [5, 7]]
    with pytest.raises(IndexError):
        rows[3]


def test_sparse_rows_resolve_to_the_pad_row():
    rows = sparse()
    expected = [[0.0, -9.0], [-0.1, -0.2], [-0.3, -0.4], [0.0, -9.0], [-0.5, -0.6]]
    assert list(rows) == expected and [rows[i] for i in range(5)] == expected
    assert rows == expected and rows == PackedRows.from_numpy(np.array(expected), "d")
    assert rows.flat().tolist() == [v for row in expected for v in row]


def test_slices_keep_the_packed_form():
    assert isinstance(dense()[1:], PackedRows) and dense()[1:] == [[3, 4], [5, 6]]
    sliced = sparse()[2:5]
    assert isinstance(sliced, PackedRows) and sliced == [[-0.3, -0.4], [0.0, -9.0], [-0.5, -0.6]]
    assert dense()[::2] == [[1, 2], [5, 6]]
    empty = dense()[3:]
    assert len(empty) == 0 and empty.width == 2 and list(empty) == []


def test_a_zero_width_table_still_has_its_rows():
    rows = PackedRows("q", 2, 0)
    assert len(rows) == 2 and list(rows) == [[], []] and rows[1] == [] and rows == [[], []]
    assert rows.to_numpy().shape == (2, 0) and rows.flat().tolist() == []


def test_numpy_round_trip_and_dtype_conversion():
    source = np.array([[7, 8, 9], [1, 2, 3]], dtype=np.int32)
    rows = PackedRows.from_numpy(source, "q")
    assert (rows.rows, rows.width, rows.typecode) == (2, 3, "q")
    assert rows.to_numpy().dtype == np.int64 and rows.to_numpy().tolist() == source.tolist()
    as_float = sparse().to_numpy(np.float32)
    assert as_float.dtype == np.float32 and as_float.shape == (5, 2)
    assert as_float[0].tolist() == [0.0, -9.0] and as_float[4].tolist() == pytest.approx([-0.5, -0.6])
    copy = rows.to_numpy()
    copy[0, 0] = 99
    assert rows[0] == [7, 8, 9]  # to_numpy copies: the stored buffer is not aliased


def test_flat_of_a_dense_table_is_the_stored_buffer():
    rows = dense()
    assert rows.flat() is rows._data and rows.flat().tolist() == [1, 2, 3, 4, 5, 6]


def test_compact_int32_and_float32_halve_storage_and_round_trip():
    ids = PackedRows.from_numpy(np.array([[10, 200000], [3, 4]], dtype=np.int64), "i")
    lps = PackedRows.from_numpy(np.array([[-0.1, -99999.0], [-0.5, -1.25]], dtype=np.float64), "f")
    assert ids.flat().itemsize == 4 and lps.flat().itemsize == 4
    assert ids.to_numpy(np.int64).dtype == np.int64 and ids.to_numpy(np.int64).tolist() == [[10, 200000], [3, 4]]
    assert lps.to_numpy(np.float32).dtype == np.float32
    assert lps[0] == pytest.approx([-0.1, -99999.0], abs=1e-6)
    assert lps[1] == pytest.approx([-0.5, -1.25], abs=1e-6)
