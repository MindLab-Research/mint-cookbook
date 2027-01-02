"""``PackedRows``: a compact 2-D ``[rows, width]`` numeric sequence (private to the package).

Top-k heads are ``[tokens, k]`` tables; as ``list[list]`` a long trajectory costs millions of Python
objects. ``runtime.client`` produces these rows from a sample response and consumes them when it
builds the SDK tensors; ``rl`` carries them in between. NumPy is imported only inside the two
conversion methods.
"""

from __future__ import annotations

from array import array
from bisect import bisect_right
from collections.abc import Sequence
from typing import Any, overload


def _numpy_dtype_for_typecode(np: Any, typecode: str) -> Any:
    if typecode == "q":
        return np.int64
    if typecode == "i":
        return np.dtype(f"i{array('i').itemsize}")
    if typecode == "f":
        return np.float32
    if typecode == "d":
        return np.float64
    raise ValueError(f"unsupported PackedRows typecode: {typecode!r}")


class PackedRows(Sequence[list[int] | list[float]]):
    """Compact 2-D ``[rows, width]`` numeric sequence backed by contiguous ``array`` storage.

    Active spans live in one flat C ``array`` (``'i'``/``'q'`` for int32/int64 token ids, ``'f'``/``'d'``
    for float32/float64 logprobs) and unlisted prompt/observation rows resolve lazily from ``_pad``,
    avoiding millions of Python list and scalar objects on long trajectories while indexing and comparing
    like ``list[list]``.
    """

    __slots__ = ("typecode", "rows", "width", "_data", "_pad", "_spans", "_starts", "_dense")

    def __init__(self, typecode: str, rows: int, width: int, data: array | None = None,
                 pad: array | None = None, spans: tuple[tuple[int, int, int], ...] | None = None):
        self.typecode = typecode
        self.rows = rows
        self.width = width
        self._data = data if data is not None else array(typecode)
        if spans is None:
            self._spans = ((0, rows, 0),) if rows > 0 and width > 0 else ()
            self._pad = pad if pad is not None else array(typecode, [0]) * width
            self._dense = True
        else:
            self._spans = spans
            self._pad = pad if pad is not None else array(typecode, [0]) * width
            self._dense = (rows == 0 or width == 0
                           or (len(spans) == 1 and spans[0] == (0, rows, 0) and len(self._data) == rows * width))
        self._starts = tuple(span[0] for span in self._spans)

    @classmethod
    def from_numpy(cls, arr: Any, typecode: str) -> PackedRows:
        import numpy as np

        np_dtype = _numpy_dtype_for_typecode(np, typecode)
        contiguous = np.ascontiguousarray(arr, dtype=np_dtype)
        rows, width = contiguous.shape if contiguous.ndim == 2 else (len(contiguous), 0)
        buf = array(typecode)
        if contiguous.size:
            buf.frombytes(memoryview(contiguous).cast("B"))
        return cls(typecode, rows, width, buf)

    def __len__(self) -> int:
        return self.rows

    @overload
    def __getitem__(self, index: int) -> list[int] | list[float]: ...

    @overload
    def __getitem__(self, index: slice) -> PackedRows | list[list[int] | list[float]]: ...

    def __getitem__(self, index: int | slice) -> Any:
        if isinstance(index, slice):
            start, stop, step = index.indices(self.rows)
            if step != 1:
                return [self[i] for i in range(start, stop, step)]
            new_rows = max(0, stop - start)
            if self.width == 0 or new_rows == 0:
                return PackedRows(self.typecode, new_rows, self.width, pad=self._pad, spans=())
            if self._dense:
                lo, hi = start * self.width, stop * self.width
                return PackedRows(self.typecode, new_rows, self.width, self._data[lo:hi], self._pad)
            sliced = []
            for s_start, s_end, s_off in self._spans:
                lo, hi = max(s_start, start), min(s_end, stop)
                if lo < hi:
                    sliced.append((lo - start, hi - start, s_off + (lo - s_start)))
            return PackedRows(self.typecode, new_rows, self.width, self._data, self._pad, tuple(sliced))
        if index < 0:
            index += self.rows
        if not 0 <= index < self.rows:
            raise IndexError("row index out of range")
        if self.width == 0:
            return []
        if self._dense:
            base = index * self.width
            return self._data[base:base + self.width].tolist()
        pos = bisect_right(self._starts, index) - 1
        if pos >= 0:
            start, end, offset = self._spans[pos]
            if index < end:
                base = (offset + index - start) * self.width
                return self._data[base:base + self.width].tolist()
        return self._pad.tolist()

    def __iter__(self):
        if self.width == 0:
            for _ in range(self.rows):
                yield []
            return
        w, data = self.width, self._data
        if self._dense:
            for base in range(0, self.rows * w, w):
                yield data[base:base + w].tolist()
            return
        cursor, pad = 0, self._pad
        for start, end, offset in self._spans:
            for _ in range(cursor, start):
                yield pad.tolist()
            base = offset * w
            for pos in range(base, base + (end - start) * w, w):
                yield data[pos:pos + w].tolist()
            cursor = end
        for _ in range(cursor, self.rows):
            yield pad.tolist()

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, PackedRows):
            if (self.rows, self.width) != (other.rows, other.width):
                return False
            if self._dense and other._dense:
                return self._data == other._data
            return all(a == b for a, b in zip(self, other, strict=True))
        if isinstance(other, list | tuple):
            return len(other) == self.rows and all(a == b for a, b in zip(self, other, strict=True))
        return NotImplemented

    def to_numpy(self, dtype: Any = None) -> Any:
        import numpy as np

        src_dtype = _numpy_dtype_for_typecode(np, self.typecode)
        target_dtype = src_dtype if dtype is None else np.dtype(dtype)
        if self.rows == 0 or self.width == 0:
            return np.empty((self.rows, self.width), dtype=target_dtype)
        if self._dense:
            view = np.frombuffer(self._data, dtype=src_dtype).reshape(self.rows, self.width)
            return view.astype(target_dtype, copy=True)
        out = np.empty((self.rows, self.width), dtype=target_dtype)
        out[:] = np.frombuffer(self._pad, dtype=src_dtype).astype(target_dtype, copy=False)
        if self._spans:
            src = np.frombuffer(self._data, dtype=src_dtype).reshape(-1, self.width)
            for start, end, offset in self._spans:
                out[start:end] = src[offset:offset + (end - start)]
        return out

    def flat(self) -> array:
        """Every cell, row-major, as one contiguous ``array`` (the stored buffer itself when dense)."""
        if self._dense:
            return self._data
        out = array(self.typecode)
        for row in self:
            out.extend(row)
        return out
