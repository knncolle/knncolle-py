from functools import singledispatch
from typing import Any
import numpy

from ._classes import Parameters, Index
from ._define_builder import define_builder
from . import _lib_knncolle as lib


@singledispatch
def build_index(param: Parameters, x: Any, **kwargs) -> Index:
    """
    Build a search index for a given nearest neighbor search algorithm.
    The default method calls :py:func:`~knncolle.define_builder` to obtain an algorithm-specific factory that builds the index from ``x``.

    Args:
        param:
            Parameters for a particular search algorithm.

        x:
            Matrix of coordinates for the observations to be searched.
            This is usually a double-precision row-major NumPy matrix where the rows are observations and columns are dimensions;
            otherwise, it can be any matrix-like object that is supported by :py:func:`~mattress.initialize`.

        kwargs:
            Additional arguments to be passed to individual methods.

    Returns:
        Instance of as :py:class:`~knncolle.Index` subclass, to be used in functions like :py:func:`~knncolle.find_knn`.

    Examples:
        >>> import knncolle
        >>> params = knncolle.KmknnParameters()
        >>> import numpy
        >>> y = numpy.random.rand(200, 10)
        >>> idx = knncolle.build_index(params, y)
        >>> type(idx)
    """
    builder, cls = define_builder(param)

    if isinstance(x, numpy.ndarray):
        fun = lib.generic_build_numpy
    else:
        import mattress
        host = mattress.initialize(x) # hold reference to avoid GC.
        x = host.ptr
        fun = lib.generic_build_mattress

    prebuilt = fun(builder.ptr, x)
    return cls(prebuilt)
