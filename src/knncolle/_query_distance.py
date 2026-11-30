from functools import singledispatch
from typing import Sequence, Optional, Union
import numpy

from ._classes import Index, GenericIndex
from . import _lib_knncolle as lib
from ._utils import process_num_neighbors, process_subset


@singledispatch
def query_distance(
    X: Index,
    query: numpy.ndarray,
    num_neighbors: Union[int, Sequence],
    num_threads: int = 1,
    **kwargs
) -> numpy.ndarray:
    """
    Find the distance to the k-th nearest neighbor in the search index for each observation in the query dataset.

    Args:
        X:
            A prebuilt search index.

        query:
            Matrix of coordinates for the query observations.
            This is usually a double-precision row-major NumPy matrix where the rows are dimensions and columns are observations;
            otherwise, it can be any matrix-like object that is supported by :py:func:`~mattress.initialize`.
            The number of dimensions should be consistent with that in ``X``.

        num_neighbors:
            Number of nearest neighbors in ``X`` at which to compute the distance from each observation in ``query``, i.e., k.
            This is automatically capped at the total number of observations in ``X``.

            Alternatively, this may be a sequence of integers of length equal to the number of observations in ``query``.
            Each element should specify the neighbor at which to compute the distance for each observation.

        num_threads:
            Number of threads to use for the search.

        kwargs:
            Additional arguments to pass to specific methods.

    Returns:
        A NumPy array of length equal to the number of observations in ``query`` containing the distance to the ``num_neighbors``-th point in ``X`` for each observation.

    Raises:
        NotImplementedError: if no method was implemented for this particular :py:class:`~knncolle.Index` subclass. 

    Examples:
        >>> import knncolle
        >>> import numpy
        >>> y = numpy.random.rand(100, 5)
        >>> idx = knncolle.build_index(knncolle.KmknnParameters(), y)
        >>> query = numpy.random.rand(10, 5)
        >>> dist = knncolle.query_distance(idx, query, 10)
    """
    raise NotImplementedError("no available method for '" + str(type(X)) + "'")


@query_distance.register
def _query_distance_generic(
    X: GenericIndex,
    query: numpy.ndarray,
    num_neighbors: Union[int, Sequence],
    num_threads: int = 1,
    **kwargs
) -> numpy.ndarray:
    num_neighbors, force_variable = process_num_neighbors(num_neighbors)

    if isinstance(query, numpy.ndarray):
        return lib.generic_query_knn_numpy(
            X.ptr, 
            query,
            num_neighbors,
            force_variable,
            num_threads, 
            True,
            False,
            False
        )
    else: 
        import mattress
        qix = mattress.initialize(query)
        return lib.generic_query_knn_mattress(
            X.ptr, 
            qix.ptr,
            num_neighbors,
            force_variable,
            num_threads, 
            True,
            False,
            False
        )
