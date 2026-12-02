from abc import ABC
from . import _lib_knncolle as lib
from functools import singledispatch
import warnings


class Parameters(ABC):
    """
    Abstract base class for the parameters of a nearest neighbor search.
    Each search algorithm should implement a subclass that contains the relevant parameters for controlling index construction or search.
    An instance of a ``Parameters`` subclass can be passed to :py:func:`~knncolle.build_index` to create an instance of corresponding :py:class:`~Index` subclass,
    or to :py:func:`~knncolle.define_builder` to create a :py:class:`~Builder`.
    """
    pass


class Builder:
    """
    Pointer to a search index builder, i.e., ``knncolle_py::WrappedBuilder``, typically created by :py:func:`~knncolle.define_builder`.
    If implemented for an algorithm, it will be called by :py:func:`~knncolle.build_index` to create an instance of corresponding :py:class:`~knncolle.GenericIndex` subclass.
    This pointer can also be passed into package C++ code to build a new neighbor search index via the **knncolle** C++  library.
    The associated memory is automatically freed upon garbage collection.

    Examples:
        >>> import knncolle
        >>> builder = knncolle.define_builder(knncolle.KmknnParameters())
        >>> builder[0].ptr # pass this into C++ code as a std::uintptr_t.
    """

    def __init__(self, ptr: int):
        """
        Args:
            ptr:
                Address of a ``knncolle_py::WrappedBuilder``.
        """
        self._ptr = ptr

    def __del__(self):
        """Frees the builder in C++."""
        lib.free_builder(self._ptr)

    @property
    def ptr(self) -> int:
        """Address of a ``knncolle_py::WrappedBuilder``, to be passed into C++ as a ``std::uintptr_t``; see ``knncolle_py.h`` for details."""
        return self._ptr


class Index(ABC):
    """
    Abstract base class for a prebuilt nearest neighbor-search index.
    Each search algorithm should implement its own subclass.
    Instances of a subclass are typically created by :py:class:`~knncolle.build_index` with an appropriate :py:class:`~Parameters` instance.

    Developers of an ``Index`` subclass are expected to provide methods for the following generics:

    - :py:func:`~num_observations`
    - :py:func:`~num_dimensions`

    They may also provide methods for any number of these generics:

    - :py:func:`~knncolle.find_knn`
    - :py:func:`~knncolle.find_distance`
    - :py:func:`~knncolle.find_neighbors`
    - :py:func:`~knncolle.query_knn`
    - :py:func:`~knncolle.query_distance`
    - :py:func:`~knncolle.query_neighbors`
    """
    pass


class GenericIndex(Index):
    """
    Abstract base class for a prebuilt nearest neighbor-search index that holds an address to a ``knncolle_py::WrappedPrebuilt`` instance in C++.
    This pointer can be passed into package C++ code to execute nearest neighbor searches via the **knncolle** C++ library.
    The associated memory is automatically freed upon garbage collection.

    A search algorithm is allowed to use a ``GenericIndex`` subclass if the algorithm is implemented via **knncolle**'s C++ interface.
    If so, methods for all generics (e.g., :py:func:`~knncolle.find_knn` and friends) are automatically implemented.

    Examples:
        >>> import knncolle
        >>> import numpy
        >>> y = numpy.random.rand(200, 10)
        >>> idx = knncolle.build_index(knncolle.KmknnParameters(), y)
        >>> idx.ptr # pass this into C++ code as a std::uintptr_t.
        >>> knncolle.num_observations(idx)
        >>> knncolle.num_dimensions(idx)
    """

    def __init__(self, ptr: int):
        """
        Args:
            ptr:
                Address of a ``knncolle_py::WrappedPrebuilt``.
        """
        self._ptr = ptr

    @property
    def ptr(self) -> int:
        """Address of a ``knncolle_py::WrappedPrebuilt``, to be passed into C++ as a ``uintptr_t``; see ``knncolle_py.h`` for details."""
        return self._ptr

    def __del__(self):
        """Frees the index in C++."""
        lib.free_prebuilt(self._ptr)

    def num_observations(self):
        warnings.warn("use 'num_observations(X)' instead", category=FutureWarning)
        return num_observations(self)

    def num_dimensions(self):
        warnings.warn("use 'num_dimensions(X)' instead", category=FutureWarning)
        return num_dimensions(self)


@singledispatch
def num_observations(X: Index) -> int:
    """
    Args:
        X:
            An :py:class:`~Index` object.

    Returns:
        Number of observations in this index.
    """
    raise NotImplementedError("no available method for '" + str(type(X)) + "'")


@num_observations.register
def _num_observations_generic(X: GenericIndex) -> int:
    return lib.generic_num_obs(X._ptr)


@singledispatch
def num_dimensions(X: Index) -> int:
    """
    Args:
        X:
            An :py:class:`~Index` object.

    Returns:
        Number of dimensions in this index.
    """
    raise NotImplementedError("no available method for '" + str(type(X)) + "'")


@num_dimensions.register
def _num_dimensions_generic(X: GenericIndex) -> int:
    return lib.generic_num_dims(X._ptr)
