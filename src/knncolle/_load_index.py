from typing import Callable
import os

from ._classes import Index 
from . import _lib_knncolle as lib
from ._annoy import AnnoyIndex
from ._exhaustive import ExhaustiveIndex 
from ._hnsw import HnswIndex 
from ._kmknn import KmknnIndex 
from ._vptree import VptreeIndex 


_loading_globals = { "generic": {}, "other": {} }


_initialized = False
def _initialize_loaders():
    global _initialized
    if not _initialized:
        lib.initialize_load_index_registry()
        register_load_generic_index_class("knncolle_annoy::Annoy", AnnoyIndex)
        register_load_generic_index_class("knncolle::Bruteforce", ExhaustiveIndex)
        register_load_generic_index_class("knncolle_hnsw::Hnsw", HnswIndex)
        register_load_generic_index_class("knncolle_kmknn::Kmknn", KmknnIndex)
        register_load_generic_index_class("knncolle::Vptree", VptreeIndex)
        _initialized = True


def load_index(dir: str, **kwargs) -> Index:
    """
    Load a :py:class:`~knncolle.Index` object from its on-disk representation back into the current Python session. 

    As discussed in :py:func:`~knncolle.save_index`, it is expected that the on-disk representation is loaded in the same Python environment that was used to save it.

    Developers should use :py:func:`~register_load_index_function` to add loading functions for their own search algorithms.

    Args:
        dir: 
            Path to a directory in which the original index was saved.
            This should be the same as the argument passed to :py:func:`~knncolle.save_index`.

        kwargs:
            Additional arguments passed to specific methods.

    Returns:
        A :py:class:`~knncolle.Index` object, created from files inside ``dir``.

    Examples:
        >>> import knncolle
        >>> import numpy
        >>> y = numpy.random.rand(100, 5)
        >>> idx = knncolle.build_index(knncolle.VptreeParameters(), y)
        >>>
        >>> import tempfile
        >>> tmp = tempfile.mkdtemp()
        >>> knncolle.save_index(idx, tmp)
        >>>
        >>> knncolle.load_index(tmp)
    """

    with open(os.path.join(dir, "ALGORITHM"), "r") as handle:
        algo = handle.read()

    global _loading_globals
    other_globals = _loading_globals["other"]
    if algo in other_globals:
        return other_globals[algo](dir, **kwargs)

    # Just in case we're dealing with a cosine-normalized thingy.
    if algo == "knncolle::L2Normalized":
        with open(os.path.join(dir, "INDEX", "ALGORITHM"), "r") as handle:
            algo = handle.read()

    _initialize_loaders()
    ptr = lib.load_index(dir)
    try:
        return _loading_globals["generic"][algo](ptr, **kwargs)
    except:
        lib.free_prebuilt(ptr)


def get_load_generic_index_registry() -> int:
    """
    Retrieve a pointer to the global registry for loading :py:class:`~knncolle.GenericIndex` objects.

    If a third-party developer implements a new search algorithm in the form of C++ subclasses of the various **knncolle** interfaces,
    they can call this function to access the registry and add a loading method for their algorithm.
    They should also call :py:func:`~register.load_generic_index_class` to specify a constructor function for the corresponding :py:class:`~knncolle.GenericIndex` subclass.

    Returns:
        A ``std::uintptr_t` that can be converted to a pointer to a global registry using the ``knncolle_py::cast_load_prebuilt_registry()`` function in ``knncolle_py.h``.
        See the documentation for ``knncolle::load_prebuilt_registry()`` for more details.
    """
    return lib.get_load_index_registry()


def register_load_generic_index_class(name: str, cls: Callable):
    """
    Register a constructor for a :py:class:`~knncolle.GenericIndex` subclass.
    This will be used by :py:func:`~load_index` to load the corresponding on-disk representation into the current Python session.

    Args:
        name:
            Name of the neighbor search algorithm implemented by this subclass.
            
        cls:
            Function that accepts a ``std::uintptr_t`` to a ``knncolle::Prebuilt`` instance, along with any other additional arguments.
            It should return an instance of the appropriate :py:class:`~knncolle.GenericIndex` subclass.

    Returns:
        The constructor for this algorithm's subclass is registered for all future uses of :py:func:`~load_index`.
    """
    global _loading_globals
    gen_globals = _loading_globals["generic"]
    gen_globals[name] = cls


def register_load_index_function(name: str, fun: Callable):
    """
    Register a function to load an :py:class:`~knncolle.Index` subclass from its on-disk representation in :py:func:`~load_index`.

    Args:
        name:
            Name of the neighbor search algorithm implemented by this subclass.
            
        cls:
            Function that accepts a directory path (see documentation for :py:func:`~load_index`) plus any number of additional arguments.
            It should return an instance of the appropriate :py:class:`~knncolle.Index` subclass.

    Returns:
        The loading function is registered for all future uses of :py:func:`~load_index`.
    """

    global _loading_globals
    other_globals = _loading_globals["other"]
    other_globals[name] = fun




