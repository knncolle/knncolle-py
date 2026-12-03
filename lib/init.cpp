#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

void init_annoy(pybind11::module&);
void init_exhaustive(pybind11::module&);
void init_generic_build_index(pybind11::module&);
void init_generic_find_all(pybind11::module&);
void init_generic_find_knn(pybind11::module&);
void init_generic_query_all(pybind11::module&);
void init_generic_query_knn(pybind11::module&);
void init_generic_save_index(pybind11::module&);
void init_hnsw(pybind11::module&);
void init_kmknn(pybind11::module&);
void init_vptree(pybind11::module&);
void init_load_prebuilt(pybind11::module&);

PYBIND11_MODULE(_lib_knncolle, m, pybind11::mod_gil_not_used()) {
    init_annoy(m);
    init_exhaustive(m);
    init_generic_build_index(m);
    init_generic_find_all(m);
    init_generic_find_knn(m);
    init_generic_query_all(m);
    init_generic_query_knn(m);
    init_generic_save_index(m);
    init_hnsw(m);
    init_kmknn(m);
    init_vptree(m);
    init_load_prebuilt(m);
}
