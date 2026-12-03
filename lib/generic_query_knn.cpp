#include "knncolle_py.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "sanisizer/sanisizer.hpp"

#include "utils.h"

#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>

template<class Query_>
pybind11::object generic_query_knn_base(
    std::uintptr_t prebuilt_ptr,
    const Query_& query,
    const NeighborVector& num_neighbors,
    const bool force_variable_neighbors,
    const int num_threads,
    const bool last_distance_only,
    bool report_index,
    bool report_distance
) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    const auto nobs = prebuilt->num_observations();
    const auto ndim = prebuilt->num_dimensions();

    // Remember, all input NumPy matrices are row-major layouts with observations in rows.
    const auto nquery = sanisizer::cast<knncolle_py::Index>(query.nobs());
    if (!sanisizer::is_equal(query.ndim(), ndim)) {
        throw std::runtime_error("mismatch in dimensionality between index and 'query'");
    }

    // Checking that 'k' is valid.
    auto sanitize_k = [&](knncolle_py::Index k) -> knncolle_py::Index {
        if (k <= nobs) {
            return k;
        }
        //Rcpp::warning("'k' capped at the number of observations");
        return nobs;
    };

    bool is_k_variable = false;
    knncolle_py::Index const_k = 0;
    std::vector<knncolle_py::Index> variable_k;
    if (num_neighbors.size() != 1 || force_variable_neighbors) {
        is_k_variable = true;
        if (!sanisizer::is_equal(num_neighbors.size(), nquery)) {
            throw std::runtime_error("length of 'k' must be equal to the number of points in the index or 'subset'");
        }

        sanisizer::resize(variable_k, nquery);
        for (I<decltype(nquery)> o = 0; o < nquery; ++o) {
            variable_k[o] = sanitize_k(num_neighbors.at(o));
        }
    } else {
        const_k = sanitize_k(num_neighbors.at(0));
    }

    // Formatting all the possible output containers.
    OutputMatrix<knncolle_py::Index> const_i;
    OutputMatrix<knncolle_py::Data> const_d;
    pybind11::array_t<knncolle_py::Data> last_d;
    knncolle_py::Index* out_i_ptr = NULL; 
    knncolle_py::Data* out_d_ptr = NULL; 
    std::vector<std::vector<knncolle_py::Index> > var_i;
    std::vector<std::vector<knncolle_py::Data> > var_d;

    if (last_distance_only) {
        last_d = sanisizer::create<pybind11::array_t<knncolle_py::Data> >(nquery);
        out_d_ptr = static_cast<knncolle_py::Data*>(last_d.request().ptr);
        report_index = false;
        report_distance = true;

    } else if (is_k_variable) {
        if (report_index) {
            sanisizer::resize(var_i, nquery);
        }
        if (report_distance) {
            sanisizer::resize(var_d, nquery);
        }

    } else {
        out_i_ptr = prepare_output(const_i, report_index, const_k, nquery);
        out_d_ptr = prepare_output(const_d, report_distance, const_k, nquery);
    }

    knncolle::parallelize(num_threads, nquery, [&](int, knncolle_py::Index start, knncolle_py::Index length) {
        auto searcher = prebuilt->initialize();
        auto qwork = query.create_workspace(start, length);
        std::vector<knncolle_py::Index> tmp_i;
        std::vector<knncolle_py::Data> tmp_d;

        for (knncolle_py::Index o = start, end = start + length; o < end; ++o) {
            searcher->search(
                query.next(qwork),
                (is_k_variable ? variable_k[o] : const_k),
                (report_index ? &tmp_i : NULL),
                (report_distance ? &tmp_d : NULL)
            );

            if (report_index) {
                if (is_k_variable) {
                    var_i[o].swap(tmp_i);
                } else {
                    std::copy_n(tmp_i.begin(), const_k, out_i_ptr + sanisizer::product_unsafe<std::size_t>(o, const_k));
                }
            }

            if (report_distance) {
                if (last_distance_only) {
                    out_d_ptr[o] = (tmp_d.empty() ? 0 : tmp_d.back());
                } else if (is_k_variable) {
                    var_d[o].swap(tmp_d);
                } else {
                    std::copy_n(tmp_d.begin(), const_k, out_d_ptr + sanisizer::product_unsafe<std::size_t>(o, const_k));
                }
            }
        }
    });

    if (last_distance_only) {
        return last_d;

    } else if (is_k_variable) {
        pybind11::tuple output(2);
        if (report_index) {
            output[0] = format_range_output(var_i);
        } else {
            output[0] = pybind11::none();
        }
        if (report_distance) {
            output[1] = format_range_output(var_d);
        } else {
            output[1] = pybind11::none();
        }
        return output;

    } else {
        pybind11::tuple output(2);
        if (report_index) {
            output[0] = const_i;
        } else {
            output[0] = pybind11::none();
        }
        if (report_distance) {
            output[1] = const_d;
        } else {
            output[1] = pybind11::none();
        }
        return output;
    }
}

pybind11::object generic_query_knn_numpy(
    std::uintptr_t prebuilt_ptr,
    const DataMatrix& query,
    const NeighborVector& num_neighbors,
    const bool force_variable_neighbors,
    const int num_threads,
    const bool last_distance_only,
    bool report_index,
    bool report_distance
) {
    return generic_query_knn_base(
        prebuilt_ptr,
        NumpyQuery(query),
        num_neighbors,
        force_variable_neighbors,
        num_threads,
        last_distance_only,
        report_index,
        report_distance
    );
}

pybind11::object generic_query_knn_mattress(
    std::uintptr_t prebuilt_ptr,
    std::uintptr_t query_ptr,
    const NeighborVector& num_neighbors,
    const bool force_variable_neighbors,
    const int num_threads,
    const bool last_distance_only,
    bool report_index,
    bool report_distance
) {
    return generic_query_knn_base(
        prebuilt_ptr,
        MattressQuery(*(mattress::cast(query_ptr)->ptr)),
        num_neighbors,
        force_variable_neighbors,
        num_threads,
        last_distance_only,
        report_index,
        report_distance
    );
}

void init_generic_query_knn(pybind11::module& m) {
    m.def("generic_query_knn_numpy", &generic_query_knn_numpy);
    m.def("generic_query_knn_mattress", &generic_query_knn_mattress);
}
