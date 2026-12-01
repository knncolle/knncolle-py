#include "knncolle_py.h"

#include "pybind11/pybind11.h"
#include "pybind11/numpy.h"
#include "pybind11/stl.h"

#include "sanisizer/sanisizer.hpp"

#include "utils.h"

#include <cstdint>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <vector>
#include <algorithm>

pybind11::object generic_find_knn(
    std::uintptr_t prebuilt_ptr,
    const NeighborVector& num_neighbors,
    const bool force_variable_neighbors,
    std::optional<ChosenVector> chosen,
    const int num_threads,
    const bool last_distance_only,
    bool report_index,
    bool report_distance
) {
    const auto& prebuilt = knncolle_py::cast_prebuilt(prebuilt_ptr)->ptr;
    const auto nobs = prebuilt->num_observations();

    // Checking if we have to handle subsets.
    auto num_output = nobs;
    const knncolle_py::Index* subset_ptr = NULL;
    if (chosen.has_value()) {
        const auto& subset = *chosen;
        num_output = subset.size();

        for (I<decltype(num_output)> i = 0; i < num_output; ++i) {
            const auto s = subset.at(i);
            if (s >= nobs) { // no need to check for negatives, as the index is unsigned. 
                throw std::runtime_error("'subset' contains out-of-range indices");
            } 
        }
        subset_ptr = static_cast<const knncolle_py::Index*>(subset.request().ptr);
    }

    // Checking that the 'k' is valid.
    auto sanitize_k = [&](knncolle_py::Index k) -> knncolle_py::Index {
        if (k < nobs) {
            return k;
        }
        //Rcpp::warning("'k' capped at the number of observations minus 1");
        if (nobs >= 1) {
            return nobs - 1;
        } else {
            return 0;
        }
    };

    bool is_k_variable = false;
    knncolle_py::Index const_k = 0;
    std::vector<knncolle_py::Index> variable_k;

    if (num_neighbors.size() != 1 || force_variable_neighbors) {
        is_k_variable = true;
        if (!sanisizer::is_equal(num_neighbors.size(), num_output)) {
            throw std::runtime_error("length of 'k' must be equal to the number of points in the index or 'subset'");
        }

        sanisizer::resize(variable_k, num_output);
        for (I<decltype(num_output)> o = 0; o < num_output; ++o) {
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
        last_d = sanisizer::create<pybind11::array_t<knncolle_py::Data> >(num_output);
        out_d_ptr = static_cast<knncolle_py::Data*>(last_d.request().ptr);
        report_index = false;
        report_distance = true;

    } else if (is_k_variable) {
        if (report_index) {
            sanisizer::resize(var_i, num_output);
        }
        if (report_distance) {
            sanisizer::resize(var_d, num_output);
        }

    } else {
        out_i_ptr = prepare_output(const_i, report_index, const_k, num_output);
        out_d_ptr = prepare_output(const_d, report_distance, const_k, num_output);
    }

    knncolle::parallelize(num_threads, num_output, [&](int, knncolle_py::Index start, knncolle_py::Index length) {
        auto searcher = prebuilt->initialize();
        std::vector<knncolle_py::Index> tmp_i;
        std::vector<knncolle_py::Data> tmp_d;

        for (knncolle_py::Index o = start, end = start + length; o < end; ++o) {
            searcher->search(
                (subset_ptr != NULL ? subset_ptr[o] : o),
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

void init_generic_find_knn(pybind11::module& m) {
    m.def("generic_find_knn", &generic_find_knn);
}
