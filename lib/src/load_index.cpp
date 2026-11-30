#include "knncolle_py.h"
#include "pybind11/pybind11.h"

#include "knncolle/knncolle.hpp"
#include "knncolle_kmknn/knncolle_kmknn.hpp"
#include "knncolle_hnsw/knncolle_hnsw.hpp"
#include "knncolle_annoy/knncolle_annoy.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

std::uintptr_t load_index(std::string prefix) {
    auto tmp = std::make_unique<knncolle_py::WrappedPrebuilt>();
    tmp->ptr.reset(knncolle::load_prebuilt_raw<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>(prefix));
    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(tmp.release()));
}

void initialize_load_index_registry() {
    knncolle::register_load_euclidean_distance<knncolle_py::MatrixValue, knncolle_py::Distance>();
    knncolle::register_load_manhattan_distance<knncolle_py::MatrixValue, knncolle_py::Distance>();

    auto& reg = knncolle::load_prebuilt_registry<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>();

    typedef knncolle::Prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>* PrebuiltPtr;

    reg[knncolle::bruteforce_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        return knncolle::load_bruteforce_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>(dir);
    };

    reg[knncolle::vptree_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        return knncolle::load_vptree_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>(dir);
    };

    reg[knncolle::l2normalized_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        auto config = knncolle::load_l2normalized_prebuilt_types(dir);
        if (config.normalized != knncolle::get_numeric_type<knncolle_py::Distance>()) {
            throw std::runtime_error("unexpected type for the L2Normalized index");
        }
        return knncolle::load_l2normalized_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance, knncolle_py::Distance>(dir);
    };

    reg[knncolle_kmknn::kmknn_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        auto config = knncolle_kmknn::load_kmknn_prebuilt_types(dir);
        if (config.kmeansfloat != knncolle::get_numeric_type<knncolle_py::Distance>()) {
            throw std::runtime_error("unexpected type for the k-means centroids");
        }
        return knncolle_kmknn::load_kmknn_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>(dir);
    };

    reg[knncolle_annoy::annoy_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        auto config = knncolle_annoy::load_annoy_prebuilt_types(dir);
        if (config.index != knncolle::get_numeric_type<std::uint32_t>()) {
            throw std::runtime_error("unexpected type for the Annoy index");
        }
        if (config.data != knncolle::get_numeric_type<float>()) {
            throw std::runtime_error("unexpected type for the Annoy data");
        }

        if (config.distance == "euclidean") {
            return knncolle_annoy::load_annoy_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance, Annoy::Euclidean>(dir);
        } else if (config.distance != "manhattan") {
            throw std::runtime_error("unknown Annoy distance");
        }
        return knncolle_annoy::load_annoy_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance, Annoy::Manhattan>(dir);
    };

    reg[knncolle_hnsw::hnsw_prebuilt_save_name] = [](const std::filesystem::path& dir) -> PrebuiltPtr {
        auto config = knncolle_hnsw::load_hnsw_prebuilt_types(dir);
        if (config.data != knncolle::get_numeric_type<float>()) {
            throw std::runtime_error("unexpected type for the HNSW data");
        }
        return knncolle_hnsw::load_hnsw_prebuilt<knncolle_py::Index, knncolle_py::MatrixValue, knncolle_py::Distance>(dir);
    };
}

std::uintptr_t get_load_index_registry() {
    auto& reg = knncolle::load_prebuilt_registry<int, double, double>();
    return reinterpret_cast<std::uintptr_t>(static_cast<void*>(&reg));
}

void init_load_prebuilt(pybind11::module& m) {
    m.def("load_index", &load_index);
    m.def("initialize_load_index_registry", &initialize_load_index_registry);
    m.def("get_load_index_registry", &get_load_index_registry);
}
