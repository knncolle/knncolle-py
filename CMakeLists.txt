cmake_minimum_required(VERSION 3.24)

project(
    knncolle_py
    VERSION 1.0.0
    DESCRIPTION "Building the knncolle_py shared library"
    LANGUAGES CXX
)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_lib_knncolle
    lib/annoy.cpp
    lib/exhaustive.cpp
    lib/generic_build_index.cpp
    lib/generic_find_all.cpp
    lib/generic_find_knn.cpp
    lib/generic_query_all.cpp
    lib/generic_query_knn.cpp
    lib/generic_save_index.cpp
    lib/hnsw.cpp
    lib/init.cpp
    lib/kmknn.cpp
    lib/vptree.cpp
    lib/load_index.cpp
)

target_include_directories(_lib_knncolle PRIVATE "src/knncolle/include")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import assorthead; print(assorthead.includes())"
    OUTPUT_VARIABLE ASSORTHEAD_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_knncolle PRIVATE "${ASSORTHEAD_INCLUDE_DIR}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import mattress; print(mattress.includes())"
    OUTPUT_VARIABLE MATTRESS_INCLUDE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
target_include_directories(_lib_knncolle PRIVATE "${MATTRESS_INCLUDE_DIR}")

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(_lib_knncolle PRIVATE -Wall -Wpedantic -Wextra)
endif()

set_property(TARGET _lib_knncolle PROPERTY CXX_STANDARD 17)
install(TARGETS _lib_knncolle LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
