cmake_minimum_required(VERSION 3.15)
project(trajopt_grad_hess LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED PATHS ${pybind11_DIR})
endif()

set(TRAJOPT_CORE_SOURCES
  bspline.cpp
  grid_sdf.cpp
  grad_hess_core.cpp
)

pybind11_add_module(trajopt_grad_hess
  bindings.cpp
  ${TRAJOPT_CORE_SOURCES}
)

target_include_directories(trajopt_grad_hess PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(trajopt_grad_hess PRIVATE -O3 -ffast-math)

add_executable(bench_txt
  bench_txt.cpp
  ${TRAJOPT_CORE_SOURCES}
)
target_include_directories(bench_txt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(bench_txt PRIVATE -O3 -ffast-math)
