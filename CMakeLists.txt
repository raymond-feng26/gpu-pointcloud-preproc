cmake_minimum_required(VERSION 3.18)
project(gpu_pointcloud_preproc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(PCP_WITH_PCL  "Build the PCL baseline backend" ON)
option(PCP_WITH_CUDA "Build the CUDA backend"         OFF)

add_library(pcp_core
  src/io.cpp
  src/compare.cpp
  src/cpu/cpu_pipeline.cpp
  src/cpu/no_backend.cpp)
target_include_directories(pcp_core PUBLIC include)
target_compile_options(pcp_core PRIVATE -Wall -Wextra)

if(PCP_WITH_PCL)
  find_package(PCL QUIET COMPONENTS common filters)
  if(PCL_FOUND)
    message(STATUS "PCL ${PCL_VERSION}: building pcl backend")
    target_sources(pcp_core PRIVATE src/cpu/pcl_pipeline.cpp)
    target_include_directories(pcp_core PRIVATE ${PCL_INCLUDE_DIRS})
    target_link_libraries(pcp_core PUBLIC ${PCL_LIBRARIES})
    target_compile_definitions(pcp_core PRIVATE PCP_HAVE_PCL)
  else()
    message(STATUS "PCL not found: pcl backend disabled")
  endif()
endif()

if(PCP_WITH_CUDA)
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # "native" = the GPU in this machine (CMake >= 3.24). 89 = RTX 40xx (Ada).
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 89)
    endif()
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  target_sources(pcp_core PRIVATE src/gpu/gpu_pipeline.cu)
  target_compile_definitions(pcp_core PRIVATE PCP_HAVE_CUDA)
  # -lineinfo lets Nsight Compute map hot spots back to source lines.
  target_compile_options(pcp_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
  message(STATUS "CUDA backend enabled (arch ${CMAKE_CUDA_ARCHITECTURES})")
endif()

add_executable(pcp_bench bench/bench.cpp)
target_link_libraries(pcp_bench PRIVATE pcp_core)

add_executable(pcp_check bench/check_backends.cpp)
target_link_libraries(pcp_check PRIVATE pcp_core)

add_executable(gen_synthetic tools/gen_synthetic.cpp)
target_link_libraries(gen_synthetic PRIVATE pcp_core)

enable_testing()
add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE pcp_core)
add_test(NAME test_cpu COMMAND test_cpu)
