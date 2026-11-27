cmake_minimum_required(VERSION 3.26.0)

include(FetchContent)

project(EXACHEM VERSION 0.0.0 LANGUAGES C CXX Fortran)
include(${PROJECT_SOURCE_DIR}/cmake/check_user_env.cmake)

find_package( CMakeBuild QUIET )

if( NOT ${CMakeBuild_FOUND} )
  if (NOT CMSB_TAG)
    set(CMSB_TAG main)
    if (ENABLE_DEV_MODE)
      set(CMSB_TAG develop)
    endif()
  endif()

  FetchContent_Declare(
    CMakeBuild
    GIT_REPOSITORY https://github.com/NWChemEx/CMakeBuild.git
    GIT_TAG ${CMSB_TAG}
  )

  FetchContent_MakeAvailable( CMakeBuild )
  set(CMSB_MACROS ${CMakeBuild_SOURCE_DIR}/cmake/macros)

  FetchContent_MakeAvailable( linalg-cmake-modules )
  set(CMSB_LAM_PATH ${linalg-cmake-modules_SOURCE_DIR})
endif()

set(CMSB_PROJECTS EXACHEM)

set(EXACHEM_DEPENDENCIES TAMM)

set(PRE_CONFIGURE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/cmake/exachem_git.hpp.in")
set(POST_CONFIGURE_FILE "${CMAKE_CURRENT_BINARY_DIR}/stage/${CMAKE_INSTALL_PREFIX}/include/exachem/exachem_git.hpp")
set(GIT_IGNORE_UNTRACKED TRUE)
set(GIT_FAIL_IF_NONZERO_EXIT FALSE)
set(GIT_ONLY_TRACK_DIRS exachem)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/git_watcher.cmake)

set(BUILD_TESTS OFF)

if(DEFINED MODULES AND (NOT "${MODULES}" STREQUAL ""))
  list(TRANSFORM MODULES TOUPPER)
else()
  message(FATAL_ERROR "Modules not specified")
endif()
message(STATUS "MODULES TO BE BUILT = ${MODULES}")

set(EXACHEM_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/exachem)
set(EXACHEM_METHODS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/methods)

if(NOT CMAKE_BUILD_TYPE)
  set (CMAKE_BUILD_TYPE Release)
endif()

if(TAMM_ENABLE_CUDA)
  set(EXACHEM_ENABLE_CUDA ON)
elseif(TAMM_ENABLE_HIP)
  set(EXACHEM_ENABLE_HIP ON)
elseif(TAMM_ENABLE_DPCPP)
  set(EXACHEM_ENABLE_DPCPP ON)
endif()

if(TAMM_ENABLE_ELPA)
  set(EXACHEM_ENABLE_ELPA ON)
endif()

if(TAMM_ENABLE_PYTHON)
  set(EXACHEM_ENABLE_PYTHON ON)
endif()

set(CMSB_BASISSET_DIR ${CMAKE_CURRENT_SOURCE_DIR}/exachem/basis)

# IRIS: ExaChem runs the DUCC-QFLOW VQE itself and evaluates each energy with IRIS "qiree" tasks
# (iris/qiree.h -> QIR-EE libcqiree -> NWQ-Sim), in exachem/cc/ducc/qflow_iris.cpp.
# CMakeBuild forwards only a fixed set of options to the inner ExaChem build, so the define and include
# path travel in MODULE_CXX_FLAGS and the library in TAMM_EXTRA_LIBS (both are forwarded).
option(USE_IRIS "Run QFLOW VQE energies as IRIS qiree tasks (requires USE_NWQSIM)" OFF)
if(USE_IRIS)
  if(NOT USE_NWQSIM)
    message(FATAL_ERROR "USE_IRIS=ON requires USE_NWQSIM=ON")
  endif()
  if(NOT IRIS_ROOT AND DEFINED ENV{IRIS})
    set(IRIS_ROOT $ENV{IRIS})   # exported by <iris-install>/setup.source
  endif()
  if(NOT IRIS_ROOT OR NOT EXISTS "${IRIS_ROOT}/include/iris/qiree.h")
    message(FATAL_ERROR "USE_IRIS=ON: set -DIRIS_ROOT=<iris install prefix> (containing include/iris/qiree.h)")
  endif()
  find_library(IRIS_LIBRARY iris PATHS "${IRIS_ROOT}/lib" "${IRIS_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
  get_filename_component(IRIS_LIBDIR "${IRIS_LIBRARY}" DIRECTORY)
  message(STATUS "IRIS enabled: ${IRIS_ROOT} (${IRIS_LIBRARY})")
  list(APPEND MODULE_CXX_FLAGS -DUSE_IRIS -I${IRIS_ROOT}/include)
  string(STRIP "${TAMM_EXTRA_LIBS} -Wl,-rpath,${IRIS_LIBDIR} ${IRIS_LIBRARY}" TAMM_EXTRA_LIBS)
endif()
build_cmsb_module(${CMAKE_CURRENT_LIST_DIR})

