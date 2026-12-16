cmake_minimum_required(VERSION 3.10.2)

# CMAKE to create the shared library of the quantum gate decomposition project

# set the project name and version
project(CQGD VERSION 1.9.9)

# reuse compilation time linking for use runtime linking 
SET(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

# Configure RPATH to prioritize conda libraries and avoid conflicts
if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
    set(CONDA_LIB_DIR "${CONDA_PREFIX}/lib")
    # Add conda lib directory to BUILD_RPATH to prioritize conda libraries at runtime
    set(CMAKE_BUILD_RPATH "${CONDA_LIB_DIR}" ${CMAKE_BUILD_RPATH})
    set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)
    # Suppress RPATH warnings when conda libraries are prioritized
    # These warnings occur because system libraries might conflict with conda libraries,
    # but BUILD_RPATH ensures conda libraries are found first
    if(POLICY CMP0144)
        cmake_policy(SET CMP0144 NEW)
    endif()
    message(STATUS "Configured BUILD_RPATH to prioritize conda libraries: ${CONDA_LIB_DIR}")
endif()

# Eigen 5 requires C++14.  Keep one explicit project-wide baseline so fetched
# and system-installed Eigen builds compile with identical language features.
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON) #for lib not just dll when no exports

# Export compile commands for clang-tidy and other tools
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# include CMAKE modules
include(CheckIncludeFile)
include(CheckIncludeFileCXX)
include(CheckFunctionExists)
include(cmake/check_AVX.cmake)

# variables for compile and link options
set(CXX_FLAGS)
set(CXX_FLAGS_DEBUG)
set(CXX_FLAGS_RELEASE)
set(EXTRA_INCLUDES)
set(BLAS_DIR)
set(PYTHON_PLAT_LIB)

# Windows-specific settings
if(WIN32)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    # Increase object file path limit
    set(CMAKE_OBJECT_PATH_MAX 4096)
    # Set /bigobj flag directly in CMAKE_CXX_FLAGS to ensure it's applied globally
    # This is needed for large object files on Windows (prevents C1083 errors)
    # The /bigobj flag allows object files with more than 65535 sections
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj" CACHE STRING "Flags used by the compiler during all build types" FORCE)
    # Also set for Release and Debug configurations to ensure coverage
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /bigobj" CACHE STRING "Flags used by the compiler during release builds" FORCE)
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} /bigobj" CACHE STRING "Flags used by the compiler during debug builds" FORCE)
    message(STATUS "MSVC: Added /bigobj flag to CMAKE_CXX_FLAGS for Windows compilation")
  endif()
endif()


#enable test target
enable_testing()

option(ENABLE_AVX "Enable AVX/AVX2/AVX512 kernels and compiler flags" ON)
option(
  SQUANDER_PROFILE_BUILD
  "Opt in to profiling-friendly frame pointers (never enabled by default)"
  OFF
)

if(SKBUILD)
    message(STATUS "The project is built using scikit-build")
endif()


# find out python packages
find_package(PythonInterp)
find_package(PythonLibs)
find_package(NumPy REQUIRED)


# Detect Python version for compatibility
exec_program(${PYTHON_EXECUTABLE}
             ARGS "-c \"import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')\""
             OUTPUT_VARIABLE PYTHON_VERSION_STRING
             RETURN_VALUE PYTHON_VERSION_NOT_FOUND
            )

if(PYTHON_VERSION_NOT_FOUND)
    message(FATAL_ERROR "Python version detection failed")
endif()

message("Detected Python version: " ${PYTHON_VERSION_STRING})

# contruct library directories
# Use sysconfig for Python >= 3.10 (distutils deprecated in 3.10, removed in 3.12)
if(${PYTHON_VERSION_STRING} VERSION_GREATER_EQUAL "3.10")
    message("Using sysconfig (Python >= 3.10)")
    exec_program(${PYTHON_EXECUTABLE}
                 ARGS "-c \"import sysconfig; lib = sysconfig.get_path('purelib'); tmp = [lib + '/../..']; ret=';'.join(tmp); print(ret)\""
                 OUTPUT_VARIABLE PYTHON_SYS_PATH
                 RETURN_VALUE SYSPATH_NOT_FOUND
                )
else()
    message("Using distutils.sysconfig (Python < 3.10)")
    exec_program(${PYTHON_EXECUTABLE}
                 ARGS "-c \"from distutils.sysconfig import get_python_lib; tmp = [s + '/../..' for s in [get_python_lib()]]; ret=';'.join(tmp); print(ret)\""
                 OUTPUT_VARIABLE PYTHON_SYS_PATH
                 RETURN_VALUE SYSPATH_NOT_FOUND
                )
endif()

if(SYSPATH_NOT_FOUND)
    message(FATAL_ERROR "Python syspath not found")
endif()

message("Python syspaths: " ${PYTHON_SYS_PATH})




# contruct include directories
# Use sysconfig for Python >= 3.10 (distutils deprecated in 3.10, removed in 3.12)
if(${PYTHON_VERSION_STRING} VERSION_GREATER_EQUAL "3.10")
    exec_program(${PYTHON_EXECUTABLE}
                 ARGS "-c \"import sysconfig; lib = sysconfig.get_path('purelib'); tmp = [lib + '/../../../include']; ret=';'.join(tmp); print(ret)\""
                 OUTPUT_VARIABLE CMAKE_REQUIRED_INCLUDES
                 RETURN_VALUE SYSPATH_NOT_FOUND
                )
else()
    exec_program(${PYTHON_EXECUTABLE}
                 ARGS "-c \"from distutils.sysconfig import get_python_lib; tmp = [s + '/../../../include' for s in [get_python_lib()]]; ret=';'.join(tmp); print(ret)\""
                 OUTPUT_VARIABLE CMAKE_REQUIRED_INCLUDES
                 RETURN_VALUE SYSPATH_NOT_FOUND
                )
endif()

if(SYSPATH_NOT_FOUND)
    message(FATAL_ERROR "Python include path not found")
endif()

message("Include paths: " ${CMAKE_REQUIRED_INCLUDES})

# Prefer NumPy headers from the active PYTHON_EXECUTABLE. FindNumPy can resolve to
# a stale system path such as /usr/include -> python3.9 numpy 1.x while the env
# runs NumPy 2.x, which then fails at import with ABI/_ARRAY_API errors.
execute_process(
    COMMAND ${PYTHON_EXECUTABLE} -c "import numpy; print(numpy.get_include())"
    OUTPUT_VARIABLE NUMPY_INC_DIR_FROM_PYTHON
    RESULT_VARIABLE NUMPY_GET_INCLUDE_FAILED
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
if(NOT NUMPY_GET_INCLUDE_FAILED AND NOT "${NUMPY_INC_DIR_FROM_PYTHON}" STREQUAL "")
    set(NUMPY_INC_DIR ${NUMPY_INC_DIR_FROM_PYTHON})
    message(STATUS "Using NumPy include from PYTHON_EXECUTABLE: ${NUMPY_INC_DIR}")
else()
    set(NUMPY_INC_DIR ${NumPy_INCLUDE_DIR})
    message(STATUS "Using NumPy include from FindNumPy: ${NUMPY_INC_DIR}")
endif()


if(NOT NumPy_FOUND AND NUMPY_GET_INCLUDE_FAILED)
    message(FATAL_ERROR "NumPy headers not found")
endif()


# adding BLAS library dir if given by environment variable
if(DEFINED ENV{BLAS_LIB_DIR})
  set(BLAS_DIR "$ENV{BLAS_LIB_DIR}")
else()
  set(FIND_NUMPY_BLAS_SCRIPT "${PROJECT_SOURCE_DIR}/cmake/find_numpy_blas_dir.py")
  execute_process(
    COMMAND ${PYTHON_EXECUTABLE} ${FIND_NUMPY_BLAS_SCRIPT}
    OUTPUT_VARIABLE BLAS_DIR
    RESULT_VARIABLE NUMPY_BLAS_NOT_FOUND
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )

  # If that failed, try a simpler approach
  if(NUMPY_BLAS_NOT_FOUND OR "${BLAS_DIR}" STREQUAL "")
    execute_process(
      COMMAND ${PYTHON_EXECUTABLE} -c "import numpy, os; print(os.path.abspath(os.path.join(os.path.dirname(numpy.__file__), '..', 'lib')))"
      OUTPUT_VARIABLE BLAS_DIR
      RESULT_VARIABLE NUMPY_BLAS_NOT_FOUND2
      OUTPUT_STRIP_TRAILING_WHITESPACE
    )
  endif()
endif()

message(STATUS "BLAS_DIR: ${BLAS_DIR}")


find_package(PythonExtensions REQUIRED)


set(CMAKE_VERBOSE_MAKEFILE ON)

#################################################################
# find MPI libraries if MPI is enables by environment variable PIQUASSOBOOST_MPI

if(DEFINED ENV{QGD_MPI})
  find_package(MPI REQUIRED)

  # openmpi which has a different c++ bindings
  #add_definitions(-DOMPI_SKIP_MPICXX)

  # setting basic compile flags
  list(APPEND CXX_FLAGS_DEBUG "-D__MPI__")
  list(APPEND CXX_FLAGS_RELEASE "-D__MPI__")

  list(APPEND EXTRA_INCLUDES "${MPI_C_INCLUDE_PATH}") 

endif()

#################################################################
# find CBLAS libraries. Hints are given by numpy library directory via variable BLAS_DIR
# Provide hints to FindBLAS
set(ENV{LD_LIBRARY_PATH} "${BLAS_DIR}:$ENV{LD_LIBRARY_PATH}")

# Set up library search paths
if(BLAS_DIR AND NOT "${BLAS_DIR}" STREQUAL "")
  list(APPEND CMAKE_PREFIX_PATH "${BLAS_DIR}")
  list(APPEND CMAKE_LIBRARY_PATH "${BLAS_DIR}")
endif()

# On Windows with conda, try to find BLAS in conda environment
if(WIN32)
  # Check if we're in a conda environment
  if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
    list(APPEND CMAKE_LIBRARY_PATH "${CONDA_PREFIX}/Library/lib")
    list(APPEND CMAKE_PREFIX_PATH "${CONDA_PREFIX}/Library")
    message(STATUS "Using conda environment: ${CONDA_PREFIX}")
  endif()
endif()

# Set PATH for runtime library finding (Windows)
if(WIN32)
  if(BLAS_DIR AND NOT "${BLAS_DIR}" STREQUAL "")
    set(ENV{PATH} "${BLAS_DIR}/Library/bin;$ENV{PATH}")
  endif()
  if(DEFINED ENV{CONDA_PREFIX})
    set(ENV{PATH} "$ENV{CONDA_PREFIX}/Library/bin;$ENV{PATH}")
  endif()
endif()

# Use MODULE mode to avoid config file issues (like nvpl)
# This forces FindBLAS to use the traditional module instead of looking for config files
set(BLAS_FOUND FALSE)

# Try to find BLAS libraries directly first (Windows-friendly)
if(WIN32)
  # On Windows, look for openblas or blas libraries
  find_library(BLAS_LIBRARIES
    NAMES openblas blas
    PATHS
      ${CMAKE_LIBRARY_PATH}
      ENV{PATH}
    NO_DEFAULT_PATH
  )
  
  if(BLAS_LIBRARIES)
    set(BLAS_FOUND TRUE)
    message(STATUS "Found BLAS library: ${BLAS_LIBRARIES}")
  endif()
endif()

# If not found via direct search, use find_package with MODULE mode
if(NOT BLAS_FOUND)
  # Force module mode to avoid nvpl config file requirement
  find_package(BLAS MODULE REQUIRED)
endif()


find_package(LAPACK REQUIRED)

# macOS-specific OpenMP detection
# On macOS, OpenMP is typically installed via Homebrew as libomp
# CMake's FindOpenMP module needs help finding it
if(APPLE)
  execute_process(
    COMMAND brew --prefix libomp
    OUTPUT_VARIABLE HOMEBREW_LIBOMP_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
  )
  if(HOMEBREW_LIBOMP_PREFIX)
    set(OpenMP_C_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include" CACHE STRING "C compiler flags for OpenMP" FORCE)
    set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${HOMEBREW_LIBOMP_PREFIX}/include" CACHE STRING "C++ compiler flags for OpenMP" FORCE)
    set(OpenMP_C_LIB_NAMES "omp" CACHE STRING "C library names for OpenMP" FORCE)
    set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "C++ library names for OpenMP" FORCE)
    find_library(OpenMP_omp_LIBRARY
      NAMES omp
      PATHS ${HOMEBREW_LIBOMP_PREFIX}/lib
      NO_DEFAULT_PATH
    )
    if(OpenMP_omp_LIBRARY)
      set(OpenMP_omp_LIBRARY ${OpenMP_omp_LIBRARY} CACHE PATH "Path to OpenMP omp library" FORCE)
    endif()
    message(STATUS "Found Homebrew libomp at: ${HOMEBREW_LIBOMP_PREFIX}")
    message(STATUS "OpenMP_C_FLAGS: ${OpenMP_C_FLAGS}")
    message(STATUS "OpenMP_CXX_FLAGS: ${OpenMP_CXX_FLAGS}")
    message(STATUS "OpenMP_omp_LIBRARY: ${OpenMP_omp_LIBRARY}")
    # Add linker flags to ensure libomp is found during linking
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${HOMEBREW_LIBOMP_PREFIX}/lib -lomp")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -L${HOMEBREW_LIBOMP_PREFIX}/lib -lomp")
  endif()
endif()

find_package(OpenMP REQUIRED)

# Convert OpenMP flags from string to list for proper handling on macOS
# This is especially important on macOS where flags are set manually as a single string
if(APPLE AND OpenMP_CXX_FLAGS)
  separate_arguments(OpenMP_CXX_FLAGS_LIST UNIX_COMMAND "${OpenMP_CXX_FLAGS}")
else()
  # On other platforms, use the flags as-is (they should already be a list)
  set(OpenMP_CXX_FLAGS_LIST ${OpenMP_CXX_FLAGS})
endif()

list(APPEND EXTRA_INCLUDES "${OpenMP_CXX_INCLUDE_DIRS}") 

# make difference between MKL and OPENBLAS by checking specific functions
set(CMAKE_REQUIRED_LIBRARIES "${BLAS_LIBRARIES}" "${LAPACK_LIBRARIES}" "-lm")
check_function_exists(MKL_Set_Num_Threads BLAS_IS_MKL)
check_function_exists(openblas_set_num_threads BLAS_IS_OPENBLAS)

message(STATUS "BLAS_IS_MKL: ${BLAS_IS_MKL}")
message(STATUS "BLAS_IS_OPENBLAS: ${BLAS_IS_OPENBLAS}")

# check the presence of lapacke library
# First, try to find LAPACKE library paths on macOS
set(LAPACKE_CHECK_LIBRARIES "${LAPACK_LIBRARIES}")
set(CMAKE_REQUIRED_LIBRARIES "${LAPACKE_CHECK_LIBRARIES}" "-lm")

# Try to find LAPACKE library
if(APPLE)
    # On macOS, try to find LAPACKE in Homebrew's lapack installation
    execute_process(
        COMMAND brew --prefix lapack
        OUTPUT_VARIABLE HOMEBREW_LAPACK_PREFIX
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(HOMEBREW_LAPACK_PREFIX)
        # Try to find liblapacke in Homebrew's lapack lib directory
        find_library(LAPACKE_LIBRARIES
            NAMES lapacke
            PATHS ${HOMEBREW_LAPACK_PREFIX}/lib
                  /opt/homebrew/opt/lapack/lib
                  /usr/local/opt/lapack/lib
            NO_DEFAULT_PATH
        )
        if(LAPACKE_LIBRARIES)
            message(STATUS "Found LAPACKE library for function check: ${LAPACKE_LIBRARIES}")
        endif()
    endif()


elseif(WIN32)


  # If MKL is being used, MKL includes LAPACKE
  if(${BLAS_IS_MKL})
    # MKL includes LAPACKE, so we can use MKL libraries
    # LAPACKE functions are in the same MKL libraries
    set(LAPACKE_CHECK_LIBRARIES "${BLAS_LIBRARIES}")
    message(STATUS "Using MKL libraries for LAPACKE: ${LAPACKE_LIBRARIES}")
  # If OpenBLAS is being used, it often includes LAPACKE on Windows

  elseif(${BLAS_IS_OPENBLAS})
    # OpenBLAS on Windows often includes LAPACKE
    set(LAPACKE_CHECK_LIBRARIES "${BLAS_LIBRARIES}")
    message(STATUS "Using OpenBLAS libraries for LAPACKE: ${LAPACKE_LIBRARIES}")

  endif()

  set(CMAKE_REQUIRED_LIBRARIES "${LAPACKE_CHECK_LIBRARIES}" "${LAPACK_LIBRARIES}" "-lm")

  check_function_exists(LAPACKE_dgesv LAPACKE_FOUND)

  if(LAPACKE_FOUND)
    message(STATUS "Found LAPACKE library for function check: ${LAPACKE_CHECK_LIBRARIES}")
    set(LAPACKE_LIBRARIES "${LAPACKE_CHECK_LIBRARIES}")

  else()

    # Try to find LAPACKE in conda environment
    if(DEFINED ENV{CONDA_PREFIX})
      set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
      find_library(LAPACKE_LIBRARIES
        NAMES lapacke
        PATHS
          "${CONDA_PREFIX}/Library/lib"
          "${BLAS_DIR}/Library/lib"
          ${CMAKE_LIBRARY_PATH}
        NO_DEFAULT_PATH
      )
    endif()
    
    # If still not found, try standard search with paths
    if(NOT LAPACKE_LIBRARIES)
      find_library(LAPACKE_LIBRARIES
        NAMES lapacke
        PATHS
          "${BLAS_DIR}/Library/lib"
          ${CMAKE_LIBRARY_PATH}
          ENV{PATH}
      )
    endif()

  endif()

else()
  find_library(LAPACKE_LIBRARIES lapacke)
endif()

if(NOT LAPACKE_LIBRARIES)
    message(FATAL_ERROR "Could not find LAPACKE library")
endif()



# If MKL is enabled
if(${BLAS_IS_MKL})
  message(STATUS "MKL is enabled")
  list(APPEND CXX_FLAGS_DEBUG "-DBLAS=1")
  list(APPEND CXX_FLAGS_RELEASE "-DBLAS=1")

  # If OpenBlas is enabled
elseif(${BLAS_IS_OPENBLAS})
  message(STATUS "OpenBLAS is enabled")
  list(APPEND CXX_FLAGS_DEBUG "-DBLAS=2")
  list(APPEND CXX_FLAGS_RELEASE "-DBLAS=2")
else()
  message(STATUS "OMP is enabled")
  list(APPEND CXX_FLAGS_DEBUG "-DBLAS=0")
  list(APPEND CXX_FLAGS_RELEASE "-DBLAS=0")
endif()

# checking for AVX/AVX2 support
if(ENABLE_AVX)
  CHECK_FOR_AVX()
else()
  set(HAVE_AVX_EXTENSIONS FALSE)
  set(HAVE_AVX2_EXTENSIONS FALSE)
  set(HAVE_AVX512F_EXTENSIONS FALSE)
  message(STATUS "AVX support disabled via ENABLE_AVX=OFF")
endif()

# Identify the compiler type and set compiler specific options
if (CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # using Clang
  message("-- Using Clang compiler")
  # setting basic compile flags for Clang
  list(APPEND CXX_FLAGS_DEBUG "-Wall" "-Wpedantic" "-Wextra" "-fexceptions" "-DDEBUG" "-fno-builtin-malloc" "-fno-builtin-calloc" "-fno-builtin-realloc" "-fno-builtin-free" "-fpermissive" "-g")
  list(APPEND CXX_FLAGS_RELEASE "-Wall" "-O3" "-m64" "-ggdb" "-DNDEBUG" "-fno-builtin-malloc" "-fno-builtin-calloc" "-fno-builtin-realloc" "-fno-builtin-free" "-fpermissive")

  if (SQUANDER_PROFILE_BUILD)
    # Frame pointers preserve useful native call stacks without changing the
    # optimizer's inlining decisions.  Disabling inlining makes Eigen's
    # fixed-size expression templates catastrophically unrepresentative.
    list(APPEND CXX_FLAGS_RELEASE "-fno-omit-frame-pointer")
    list(APPEND CXX_FLAGS_DEBUG "-fno-omit-frame-pointer")
  endif()

elseif (CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  # using GCC
  message("-- Using GNU compiler")
  # setting basic compile flags for GCC
  list(APPEND CXX_FLAGS_DEBUG "-Wall" "-Wpedantic" "-Wextra" "-fexceptions" "-DDEBUG" "-fno-builtin-malloc" "-fno-builtin-calloc" "-fno-builtin-realloc" "-fno-builtin-free" "-fpermissive" "-g3" "-ggdb")
  list(APPEND CXX_FLAGS_RELEASE "-Wall" "-O3" "-m64" "-ggdb" "-DNDEBUG" "-fno-builtin-malloc" "-fno-builtin-calloc" "-fno-builtin-realloc" "-fno-builtin-free" "-fpermissive" "-ftree-vectorize")

  if (SQUANDER_PROFILE_BUILD)
    # Keep profiling builds optimized and representative; perf only needs
    # frame pointers here, while Eigen depends on aggressive inlining.
    list(APPEND CXX_FLAGS_RELEASE "-fno-omit-frame-pointer")
    list(APPEND CXX_FLAGS_DEBUG "-fno-omit-frame-pointer")
  endif()

  if (${HAVE_AVX512F_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx512f" "-mfma" "-DUSE_AVX")
  elseif (${HAVE_AVX2_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx2" "-mfma" "-DUSE_AVX")
    list(APPEND EXTRA_INCLUDES "./squander/src-cpp/gates/kernels/include/")
  elseif (${HAVE_AVX_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx" "-mfma" "-DUSE_AVX")
  endif()


elseif (CMAKE_CXX_COMPILER_ID STREQUAL "Intel")
  # using Intel C++
  message("-- Using Intel compiler")
  # setting basic compile flags for Intel (similar to GCC/Clang)
  list(APPEND CXX_FLAGS_DEBUG "-Wall" "-DDEBUG")
  list(APPEND CXX_FLAGS_RELEASE "-O3" "-DNDEBUG")
  
  if (BLAS_IS_MKL)
    list(APPEND CXX_FLAGS_DEBUG "-mkl" "-tbb")
    list(APPEND CXX_FLAGS_RELEASE "-mkl" "-tbb")
  endif()

  if (${HAVE_AVX512F_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx512f" "-mfma" "-DUSE_AVX512F")
  elseif (${HAVE_AVX2_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx2" "-mfma" "-DUSE_AVX")
  elseif (${HAVE_AVX_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "-mavx" "-mfma" "-DUSE_AVX")
  endif()

elseif (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # using Visual Studio C++
  message("-- Using Visual Studio C++ compiler")

  # Add /bigobj flag for large object files (needed for Windows compilation)
  # This flag is critical for files that generate large object files (like numpy_interface.cpp)
  list(APPEND CXX_FLAGS "/bigobj")
  # Also ensure it's in the global CMAKE_CXX_FLAGS (applied to all targets)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /bigobj" CACHE STRING "" FORCE)

  # MSVC-specific flags
  # Note: /O2 (optimization) and /W3 (warnings) are typically set by CMake for Release builds
  # /DNDEBUG is automatically set by CMake for Release configuration
  # No need for -fno-builtin-* or -fpermissive (these are GCC-specific)
  list(APPEND CXX_FLAGS_DEBUG "/W3" "/DDEBUG")
  list(APPEND CXX_FLAGS_RELEASE "/W3" "/DNDEBUG")

  if (${HAVE_AVX512F_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "/arch:AVX512F" "-DUSE_AVX512F")
  elseif (${HAVE_AVX2_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "/arch:AVX2" "-DUSE_AVX")
  elseif (${HAVE_AVX_EXTENSIONS})
    list(APPEND CXX_FLAGS_RELEASE "/arch:AVX" "-DUSE_AVX")
  endif()

endif()





############################################################xx
# checking TBB libraries and headers

# On Windows, check for conda environment first
if(WIN32)
  if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
    set(CONDA_TBB_LIB_DIR "${CONDA_PREFIX}/Library/lib")
    set(CONDA_TBB_INC_DIR "${CONDA_PREFIX}/Library/include")
    message(STATUS "Found conda environment: ${CONDA_PREFIX}")
  endif()
endif()

# adding TBB library dir if given by environment variable
if(DEFINED ENV{TBB_LIB_DIR})
  set(TBB_LIB_DIR "$ENV{TBB_LIB_DIR}")
  message(STATUS "Using TBB_LIB_DIR from environment: ${TBB_LIB_DIR}")
elseif(WIN32 AND DEFINED CONDA_PREFIX)
  # Windows with conda: use conda's TBB location
  set(TBB_LIB_DIR "${CONDA_TBB_LIB_DIR}")
  message(STATUS "Using conda TBB library directory: ${TBB_LIB_DIR}")
else()
  # Try to find TBB in Python syspath (fallback)
  set(TBB_LIB_DIR "${PYTHON_SYS_PATH}")
  message(STATUS "Using Python syspath for TBB: ${TBB_LIB_DIR}")
endif()

# Set up search paths
set(TBB_SEARCH_PATHS)
if(TBB_LIB_DIR)
  list(APPEND TBB_SEARCH_PATHS "${TBB_LIB_DIR}")
endif()
if(WIN32 AND DEFINED CONDA_PREFIX)
  list(APPEND TBB_SEARCH_PATHS "${CONDA_TBB_LIB_DIR}")
  # Also check bin directory for DLLs (Windows)
  list(APPEND TBB_SEARCH_PATHS "${CONDA_PREFIX}/Library/bin")
endif()
list(APPEND TBB_SEARCH_PATHS ${PYTHON_SYS_PATH})

# Find TBB library - try multiple names for Windows
set(TBB_LIB)
if(WIN32)
  # On Windows, try different library names
  # TBB from conda might be named tbb, tbb12, or version-specific
  find_library(TBB_LIB
    NAMES tbb12 tbb tbb12.lib tbb.lib
    PATHS ${TBB_SEARCH_PATHS}
    PATH_SUFFIXES lib Library/lib
    NO_DEFAULT_PATH
  )
  
  # If not found with NO_DEFAULT_PATH, try with default paths
  if(NOT TBB_LIB)
    find_library(TBB_LIB
      NAMES tbb12 tbb tbb12.lib tbb.lib
      PATHS ${TBB_SEARCH_PATHS}
      PATH_SUFFIXES lib Library/lib
    )
  endif()
else()
  # Unix-like systems
  find_library(TBB_LIB
    NAMES tbb
    PATHS ${TBB_SEARCH_PATHS}
    PATH_SUFFIXES lib
    NO_DEFAULT_PATH
  )
  
  if(NOT TBB_LIB)
    find_library(TBB_LIB
      NAMES tbb
      PATHS ${TBB_SEARCH_PATHS}
      PATH_SUFFIXES lib
    )
  endif()
endif()

if(NOT TBB_LIB)
  message(FATAL_ERROR "Could not find TBB library. Searched in: ${TBB_SEARCH_PATHS}")
else()
  message(STATUS "Found TBB library: ${TBB_LIB}")
endif()

# Find TBBMALLOC library
find_library(TBBMALLOC_LIB
  NAMES tbbmalloc tbbmalloc.lib
  PATHS ${TBB_SEARCH_PATHS}
  PATH_SUFFIXES lib Library/lib
  NO_DEFAULT_PATH
)

if(NOT TBBMALLOC_LIB)
  find_library(TBBMALLOC_LIB
    NAMES tbbmalloc tbbmalloc.lib
    PATHS ${TBB_SEARCH_PATHS}
    PATH_SUFFIXES lib Library/lib
  )
endif()

if(NOT TBBMALLOC_LIB)
  message(WARNING "Could not find TBBMALLOC library. Continuing without it.")
else()
  message(STATUS "Found TBBMALLOC library: ${TBBMALLOC_LIB}")
endif()

# Find TBBMALLOC_PROXY library
find_library(TBBMALLOC_PROXY_LIB
  NAMES tbbmalloc_proxy tbbmalloc_proxy.lib
  PATHS ${TBB_SEARCH_PATHS}
  PATH_SUFFIXES lib Library/lib
  NO_DEFAULT_PATH
)

if(NOT TBBMALLOC_PROXY_LIB)
  find_library(TBBMALLOC_PROXY_LIB
    NAMES tbbmalloc_proxy tbbmalloc_proxy.lib
    PATHS ${TBB_SEARCH_PATHS}
    PATH_SUFFIXES lib Library/lib
  )
endif()

if(NOT TBBMALLOC_PROXY_LIB)
  message(WARNING "Could not find TBBMALLOC_PROXY library. Continuing without it.")
else()
  message(STATUS "Found TBBMALLOC_PROXY library: ${TBBMALLOC_PROXY_LIB}")
endif()

# adding TBB include dir
set(TBB_INC_DIR)
set(TBB_HEADER_FOUND FALSE)

# First, try environment variable
if(DEFINED ENV{TBB_INC_DIR})
  set(TBB_INC_DIR "$ENV{TBB_INC_DIR}")
  message(STATUS "TBB_INC_DIR from environment: ${TBB_INC_DIR}")
endif()

# Clean up the path if set
if(TBB_INC_DIR)
  string(STRIP "${TBB_INC_DIR}" TBB_INC_DIR)
  string(REGEX REPLACE "\\*" "" TBB_INC_DIR "${TBB_INC_DIR}")
  string(REGEX REPLACE "  +" " " TBB_INC_DIR "${TBB_INC_DIR}")
  string(STRIP "${TBB_INC_DIR}" TBB_INC_DIR)
  
  # Validate the path
  if("${TBB_INC_DIR}" MATCHES "\\*|  " OR "${TBB_INC_DIR}" STREQUAL "")
    message(WARNING "Invalid TBB_INC_DIR detected: '${TBB_INC_DIR}'. Clearing it.")
    set(TBB_INC_DIR)
  endif()
endif()

# On Windows, also check CONDA_PREFIX
if(WIN32)
  if(DEFINED ENV{CONDA_PREFIX})
    set(CONDA_PREFIX "$ENV{CONDA_PREFIX}")
    set(CONDA_TBB_INC_DIR "${CONDA_PREFIX}/Library/include")
    message(STATUS "CONDA_PREFIX: ${CONDA_PREFIX}")
    message(STATUS "CONDA_TBB_INC_DIR: ${CONDA_TBB_INC_DIR}")
    
    # If TBB_INC_DIR not set or invalid, use conda path
    if(NOT TBB_INC_DIR OR NOT EXISTS "${TBB_INC_DIR}/tbb/tbb.h")
      set(TBB_INC_DIR "${CONDA_TBB_INC_DIR}")
      message(STATUS "Using conda TBB include directory: ${TBB_INC_DIR}")
    endif()
  endif()
endif()

# Try multiple search paths
set(TBB_SEARCH_PATHS)
if(TBB_INC_DIR)
  list(APPEND TBB_SEARCH_PATHS "${TBB_INC_DIR}")
endif()
if(WIN32 AND DEFINED CONDA_PREFIX)
  list(APPEND TBB_SEARCH_PATHS "${CONDA_PREFIX}/Library/include")
  list(APPEND TBB_SEARCH_PATHS "${CONDA_PREFIX}/include")
endif()
# Add common system paths
if(WIN32)
  list(APPEND TBB_SEARCH_PATHS "C:/Program Files/Intel/oneAPI/tbb/latest/include")
  list(APPEND TBB_SEARCH_PATHS "C:/tbb/include")
endif()

message(STATUS "Searching for TBB header in: ${TBB_SEARCH_PATHS}")

# Try to find TBB header in search paths
foreach(SEARCH_PATH ${TBB_SEARCH_PATHS})
  if(EXISTS "${SEARCH_PATH}/tbb/tbb.h")
    set(TBB_INC_DIR "${SEARCH_PATH}")
    set(TBB_HEADER_FOUND TRUE)
    message(STATUS "Found TBB header at: ${TBB_INC_DIR}/tbb/tbb.h")
    break()
  endif()
endforeach()

# If not found by file check, try check_include_file_cxx
if(NOT TBB_HEADER_FOUND)
  foreach(SEARCH_PATH ${TBB_SEARCH_PATHS})
    set(CMAKE_REQUIRED_FLAGS "-c")
    file(TO_CMAKE_PATH "${SEARCH_PATH}" SEARCH_PATH_NORMALIZED)
    check_include_file_cxx(tbb/tbb.h TBB_HEADER "-I${SEARCH_PATH_NORMALIZED}")
    
    if(TBB_HEADER)
      set(TBB_INC_DIR "${SEARCH_PATH_NORMALIZED}")
      set(TBB_HEADER_FOUND TRUE)
      message(STATUS "Found TBB header via check_include_file_cxx at: ${TBB_INC_DIR}")
      break()
    endif()
  endforeach()
endif()

# Last resort: try without explicit path
if(NOT TBB_HEADER_FOUND)
  set(CMAKE_REQUIRED_FLAGS "-c")
  check_include_file_cxx(tbb/tbb.h TBB_HEADER)
  
  if(TBB_HEADER)
    set(TBB_HEADER_FOUND TRUE)
    message(STATUS "Found TBB header in system paths")
    list(APPEND EXTRA_INCLUDES "${CMAKE_REQUIRED_INCLUDES}")
  endif()
endif()

# Add the include directory if found
if(TBB_HEADER_FOUND AND TBB_INC_DIR)
  file(TO_CMAKE_PATH "${TBB_INC_DIR}" TBB_INC_DIR_NORMALIZED)
  list(APPEND EXTRA_INCLUDES "${TBB_INC_DIR_NORMALIZED}")
  message(STATUS "Added TBB include directory: ${TBB_INC_DIR_NORMALIZED}")
elseif(NOT TBB_HEADER_FOUND)
  message(FATAL_ERROR "TBB header tbb.h not found. Searched in: ${TBB_SEARCH_PATHS}. Please set TBB_INC_DIR or install TBB.")
endif()


list(APPEND qgd_files 
    ${PROJECT_SOURCE_DIR}/squander/src-cpp//common/common.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/config_element.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/dot.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix_float.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix_real_float.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix_template.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix_real.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/matrix_sparse.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/logging.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/Adam.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/grad_descend.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/BFGS_Powell.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/Powells_method.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/Bayes_Opt.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/n_aryGrayCodeCounter.cpp    
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/RL_experience.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/ADAM_BATCHED.cpp    
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/ADAM.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/AGENTS.cpp    
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/BAYES_OPT.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/BAYES_AGENTS.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/BFGS.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/BFGS2.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/COSINE.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/GRAD_DESCEND.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/optimization_engines/GRAD_DESCEND_PARAMETER_SHIFT_RULE.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CU.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CNOT.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/SYC.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CZ.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CH.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Gate.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CROT.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Gates_block.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/H.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/X.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Y.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Z.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/S.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/SDG.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/T.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Tdg.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/SX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/SXdg.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/U1.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/U2.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/U3.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RY.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CRY.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RXX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RYY.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RZZ.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/RZ.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CRX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CRZ.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CP.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CCX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/SWAP.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CSWAP.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/CR.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Adaptive.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/R.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/Permutation.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_input.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_state_vector_input.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_large_kernel_to_input.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_dedicated_gate_kernel_to_input.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/nn/NN.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/Decomposition_Base.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/Optimization_Interface.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition_adaptive.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition_custom.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition_Cost_Function.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/Sub_Matrix_Decomposition_Cost_Function.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/Sub_Matrix_Decomposition.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition_Tree_Search.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/N_Qubit_Decomposition_Tabu_Search.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/variational_quantum_eigensolver/Variational_Quantum_Eigensolver_Base.cpp  
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/variational_quantum_eigensolver/Generative_Quantum_Machine_Learning_Base.cpp  
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/density_matrix/density_matrix.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/density_matrix/noisy_circuit.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/density_matrix/noise_channel.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/density_matrix/gate_operation.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/density_matrix/noise_operation.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/random_unitary/Random_Unitary.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/random_unitary/Random_Orthogonal.cpp
)

if (${HAVE_AVX512F_EXTENSIONS})
  list(APPEND qgd_files 
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_input_AVX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_state_vector_input_AVX.cpp    
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_large_kernel_to_input_AVX.cpp    
  )
elseif (${HAVE_AVX2_EXTENSIONS})
  list(APPEND qgd_files 
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_input_AVX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_state_vector_input_AVX.cpp        
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_large_kernel_to_input_AVX.cpp        
  )
elseif (${HAVE_AVX_EXTENSIONS})
  list(APPEND qgd_files 
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_input_AVX.cpp
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_kernel_to_state_vector_input_AVX.cpp        
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/kernels/apply_large_kernel_to_input_AVX.cpp        
  )
endif()



if(DEFINED ENV{QGD_MPI})

    list(APPEND qgd_files 
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/mpi_base.cpp
    )

endif()


if (DEFINED ENV{QGD_DFE})
  list(APPEND qgd_files 
      ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/common_DFE.cpp
  )

  list(APPEND CXX_FLAGS_DEBUG "-D__DFE__=1")
  list(APPEND CXX_FLAGS_RELEASE "-D__DFE__=1")


endif()



if (DEFINED ENV{QGD_GROQ})
  list(APPEND qgd_files 
      ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/common_GROQ.cpp
  )

  list(APPEND CXX_FLAGS_DEBUG "-D__GROQ__=1")
  list(APPEND CXX_FLAGS_RELEASE "-D__GROQ__=1")


endif()


add_library(qgd SHARED
    ${qgd_files})

# Eigen's complex<float> eigensolver triggers GCC's historical psABI note
# about the GCC 4.4 calling convention.  It is irrelevant to supported
# toolchains; suppress it only for the Eigen-heavy translation unit.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  set_source_files_properties(
    ${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Eigen_SVD.cpp
    PROPERTIES COMPILE_OPTIONS "-Wno-psabi"
  )
endif()

# OSR evaluates decompositions of only a few tiny matrices (4x4, 16x4,
# 64x4, and 16x16).
# Use Eigen's header-only, fixed-size implementation for those SVDs rather
# than paying the BLAS/LAPACK dispatch and thread-management cost per call.
find_package(Eigen3 5.0.1 NO_MODULE QUIET)
if(NOT TARGET Eigen3::Eigen)
  if(CMAKE_VERSION VERSION_LESS 3.11)
    message(FATAL_ERROR
      "Eigen 5.0.1 was not found. Install Eigen or configure with CMake 3.11+ "
      "so it can be fetched automatically.")
  endif()

  message(STATUS "Eigen 5.0.1 not found on system; fetching pinned Eigen 5.0.1 archive")
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  FetchContent_Declare(
    eigen
    URL
      https://github.com/eigen-mirror/eigen/archive/refs/tags/5.0.1.tar.gz
      https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    TLS_VERIFY TRUE
    # Deliberately absent: consume headers without configuring Eigen's project.
    SOURCE_SUBDIR squander_headers_only
  )
  if(CMAKE_VERSION VERSION_LESS 3.18)
    # Older CMake cannot honor SOURCE_SUBDIR in MakeAvailable yet.
    FetchContent_GetProperties(eigen)
    if(NOT eigen_POPULATED)
      FetchContent_Populate(eigen)
    endif()
  else()
    FetchContent_MakeAvailable(eigen)
  endif()

  # Eigen is header-only.  Exposing just its include directory avoids adding
  # Eigen's own tests, benchmarks, and documentation to the SQUANDER build.
  add_library(squander_eigen INTERFACE)
  target_include_directories(squander_eigen SYSTEM INTERFACE
    "${eigen_SOURCE_DIR}")
  add_library(Eigen3::Eigen ALIAS squander_eigen)
endif()
# Ensure nlohmann/json is available for CI and local builds. Prefer a
# vendored single-header in-tree to avoid FetchContent/configuring the
# upstream CMake project (which can fail on some CI macOS/toolchain combos).

# Path where a vendored single-header would live if added to repo
set(NLOHMANN_VENDOR_HEADER "${PROJECT_SOURCE_DIR}/third_party/nlohmann/single_include/nlohmann/json.hpp")
if(EXISTS "${NLOHMANN_VENDOR_HEADER}")
  message(STATUS "Using vendored nlohmann/json.hpp from ${NLOHMANN_VENDOR_HEADER}")
  list(APPEND EXTRA_INCLUDES "${PROJECT_SOURCE_DIR}/third_party/nlohmann/single_include")
  set(NLOHMANN_USING_VENDOR TRUE)
else()
  # Try to find an installed package first
  find_package(nlohmann_json QUIET)
  if(TARGET nlohmann_json::nlohmann_json)
    message(STATUS "Found system nlohmann_json target")
    set(NLOHMANN_USING_PACKAGE TRUE)
  else()
    # Last resort: use FetchContent to fetch the project (may attempt to
    # configure the dependency project which can fail on some platforms).
    # Instead of configuring the upstream nlohmann CMake project (which can
    # fail on some CI/toolchains), attempt to download the single-header
    # directly into the build tree as a header-only fallback.
    message(STATUS "Attempting to download nlohmann single_header as fallback")
    set(NLOHMANN_BUILD_DIR "${CMAKE_BINARY_DIR}/third_party/nlohmann/single_include/nlohmann")
    file(MAKE_DIRECTORY "${NLOHMANN_BUILD_DIR}")
    set(NLOHMANN_RAW_URL "https://raw.githubusercontent.com/nlohmann/json/v3.11.2/single_include/nlohmann/json.hpp")
    set(NLOHMANN_OUT "${NLOHMANN_BUILD_DIR}/json.hpp")
    file(DOWNLOAD "${NLOHMANN_RAW_URL}" "${NLOHMANN_OUT}" SHOW_PROGRESS STATUS _nlohmann_dl_status EXPECTED_HASH SHA256=665fa14b8af3837966949e8eb0052d583e2ac105d3438baba9951785512cf921)
    list(GET _nlohmann_dl_status 0 _nlohmann_dl_code)
    if(_nlohmann_dl_code EQUAL 0 AND EXISTS "${NLOHMANN_OUT}")
      message(STATUS "Downloaded nlohmann/json.hpp to ${NLOHMANN_OUT}")
      list(APPEND EXTRA_INCLUDES "${CMAKE_BINARY_DIR}/third_party/nlohmann/single_include")
    else()
      message(WARNING "Could not download nlohmann/json.hpp fallback. Consider vendoring the header at third_party/nlohmann/single_include/nlohmann/json.hpp")
    endif()
  endif()
endif()

# adding compile options
target_compile_options(qgd PUBLIC
    ${CXX_FLAGS}
    "$<$<CONFIG:Debug>:${CXX_FLAGS_DEBUG}>"
    "$<$<CONFIG:Release>:${CXX_FLAGS_RELEASE}>"
    ${OpenMP_CXX_FLAGS_LIST}
)

# adding linking options
target_link_libraries( qgd PRIVATE
    Eigen3::Eigen
    ${BLAS_LIBRARIES}
    ${LAPACK_LIBRARIES}
    ${LAPACKE_LIBRARIES}
    ${TBBMALLOC_LIB}
    ${TBBMALLOC_PROXY_LIB}
    ${TBB_LIB}
    ${MPI_C_LIBRARIES}
    ${OpenMP_CXX_LIBRARIES}
    )

# Link the imported nlohmann target if available (preferred when find_package
# or FetchContent provided it). If we're using a header-only vendor include,
# no link is necessary.
if(TARGET nlohmann_json::nlohmann_json)
  target_link_libraries(qgd PRIVATE nlohmann_json::nlohmann_json)
endif()


target_include_directories(qgd PRIVATE
                            ${EXTRA_INCLUDES}
                            .
                            ./squander/src-cpp/common/include
                            ./squander/src-cpp/gates/include
                            ./squander/src-cpp/decomposition/include
                            ./squander/src-cpp/random_unitary/include
                            ./squander/src-cpp/optimization_engines/include
                            ./squander/src-cpp/nn/include
                            ./squander/src-cpp/gates/kernels/include
                            ./squander/src-cpp/variational_quantum_eigensolver/include
                            ./squander/src-cpp/density_matrix/include
                            )






configure_file(${PROJECT_SOURCE_DIR}/squander/src-cpp/common/include/Config.h.in
               ${PROJECT_SOURCE_DIR}/squander/src-cpp/common/include/Config.h)


# Set BUILD_RPATH for qgd to prioritize conda libraries
if(DEFINED ENV{CONDA_PREFIX})
    set_target_properties(qgd PROPERTIES
        BUILD_RPATH "${CONDA_PREFIX}/lib"
        BUILD_RPATH_USE_ORIGIN TRUE
    )
endif()

set_target_properties(
    qgd
    PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/squander
    )

if(WIN32)
    set_target_properties(
        qgd
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/squander/decomposition
    )
endif()

# ===================================================================
# Modern CMake: INTERFACE library for common dependencies
# ===================================================================

add_library(squander_common INTERFACE)

target_include_directories(squander_common INTERFACE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/squander/src-cpp/common/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/squander/src-cpp/gates/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/squander/src-cpp/decomposition/include>
    $<BUILD_INTERFACE:${NUMPY_INC_DIR}>
    $<BUILD_INTERFACE:${EXTRA_INCLUDES}>
    $<INSTALL_INTERFACE:include/squander>
)

target_link_libraries(squander_common INTERFACE
    ${BLAS_LIBRARIES}
    ${LAPACK_LIBRARIES}
    ${LAPACKE_LIBRARIES}
    ${TBB_LIB}
    ${TBBMALLOC_LIB}
    ${OpenMP_CXX_LIBRARIES}
)

target_compile_features(squander_common INTERFACE cxx_std_14)


# adding CMAKE files for Python extensions
add_subdirectory (squander/decomposition)
add_subdirectory (squander/gates)
add_subdirectory (squander/nn)
add_subdirectory (squander/VQA)

# ===================================================================
# Density Matrix Module
# ===================================================================

add_subdirectory (squander/src-cpp/density_matrix)

# ===================================================================
# SABRE Router Module
# ===================================================================

add_subdirectory (squander/src-cpp/sabre_router)

if(DEFINED ENV{QGD_CTEST})
    # adding CMAKE files for executables
    add_subdirectory (test_standalone)
endif()


install(TARGETS qgd 
        LIBRARY DESTINATION squander
        RUNTIME DESTINATION squander  # Add this for Windows
        COMPONENT python)

# Matrix-derived logical factors keep Eigen code out of Tree Search rebuilds.
target_sources(qgd PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Logical_Factor_Tree.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Logical_Phase_Clifford.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Parity_Network.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Phase_Parity_Network.cpp
)

set(qgd_osr_eigen_sources
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Eigen_SVD.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Logical_Factor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Logical_Phase_Factor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/squander/src-cpp/decomposition/OSR_Phase_Polynomial.cpp
)

if(MSVC)
  # Auto-exporting Eigen's template instantiations creates more than 65535
  # members in qgd.lib (LNK1189). CMake scans qgd's own objects, not private
  # static libraries, so keep these implementation details in an archive.
  add_library(qgd_osr_eigen STATIC ${qgd_osr_eigen_sources})
  set_target_properties(qgd_osr_eigen PROPERTIES
      WINDOWS_EXPORT_ALL_SYMBOLS OFF
      POSITION_INDEPENDENT_CODE ON)
  target_include_directories(qgd_osr_eigen PRIVATE
      $<TARGET_PROPERTY:qgd,INCLUDE_DIRECTORIES>)
  target_compile_options(qgd_osr_eigen PRIVATE
      $<TARGET_PROPERTY:qgd,COMPILE_OPTIONS>)
  # These objects still implement qgd.dll, including its explicit C exports.
  target_compile_definitions(qgd_osr_eigen PRIVATE qgd_EXPORTS)
  target_link_libraries(qgd_osr_eigen PRIVATE Eigen3::Eigen)
  target_link_libraries(qgd PRIVATE qgd_osr_eigen)
  # The logical-factor ABI already has dllexport; preserve the unannotated
  # phase-polynomial ABI explicitly when it moves out of qgd's own objects.
  target_sources(qgd PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/qgd_osr.def)
else()
  target_sources(qgd PRIVATE ${qgd_osr_eigen_sources})
endif()
