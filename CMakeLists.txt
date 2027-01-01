cmake_minimum_required(VERSION 3.20)

# ============================================================================
#  Equinox - root build script
# ============================================================================
#
#  Layout of the repository (only the parts that matter to the build):
#
#    CMakeLists.txt              <- this file: global settings + dependencies
#    src/core/                   <- static library `equinox-core`
#      CMakeLists.txt
#      include/                  <- public headers of the library
#    src/tools/                  <- the command-line programs
#      CMakeLists.txt            <- settings shared by both programs
#      common/                   <- headers used by both programs
#      learner/                  <- `equinox-learner` (project EquinoxLearner)
#      thinker/                  <- `equinox-thinker` (project EquinoxThinker)
#
#  What this file does
#  -------------------
#
#    1. Declares the root project (Equinox) and its version.
#    2. Sets build-wide options: C++ standard, output folder, warnings.
#    3. Finds the third-party dependencies (Threads and NATS, plus OpenSSL
#       when encryption is enabled) ONCE, so missing dependencies fail during
#       configuration rather than later at link time.
#    4. Adds the two sub-folders, `core` first and `tools` second. The tools
#       folder also declares install rules for both command-line binaries.
#
#  Everything set here (variables, compile options) is inherited by the
#  sub-folders added with add_subdirectory(), so they do not repeat it.
#
#  Dependencies
#  ------------
#
#  The repository contains the JSON and SHA-256 headers it uses, but it does
#  not contain the NATS C library. Configure with an installed NATS C static
#  library. The option defaults to OFF. OpenSSL is required when encryption is
#  ON, and may also be needed when the installed nats.c package was built with
#  TLS support because its exported target can list OpenSSL as a dependency.
#  Examples:
#
#    cmake -S . -B build \
#      -DNATS_ROOT=/path/to/nats.c/build \
#      -DEQUINOX_ENABLE_ENCRYPTION=ON \
#      -DOPENSSL_ROOT_DIR=/path/to/openssl
#
#  If dependencies are installed outside the platform's normal search paths,
#  pass explicit, platform-appropriate paths:
#
#    cmake -S . -B build -G Ninja \
#      -DCMAKE_PREFIX_PATH=/path/to/nats \
#      -DNATS_ROOT=/path/to/nats \
#      -DOPENSSL_ROOT_DIR=/path/to/openssl
#
#  TLS dependency note
#  -------------------
#
#  When encryption is enabled, OpenSSL static libraries are preferred, both
#  tools link OpenSSL, and their NATS connections require TLS. The installed
#  nats.c library must also have TLS support. Equinox checks the imported
#  target's exported OpenSSL dependencies and stops configuration with a
#  specific error when they are absent. With encryption disabled, a TLS-capable
#  nats.c package may still require OpenSSL to resolve its exported target;
#  Equinox simply does not request TLS for its connections.
#
# ============================================================================

# The root project. Its version describes the Equinox suite as a whole and is
# INDEPENDENT of the versions of the learner and thinker programs (those are
# declared in their own CMakeLists.txt files). Format: MAJOR.MINOR.PATCH.
project(Equinox VERSION 1.0.0 LANGUAGES CXX)

# Encryption is an explicit build-time choice. When ON, both online services
# enable TLS in their NATS connection options and directly link OpenSSL.
# Keeping the default OFF preserves plain NATS connections; a TLS-capable NATS
# package may still require OpenSSL for its own exported link dependencies.
option(EQUINOX_ENABLE_ENCRYPTION
    "Enable TLS encryption for Equinox NATS connections" OFF)

# GNUInstallDirs selects the standard platform-specific destination for the
# command-line binaries installed by src/tools/CMakeLists.txt.
include(GNUInstallDirs)

# The source and public headers require C++20. Requiring the standard prevents
# a compiler from silently selecting an older language mode.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Put every executable in <build>/bin so they are easy to find. Because this
# variable is set before the sub-folders are added, it applies to the
# executables defined in src/tools/.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# -----------------------------------------------------------------------------
# Compiler diagnostics
# -----------------------------------------------------------------------------

# add_compile_options() applies to every target created from here on, in this
# folder and in all sub-folders, so the core library and both programs get the
# same warnings.
if(MSVC)
    # /W4 gives useful diagnostics without turning third-party headers into
    # fatal errors. /permissive- asks MSVC to follow standard C++ more closely.
    add_compile_options(/W4 /permissive-)
else()
    # These warnings are especially useful in the serialization and concurrency
    # code. They are warnings, not errors, because compiler versions differ in
    # how aggressively they diagnose third-party header code.
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# -----------------------------------------------------------------------------
# OpenSSL: locate targets before loading nats.c, which may reference them
# -----------------------------------------------------------------------------

if(EQUINOX_ENABLE_ENCRYPTION)
    # FindOpenSSL honors this variable when selecting imported libraries.
    # Static preference matches the project's static NATS dependency setup.
    set(OPENSSL_USE_STATIC_LIBS TRUE CACHE BOOL
        "Prefer static OpenSSL libraries for Equinox TLS" FORCE)
    find_package(OpenSSL REQUIRED COMPONENTS SSL Crypto)
else()
    # A TLS-enabled cnats-config.cmake can reference these imported targets
    # even when Equinox itself will use plain NATS. Find them quietly first so
    # loading that package succeeds when OpenSSL is installed, without making
    # OpenSSL a hard requirement for non-TLS NATS packages.
    find_package(OpenSSL QUIET COMPONENTS SSL Crypto)
endif()

if(TARGET OpenSSL::SSL AND TARGET OpenSSL::Crypto)
    message(STATUS "Equinox: OpenSSL SSL and Crypto targets are available")
elseif(EQUINOX_ENABLE_ENCRYPTION)
    message(FATAL_ERROR
        "NATS encryption is enabled, but OpenSSL SSL/Crypto targets are missing. "
        "Install OpenSSL and set OPENSSL_ROOT_DIR if needed.")
endif()

# Threads are needed by the NATS client and by the learner's online condition
# variable/callback design. CMake chooses the correct platform implementation.
find_package(Threads REQUIRED)

# -----------------------------------------------------------------------------
# NATS C static library discovery through the installed CMake package
# -----------------------------------------------------------------------------

# nats.c installs `cnats-config.cmake`, which exports the static target
# `cnats::nats_static`. NATS_ROOT is optional; when supplied, adding it to
# CMAKE_PREFIX_PATH lets find_package locate that installed package without
# requiring the caller to repeat the prefix separately.
set(NATS_ROOT "" CACHE PATH
    "Install prefix containing lib/cmake/cnats/cnats-config.cmake")
if(NATS_ROOT)
    list(PREPEND CMAKE_PREFIX_PATH "${NATS_ROOT}")
endif()

find_package(cnats CONFIG REQUIRED)

if(NOT TARGET cnats::nats_static)
    message(FATAL_ERROR
        "The installed nats.c CMake package was found, but it does not export "
        "cnats::nats_static. Rebuild/install nats.c with its static library "
        "and CMake export targets enabled.")
endif()

# nats.c's installed CMake target records OpenSSL::SSL and OpenSSL::Crypto
# in its interface when that library was built with TLS support. Inspect that
# exported contract instead of merely checking whether OpenSSL is installed:
# finding OpenSSL alone cannot make a TLS-disabled nats.c library secure.
get_target_property(EQUINOX_CNATS_INTERFACE_LIBRARIES
    cnats::nats_static INTERFACE_LINK_LIBRARIES)
set(EQUINOX_CNATS_HAS_TLS FALSE)
if(EQUINOX_CNATS_INTERFACE_LIBRARIES)
    if("OpenSSL::SSL" IN_LIST EQUINOX_CNATS_INTERFACE_LIBRARIES
       AND "OpenSSL::Crypto" IN_LIST EQUINOX_CNATS_INTERFACE_LIBRARIES)
        set(EQUINOX_CNATS_HAS_TLS TRUE)
    endif()
endif()

if(EQUINOX_ENABLE_ENCRYPTION AND NOT EQUINOX_CNATS_HAS_TLS)
    message(FATAL_ERROR
        "EQUINOX_ENABLE_ENCRYPTION is ON, but cnats::nats_static does not "
        "declare OpenSSL::SSL and OpenSSL::Crypto as link dependencies. "
        "The selected nats.c package appears to have been built without TLS; "
        "rebuild and reinstall nats.c with TLS support, then configure again.")
endif()

if(EQUINOX_CNATS_HAS_TLS)
    message(STATUS "Equinox: NATS package reports TLS support")
else()
    message(STATUS "Equinox: NATS package reports no TLS support")
endif()

message(STATUS "Equinox: NATS target = cnats::nats_static")

# -----------------------------------------------------------------------------
# Sub-folders
# -----------------------------------------------------------------------------

# The core library comes first because the programs in src/tools link against
# the `equinox-core` target it defines. (CMake would also accept the opposite
# order, but this order mirrors the dependency direction and is easier to read.)
add_subdirectory(src/core)

# The programs: equinox-learner and equinox-thinker.
add_subdirectory(src/tools)

# -----------------------------------------------------------------------------
# Final configure-time summary
# -----------------------------------------------------------------------------

message(STATUS "")
message(STATUS "Equinox ${Equinox_VERSION} configuration complete")
message(STATUS "  C++ standard: C++${CMAKE_CXX_STANDARD}")
message(STATUS "  Output directory: ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "  Targets: equinox-core, equinox-learner, equinox-thinker")
message(STATUS "  NATS: static library requested")
if(EQUINOX_ENABLE_ENCRYPTION)
    message(STATUS "  NATS encryption: enabled (client TLS required)")
else()
    message(STATUS "  NATS encryption: disabled (client uses plain NATS)")
endif()
message(STATUS "")
