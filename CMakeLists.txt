# This project uses CMake features available in 3.20, including the imported
# targets returned by FindOpenSSL and the modern C++ target properties below.
# Requiring the version here makes unsupported generators fail immediately.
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
#  not contain the NATS C library or OpenSSL. Configure with an installed NATS
#  C package; OpenSSL is needed when encryption is ON or the package was built
#  with TLS support. NATS and OpenSSL linkage are configured independently;
#  static NATS is selected and static OpenSSL is preferred by default.
#  Examples:
#
#    cmake -S . -B build \
#      -DNATS_ROOT=/path/to/nats.c/build \
#      -DEQUINOX_USE_STATIC_NATS=ON \
#      -DEQUINOX_USE_STATIC_OPENSSL=ON \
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
#  EQUINOX_USE_STATIC_NATS strictly selects the exported static/shared NATS
#  target. EQUINOX_USE_STATIC_OPENSSL sets CMake's static-library preference;
#  it does not strictly verify the selected library type. The user is
#  responsible for making any shared-library runtime files available to the
#  OS loader.
#  When encryption is enabled, the selected nats.c target must report TLS
#  support through its exported OpenSSL dependencies. Equinox checks this and
#  stops configuration with a specific error if TLS support is absent.
#
# ============================================================================

# Declare the top-level project before defining options, finding dependencies,
# or adding subdirectories. Its version describes the Equinox suite as a whole and is
# INDEPENDENT of the versions of the learner and thinker programs (those are
# declared in their own CMakeLists.txt files). Format: MAJOR.MINOR.PATCH.
project(Equinox VERSION 1.0.0 LANGUAGES CXX)

# Encryption and dependency linkage are separate build-time choices:
#
#   EQUINOX_ENABLE_ENCRYPTION
#     OFF: the online services use ordinary, unencrypted NATS connections.
#     ON:  both services call the NATS secure-connection API; the selected
#          nats.c target must have been built with TLS support.
#
#   EQUINOX_USE_STATIC_NATS
#     ON:  require nats.c's exported static target, cnats::nats_static.
#     OFF: require its exported shared target, cnats::nats.
#
#   EQUINOX_USE_STATIC_OPENSSL
#     ON:  ask FindOpenSSL to prefer static SSL/Crypto libraries.
#     OFF: use FindOpenSSL's normal search order. This is a preference, so
#          it does not guarantee that the result is shared when only a static
#          installation is available.
#
# The NATS package can itself refer to OpenSSL in its imported target, even
# when EQUINOX_ENABLE_ENCRYPTION is OFF. That is why OpenSSL discovery happens
# before loading the cnats package below.
option(EQUINOX_ENABLE_ENCRYPTION
    "Enable TLS encryption for Equinox NATS connections" OFF)
option(EQUINOX_USE_STATIC_NATS
    "Link the NATS C library statically instead of using a shared library" ON)
option(EQUINOX_USE_STATIC_OPENSSL
    "Prefer static OpenSSL libraries instead of shared libraries" ON)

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
    # Encryption needs both SSL and Crypto, so this is a REQUIRED search. The
    # imported OpenSSL targets are created here before cnats is loaded; the
    # nats.c package may refer to those targets in its own link interface.
    # The NATS and OpenSSL linkage selections are independent: this variable
    # controls only which OpenSSL library type FindOpenSSL prefers.
    set(OPENSSL_USE_STATIC_LIBS ${EQUINOX_USE_STATIC_OPENSSL} CACHE BOOL
        "Select static OpenSSL libraries for Equinox" FORCE)
    find_package(OpenSSL REQUIRED COMPONENTS SSL Crypto)
else()
    # TLS-enabled nats.c packages publish OpenSSL targets as link dependencies.
    # Find them quietly before find_package(cnats), so those dependencies can
    # resolve when OpenSSL exists, without making it mandatory for a NATS build
    # that has no TLS support and an Equinox build that does not request TLS.
    # QUIET only suppresses the missing-package diagnostic here; if a TLS NATS
    # package later references absent targets, CMake will still report that.
    set(OPENSSL_USE_STATIC_LIBS ${EQUINOX_USE_STATIC_OPENSSL} CACHE BOOL
        "Select static OpenSSL libraries for Equinox" FORCE)
    find_package(OpenSSL QUIET COMPONENTS SSL Crypto)
endif()

if(TARGET OpenSSL::SSL AND TARGET OpenSSL::Crypto)
    # This reports that FindOpenSSL supplied both imported targets. It does not
    # by itself turn TLS on; the service code only calls SetSecure when the
    # separate EQUINOX_ENABLE_ENCRYPTION option is true.
    message(STATUS "Equinox: OpenSSL SSL and Crypto targets are available")
elseif(EQUINOX_ENABLE_ENCRYPTION)
    message(FATAL_ERROR
        "NATS encryption is enabled, but OpenSSL SSL/Crypto targets are missing. "
        "Install OpenSSL and set OPENSSL_ROOT_DIR if needed.")
endif()

# Threads are needed by nats.c and by the learner's online condition-variable
# and callback design. FindThreads creates Threads::Threads, which carries the
# platform-specific compiler and linker settings to the executable targets.
find_package(Threads REQUIRED)

# -----------------------------------------------------------------------------
# NATS C static library discovery through the installed CMake package
# -----------------------------------------------------------------------------

# nats.c installs `cnats-config.cmake`, which creates imported CMake targets
# for whichever library forms were installed. In the nats.c package, the
# target names are `cnats::nats_static` for the archive and `cnats::nats` for
# the shared library. `find_package` loads those target descriptions; the
# target selection below chooses exactly one for Equinox's tools.
#
# NATS_ROOT is an optional install prefix. If provided, prepend it to
# CMAKE_PREFIX_PATH so find_package can locate its config file. CMAKE_PREFIX_PATH
# remains available for additional package locations supplied by the caller.
set(NATS_ROOT "" CACHE PATH
    "Install prefix containing lib/cmake/cnats/cnats-config.cmake")
if(NATS_ROOT)
    list(PREPEND CMAKE_PREFIX_PATH "${NATS_ROOT}")
endif()

find_package(cnats CONFIG REQUIRED)

# Turn the user-facing ON/OFF setting into the exact imported target name. This
# is a strict choice: we do not silently fall back to the other linkage type.
if(EQUINOX_USE_STATIC_NATS)
    set(EQUINOX_NATS_TARGET cnats::nats_static)
else()
    set(EQUINOX_NATS_TARGET cnats::nats)
endif()

# A package can be found successfully while omitting one library form. Check
# that the requested imported target exists now, producing a useful message
# during configuration instead of an obscure target-not-found link failure.
if(NOT TARGET ${EQUINOX_NATS_TARGET})
    if(EQUINOX_USE_STATIC_NATS)
        set(EQUINOX_NATS_LINKAGE_DESCRIPTION "static")
    else()
        set(EQUINOX_NATS_LINKAGE_DESCRIPTION "shared")
    endif()
    message(FATAL_ERROR
        "The installed nats.c CMake package does not export the requested "
        "${EQUINOX_NATS_LINKAGE_DESCRIPTION} target ${EQUINOX_NATS_TARGET}. "
        "EQUINOX_USE_STATIC_NATS selected this library type. "
        "Install nats.c with the matching library type enabled, or change "
        "EQUINOX_USE_STATIC_NATS.")
endif()

# nats.c's installed CMake target records OpenSSL::SSL and OpenSSL::Crypto in
# INTERFACE_LINK_LIBRARIES when built with TLS support. Inspect the selected
# target's exported contract to distinguish TLS capability from the mere fact
# that Equinox found OpenSSL. Having OpenSSL installed cannot add TLS support
# to a nats.c binary that was compiled without it.
get_target_property(EQUINOX_CNATS_INTERFACE_LIBRARIES
    ${EQUINOX_NATS_TARGET} INTERFACE_LINK_LIBRARIES)
set(EQUINOX_CNATS_HAS_TLS FALSE)
if(EQUINOX_CNATS_INTERFACE_LIBRARIES)
    if("OpenSSL::SSL" IN_LIST EQUINOX_CNATS_INTERFACE_LIBRARIES
       AND "OpenSSL::Crypto" IN_LIST EQUINOX_CNATS_INTERFACE_LIBRARIES)
        set(EQUINOX_CNATS_HAS_TLS TRUE)
    endif()
endif()

# If TLS was requested but the chosen NATS library declares no OpenSSL targets,
# stop before compiling Equinox. The missing feature belongs to the installed
# nats.c build, so the diagnostic tells the user to rebuild that dependency.
if(EQUINOX_ENABLE_ENCRYPTION AND NOT EQUINOX_CNATS_HAS_TLS)
    message(FATAL_ERROR
        "EQUINOX_ENABLE_ENCRYPTION is ON, but ${EQUINOX_NATS_TARGET} does not "
        "declare OpenSSL::SSL and OpenSSL::Crypto as link dependencies. "
        "The selected nats.c package appears to have been built without TLS; "
        "rebuild and reinstall nats.c with TLS support, then configure again.")
endif()

# Print the capability reported by the selected NATS package. This is separate
# from the TLS-on/off choice printed in the final summary below.
if(EQUINOX_CNATS_HAS_TLS)
    message(STATUS "Equinox: NATS package reports TLS support")
else()
    message(STATUS "Equinox: NATS package reports no TLS support")
endif()

message(STATUS "Equinox: NATS target = ${EQUINOX_NATS_TARGET}")

# -----------------------------------------------------------------------------
# Sub-folders
# -----------------------------------------------------------------------------

# The core library comes first because the programs in src/tools link against
# the `equinox-core` target it defines. CMake records target dependencies, so
# this ordering is not needed by the linker; it keeps the file organized in
# dependency order and makes the target available before the tools refer to it.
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
# This summary repeats the important choices after dependency discovery. It
# helps diagnose which imported NATS target, linkage preferences, and runtime
# connection mode CMake placed in the generated build files.
message(STATUS "  Targets: equinox-core, equinox-learner, equinox-thinker")
message(STATUS "  NATS library: ${EQUINOX_NATS_TARGET}")
if(EQUINOX_USE_STATIC_NATS)
    message(STATUS "  NATS linkage: static")
else()
    message(STATUS "  NATS linkage: shared")
endif()
if(EQUINOX_USE_STATIC_OPENSSL)
    message(STATUS "  OpenSSL linkage preference: static (when used)")
else()
    message(STATUS "  OpenSSL linkage preference: shared (when used)")
endif()
if(EQUINOX_ENABLE_ENCRYPTION)
    message(STATUS "  NATS encryption: enabled (client TLS required)")
else()
    message(STATUS "  NATS encryption: disabled (client uses plain NATS)")
endif()
message(STATUS "")
