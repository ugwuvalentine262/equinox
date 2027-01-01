# ============================================================================
#  Equinox tools - settings shared by the two command-line programs
# ============================================================================
#
#  This folder has no project() and no target of its own. It only:
#
#    1. makes the `common/` headers visible to both programs;
#    2. builds the list of libraries both programs link against;
#    3. adds the two program folders.
#
#  Each program folder declares its OWN project and version:
#
#    learner/  ->  project EquinoxLearner  ->  executable equinox-learner
#    thinker/  ->  project EquinoxThinker  ->  executable equinox-thinker
#
#  Variables and include directories set in this file are inherited by the
#  folders added with add_subdirectory() at the bottom, so they must be set
#  BEFORE those add_subdirectory() calls.
#
# ============================================================================

# -----------------------------------------------------------------------------
# Headers shared by both programs
# -----------------------------------------------------------------------------

# src/tools/common/ holds chunk_transfer.hpp and json_utils.hpp, which both
# the learner and the thinker use (it splits big NATS messages into chunks).
# include_directories() adds the folder to the include path of every target
# created in this directory and the child directories added below, so both
# programs can write:
#     #include <chunk_transfer.hpp>
#     #include <json_utils.hpp>
# without a relative path such as "../common/chunk_transfer.hpp".
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/common")

# -----------------------------------------------------------------------------
# Platform libraries required by NATS and optional OpenSSL TLS
# -----------------------------------------------------------------------------

# Threads::Threads was created by find_package(Threads REQUIRED) in the root
# CMakeLists.txt. Start with that imported target because both NATS services
# and the learner's synchronization code need thread support.
set(EQUINOX_PLATFORM_LIBRARIES Threads::Threads)

if(WIN32)
    # NATS uses Winsock. NATS and OpenSSL builds may also require these Windows
    # system libraries depending on how the selected libraries were compiled.
    list(APPEND EQUINOX_PLATFORM_LIBRARIES
        ws2_32
        advapi32
        crypt32
        bcrypt
    )
elseif(UNIX)
    # dl is needed by some Unix NATS/OpenSSL builds; CMAKE_DL_LIBS is empty on
    # platforms where it is not needed.
    if(CMAKE_DL_LIBS)
        list(APPEND EQUINOX_PLATFORM_LIBRARIES ${CMAKE_DL_LIBS})
    endif()
endif()

# -----------------------------------------------------------------------------
# Everything a tool links besides equinox-core
# -----------------------------------------------------------------------------

# Both programs use the same selected NATS and platform libraries. The root
# project put the requested imported NATS target's exact name in
# EQUINOX_NATS_TARGET after verifying that the target exists.
#
# If Equinox TLS is enabled, add OpenSSL's imported targets directly too. This
# makes the dependency explicit for the services that call the TLS API. A
# TLS-enabled NATS target can already carry these same libraries transitively,
# so they may be present both directly and through the NATS target.
#
# For static linkers, keep dependency order intuitive: the NATS library first,
# then direct OpenSSL libraries, then platform support libraries. The core
# library has no network dependency, so it does not link any of these.
#
# equinox-core itself does NOT need any of these: it contains no networking
# code. That is why they are listed here and not in src/core/CMakeLists.txt.
set(EQUINOX_TOOLS_LINK_LIBRARIES
    ${EQUINOX_NATS_TARGET}
    ${EQUINOX_PLATFORM_LIBRARIES}
)

if(EQUINOX_ENABLE_ENCRYPTION)
    # The NATS client calls OpenSSL for TLS when nats.c was built with TLS
    # support. Linking these targets makes the cryptographic implementation
    # available to both Equinox services.
    # Insert after NATS and before platform libraries so static linkers see
    # dependencies after the library that needs them.
    list(INSERT EQUINOX_TOOLS_LINK_LIBRARIES 1 OpenSSL::SSL OpenSSL::Crypto)
endif()

# -----------------------------------------------------------------------------
# The programs
# -----------------------------------------------------------------------------

add_subdirectory(learner)
add_subdirectory(thinker)

# The NATS connection source files need a compile-time 0/1 value so they can
# conditionally call natsOptions_SetSecure(). Define the macro for both tools
# explicitly; an undefined preprocessor symbol in #if can otherwise look like
# zero and accidentally hide a missing build definition.
if(EQUINOX_ENABLE_ENCRYPTION)
    set(EQUINOX_ENCRYPTION_DEFINE 1)
else()
    set(EQUINOX_ENCRYPTION_DEFINE 0)
endif()
target_compile_definitions(equinox-learner PRIVATE
    EQUINOX_ENABLE_ENCRYPTION=${EQUINOX_ENCRYPTION_DEFINE})
target_compile_definitions(equinox-thinker PRIVATE
    EQUINOX_ENABLE_ENCRYPTION=${EQUINOX_ENCRYPTION_DEFINE})

# Install only the two user-facing command-line programs. equinox-core is an
# internal static library linked into them, not a separately installed API.
# This install rule places executable runtime files in CMAKE_INSTALL_BINDIR;
# it intentionally does not copy third-party shared-library dependencies.
# GNUInstallDirs, included by the root project, supplies the platform's usual
# executable directory name (such as bin).
install(TARGETS equinox-learner equinox-thinker
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT Runtime
)
