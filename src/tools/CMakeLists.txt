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
# created in this folder and in the sub-folders added after this line, so both 
# programs can write:
#     #include <chunk_transfer.hpp>
#     #include <json_utils.hpp>
# without a relative path such as "../common/chunk_transfer.hpp".
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/common")

# -----------------------------------------------------------------------------
# Platform libraries required by static NATS and optional OpenSSL TLS
# -----------------------------------------------------------------------------

# Threads::Threads was located in the root CMakeLists.txt.
set(EQUINOX_PLATFORM_LIBRARIES Threads::Threads)

if(WIN32)
    # NATS uses Winsock. Static NATS builds and optional static OpenSSL builds
    # may also require these Windows system libraries depending on how the
    # dependencies were compiled.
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

# Both programs use the same NATS and platform libraries. OpenSSL is appended
# directly when TLS encryption is enabled; the imported NATS target may also
# bring its own OpenSSL dependency when its package was built with TLS. The
# order matters for static linking on some linkers: NATS comes first, then
# OpenSSL when enabled, then platform libraries.
#
# equinox-core itself does NOT need any of these: it contains no networking
# code. That is why they are listed here and not in src/core/CMakeLists.txt.
set(EQUINOX_TOOLS_LINK_LIBRARIES
    cnats::nats_static
    ${EQUINOX_PLATFORM_LIBRARIES}
)

if(EQUINOX_ENABLE_ENCRYPTION)
    # The NATS client calls OpenSSL for TLS when nats.c was built with TLS
    # support. Linking these targets makes the cryptographic implementation
    # available to both Equinox services.
    list(INSERT EQUINOX_TOOLS_LINK_LIBRARIES 1 OpenSSL::SSL OpenSSL::Crypto)
endif()

# -----------------------------------------------------------------------------
# The programs
# -----------------------------------------------------------------------------

add_subdirectory(learner)
add_subdirectory(thinker)

# Give both connection implementations one explicit, numeric compile-time
# switch. The source can then enable natsOptions_SetSecure() only for TLS
# builds while the default build makes no secure-connection API call.
if(EQUINOX_ENABLE_ENCRYPTION)
    set(EQUINOX_ENCRYPTION_DEFINE 1)
else()
    set(EQUINOX_ENCRYPTION_DEFINE 0)
endif()
target_compile_definitions(equinox-learner PRIVATE
    EQUINOX_ENABLE_ENCRYPTION=${EQUINOX_ENCRYPTION_DEFINE})
target_compile_definitions(equinox-thinker PRIVATE
    EQUINOX_ENABLE_ENCRYPTION=${EQUINOX_ENCRYPTION_DEFINE})

# Install only the user-facing command-line programs. equinox-core is linked
# statically into these executables and is not exposed as a separately
# installed development library by this project. GNUInstallDirs, included by
# the root project, selects the standard platform-specific binary directory.
install(TARGETS equinox-learner equinox-thinker
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    COMPONENT Runtime
)
