# ============================================================================
#  EquinoxThinker - the thinker command-line program
# ============================================================================
#
#  Serves predictions through NATS using a loaded model.
#  Produces one executable: equinox-thinker.
#
# ============================================================================

# This sub-project has its OWN version, independent of the root Equinox
# version and of the learner's version. Bump it when the thinker changes.
# Format: MAJOR.MINOR.PATCH (CMake then fills in EquinoxThinker_VERSION_MAJOR,
# EquinoxThinker_VERSION_MINOR and EquinoxThinker_VERSION_PATCH).
project(EquinoxThinker VERSION 1.0.0 LANGUAGES CXX)

# The program's only source file. All the real work lives in equinox-core;
# main.cpp is just the NATS service front end.
add_executable(equinox-thinker
    main.cpp
)

# Link against:
#   equinox-core                   - the Equinox library. Linking it also
#                                     gives this target the core's public
#                                     include folder and its C++20 requirement.
#   EQUINOX_TOOLS_LINK_LIBRARIES   - NATS, OpenSSL and the platform libraries
#                                     (built in src/tools/CMakeLists.txt).
#
# The shared common/ include folder was already added by src/tools/CMakeLists.txt.
#
# Because equinox-core is a static library, the linker only copies the parts
# the thinker actually uses, so the learner's training code is left out.
target_link_libraries(equinox-thinker PRIVATE
    equinox-core
    ${EQUINOX_TOOLS_LINK_LIBRARIES}
)

# Expose the thinker's version to the C++ code as three preprocessor macros.
# These are plain integers, so in main.cpp they can be used like this:
#
#     #define PX_STR_(x) #x
#     #define PX_STR(x)  PX_STR_(x)
#     constexpr const char* kVersion =
#         PX_STR(EQUINOX_THINKER_VERSION_MAJOR) "."
#         PX_STR(EQUINOX_THINKER_VERSION_MINOR) "."
#         PX_STR(EQUINOX_THINKER_VERSION_PATCH);
#
# or, as numbers:   int major = EQUINOX_THINKER_VERSION_MAJOR;
target_compile_definitions(equinox-thinker PRIVATE
    EQUINOX_THINKER_VERSION_MAJOR=${EquinoxThinker_VERSION_MAJOR}
    EQUINOX_THINKER_VERSION_MINOR=${EquinoxThinker_VERSION_MINOR}
    EQUINOX_THINKER_VERSION_PATCH=${EquinoxThinker_VERSION_PATCH}
)
