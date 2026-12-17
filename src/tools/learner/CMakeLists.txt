# ============================================================================
#  EquinoxLearner - the learner command-line program
# ============================================================================
#
#  Trains models, either offline (from files) or online (through NATS).
#  Produces one executable: equinox-learner.
#
# ============================================================================

# This sub-project has its OWN version, independent of the root Equinox
# version and of the thinker's version. Bump it when the learner changes.
# Format: MAJOR.MINOR.PATCH (CMake then fills in EquinoxLearner_VERSION_MAJOR,
# EquinoxLearner_VERSION_MINOR and EquinoxLearner_VERSION_PATCH).
project(EquinoxLearner VERSION 1.0.0 LANGUAGES CXX)

# The program's only source file. All the real work lives in equinox-core;
# main.cpp is just the command-line / NATS front end.
add_executable(equinox-learner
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
target_link_libraries(equinox-learner PRIVATE
    equinox-core
    ${EQUINOX_TOOLS_LINK_LIBRARIES}
)

# Expose the learner's version to the C++ code as three preprocessor macros.
# These are plain integers, so in main.cpp they can be used like this:
#
#     #define PX_STR_(x) #x
#     #define PX_STR(x)  PX_STR_(x)
#     constexpr const char* kVersion =
#         PX_STR(EQUINOX_LEARNER_VERSION_MAJOR) "."
#         PX_STR(EQUINOX_LEARNER_VERSION_MINOR) "."
#         PX_STR(EQUINOX_LEARNER_VERSION_PATCH);
#
# or, as numbers:   int major = EQUINOX_LEARNER_VERSION_MAJOR;
target_compile_definitions(equinox-learner PRIVATE
    EQUINOX_LEARNER_VERSION_MAJOR=${EquinoxLearner_VERSION_MAJOR}
    EQUINOX_LEARNER_VERSION_MINOR=${EquinoxLearner_VERSION_MINOR}
    EQUINOX_LEARNER_VERSION_PATCH=${EquinoxLearner_VERSION_PATCH}
)
