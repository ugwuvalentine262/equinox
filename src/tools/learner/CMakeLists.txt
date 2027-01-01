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

# The program's source files. The learning algorithm itself lives in
# equinox-core; these files provide command-line parsing, configuration,
# reporting, and the optional online NATS service around it. CMake compiles
# the .cpp files and lists the headers for IDE/project organization; headers
# are not compiled as separate translation units.
add_executable(equinox-learner
    main.cpp             # start-up: command line, settings, log, mode
    command_line.cpp     # options, help text, version
    command_line.hpp
    runtime_config.cpp   # the -c JSON configuration file
    runtime_config.hpp
    processing.cpp       # datasets, training, testing, report, offline mode
    processing.hpp
    nats_service.cpp     # online mode (NATS, threads, shutdown)
    nats_service.hpp
)

# Link against:
#   equinox-core                   - the Equinox library. Linking it also
#                                     gives this target the core's public
#                                     include folder and its C++20 requirement.
#   EQUINOX_TOOLS_LINK_LIBRARIES   - selected static/shared NATS, optional
#                                     OpenSSL, and platform libraries (built
#                                     in src/tools/CMakeLists.txt).
#
# `PRIVATE` means these libraries are needed to build this executable but are
# not a public dependency contract for another CMake target consuming a learner
# library (this target is an executable, not a reusable library).
#
# The common/ include folder was already added by src/tools/CMakeLists.txt.
target_link_libraries(equinox-learner PRIVATE
    equinox-core
    ${EQUINOX_TOOLS_LINK_LIBRARIES}
)

# Derive the preprocessor version values from this directory's `project()`
# declaration instead of repeating numeric literals here. CMake fills these
# variables from `project(EquinoxLearner VERSION ...)`, and command_line.cpp
# uses the macros when printing --version output.
#
# Expose the learner's version to the C++ code as three preprocessor macros.
# These are plain integers, so in command_line.cpp they can be used like this:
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
