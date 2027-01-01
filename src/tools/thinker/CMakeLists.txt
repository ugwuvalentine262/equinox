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

# The program's source files, all in this same folder. The model evaluation
# logic lives in equinox-core; these files implement the command-line process,
# runtime configuration, NATS service, and message-to-prediction flow around
# it.
#
# Every new .cpp file must be added to this list, otherwise it is not compiled
# and the build stops with "undefined reference" / "unresolved external"
# errors at link time.
add_executable(equinox-thinker
    # ---- Source files (compiled) -------------------------------------------
    main.cpp               # startup, step by step
    command_line.cpp       # command-line options and the help text
    runtime_config.cpp     # the runtime JSON file and the log redirect
    nats_service.cpp       # connection, chunked receiving, shared state
    processing.cpp         # messages, model loading, predicting, main loop

    # ---- Header files (not compiled on their own) --------------------------
    # Listed only so that IDEs (Visual Studio, CLion, ...) show them as part
    # of this target.
    command_line.hpp
    runtime_config.hpp
    nats_service.hpp
    processing.hpp
)

# Link against:
#   equinox-core                   - the Equinox library. Linking it also
#                                     gives this target the core's public
#                                     include folder and its C++20 requirement.
#   EQUINOX_TOOLS_LINK_LIBRARIES   - selected static/shared NATS, optional
#                                     OpenSSL, and platform libraries (built
#                                     in src/tools/CMakeLists.txt).
#                                     This shared list includes Threads::Threads.
#
# `PRIVATE` keeps these dependencies on the executable's own link command.
# The common/ include folder was already added by src/tools/CMakeLists.txt.
#
# Because equinox-core is a static library, the linker only copies the parts
# the thinker actually uses, so the learner's training code is left out.
target_link_libraries(equinox-thinker PRIVATE
    equinox-core
    ${EQUINOX_TOOLS_LINK_LIBRARIES}
)

# Derive the preprocessor version values from this directory's `project()`
# declaration instead of repeating numeric literals here. CMake fills these
# variables from `project(EquinoxThinker VERSION ...)`, and command_line.cpp
# uses the macros when printing --version output.
#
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
