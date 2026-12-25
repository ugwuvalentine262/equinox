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

# The program's source files, all in this same folder. All the learning and
# prediction logic lives in equinox-core; these files are the NATS service
# around it.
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

# The service waits on a std::mutex / std::condition_variable while the NATS
# library calls back from its own threads (nats_service.hpp), and pauses with
# std::this_thread between connection attempts (nats_service.cpp). Some
# toolchains (notably older Linux ones) need the thread library linked
# explicitly for this. Threads::Threads does that portably, and adds nothing
# where it is not needed, so it is harmless if EQUINOX_TOOLS_LINK_LIBRARIES
# already brings threads in.
find_package(Threads REQUIRED)

# Link against:
#   equinox-core                   - the Equinox library. Linking it also
#                                     gives this target the core's public
#                                     include folder and its C++20 requirement.
#   EQUINOX_TOOLS_LINK_LIBRARIES   - NATS, OpenSSL and the platform libraries
#                                     (built in src/tools/CMakeLists.txt).
#   Threads::Threads               - the system's thread library (see above).
#
# The shared common/ include folder was already added by src/tools/CMakeLists.txt.
#
# Because equinox-core is a static library, the linker only copies the parts
# the thinker actually uses, so the learner's training code is left out.
target_link_libraries(equinox-thinker PRIVATE
    equinox-core
    ${EQUINOX_TOOLS_LINK_LIBRARIES}
    Threads::Threads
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
