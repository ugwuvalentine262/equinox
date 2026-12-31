# ============================================================================
#  Equinox one-command build
# ============================================================================
#
#  The default target intentionally performs both CMake steps in one command:
#
#      make
#      make clean
#
#  1. Configure the project and generate the build files.
#  2. Build both equinox-learner and equinox-thinker.
#
#  `make clean` removes the configured build directory, including generated
#  files and binaries. Override `BUILD_DIR` on either command to use a
#  different build location.
#
#  The second step runs only when the first one succeeds because the commands
#  are joined with `&&`. This means a missing dependency produces the CMake
#  diagnostic instead of a confusing compiler/linker error afterward.
#
#  Dependency paths are intentionally empty by default so the build works with
#  normal system/package-manager installations on Linux, macOS, and Windows.
#  Every path can be overridden on the make command line, for example:
#
#      make NATS_ROOT=D:/deps/nats OPENSSL_ROOT_DIR=D:/deps/openssl
#
#  `CMAKE_PREFIX_PATH` must contain the installation prefix that contains
#  lib/cmake/cnats/cnats-config.cmake. The CMake file then obtains the static
#  NATS target (`cnats::nats_static`) through find_package(cnats CONFIG).
#
# ============================================================================

# The CMake executable. Override this when more than one CMake is installed.
CMAKE ?= cmake

# Leave the generator empty to let CMake choose the platform default. Set it
# explicitly to Ninja, Unix Makefiles, Visual Studio, or another installed
# generator when desired.
CMAKE_GENERATOR ?=

ifneq ($(strip $(CMAKE_GENERATOR)),)
GENERATOR_ARGUMENT := -G "$(CMAKE_GENERATOR)"
else
GENERATOR_ARGUMENT :=
endif

# Where CMake places generated files and the final binaries.
BUILD_DIR ?= build

# Release is appropriate for the command-line services. Override with
# CMAKE_BUILD_TYPE=Debug while investigating a problem.
CMAKE_BUILD_TYPE ?= Release

# Optional dependency prefixes. Leave these empty when the dependencies are
# installed in a standard system location. CMake will then search normally.
NATS_ROOT ?=
OPENSSL_ROOT_DIR ?=
CMAKE_PREFIX_PATH ?=

.PHONY: build clean

# Configure and build in one invocation. The line must begin with a tab.
build:
	$(CMAKE) -S . -B "$(BUILD_DIR)" $(GENERATOR_ARGUMENT) -DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) -DCMAKE_PREFIX_PATH="$(CMAKE_PREFIX_PATH)" -DNATS_ROOT="$(NATS_ROOT)" -DOPENSSL_ROOT_DIR="$(OPENSSL_ROOT_DIR)" -DOPENSSL_USE_STATIC_LIBS=TRUE && $(CMAKE) --build "$(BUILD_DIR)" --parallel

# Remove the configured build directory, including generated files and
# binaries. `cmake -E rm -rf` works across Linux, macOS, and Windows and does
# not fail when the directory does not exist. The recipe must begin with a tab.
clean:
	$(CMAKE) -E rm -rf "$(BUILD_DIR)"
