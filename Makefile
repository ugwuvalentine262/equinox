# ============================================================================
#  Equinox one-command build
# ============================================================================
#
#  `make` configures and builds both executables. `make install` builds them
#  first and installs them through CMake's install rules. Builds use two jobs
#  by default; BUILD_JOBS can override that number. NATS TLS encryption is
#  disabled by default; set ENABLE_ENCRYPTION=ON to require TLS on both client
#  connections. Static NATS and OpenSSL are preferred by default; set
#  USE_STATIC_NATS=OFF and/or USE_STATIC_OPENSSL=OFF to request shared linkage
#  for either dependency independently. NATS target selection is strict;
#  OpenSSL uses CMake's library search preference.
#
#      make BUILD_JOBS=4
#      make ENABLE_ENCRYPTION=ON NATS_ROOT=D:/deps/nats OPENSSL_ROOT_DIR=D:/deps/openssl
#      make USE_STATIC_NATS=OFF USE_STATIC_OPENSSL=OFF
#      make install INSTALL_PREFIX=/opt/equinox
#      make clean
#
#  `make clean` removes the configured build directory, including generated
#  files and binaries. It does not remove files installed by `make install`.
#  Override BUILD_DIR on any target to use a different build location.
#
#  Configuration and compilation are joined with `&&`, so a missing
#  dependency produces the configure diagnostic instead of a later compiler
#  or linker error. The install target depends on build, so it installs the
#  just-configured and just-built executables.
#
#  Dependency paths are intentionally empty by default so the build works with
#  normal system/package-manager installations on Linux, macOS, and Windows.
#  OPENSSL_ROOT_DIR is needed when ENABLE_ENCRYPTION is ON, and may also be
#  needed to resolve a TLS-capable NATS package when it is OFF.
#  Shared NATS requires the package to export its shared target. The OpenSSL
#  setting is a search preference, so OFF may still find static libraries if
#  no shared OpenSSL libraries are available. Equinox does not copy runtime
#  libraries into the install directory.
#  Every path can be overridden on the make command line, for example:
#
#      make NATS_ROOT=D:/deps/nats OPENSSL_ROOT_DIR=D:/deps/openssl
#
#  `CMAKE_PREFIX_PATH` must contain the installation prefix that contains
#  lib/cmake/cnats/cnats-config.cmake. CMake obtains the selected NATS target
#  (`cnats::nats_static` or `cnats::nats`) through
#  find_package(cnats CONFIG).
#
# ============================================================================

# The executable used for both configuration and compilation. Override this
# if the desired CMake installation is not first on PATH, for example
# `make CMAKE=/opt/cmake/bin/cmake`.
CMAKE ?= cmake

# Leave the generator empty to let CMake choose the platform default. If a
# value is supplied, the conditional below adds CMake's `-G` argument. Choose
# a generator actually installed for the active compiler/toolchain, such as
# Ninja, Unix Makefiles, or Visual Studio.
CMAKE_GENERATOR ?=

# GNU make's `ifneq` test omits `-G` for an empty or whitespace-only value.
# Quotes keep generator names containing spaces together as one shell argument.
ifneq ($(strip $(CMAKE_GENERATOR)),)
GENERATOR_ARGUMENT := -G "$(CMAKE_GENERATOR)"
else
GENERATOR_ARGUMENT :=
endif

# Where CMake writes its cache, generated build files, object files, and
# binaries. A separate directory can be supplied for a second configuration
# without overwriting this one, e.g. `make BUILD_DIR=build-shared`.
BUILD_DIR ?= build

# Maximum number of build jobs CMake may run at once. Keep the default modest
# for machines with limited CPU or memory; callers may request more with, for
# example, `make BUILD_JOBS=4`.
BUILD_JOBS ?= 2

# Release is appropriate for the command-line services. Override with
# CMAKE_BUILD_TYPE=Debug while investigating a problem.
CMAKE_BUILD_TYPE ?= Release

# Whether both online NATS clients must use TLS. The value is passed directly
# to the CMake option EQUINOX_ENABLE_ENCRYPTION, whose default is OFF as well.
ENABLE_ENCRYPTION ?= OFF

# Choose NATS and OpenSSL linkage independently. NATS target selection is
# strict; OpenSSL's static setting is a preference. Both default to static.
USE_STATIC_NATS ?= ON
USE_STATIC_OPENSSL ?= ON

# Optional dependency prefixes. NATS_ROOT is the nats.c install prefix and is
# passed into CMake's package search. CMAKE_PREFIX_PATH can list other package
# roots. OPENSSL_ROOT_DIR helps FindOpenSSL find headers and libraries when
# they are outside the toolchain's normal search paths. Empty values let CMake
# use its normal platform search locations.
NATS_ROOT ?=
OPENSSL_ROOT_DIR ?=
CMAKE_PREFIX_PATH ?=

# Optional installation prefix. When empty, CMake uses its platform default
# (usually /usr/local on Unix-like systems). Override with, for example,
# `make install INSTALL_PREFIX=/opt/equinox`.
INSTALL_PREFIX ?=

.PHONY: build install clean

# Configure and build in one invocation. The first CMake command writes all
# selected options to BUILD_DIR; only if configuration succeeds (`&&`) does
# the second command compile the targets. BUILD_JOBS is passed as CMake's
# `--parallel` count, independently of the generator selected above.
build:
	$(CMAKE) -S . -B "$(BUILD_DIR)" $(GENERATOR_ARGUMENT) -DCMAKE_BUILD_TYPE=$(CMAKE_BUILD_TYPE) -DCMAKE_PREFIX_PATH="$(CMAKE_PREFIX_PATH)" -DNATS_ROOT="$(NATS_ROOT)" -DOPENSSL_ROOT_DIR="$(OPENSSL_ROOT_DIR)" -DEQUINOX_ENABLE_ENCRYPTION=$(ENABLE_ENCRYPTION) -DEQUINOX_USE_STATIC_NATS=$(USE_STATIC_NATS) -DEQUINOX_USE_STATIC_OPENSSL=$(USE_STATIC_OPENSSL) && $(CMAKE) --build "$(BUILD_DIR)" --config "$(CMAKE_BUILD_TYPE)" --parallel "$(BUILD_JOBS)"

# Install the two command-line programs using the install rules declared by
# the CMake project. A non-empty INSTALL_PREFIX overrides CMake's configured
# default for this install invocation only.
install: build
	$(CMAKE) --install "$(BUILD_DIR)" --config "$(CMAKE_BUILD_TYPE)" $(if $(strip $(INSTALL_PREFIX)),--prefix "$(INSTALL_PREFIX)")

# Remove the configured build directory, including generated files and
# binaries. `cmake -E rm -rf` works across Linux, macOS, and Windows and does
# not fail when the directory does not exist. The recipe must begin with a tab.
clean:
	$(CMAKE) -E rm -rf "$(BUILD_DIR)"
