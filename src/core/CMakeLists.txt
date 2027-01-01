# ============================================================================
#  Equinox core library
# ============================================================================
#
#  This directory builds the reusable C++ library used by both applications:
#
#      equinox-learner  -> trains and serializes models
#      equinox-thinker  -> loads models and produces predictions
#
#  The command-line programs live under src/tools/. Their CMake files link
#  against the `equinox-core` target declared here instead of compiling these
#  implementation files a second time.
#
#  This file deliberately lists every source explicitly. When adding a new
#  implementation file under src/core/, add it to the appropriate section
#  below. Otherwise CMake will not compile it, even if its matching header is
#  included by another file. Header files are also listed for IDE visibility;
#  listing a header does not compile it as a translation unit.
#
#  The root CMakeLists.txt selects C++20 for the entire project. The public
#  include directory is attached to this target below, so it propagates to
#  both tools through their link to `equinox-core`.
#
# ============================================================================

# Declare one named CMake target rather than manually compiling the same core
# implementation files into both programs. `STATIC` produces an archive (or
# the platform's equivalent); the final linker then pulls in the object files
# needed by each executable. The thinker therefore does not include learner
# implementation objects merely because both tools link this target.
add_library(equinox-core STATIC
    # ------------------------------------------------------------------------
    # Shared data and model types
    # ------------------------------------------------------------------------
    # These files implement the state and dataset representations and the
    # model containers used at training and prediction time.
    state.cpp
    dataset.cpp
    nodes.cpp
    leafs.cpp
    tree.cpp
    boost.cpp

    # ------------------------------------------------------------------------
    # Learner
    # ------------------------------------------------------------------------
    # The learner's context and node traversal build candidate splits. The
    # goal-matching files score assignments, while leafs/tree assemble the
    # terminal predictions and complete model. `test.cpp` implements the
    # learner's testing/evaluation support.
    learner/context.cpp
    learner/nodes.cpp
    learner/leafs.cpp
    learner/goal_matching.cpp
    learner/goal_matching_utils.cpp
    learner/tree.cpp
    learner/boost.cpp
    learner/test.cpp

    # ------------------------------------------------------------------------
    # Thinker
    # ------------------------------------------------------------------------
    # The thinker validates/loads the trained model and evaluates it against
    # an input state. These implementations are shared by the thinker tool.
    thinker/nodes.cpp
    thinker/leafs.cpp
    thinker/tree.cpp
    thinker/boost.cpp

    # ------------------------------------------------------------------------
    # Public headers
    # ------------------------------------------------------------------------
    # Public headers are grouped here so IDEs can show the library interface
    # in the same project entry as its implementation files. Their directory
    # is exported separately by target_include_directories() below.
    include/state.hpp
    include/dataset.hpp
    include/nodes.hpp
    include/leafs.hpp
    include/tree.hpp
    include/boost.hpp
    include/learner/nodes.hpp
    include/learner/goal_matching.hpp
    include/learner/leafs.hpp
    include/learner/tree.hpp
    include/learner/boost.hpp
    include/thinker/nodes.hpp
    include/thinker/leafs.hpp
    include/thinker/tree.hpp
    include/thinker/boost.hpp
    include/nlohmann/json.hpp

    # ------------------------------------------------------------------------
    # Private implementation headers
    # ------------------------------------------------------------------------
    # These headers are included by core implementation files but are not
    # part of the public include tree. They are listed for IDE organization.
    learner/context.hpp
    learner/goal_matching_utils.hpp
    learner/test.hpp
    picosha2.h
)

# The public headers use project-rooted include spellings such as
# `#include <state.hpp>` and `#include <learner/tree.hpp>`. Marking this as a
# PUBLIC include path lets core source files and every linked executable use
# those spellings without adding separate include paths in the tool targets.
target_include_directories(equinox-core
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
