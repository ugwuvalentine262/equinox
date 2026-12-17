# ============================================================================
#  Equinox core - the inbuilt library used by the learner and the thinker
# ============================================================================
#
#  This folder deliberately has NO project() command and NO version of its own.
#  It belongs to the root project (Equinox) and only defines ONE target:
#
#    equinox-core    a static library (libequinox-core.a / equinox-core.lib)
#
#  Folder layout
#  -------------
#
#    include/              public headers (what the programs #include)
#      boost.hpp             the boosting MODEL container
#      dataset.hpp, decision_tree.hpp, indexes.hpp
#      learner/              headers of the LEARNING side
#      thinker/              headers of the PREDICTION side
#      nlohmann/json.hpp     third-party JSON header
#    *.cpp                 implementation shared by both sides
#    learner/*.cpp         implementation of the learning side
#    thinker/*.cpp         implementation of the prediction side
#    serialization.hpp,
#    picosha2.h            internal headers (NOT part of the public interface)
#
#  Why one library holds both the learner and thinker code
#  -------------------------------------------------------
#
#  The learner calls boost::evaluate() while growing the ensemble, and that
#  function is implemented by the thinker side. So the learner needs the
#  thinker implementation too. Putting everything in one static library keeps
#  the build simple, and it is still safe: a linker only copies the object
#  files from a static library that the program actually references, so the
#  thinker executable does not end up containing the learner's training code.
#
#  Several files share a name (boost.cpp, decision_tree.cpp). That is fine
#  because they live in different folders; CMake keeps their object files
#  apart. Source paths below are relative to THIS folder.
#
# ============================================================================

add_library(equinox-core STATIC
    # ---- shared by both sides -------------------------------------------
    dataset.cpp
    decision_tree.cpp
    boost.cpp

    # ---- learning side ---------------------------------------------------
    learner/boost.cpp
    learner/decision_tree.cpp
    learner/objective.cpp

    # ---- prediction side -------------------------------------------------
    thinker/boost.cpp
    thinker/decision_tree.cpp
)

# Include directories
# -------------------
#
#  PUBLIC  : src/core/include. "PUBLIC" means the library itself AND every
#            target that links to it (the learner and the thinker) get this
#            folder on their include path automatically. This is why the
#            programs need no -I flag of their own for the core headers.
#
#  PRIVATE : src/core itself, so the library's own .cpp files can include the
#            internal headers that sit next to them (serialization.hpp,
#            picosha2.h). Targets that link the library do NOT inherit this.
#            If a program ever needs one of those headers, change PRIVATE to
#            PUBLIC (or move the header into include/).
target_include_directories(equinox-core
    PUBLIC  "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Anyone who uses the library must compile as C++20 (the headers need it).
# PUBLIC passes the requirement on to the programs that link the library.
target_compile_features(equinox-core PUBLIC cxx_std_20)
