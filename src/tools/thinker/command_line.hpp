// ============================================================================
//  thinker/command_line.hpp
// ============================================================================
//
//  Command-line options, program name, author, version and the help text.
// ============================================================================

#ifndef EQUINOX_THINKER_COMMAND_LINE_HPP
#define EQUINOX_THINKER_COMMAND_LINE_HPP

#include <optional>            // std::optional ("a value that may be absent")
#include <string>              // std::string

namespace equinox::thinker {

// ----------------------------------------------------------------------------
//  Command line (options, version, author and the help text)
// ----------------------------------------------------------------------------

// The name the program calls itself in messages (it matches the executable
// that CMakeLists.txt builds).
inline constexpr const char* kProgramName = "equinox-thinker";

// The author/designer printed by -a / --author.
inline constexpr const char* kAuthor = "Ugwu Valentine .N";

// The version printed by -v / --version. CMakeLists.txt passes the three
// numbers of `project(EquinoxThinker VERSION ...)` in as macros, so bumping
// the version there is all that is needed. PX_STR turns a macro's VALUE into
// text (the two-step form is the standard trick that makes this work).
#define PX_STR_(x) #x
#define PX_STR(x)  PX_STR_(x)
#if defined(EQUINOX_THINKER_VERSION_MAJOR) && \
    defined(EQUINOX_THINKER_VERSION_MINOR) && \
    defined(EQUINOX_THINKER_VERSION_PATCH)
inline constexpr const char* kVersion =
    PX_STR(EQUINOX_THINKER_VERSION_MAJOR) "."
    PX_STR(EQUINOX_THINKER_VERSION_MINOR) "."
    PX_STR(EQUINOX_THINKER_VERSION_PATCH);
#else
inline constexpr const char* kVersion = "unknown";   // built without CMake's version macros
#endif

// What the command line asked for.
struct command_line {
    bool show_help = false;                    // -h / --help
    bool show_version = false;                 // -v / --version
    bool show_author = false;                  // -a / --author
    std::optional<std::string> config_path;    // -c / --config <file>
};

// Reads the arguments into `result`. False (with `error` set) on bad usage.
bool parse_command_line(int argc, char* argv[], command_line& result,
                        std::string& error);

// Prints the user manual to std::cout.
void print_help();

}  // namespace equinox::thinker

#endif  // EQUINOX_THINKER_COMMAND_LINE_HPP
