// ============================================================================
//  learner/command_line.hpp
// ============================================================================
//
//  Understanding the words typed after the program name, and the help text.
//
//  COMMAND LINE
//  ------------
//      -c, --config <file>   the JSON runtime configuration file (required to
//                            run; --config=<file> is accepted too)
//      -h, --help            print the full user manual (usage, modes and the
//                            runtime JSON templates) to std::cout, then exit 0
//      -v, --version         print the program version, then exit 0
//      -a, --author          print the author's name, then exit 0
//
//  Started with no arguments at all, the program only tells the user to run it
//  with -h or --help. The version printed by -v comes from CMakeLists.txt (see
//  the EQUINOX_LEARNER_VERSION_* macros). The help text is print_help() in
//  command_line.cpp: keep it in step with the templates in runtime_config.hpp.
//
//  The runtime configuration has a field called "mode" that must be either
//  "offline" or "online". Everything else in that file depends on the mode.
//
//  (NATS is a lightweight messaging system: programs publish messages to named
//  "subjects" and other programs subscribe to those subjects. Think of a
//  subject as a mailbox name. This program never talks to other programs
//  directly; it only reads from and writes to subjects.)
//
//
// ============================================================================

#ifndef EQUINOX_LEARNER_COMMAND_LINE_HPP
#define EQUINOX_LEARNER_COMMAND_LINE_HPP

#include <optional>
#include <string>

namespace equinox::learner {

// The name the program calls itself in messages (it matches the executable
// that CMakeLists.txt builds).
inline constexpr const char* kProgramName = "equinox-learner";

// The author/designer printed by -a / --author.
inline constexpr const char* kAuthor = "Ugwu Valentine .N";

// The version printed by -v / --version (defined in command_line.cpp).
extern const char* const kVersion;

// What the command line asked for.
struct command_line {
    bool show_help = false;                    // -h / --help
    bool show_version = false;                 // -v / --version
    bool show_author = false;                  // -a / --author
    std::optional<std::string> config_path;    // -c / --config <file>
};

// Fills `result` from the arguments. Returns false, with the reason in
// `error`, when something is not understood.
bool parse_command_line(int argc, char* argv[], command_line& result,
                        std::string& error);

// Prints the complete user manual to std::cout.
void print_help();

}  // namespace equinox::learner

#endif  // EQUINOX_LEARNER_COMMAND_LINE_HPP
