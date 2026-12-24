// ============================================================================
//  Equinox-thinker
// ============================================================================
//
//  This executable is a NATS prediction service. It listens for serialized
//  boosting models and for JSON requests, answers every request with the
//  JSON text of a prediction result, and keeps running until it is told to shut down.
//
//  Each request on subjects.subscriptions.state carries its own settings next
//  to the facts (the full rules are in processing.hpp):
//
//      {"hyperparameters": { ... }, "state": { ... }}
//
//  (NATS is a lightweight messaging system: programs publish messages to named
//  "subjects" and other programs subscribe to those subjects. Think of a
//  subject as a mailbox name. This program never talks to other programs
//  directly; it only reads from and writes to subjects.)
//
//  The process has no hidden runtime defaults. To run, it requires a JSON
//  file given with -c (or --config), and every value in it must be written out
//  (the four size limits may be the word "default", which explicitly selects a
//  built-in value):
//
//      equinox-thinker -c runtime-config.json
//
//  Command line
//  ------------
//      -c, --config <file>   the JSON runtime configuration file (required to
//                            run; --config=<file> is accepted too)
//      -h, --help            print the full user manual (usage, the runtime
//                            JSON template and its requirements) to
//                            std::cout, then exit 0
//      -v, --version         print the program version, then exit 0
//      -a, --author          print the author's name, then exit 0
//
//  Started with no arguments, the program only says to run it with -h or
//  --help. The version printed by -v comes from CMakeLists.txt.
//
//  Where everything lives
//  ----------------------
//      main.cpp             startup, step by step (this file)
//      command_line.*       options and the help text
//      runtime_config.*     the runtime JSON file and the log redirect
//      <json_utils.hpp>     duplicate-free JSON parsing (common folder)
//      nats_service.*       connection, chunked receiving, shared state
//      processing.*         messages, model loading, predicting, main loop
//
//  The full user manual is print_help() (run with --help).
//
// ============================================================================

#include "command_line.hpp"
#include "nats_service.hpp"
#include "processing.hpp"
#include "runtime_config.hpp"

#include <iostream>            // std::cerr and std::clog (error/log streams)
#include <string>              // std::string
#include <utility>             // std::move, std::pair

int main(int argc, char* argv[]) {
    // The pieces of this program live in this namespace.
    using namespace equinox::thinker;

    // Run with nothing at all: point the user at the help text.
    if (argc < 2) {
        std::cerr << "no arguments given; run '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 0: understand the command line.
    command_line options;
    std::string error;
    if (!parse_command_line(argc, argv, options, error)) {
        std::cerr << error << "\nrun '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // The information options need no configuration file, so they are
    // answered before anything is read. Help wins over the others.
    if (options.show_help) {
        print_help();
        return 0;
    }
    if (options.show_version || options.show_author) {
        if (options.show_version) {
            std::cout << kProgramName << " version " << kVersion << '\n';
        }
        if (options.show_author) {
            std::cout << "Author: " << kAuthor << '\n';
        }
        return 0;
    }

    // Deployment-specific addresses and subjects must come from the supplied
    // JSON file, so -c / --config is mandatory for real work.
    if (!options.config_path.has_value()) {
        std::cerr << "missing required option -c/--config <runtime-config.json>\n"
                     "run '" << kProgramName << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 1: read and validate the runtime JSON. Errors here still go to the
    // normal console because the log file name is not known yet.
    runtime_config settings;
    if (!read_runtime_config(*options.config_path, settings, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    // Step 2: optional log redirect. A failure is only a warning; because the
    // redirect leaves stderr untouched when it fails, the warning is still
    // visible on the console.
    if (settings.log_file) {
        std::string log_error;
        if (!redirect_stderr(*settings.log_file, log_error)) {
            std::cerr << "warning: " << log_error
                      << "; continuing with the normal error output\n";
        }
    }

    // Declaration order matters: locals are destroyed in reverse order, so
    // `nats` (which stops all callbacks) is cleaned up BEFORE `shared` and the
    // two chunk inboxes, which the callbacks use. That way no callback can
    // touch a destroyed object.
    shared_state shared;
    // Each inbox glues the chunks of one subject back into a whole payload.
    // The size limits come from the "limits" object of the runtime JSON, with
    // any "default" already replaced by a real byte count. A transfer that
    // announces more than its inbox's limit is refused.
    //
    // These are the max_* limits (size of ONE payload). The *_pending_bytes
    // limits (size of the NATS queue) are applied when subscribing, inside
    // connect_and_subscribe().
    chunk_inbox model_inbox(shared, settings.max_model_bytes);  // reassembles model chunks
    chunk_inbox state_inbox(shared, settings.max_state_bytes);  // reassembles state chunks
    nats_resources nats;

    // Step 3: connect (retrying as configured by the "retry" object) only after
    // the complete runtime configuration has been checked. Connecting BEFORE the startup model is loaded means state
    // messages that arrive during a slow load are queued instead of being lost.
    if (!connect_and_subscribe(settings, shared, model_inbox, state_inbox, nats)) {
        std::cerr << "unable to connect to NATS after " << settings.retry_attempts
                  << " attempts\n";
        return 1;
    }

    // Step 4: optional startup model. Failure is logged inside
    // load_model_file() and leaves `initial` empty; it never stops the program.
    model_ptr initial;
    if (settings.model_file) initial = load_model_file(*settings.model_file);

    // Step 5: run until a shutdown message (status 0) or a fatal error
    // (status 1). Returning from main destroys `nats`, the chunk inboxes and
    // `shared` as described above.
    return serve(settings, shared, nats.connection, std::move(initial));
}
