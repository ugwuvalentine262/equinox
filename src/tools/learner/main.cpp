// ============================================================================
//  Equinox-learner
// ============================================================================
//
//  WHAT THIS PROGRAM IS
//  --------------------
//  A command-line "trainer" for the Equinox boosting algorithm. It takes
//  datasets, trains a model on them, and hands the model back, either through
//  files (offline mode) or through a message system called NATS (online mode).
//  It is the training-side twin of the Equinox-thinker program, which is the
//  one that later loads these models and uses them to make predictions.
//
//  The program has NO built-in defaults for where things live. To do any real
//  work it must be started with -c (or --config) followed by the path of a
//  JSON "runtime configuration" file:
//
//      equinox-learner -c runtime-config.json
//
//
//  WHERE EVERYTHING IS
//  -------------------
//      main.cpp             start-up: command line, settings, log, mode
//      command_line.hpp/cpp options and help text
//      runtime_config.hpp/cpp   the -c JSON file (templates in the header)
//      processing.hpp/cpp   datasets, training, testing, report, offline mode
//      nats_service.hpp/cpp online mode (NATS, threads, shutdown)
//
//  WHAT HAPPENS WHEN SOMETHING THROWS
//  ----------------------------------
//  C++ libraries report some problems by "throwing exceptions". A throw that
//  nobody catches kills the program instantly. Here every exception is caught:
//  in online mode a throw while handling ONE dataset is logged and that
//  dataset is dropped, while the service keeps running. In offline mode a
//  throw is logged and the program exits with status 1.
//
//
//  LOGGING
//  -------
//  Errors go to std::cerr, informational messages to std::clog. If the runtime
//  JSON has a "log" field holding a file name, everything that would go to the
//  error stream is appended to that file instead of the console. Output sent
//  before the log file is opened (runtime JSON problems) still goes to the
//  console, because the file name is only known after the JSON was read.
//
//
//  EXIT STATUSES
//  -------------
//      0   offline: the run finished and the report was written.
//          online:  a message arrived on subjects.subscriptions.shutdown.
//          also:    -h, -v or -a was given and its text was printed.
//      1   anything else: bad runtime JSON, unreadable or invalid files, a
//          failed training run (offline), no NATS connection after all
//          attempts, a lost NATS connection, a failed publish (other than
//          "too big"), or an unexpected exception.
//      2   wrong command-line usage (no arguments, an unknown option, a missing
//          option value, or -c/--config repeated or missing).
//
//
// ============================================================================

#include <cstdio>
#include <exception>
#include <iostream>
#include <string>

#include "command_line.hpp"
#include "nats_service.hpp"
#include "processing.hpp"
#include "runtime_config.hpp"

using namespace equinox::learner;

namespace {

// Sends the program's error stream into a file instead of the console.
//
// On success, everything written to std::cerr / std::clog / stderr from now on
// is appended to the file. On failure it returns false with a reason in
// `error`, and the error stream is left as it was (still the console).
bool redirect_stderr(const std::string& path, std::string& error) {
    // Step 1: probe. std::freopen CLOSES the old stream before it tries the
    // new file, so if the file could not be opened we would be left with no
    // error stream at all. Opening the file once ourselves first lets us
    // detect that problem while the console is still intact. Mode "a" means
    // "append": create the file if needed, always write at the end, so
    // restarts never erase old logs.
    std::FILE* probe = std::fopen(path.c_str(), "a");
    if (probe == nullptr) {
        error = "cannot open log file: " + path;
        return false;
    }
    std::fclose(probe);  // the probe has done its job

    // Step 2: re-attach the C error stream (`stderr`) to the file. std::cerr
    // and std::clog are wired to stderr by default, so they follow it.
    if (std::freopen(path.c_str(), "a", stderr) == nullptr) {
        error = "cannot redirect stderr to log file: " + path;
        return false;
    }

    // Step 3: error output is normally unbuffered (every message appears
    // immediately). Make sure that is still true for the file, so a crash
    // cannot swallow the last log lines.
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    return true;
}

}  // namespace

int main(int argc, char* argv[]) {
    // Run with nothing at all: point the user at the help text.
    if (argc < 2) {
        std::cerr << "no arguments given; run '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 1: understand the command line.
    command_line options;
    std::string error;
    if (!parse_command_line(argc, argv, options, error)) {
        std::cerr << error << "\nrun '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 2: the information options. They need no configuration file, so
    // they are answered before anything is read. Help wins over the others.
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

    // Deployment-specific settings must come from the supplied JSON file, so
    // -c / --config is mandatory for real work.
    if (!options.config_path.has_value()) {
        std::cerr << "missing required option -c/--config <runtime-config.json>\n"
                     "run '" << kProgramName << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 3: read and validate the runtime JSON. Errors here still go to the
    // normal console because the log file name is not known yet.
    runtime_config settings;
    if (!read_runtime_config(*options.config_path, settings, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    // Step 4: optional log redirect. A failure is only a warning: the
    // redirect leaves stderr untouched when it fails, so the warning is still
    // visible on the console.
    if (settings.log_file.has_value()) {
        std::string log_error;
        if (!redirect_stderr(*settings.log_file, log_error)) {
            std::cerr << "warning: " << log_error
                      << "; continuing with the normal error output\n";
        }
    }

    // Step 5: run the selected mode. The try/catch is the last safety net: any
    // exception that escaped the code above is logged here, and the program
    // ends with a clean status 1 instead of crashing.
    try {
        return settings.selected_mode == mode::offline ? run_offline(settings)
                                                       : run_online(settings);
    } catch (const std::exception& exception) {
        std::cerr << "fatal error: " << exception.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "fatal error: unknown exception\n";
        return 1;
    }
}
