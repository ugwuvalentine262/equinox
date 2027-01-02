// ============================================================================
//  learner/processing.hpp
// ============================================================================
//
//  The work itself: datasets, training, testing and the report. Nothing in
//  here knows about NATS.
//
//  OFFLINE MODE (files in, files out)
//  ----------------------------------
//  Required: "model" (model file).
//  Optional: "trainset" (dataset file), "testset" (ARRAY of dataset files),
//  "log" and "report". There must be a trainset, at least one testset, or both.
//
//    * trainset given -> train a model and WRITE it to the "model" file.
//    * no trainset    -> LOAD the model from the "model" file.
//    * testsets       -> AFTER training (or loading), each file is opened,
//                        parsed, checked and evaluated, one at a time, in the
//                        order listed.
//
//  A testset that cannot be read or is invalid is logged and left out of the
//  report; the remaining ones are still evaluated, a configured report file
//  is still written (so a finished training run is not lost), and the exit
//  status is 1.
//
//  The report is written only to the explicitly configured "report" file.
//  When that setting is absent or null, no report output is produced.
//  "training" is null for a test-only run; "testing" is [] when there are no
//  testsets.
//
//  METRICS (training and testing use the same definitions)
//    accuracy  = certainty of correct samples / certainty of ALL samples
//    precision = certainty of correct samples / certainty of CLASSIFIED ones
//    correct   = plain (unweighted) number of correct samples
//  A sample is "classified" when at least one tree predicts something for it,
//  and "correct" when its goal is (or ties for) the top-scoring prediction.
//
//
// ============================================================================

#ifndef EQUINOX_LEARNER_PROCESSING_HPP
#define EQUINOX_LEARNER_PROCESSING_HPP

#include <cstddef>
#include <string>
#include <vector>

#include <boost.hpp>           // equinox::boost, the model
#include <dataset.hpp>         // equinox::dataset

#include "runtime_config.hpp"

namespace equinox::learner {

// Short, unambiguous names. Note the two classes called boost.
using model_type = equinox::boost;                  // the trained model
using learner_type = boost;                         // the trainer (equinox::learner::boost)
using metric = learner_type::report::metric;        // accuracy/precision/correct

// The result of testing on one file.
struct test_report {
    std::string dataset_file;      // name exactly as written in "testset"
    std::size_t dataset_size = 0;  // number of samples in it
    metric result;                 // accuracy, precision, correct
};

// Builds the JSON report text. `training` is null for a test-only run. When
// present, the training object includes the learner's termination_reason and
// elapsed time from boost::learn(), split into nonzero units.
std::string format_report(const learner_type::report* training,
                          const std::vector<test_report>& testing);

// Trains a model. Returns false when the number of goal concepts differs from
// the goal arity, any configured goal concept predicate is absent from a
// training sample, or the learner produced an empty model. `samples` and
// `parameters` are passed on to the learner by const reference (not copied).
bool train_model(const dataset& samples, const hyperparameters& parameters,
                 model_type& model, learner_type::report& report);

// Decodes one online training message into its two parts.
bool load_training_request(const std::string& payload, hyperparameters& parameters,
                           dataset& samples);

// Runs offline mode and returns the process exit status.
int run_offline(const runtime_config& settings);

}  // namespace equinox::learner

#endif  // EQUINOX_LEARNER_PROCESSING_HPP
