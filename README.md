# Equinox

Equinox is a C++20 machine-learning application built around configurable
datasets, decision-tree models, and boosted ensembles. JSON is used for
configuration and datasets; trained models use a validated binary format. It
provides two command-line programs:

- `equinox-learner` trains and evaluates models.
- `equinox-thinker` loads models and serves predictions through NATS.

## Requirements

- CMake 3.20 or newer and a C++20 compiler
- A NATS C installation that exports the static CMake target
  `cnats::nats_static` and is discoverable through `CMAKE_PREFIX_PATH`
- OpenSSL development libraries
- Optional: Ninja (`make CMAKE_GENERATOR=Ninja`)

## Building

```sh
make
```

If NATS or OpenSSL is in a non-standard location, override the paths:

```sh
make NATS_ROOT=/path/to/nats OPENSSL_ROOT_DIR=/path/to/openssl CMAKE_PREFIX_PATH=/path/to/nats
```

The equivalent direct CMake commands:

```sh
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=/path/to/nats \
  -DNATS_ROOT=/path/to/nats \
  -DOPENSSL_ROOT_DIR=/path/to/openssl \
  -DOPENSSL_USE_STATIC_LIBS=TRUE

cmake --build build --parallel
```

The binaries are `build/bin/equinox-learner` and `build/bin/equinox-thinker`
(with `.exe` on Windows). `make clean` deletes the build directory.

## Project layout

```text
CMakeLists.txt   root project (Equinox): shared settings and dependencies
Makefile         one-command build wrapper
samples/         example schema, samples and runtime configurations
src/
  core/          static library equinox-core (dataset, decision-tree and
    include/       boosting code); public headers
  tools/
    common/        headers shared by both programs (chunk_transfer.hpp)
    learner/       equinox-learner (project EquinoxLearner)
    thinker/       equinox-thinker (project EquinoxThinker)
```

The two programs are thin front ends that link the core library, NATS and
OpenSSL.

### Versions

The root project and each program have an independent `MAJOR.MINOR.PATCH`
version in the `project()` command of their `CMakeLists.txt`; the core library
has none. CMake passes each program's version to its C++ code as the integer
macros `EQUINOX_LEARNER_VERSION_MAJOR`, `_MINOR`, `_PATCH` (thinker:
`EQUINOX_THINKER_VERSION_*`). `--version` prints them.

## Command line

Both programs take the same options:

| Option | What it does |
| --- | --- |
| `-c`, `--config <file>` | Runtime configuration JSON. Required to run. `--config=<file>` also works. |
| `-h`, `--help` | Prints the full manual to standard output: usage, the runtime JSON template, and its requirements. |
| `-v`, `--version` | Prints the program version. |
| `-a`, `--author` | Prints the author's name (Ugwu Valentine .N). |

`-h`, `-v` and `-a` do not read the configuration file and exit with status 0.
Run with no arguments, a program only asks you to use `-h` or `--help`.

Exit statuses:

| Status | Meaning |
| --- | --- |
| `0` | Success: offline learner run finished, a shutdown message arrived (online learner, thinker), or `-h`/`-v`/`-a` was used. |
| `1` | Any other failure: bad configuration, unreadable files, failed training, no NATS connection, lost connection, or failed publish. |
| `2` | Wrong command-line usage: unknown option, missing option value, or `-c`/`--config` repeated or missing. |

## Sample files

The [`samples`](samples) directory has working starting points (paths in the
learner configurations assume you run from the project root):

- [`schema.json`](samples/schema.json): feature groups, label groups, target
  arguments, and `goal_id`.
- [`samples.json`](samples/samples.json): sample training/testing data.
- [`learner-offline.json`](samples/learner-offline.json) and
  [`learner-online.json`](samples/learner-online.json): learner configurations.
- [`thinker.json`](samples/thinker.json): thinker configuration.

## Running the learner

### Offline mode

Reads the schema and datasets from files:

```sh
./build/bin/equinox-learner -c samples/learner-offline.json
```

With a `trainset`, the learner trains a model and writes it to `model`. With a
`testset`, it evaluates the model (the one just trained, or the one loaded from
`model` when there is no trainset). The report has exactly two top-level
fields, written to the `report` path or printed to standard output:

- `training`: the learner's report (`dataset_size`, `hyperparameter`,
  `population`, `metrics`, `decision_tree_reports`), or `null` for test-only
  runs.
- `testing`: `dataset_size`, `accuracy` and `misclassified_samples`, or `null`
  values when there is no testset.

### Online mode

Connects to NATS, listens for datasets, and publishes trained models:

```sh
./build/bin/equinox-learner -c samples/learner-online.json
```

- Dataset payloads (dataset subject): `[schema JSON][samples JSON]`
- Model payloads (model subject): `[schema JSON][serialized boost model]`
- A message on the shutdown subject stops the learner with status 0.

Both payloads are chunked transfers (see [Large payloads](#large-payloads)).
One dataset is processed at a time; a dataset that is fully received while the
learner is busy is discarded.

## Running the thinker

The prediction service:

```sh
./build/bin/equinox-thinker -c samples/thinker.json
```

It subscribes to the model, input and shutdown subjects and publishes
predictions on the output subject; models from the online learner can be sent
to its model subject. Input payloads hold feature indexes. Model, input and
output payloads are chunked transfers. The optional `model` field loads a model
file at startup, and a shutdown message stops the thinker with status 0.

## Data schema

The runtime configurations are separate from the data schema, which must
contain:

```json
{
  "goal_id": 0,
  "x": {"feature_group": [0]},
  "y": {"label_group": [0]},
  "args": [["label_group"]]
}
```

## Large payloads

A NATS server refuses messages above its `max_payload` (1 MB by default), so
Equinox sends datasets, models, inputs and outputs as numbered chunks:

| Program | Chunked subjects |
| --- | --- |
| `equinox-learner` (online) | receives datasets, publishes models |
| `equinox-thinker` | receives models and inputs, publishes outputs |

Each chunk is one NATS message: a 32-byte header (including a CRC-32 of the
whole payload) plus a slice of the payload. The sender and receiver are in
[`chunk_transfer.hpp`](src/tools/common/chunk_transfer.hpp), whose top comment
documents the exact layout.

- Any other program that publishes datasets or inputs, or reads outputs, must
  use the same framing, even for a one-chunk payload.
- Shutdown subjects are not chunked; any message stops the program.
- Each chunked subject is assumed to have exactly one publisher.
- An incomplete, out-of-order or corrupted transfer is logged and dropped.
  NATS never redelivers, so the sender must resend it.

## Runtime configuration reference

`equinox-learner -h` and `equinox-thinker -h` print the same templates and
requirements. Neither program has hidden defaults: every setting below must be
present. Where `"default"` is accepted, writing it selects the built-in value
shown; leaving the key out is an error. An invalid or missing value stops the
program at startup with exit status 1 and a message naming the key.

### Learner hyperparameters

A `hyperparameters` object with all six keys is required whenever the learner
trains: always online, and offline when `trainset` is given. Each value is a
number or `"default"`, which keeps the value built into `boost::learner`.

| Key | Type | Default | What it controls |
| --- | --- | --- | --- |
| `max_features` | whole number | `-1` (no limit) | Features considered when evaluating each split. Negative means all. |
| `min_samples_leaf` | whole number | `-1` (disabled) | Minimum samples at any leaf. Negative ignores the constraint. |
| `min_samples_split` | whole number | `-1` (disabled) | Minimum samples a node needs to be split. Negative ignores the constraint. |
| `growth_rate` | number | `2.5` | The constant `k` in `f(x) = e^(k * x) - 1`, which weights leaf nodes by purity. Must be greater than 0. Not a shrinkage rate. |
| `max_population` | whole number | `20` | Maximum number of boosting stages (trees). Must be greater than 0. |
| `min_accuracy` | number | `0.5` | Minimum accuracy, a fraction in (0, 1]. |

Validation has two steps. At startup, whole-number settings must be real whole
numbers (`3`, not `3.0`) that fit in a C++ `int`, and the others must be finite
numbers that fit in a `float`. When training starts, the learner's setters
check the values: the first three accept any non-zero whole number (zero is
rejected), and the ranges above apply to the rest. A rejected value ends an
offline run with status 1; online, the dataset is dropped, the reason is
logged, and the learner keeps serving.

```json
"hyperparameters": {
  "max_features": "default",
  "min_samples_leaf": "default",
  "min_samples_split": "default",
  "growth_rate": "default",
  "max_population": 20,
  "min_accuracy": 0.95
}
```

### Limits

Each value is a whole number of bytes (1 or more) or `"default"`.

**Learner, online only** (`limits` object, all three keys):

| Key | Default | Maximum | What it controls |
| --- | --- | --- | --- |
| `max_dataset_bytes` | 1 GiB | 64-bit integer | Largest dataset payload accepted; a larger transfer is refused. |
| `max_model_bytes` | 1 GiB | 64-bit integer | Largest model published; a bigger one is logged and dropped. Keep it equal to the thinker's `max_model_bytes`. |
| `dataset_pending_bytes` | 1 GiB | `2147483647` | Bytes NATS may queue for the dataset subscription while the learner is busy. |

**Thinker** (`limits` object, all four keys):

| Key | Default | Maximum | What it controls |
| --- | --- | --- | --- |
| `max_model_bytes` | 1 GiB | 64-bit integer | Largest model payload accepted. |
| `max_input_bytes` | 64 MiB | 64-bit integer | Largest input payload accepted. |
| `model_pending_bytes` | 1 GiB | `2147483647` | NATS queue limit for the model subscription. |
| `input_pending_bytes` | 128 MiB | `2147483647` | NATS queue limit for the input subscription. |

```json
"limits": {
  "max_model_bytes": "default",
  "max_input_bytes": 67108864,
  "model_pending_bytes": "default",
  "input_pending_bytes": "default"
}
```

Notes:

- `"default"` is Equinox's built-in value, not the NATS library's.
- The pending limits only bound the backlog while the receiver catches up, not
  the total transfer size. When the queue is full, NATS drops messages ("slow
  consumer") and the transfer is ruined, so keep them well above the sender's
  burst. A higher limit can use more memory.

### Connection retry

The thinker and the online learner require a `retry` object:

| Key | Accepted values | What it controls |
| --- | --- | --- |
| `delay_ms` | whole number, `0` or more | Pause after a failed attempt (capped at one hour, with a logged warning). |
| `attempts` | whole number, `1` or more | Total attempts; the first try counts as attempt 1. |

```json
"retry": {"delay_ms": 1000, "attempts": 5}
```

If every attempt fails, the program exits with status 1. For the thinker, an
attempt also fails if a subscription cannot be created. Once connected, neither
program reconnects: losing the connection for good ends it with status 1.

## Acknowledgements

Equinox includes and uses the following third-party components:

- [nlohmann/json](https://github.com/nlohmann/json), by Niels Lohmann, used for
  JSON parsing and serialization. It is distributed under the MIT License.
- [picosha2](https://github.com/okdshin/PicoSHA2), by okdshin, used for SHA-256
  hashing in the model serialization code. It is distributed under the MIT
  License.

The original license notices are retained in
`src/core/include/nlohmann/json.hpp` and `src/core/picosha2.h`.
