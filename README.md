# Equinox

Equinox is a C++20 logic-learning system. It learns decision-tree ensembles
from concept facts and role relationships, then uses them to predict goal
tuples. Concepts, roles, and goals are represented symbolically by the
algorithm, while predicate and constant identifiers are numeric in the data.
JSON carries those facts and datasets in a flexible format; it is the input
representation, not the logic Equinox learns. The repository contains a core
library, an offline/online learner program, and an online NATS prediction
service.

## What is in the repository

```text
  src/core/
    include/                 Public model, dataset, learner, and thinker headers
    learner/                 Tree and boosting training algorithms
    thinker/                 Tree and boosting prediction algorithms
    state.cpp                Fact-state loading and indexing
    dataset.cpp              Dataset validation and loading
    nodes.cpp, leafs.cpp,
    tree.cpp, boost.cpp      Model storage and binary serialization
  src/tools/
    learner/                 equinox-learner command-line program
    thinker/                 equinox-thinker command-line program
    common/                  NATS chunk-transfer and JSON helpers
  samples/                   Runtime configuration examples and a dataset example
```

`equinox::state` stores concept facts `P(c)` and role facts `R(a, b)`. Predicate
and constant identifiers are unsigned 32-bit integers. A dataset supplies a
goal id, goal arity, and samples. Each sample contains a state, a goal tuple,
and a certainty in `(0, 1]`.

The learner builds packed decision trees and combines them with Equinox's
custom boosting procedure. A tree test intersects concept or role-derived
constant sets. The thinker follows each input through the packed tree, expands
the reached leaf's goal bindings, applies tuple filters, and merges tree
predictions. Prediction scores rank outputs; they are not probabilities.

## Build requirements

The build scripts require CMake 3.20+, a C++20 compiler, and an installed NATS
C package exporting the selected static or shared CMake target. Client TLS is
off by default. When enabled, both online services require a secure connection
and Equinox requires OpenSSL plus an nats.c library built with TLS support.
Static NATS is selected and static OpenSSL is preferred by default. Set
`USE_STATIC_NATS=OFF` and/or `USE_STATIC_OPENSSL=OFF` with Make, or use the
matching `EQUINOX_USE_STATIC_NATS` and `EQUINOX_USE_STATIC_OPENSSL` CMake
options, to request shared libraries:

```sh
make ENABLE_ENCRYPTION=ON NATS_ROOT=/path/to/nats OPENSSL_ROOT_DIR=/path/to/openssl
make USE_STATIC_NATS=OFF USE_STATIC_OPENSSL=OFF
make USE_STATIC_NATS=ON USE_STATIC_OPENSSL=OFF
```

The equivalent CMake switches are `-DEQUINOX_ENABLE_ENCRYPTION=ON`,
`-DEQUINOX_USE_STATIC_NATS=OFF`, and `-DEQUINOX_USE_STATIC_OPENSSL=OFF`.
The encryption option controls whether Equinox asks the NATS client to use
TLS. A TLS-capable nats.c package can still
require OpenSSL when encryption is OFF, because its exported CMake target may
list OpenSSL as a dependency. With encryption OFF, Equinox clients use plain
NATS connections.

When encryption is ON, CMake checks whether the selected NATS target exports
both `OpenSSL::SSL` and `OpenSSL::Crypto` dependencies. If it does not,
configuration stops with an error explaining that the selected nats.c package
needs to be rebuilt with TLS support. The NATS static choice expects
`cnats::nats_static`; the shared choice expects `cnats::nats`. OpenSSL linkage
is independently controlled by the `EQUINOX_USE_STATIC_OPENSSL` preference.
Unlike NATS target selection, this sets CMake's `OPENSSL_USE_STATIC_LIBS`
search behavior: ON prefers static libraries, while OFF uses CMake's normal
library search order. OFF may still find static OpenSSL if no shared library
is available. CMake fails when OpenSSL itself is required but unavailable; it
does not currently reject a found library solely because its type differs
from the preference.

Equinox does not copy runtime libraries into the install directory. Make any
selected shared libraries available through the platform's normal loader
search paths (for example, `PATH` on Windows) when running the executables.

The NATS server must also be configured to accept TLS before clients built
with encryption enabled can connect. Server configuration and certificates
are managed outside Equinox. The runtime JSON supplies the server address and
port; TLS is selected by the build option, not by changing the URL scheme.

The root build is intended to place binaries in `build/bin/`:

```text
build/bin/equinox-learner
build/bin/equinox-thinker
```

The Makefile uses two parallel build jobs by default. Set `BUILD_JOBS` to
choose another count, and use `make install` to install both executables:

```sh
make BUILD_JOBS=4
make install INSTALL_PREFIX=/opt/equinox
```

If `INSTALL_PREFIX` is omitted, CMake uses its platform default install
prefix. The binaries go into that prefix's standard `bin` directory. The
equivalent direct CMake command is `cmake --install build`; add
`--prefix <path>` to choose a different destination.

Both programs accept `-c <file>` or `--config <file>`. `--help`, `--version`,
and `--author` are also supported. Run `--help` for the current full
configuration reference and exit-status details.

## Dataset and state JSON

A dataset is one JSON object. There is no separate schema file. See
[`samples/dataset.json`](samples/dataset.json) for a dataset example.

Each concept entry is `[predicate, constant]`; each role entry is
`[predicate, subject, object]`. A sample goal has exactly the declared arity,
and every goal constant must occur in that sample's state. State concept and
role predicate ids cannot overlap. Role arguments must also occur in a
concept fact. Repeated fact entries are deduplicated by the state loader.

`certainty` must be a finite JSON floating-point number in `(0, 1]`; write
`1.0`, not the integer literal `1`. JSON text at the tool boundary rejects
duplicate object keys.

## Learner

The offline learner reads datasets and writes a serialized boost model:

```sh
equinox-learner -c learner-offline.json
```

Offline runtime configuration requires `mode: "offline"` and a `model` path.
Provide `trainset`, a nonempty `testset` array, or both. Training requires a
`hyperparameters` object containing all fifteen fields. See
[`samples/learner-offline.json`](samples/learner-offline.json) and
[`samples/learner-online.json`](samples/learner-online.json) for complete
configuration examples.

`goal_concepts` must contain one predicate id for each goal argument. Every
listed predicate must occur in the concept facts of every training
sample. The other fields accept their documented literal values or the string
`"default"`. `test_budgets` can also be an ordered array of entries with
`complexity` and `attempts` fields. The learner help output gives the accepted
ranges and defaults. `bound_table_max_exponent` caps the optional pruning table
at 2^value entries (default 20, maximum 32). If the row-suffix table is too
large, the matcher uses a looser all-rows maxima layer when that fits;
otherwise pruning is disabled. `time_limit_ms` caps each goal-matching solve
(default 500 ms); a timed-out solve returns its best complete match found so
far, or no match if it has not found one yet.

`max_derived_concepts_for_matching` limits how many derived-concept indexes
each matching call processes (default 50) and must be greater than the goal
arity. Matching ranks the top goal-arity established indexes by points
accumulated along the current path, with selected matches weighted by their
one-based depth. Freshly derived indexes come next, followed by the remaining
indexes ranked by points. Competing tests start with the same inherited
points, and each child branch carries its own selected-match points into
deeper nodes.

`max_tree_prediction` limits how many accepted goal tuples a single tree emits
from its reached leaf's Cartesian product (default 50). Filtering happens
before the count, so rejected candidates do not consume the limit. A value of
0 makes every tree emit no tuples. The learner uses the same limit when it
evaluates trees during boosting; this setting does not limit the ensemble's
merged prediction count or training-test generation.

Offline mode writes its JSON report only when `report` names a file; when the
field is omitted or `null`, it writes no report to stdout or a file. The report
includes training results (or `null` for a test-only run) and one testing
result per usable testset. Accuracy and precision are weighted
by sample certainty; correct-sample counts are unweighted. An invalid testset
is omitted and reported as an error. Training reports include `total_test_count`,
`total_duplicate_test_count`, and `total_failed_test_count`, summed across
tree-learning attempts, including attempts whose trees were later rejected.
Duplicate counts cover repeated non-empty tests at a node (hash collisions
count as duplicates); failed counts cover attempts that generated no usable
test. `successful_test_complexities` is an ascending array of
`{"complexity": n, "successes": count}` entries for successfully generated
tests, including duplicates and using each test's actual complexity.

Online mode subscribes to the configured trainset and shutdown subjects and
publishes models to its model subject. A trainset message contains a
`hyperparameters` member and a `trainset` member containing a dataset.
Hyperparameters are supplied per training request in online mode; see
[`samples/learner-online.json`](samples/learner-online.json).

## Thinker

The thinker subscribes to model, state, and shutdown subjects and publishes
prediction JSON. A state request has `hyperparameters` and `state` members.
See [`samples/thinker.json`](samples/thinker.json) for a complete example.

Thinker hyperparameter fields are optional. `goal_id` selects matching trees;
`max_tree_prediction` limits accepted tuples emitted by each tree's reached
leaf (default 50), and `max_total_prediction` limits exported predictions
from the merged ensemble. Filters are partial tuple
patterns: at least one permitting pattern must match, and any matching reject
pattern excludes the tuple. An empty permitting pattern matches every tuple.

The response includes `goal_id`, total and exported prediction counts,
ranked predictions (`score`, `votes`, and tuple), and a histogram of how many
predictions each tree produced. Equal top scores are all considered top
predictions by the core result API.

## NATS messages

The learner and thinker send large payloads as numbered chunks, including
payloads that fit in one chunk. Each message begins with a 32-byte header
containing a transfer id, total payload size, `PXCH` marker, chunk index/count,
and CRC-32 of the full payload. Chunk fields use native byte order. Publishers
and external clients on these subjects must use the same framing described in
[`chunk_transfer.hpp`](src/tools/common/chunk_transfer.hpp).

Shutdown messages are unchunked; any message on the configured shutdown
subject requests a clean stop. The services retry their initial NATS
connection according to `retry`; they do not automatically reconnect after an
established connection is lost.

## Model files

Nodes and leaf records each have their own native-endian binary record. A
complete tree wraps its goal id, node record, and leaf record in a versioned
envelope with a byte-order marker and SHA-256 digest. A boost model is the
ordered concatenation of its tree records and ends at EOF: it has no outer
start marker, tree count, or end marker, and no data can follow it in the same
stream. An empty stream represents an empty boost model. Tree construction
checks the packed node graph, descriptor encodings, path-local derived
references, leaf indexes, and leaf bindings. The digest detects payload
corruption; it does not authenticate the writer. Previously serialized boost
models using an outer marker and tree count must be rewritten in the current
format.

Models are native-endian and are rejected on machines with the opposite byte
order. Open model files in binary mode.

## Samples and third-party code

`samples/` contains offline learner, online learner, and thinker runtime
examples, plus a small dataset example.

The repository includes nlohmann/json and picosha2 headers. Their license
notices are retained in `src/core/include/nlohmann/json.hpp` and
`src/core/picosha2.h`; see [`LICENSE.txt`](LICENSE.txt) for the project
license.
