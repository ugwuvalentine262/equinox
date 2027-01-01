// ============================================================================
//  boost.cpp
// ============================================================================
//
//  Implements serialization for equinox::boost:
//
//      boost::write()   writes the ensemble's tree records in order
//      boost::read()    reads tree records until the stream reaches EOF
//
//  The boost layer does not add its own header or trailer. Its complete
//  serialization is exactly the concatenation of the serialized trees:
//
//      tree record 0 | tree record 1 | ... | tree record N-1 | EOF
//
//  There is no boost start marker, tree count, or boost end marker. A valid
//  empty ensemble is represented by an empty stream. Because EOF delimits the
//  ensemble, no other object or bytes may follow it in the same stream.
//
//  HOW THE READER KNOWS WHEN TO STOP
//
//  tree::read(in, magic_read) attempts to read exactly one self-delimiting
//  tree envelope. The boolean reports whether any bytes of that tree's magic
//  field were consumed. boost::read() keeps reading successful trees and
//  handles a failed tree read as follows:
//
//    * no magic bytes consumed + EOF + no badbit: clean end of ensemble;
//    * no magic bytes consumed without EOF: unexpected stream failure/data;
//    * any magic bytes consumed: a tree was started but failed to load.
//
//  This also makes a partial trailing magic an error: even one consumed byte
//  means EOF truncated a tree record, not that the ensemble ended cleanly.
//  A complete tree magic followed by a damaged or truncated tree is likewise
//  an error, because magic_read remains true for the rest of that read.
//
//  TRANSACTIONAL BEHAVIOUR
//
//  Both operations stage their work in temporary storage. write() assembles
//  every tree before touching the caller's stream; read() collects and
//  validates every tree before replacing ensemble_. A failure leaves the
//  model object unchanged. The caller's stream cannot be rewound after a
//  failed read, and the destination stream can still fail during write().
//
//  Each tree owns its own version, byte-order marker and SHA-256 digest. The
//  boost layer delegates those format and integrity checks to tree::write()
//  and tree::read(), and contributes no additional binary fields of its own.
//
//  File streams must be opened in binary mode so platforms do not translate
//  bytes in the tree records.
// ============================================================================

#include <boost.hpp>   // equinox::boost and equinox::tree

#include <exception>   // std::exception
#include <iostream>    // std::clog
#include <sstream>     // std::ostringstream, the staged write buffer
#include <string>      // std::string
#include <utility>     // std::move

namespace equinox {

// ----------------------------------------------------------------------------
// boost::write
// ----------------------------------------------------------------------------
//
// Writes each valid tree in ensemble order. Since there is no outer count or
// terminator, the end of this model is the end of the resulting stream. An
// empty model writes zero bytes and is therefore a valid empty serialization.
//
// The complete sequence is built in memory first. If any tree rejects its
// own serialization, the temporary buffer is discarded and `out` has not
// been changed. Only the final copy can leave a partial sequence in `out` if
// that destination itself fails while accepting bytes.
bool boost::write(std::ostream& out) const {
    try {
        // Binary mode preserves the raw bytes returned by every tree writer.
        // An empty ensemble simply leaves this buffer empty.
        std::ostringstream buffer(std::ios::out | std::ios::binary);

        // The vector order is the model's training/ensemble order, and must
        // be preserved because thinker::boost adds predictions in that same
        // order. Each tree record is self-delimiting, so no count or wrapper
        // bytes are written between this loop and EOF.
        for (const tree& member : ensemble_) {
            // Invalid trees cannot be serialized. Any failure aborts the
            // entire staged write; no prefix reaches the caller's stream.
            if (!member.write(buffer)) {
                std::clog << "boost::write: a tree could not be written\n";
                return false;
            }
        }

        // Check the staging stream before exporting its bytes. This also
        // succeeds for an empty ensemble, whose valid representation is empty.
        if (!buffer) {
            std::clog << "boost::write: could not assemble the tree sequence\n";
            return false;
        }

        // Tree envelopes contain arbitrary binary bytes, including zeroes.
        // Always write the complete string by its explicit length.
        const std::string records = buffer.str();
        out.write(records.data(), static_cast<std::streamsize>(records.size()));
        if (!out) {
            std::clog << "boost::write: could not write the tree sequence\n";
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        std::clog << "boost::write: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::write: unknown error\n";
        return false;
    }
}

// ----------------------------------------------------------------------------
// boost::read
// ----------------------------------------------------------------------------
//
// Reads consecutive tree records until a tree read fails at a clean EOF
// before consuming any byte of the next tree's magic. That one condition is
// the only normal end-of-ensemble signal. Every other false tree read means
// malformed input, a truncated tree, a stream error, or unexpected trailing
// data and therefore fails the complete boost read.
//
// The loaded trees stay local until clean EOF is confirmed. This means a
// malformed later record cannot partially replace the model's prior ensemble.
// On success, the stream has been probed through EOF; bytes after a model are
// impossible by format definition and cannot be read as a following object.
bool boost::read(std::istream& in) {
    try {
        ensemble loaded;

        // There is intentionally no count to trust or reserve against. Grow
        // the local vector only after each tree record has passed its own
        // integrity and semantic validation.
        for (;;) {
            tree member;
            bool tree_magic_read = false;

            // tree::read() consumes no more than one tree envelope. A false
            // result at the boundary may mean clean EOF; its flag separates
            // that case from any input that started a tree's magic field.
            if (!member.read(in, tree_magic_read)) {
                const bool clean_eof =
                    !tree_magic_read && in.eof() && !in.bad();
                if (clean_eof) {
                    // No byte of another tree was available. This commits
                    // the complete sequence, including the zero-tree case.
                    ensemble_ = std::move(loaded);
                    return true;
                }

                // A consumed magic byte means the final record was partial,
                // wrong, or corrupt. No consumed magic without EOF means a
                // non-EOF stream failure or other unexpected input boundary.
                if (tree_magic_read) {
                    std::clog << "boost::read: a tree record could not be read\n";
                } else {
                    std::clog << "boost::read: stream failed before clean EOF\n";
                }
                return false;
            }

            // A successful tree is moved into the temporary sequence. Its
            // position is retained, and the next iteration tries the next
            // byte as the beginning of another self-delimiting tree record.
            loaded.push_back(std::move(member));
        }
    } catch (const std::exception& error) {
        std::clog << "boost::read: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::read: unknown error\n";
        return false;
    }
}

} // namespace equinox
