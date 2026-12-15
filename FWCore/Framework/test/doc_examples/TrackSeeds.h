#ifndef FWCore_Framework_doc_examples_TrackSeeds_h
#define FWCore_Framework_doc_examples_TrackSeeds_h

#include <vector>

namespace edm::doc_examples {
  struct TrackSeeds {
    std::vector<unsigned int> hitIndices;
  };
}  // namespace edm::doc_examples

#endif
