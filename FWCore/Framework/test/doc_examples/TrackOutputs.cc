#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Framework/test/doc_examples/TrackCount.h"
#include "FWCore/Framework/test/doc_examples/TrackSeeds.h"
#include "FWCore/Framework/test/doc_examples/Tracks.h"
#include "FWCore/Utilities/interface/EDPutToken.h"
#include "FWCore/Utilities/interface/TransitionAction.h"

#include <memory>
#include <type_traits>

namespace edm::doc_examples {
  class TrackOutputs : public global::EDProducer<EndRunProducer> {
  public:
#include <produces.inc>
#include <put.inc>

  private:
#include <put-tokens.inc>
  };

  // The compile-only check never instantiates the module, so check that it implements all required callbacks.
  // Actual plugins are instantiated by the framework, so this assertion is usually unnecessary in user code.
  static_assert(!std::is_abstract_v<TrackOutputs>);
}  // namespace edm::doc_examples
