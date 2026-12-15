#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/LuminosityBlock.h"
#include "FWCore/Framework/interface/ProcessBlock.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Framework/test/doc_examples/IntegratedLuminosity.h"
#include "FWCore/Framework/test/doc_examples/ProcessingVersion.h"
#include "FWCore/Framework/test/doc_examples/TrackCount.h"
#include "FWCore/Framework/test/doc_examples/TrackSeeds.h"
#include "FWCore/Framework/test/doc_examples/Tracks.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TransitionAction.h"

#include <type_traits>

namespace edm::doc_examples {
  class TrackInputs : public one::EDAnalyzer<one::WatchRuns, WatchProcessBlock> {
  public:
#include <consumes.inc>
#include <get-event.inc>
#include <get-transitions.inc>

  private:
#include <get-output-tokens.inc>
#include <get-other-tokens.inc>

    static void recordTracks(Tracks const&);
    static void recordSeeds(TrackSeeds const&);
    static void recordLuminosity(double);
    static void recordCount(unsigned int);
    static void recordVersion(unsigned int);
  };

  // The compile-only check never instantiates the module, so check that it implements all required callbacks.
  // Actual plugins are instantiated by the framework, so this assertion is usually unnecessary in user code.
  static_assert(!std::is_abstract_v<TrackInputs>);
}  // namespace edm::doc_examples
