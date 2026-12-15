#include "DataFormats/Common/interface/Handle.h"
#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/LuminosityBlock.h"
#include "FWCore/Framework/interface/ProcessBlock.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/one/EDAnalyzer.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/TransitionAction.h"

#include <type_traits>

namespace edm::doc_examples {
  class MeasurementInputs : public one::EDAnalyzer<one::WatchRuns, WatchProcessBlock> {
  public:
#include <consumes.inc>
#include <get-event.inc>
#include <get-transitions.inc>

  private:
    EDGetTokenT<double> const measurementToken_;
    EDGetTokenT<double> const uncertaintyToken_;
    EDGetTokenT<double> const luminosityToken_;
    EDGetTokenT<unsigned int> const countToken_;
    EDGetTokenT<unsigned int> const versionToken_;
  };

  static_assert(!std::is_abstract_v<MeasurementInputs>);
}  // namespace edm::doc_examples
