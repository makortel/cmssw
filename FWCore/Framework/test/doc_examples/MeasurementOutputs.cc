#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/Run.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/Utilities/interface/EDPutToken.h"
#include "FWCore/Utilities/interface/TransitionAction.h"

#include <memory>
#include <type_traits>

namespace edm::doc_examples {
  class MeasurementOutputs : public global::EDProducer<EndRunProducer> {
  public:
#include <produces.inc>
#include <put.inc>

  private:
    EDPutTokenT<double> const measurementToken_;
    EDPutTokenT<double> const uncertaintyToken_;
    EDPutTokenT<unsigned int> const countToken_;
  };

  static_assert(!std::is_abstract_v<MeasurementOutputs>);
}  // namespace edm::doc_examples
