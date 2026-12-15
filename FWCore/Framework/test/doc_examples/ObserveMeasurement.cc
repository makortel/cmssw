#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/stream/EDAnalyzer.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"

#include <cstdint>
#include <type_traits>

namespace edm::doc_examples {
  class ObserveMeasurement : public stream::EDAnalyzer<> {
  public:
    explicit ObserveMeasurement(ParameterSet const& config)
        : calibratedToken_(consumes<double>(config.getParameter<InputTag>("calibrated"))) {}

    void analyze(Event const& event, EventSetup const&) override {
      sum_ += event.get(calibratedToken_);
      ++count_;
    }

  private:
    EDGetTokenT<double> const calibratedToken_;
    double sum_ = 0.;
    std::uint64_t count_ = 0;
  };

  // The compile-only check never instantiates the module, so check that it implements all required callbacks.
  // Actual plugins are instantiated by the framework, so this assertion is usually unnecessary in user code.
  static_assert(!std::is_abstract_v<ObserveMeasurement>);
}  // namespace edm::doc_examples
