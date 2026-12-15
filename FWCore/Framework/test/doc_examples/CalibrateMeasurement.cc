#include "FWCore/Framework/interface/Event.h"
#include "FWCore/Framework/interface/EventSetup.h"
#include "FWCore/Framework/interface/EventSetupRecordImplementation.h"
#include "FWCore/Framework/interface/global/EDProducer.h"
#include "FWCore/ParameterSet/interface/ParameterSet.h"
#include "FWCore/Utilities/interface/EDGetToken.h"
#include "FWCore/Utilities/interface/EDPutToken.h"
#include "FWCore/Utilities/interface/ESGetToken.h"
#include "FWCore/Utilities/interface/InputTag.h"
#include "FWCore/Utilities/interface/StreamID.h"

#include <type_traits>

namespace edm::doc_examples {
  struct MeasurementCalibration {
    double scale;
  };

  class MeasurementCalibrationRcd : public eventsetup::EventSetupRecordImplementation<MeasurementCalibrationRcd> {};

  class CalibrateMeasurement : public global::EDProducer<> {
  public:
    explicit CalibrateMeasurement(ParameterSet const& config)
        : rawToken_(consumes<double>(config.getParameter<InputTag>("measurement"))),
          calibratedToken_(produces<double>()),
          calibrationToken_(esConsumes<MeasurementCalibration, MeasurementCalibrationRcd>()) {}

    void produce(StreamID, Event& event, EventSetup const& setup) const override {
      auto const& calibration = setup.getData(calibrationToken_);
      event.emplace(calibratedToken_, event.get(rawToken_) * calibration.scale);
    }

  private:
    EDGetTokenT<double> const rawToken_;
    EDPutTokenT<double> const calibratedToken_;
    ESGetToken<MeasurementCalibration, MeasurementCalibrationRcd> const calibrationToken_;
  };

  static_assert(!std::is_abstract_v<CalibrateMeasurement>);
}  // namespace edm::doc_examples
