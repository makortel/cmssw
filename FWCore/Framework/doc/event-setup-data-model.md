# EventSetup data model

**EventSetup (ES)** provides conditions and other setup data, such as calibration
constants. Unlike [ED products](ed-data-model.md), ES data belong to Records,
not to event, lumi, or run product containers.

## Records and validity

EventSetup groups data into typed [Records](../interface/EventSetupRecord.h).
Within a Record, an ES product is identified by its C++ type and data label
(which can be empty). A Record's products share an
[interval of validity (IOV)](../interface/ValidityInterval.h). At a transition,
the framework presents setup data valid for its synchronization point, expressed
as an [`IOVSyncValue`](../interface/IOVSyncValue.h), which can carry an event ID,
a timestamp, or both.

An IOV can cover multiple events and need not follow ED run or lumi boundaries.
For example, events whose synchronization points fall in the same Record IOV
can use the same calibration. A Record can get a new `cacheIdentifier()` even
if `validityInterval()` is unchanged. A cache derived from the Record must
track the cache identifier, not just the interval.

## Providers and consumers

- **`ESSource`:** Can establish validity intervals for Records and can also
  supply data, for example from a conditions store.
- **[`ESProducer`](../interface/ESProducer.h):** Computes or assembles data for
  a Record, potentially using other ES data.
- **ED module:** Declares its dependency in its constructor with
  [`esConsumes`](../interface/EDConsumerBase.h), specifying the product and
  Record types and, if needed, the data label. The token is specific to the
  consuming transition; the default is the event transition. The matching
  callback retrieves the product with `setup.getData(token)` on the
  [`edm::EventSetup`](../interface/EventSetup.h) it receives.

The [calibration producer fragment](../test/doc_examples/CalibrateMeasurement.cc)
reads a [`MeasurementCalibration`](../test/doc_examples/MeasurementCalibration.h)
from [`MeasurementCalibrationRcd`](../test/doc_examples/MeasurementCalibrationRcd.h)
and writes a separate calibrated ED product. These compile-only examples do not
register the Record or supply an ES provider.
