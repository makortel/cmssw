# EventSetup data model

The raw and calibrated measurements are [ED products](ed-data-model.md). The
calibration constants are **EventSetup (ES) data**: conditions and other setup
data that can be shared across events rather than copied into each event.

## Records and validity

EventSetup groups data into typed [Records](../interface/EventSetupRecord.h).
Within a Record, an ES product is identified by its C++ type and data label
(which can be empty). A Record's products share an
[interval of validity (IOV)](../interface/ValidityInterval.h). At a transition,
the framework presents setup data valid for its synchronization point, expressed
as an [`IOVSyncValue`](../interface/IOVSyncValue.h), which can carry an event ID,
a timestamp, or both.

A new event does not necessarily mean a new IOV. Many events can use the same
calibration if their synchronization points fall in its Record's IOV. IOVs need
not follow ED run or lumi boundaries. If you cache something derived from a
Record, do not compare `validityInterval()` to detect cache changes: the Record
can get a new `cacheIdentifier()` even when the interval is unchanged.

## From provider to consumer

1. An `ESSource` can establish validity intervals for Records and can also
   supply data, for example from a conditions store. An
   [`ESProducer`](../interface/ESProducer.h) computes or assembles data for a
   Record, potentially using other ES data.
2. The ED module declares its dependency in its constructor with
   [`esConsumes`](../interface/EDConsumerBase.h), specifying the product and
   Record types and, if needed, the data label. The default transition is the
   event; for a callback such as begin run, declare a token for that transition.
3. In the matching callback, the module calls `setup.getData(token)` on the
   [`edm::EventSetup`](../interface/EventSetup.h) it receives, not on the event,
   run, or lumi container.

The [calibration producer fragment](../test/doc_examples/CalibrateMeasurement.cc)
reads a scale factor from a toy ES Record and writes a separate calibrated ED
product. The fragment declares the Record type but does not register it or
supply an ES provider. Next: [Processing model](processing-model.md).
