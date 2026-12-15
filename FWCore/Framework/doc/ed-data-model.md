# ED data model

A calibration producer reads a raw measurement and puts its calibrated result
into the same event. A filter can use the result to make a Path decision, and an
analyzer can read it without changing it. These measurements are ED products:
data placed in a framework container at a particular scope.

## Where products live

In this guide, *transition record* is informal shorthand for an ED product
container, not a C++ type or an [EventSetup Record](event-setup-data-model.md).

| Container | Scope | Example |
| --- | --- | --- |
| [`edm::Event`](../interface/Event.h) | One event | Its calibrated measurement |
| [`edm::LuminosityBlock`](../interface/LuminosityBlock.h) | One luminosity block within a run | A summary for that lumi |
| [`edm::Run`](../interface/Run.h) | One run | A count accumulated across the run |
| [`edm::ProcessBlock`](../interface/ProcessBlock.h) | One process block, outside the run/lumi/event hierarchy | Metadata for that block of processing |

A container is not a callback. Begin run and end run act on the same run scope,
not two different product containers. The same distinction applies to begin and
end lumi. Which products are available depends on when they were put: the event
can reach its enclosing run through `event.getRun()`, but it cannot read a
summary that will only be produced at end run. Even a run product already
available during event processing still lives in the run, not in every event.

## Declaring and accessing products

Within a branch scope, a product is identified by its C++ type, producing
module's configuration label, product instance label (which may be empty), and
process name. [Branch scope](../../../DataFormats/Provenance/interface/BranchType.h)
also matters: an event `double` and a run `double` are different products even
if they have the same labels.

1. In the constructor, a producing module declares the output with `produces`
   (exposed by [`ProducerBase`](../interface/ProducerBase.h)). For non-event
   output it declares the transition that will produce it. In the callback,
   it uses the put token with `put` or `emplace` on the corresponding container.
2. In the constructor, the reader declares the input with `consumes` (see
   [`EDConsumerBase`](../interface/EDConsumerBase.h)). The C++ type and `InputTag`
   describe what to read; the `InputTag` provides the module label, instance,
   and optionally the process. Event inputs use the default scope. For run
   and lumi inputs, specify the branch scope and consuming transition.
3. In the callback, the reader uses the typed get token with the appropriate
   container's `get`, such as `event.get(token)` for the calibrated measurement.

The [calibration producer fragment](../test/doc_examples/CalibrateMeasurement.cc)
shows the event input and output tokens together. Next: [EventSetup data
model](event-setup-data-model.md), where the calibration itself lives.
