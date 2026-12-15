# ED data model

An ED product belongs to an event, luminosity block, run, or process block.
It is distinct from data provided by [EventSetup](event-setup-data-model.md).

## Product scopes

In this guide, *transition record* is informal shorthand for an ED product
container, not a C++ type or an [EventSetup Record](event-setup-data-model.md).

| Container | Scope | Example |
| --- | --- | --- |
| [`edm::Event`](../interface/Event.h) | One event | Its calibrated measurement |
| [`edm::LuminosityBlock`](../interface/LuminosityBlock.h) | One luminosity block within a run | A summary for that lumi |
| [`edm::Run`](../interface/Run.h) | One run | A count accumulated across the run |
| [`edm::ProcessBlock`](../interface/ProcessBlock.h) | One process block, outside the run/lumi/event hierarchy | Metadata for that block of processing |

Begin-run and end-run callbacks operate on the same run product container. The
same applies to begin-lumi and end-lumi callbacks. An event can access its
enclosing run through `event.getRun()`, but a run product is not copied into the
event. A run summary produced at end run is not available during event
processing in that run.

## Product identity

Within a product scope, these four fields uniquely identify an ED product:

| Field | Meaning | Example |
| --- | --- | --- |
| Data type | C++ type of the product | `double` |
| Module label | Configuration label of the producing module instance, not its C++ class name | `calibrator` |
| Product instance name | Name declared by the producer for that output; may be empty | `""` |
| Process name | Name of the configured process that produced the product | `RECO` |

An event product and a run product can have identical values for all four
fields without referring to the same product. The product scope determines
which container holds the data.

## Product declaration and access

- **Production:** A module declares its output with `produces` in its
  constructor (see [`ProducerBase`](../interface/ProducerBase.h)). For non-event
  output, the declaration specifies the producing transition. The callback
  uses the put token with `put` or `emplace` on the corresponding container.
- **Consumption:** A module declares its input with `consumes<T>` in its
  constructor (see [`EDConsumerBase`](../interface/EDConsumerBase.h)). The
  template argument supplies the data type; the
  [`edm::InputTag`](../../Utilities/interface/InputTag.h) supplies the module
  label, product instance name, and process name, in that order. An empty
  process name requests the most recently produced match rather than specifying
  an exact product identity. Event inputs use the default scope; declarations
  for run and lumi inputs specify the product scope and consuming transition.
- **Retrieval:** The callback passes the typed get token to the appropriate
  container's `get`, for example `event.get(token)` for an event product.

The [calibration producer fragment](../test/doc_examples/CalibrateMeasurement.cc)
declares and accesses both an event input and an event output.
