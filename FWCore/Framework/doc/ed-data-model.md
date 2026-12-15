# ED data model

Each ED product belongs to a **transition record**: an `Event`, a
`LuminosityBlock`, a `Run`, or a `ProcessBlock`. These records are distinct
from [EventSetup Records](event-setup-data-model.md).

## Transition record hierarchy

| Transition record | Position in the hierarchy | Example product |
| --- | --- | --- |
| [`Event`](../interface/Event.h) | Belongs to one `LuminosityBlock` | Reconstructed tracks |
| [`LuminosityBlock`](../interface/LuminosityBlock.h) | Belongs to one `Run` and can contain zero or more `Event` records | Integrated luminosity |
| [`Run`](../interface/Run.h) | Can contain zero or more `LuminosityBlock` records | Summary count |
| [`ProcessBlock`](../interface/ProcessBlock.h) | Separate from the `Run`, `LuminosityBlock`, and `Event` hierarchy | Processing metadata |

An empty `LuminosityBlock` or `Run` can still hold products of its own. Begin
and end callbacks for a `Run` operate on the same `Run` record. The same
applies to `LuminosityBlock`.

An `Event` exposes its enclosing records through `getLuminosityBlock()` and
`getRun()`. Accessing an enclosing record does not copy its products into the
`Event`. A product written at the end of a `Run` is not available while
processing the `Event` records in that `Run`.

## Product identity

Within a particular transition record, four fields uniquely identify an ED
product:

| Field | Meaning | Example |
| --- | --- | --- |
| Data type | C++ type of the product | `Tracks` |
| Module label | Configuration label of the producing module, not its C++ class name | `"trackProducer"` |
| Product instance name | Name declared by the producer for that output; may be empty | `""` |
| Process name | Name of the configured process that produced the product | `"RECO"` |

The same four values can identify distinct products in two different `Event`
records. They can also identify an `Event` product and a `Run` product without
ambiguity because the products belong to different transition records.

## API reference

- [Declaring and inserting outputs](ed-declaring-outputs.md)
- [Declaring inputs](ed-declaring-inputs.md)
- [Retrieving products](ed-retrieving-products.md)

The C++ fragments on these three pages are compile-checked by
`scram b runtests_TestFWCoreFrameworkDocEDDataModel`. The check does not run
`cmsRun`.
