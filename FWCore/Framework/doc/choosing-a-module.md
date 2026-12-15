# Module types and concurrency

## Module roles

| Responsibility | Module type |
| --- | --- |
| Read or observe ED data, such as the calibrated measurement | `EDAnalyzer` |
| Add an ED product, such as the calibrated measurement | `EDProducer` |
| Decide whether a Path continues, such as by applying a threshold | `EDFilter` (which can also produce ED products) |
| Supply input to the process | [`InputSource`](../interface/InputSource.h) |
| Write selected ED events and products | `OutputModule` |
| Supply conditions or other [setup data](event-setup-data-model.md) | `ESProducer` or `ESSource` |

## Concurrency models

`EDAnalyzer`, `EDProducer`, and `EDFilter` support all four flavors below.
Output modules support [`global`](../interface/global/OutputModule.h),
[`one`](../interface/one/OutputModule.h), and
[`limited`](../interface/limited/OutputModule.h), not `stream`. Input sources
and ES providers use separate interfaces rather than these ED flavors.

| ED flavor | Typical use | Instance and event callback behavior |
| --- | --- | --- |
| [`global`](../interface/global/EDProducer.h) | Default for stateless or thread-safe work | One shared instance; event callbacks can run concurrently across streams. |
| [`stream`](../interface/stream/EDAnalyzer.h) | Mutable event state that should be private to a stream | One instance per stream, not per thread. Event callbacks on that instance do not overlap. |
| [`one`](../interface/one/EDAnalyzer.h) | The work genuinely needs serialization | One instance; its event callbacks do not overlap. Other modules can still run concurrently. |
| [`limited`](../interface/limited/EDAnalyzer.h) | A resource calls for bounded concurrency | One shared instance; the configured `concurrencyLimit` bounds concurrent work in the module. Shared state still needs to be safe under that concurrency. |

For the three ED module roles, `global` and `limited` event callbacks take an
`edm::StreamID` first and are `const`; `stream` and `one` omit the stream ID
argument and their event callbacks are non-`const`. The base class for the
module role and flavor defines the full callback signature.

The [global producer](../test/doc_examples/CalibrateMeasurement.cc) retains only
tokens and computes from its inputs. The [stream analyzer](../test/doc_examples/ObserveMeasurement.cc)
keeps a running count and sum on its instance. Those values cover only the
events that reach that analyzer on that stream, not the job as a whole. A
job-wide total requires combining the contributions; a run summary also needs
to keep contributions for each run separate. Both fragments are compile-checked,
not runnable modules.

## Transition abilities

Scope and concurrency are separate choices. A producer of an end-run summary
needs an end-run production ability (for example, `edm::EndRunProducer` on a
`global` producer), not just a different event callback. Abilities are template
arguments to the module base; they enable features such as watching transitions,
producing at a transition, or holding scoped caches.
[`moduleAbilities.h`](../interface/moduleAbilities.h) defines ability names.
Each flavor's mapping determines the supported abilities and their interfaces.
The [global producer mapping](../interface/global/producerAbilityToImplementor.h)
leads to the [global implementors](../interface/global/implementors.h) and the
`globalEndRunProduce` callback.
