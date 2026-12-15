# ED data model

An ED product belongs to a **transition record**, also called a **product
container**. The four kinds of transition record are `Event`, `LuminosityBlock`,
`Run`, and `ProcessBlock`. They are distinct from
[EventSetup Records](event-setup-data-model.md).

## Transition record hierarchy

| Transition record | Position in the hierarchy | Example product |
| --- | --- | --- |
| [`Event`](../interface/Event.h) | Belongs to one `LuminosityBlock` | Calibrated measurement |
| [`LuminosityBlock`](../interface/LuminosityBlock.h) | Belongs to one `Run`; can contain multiple `Event`s | Integrated luminosity |
| [`Run`](../interface/Run.h) | Can contain multiple `LuminosityBlock`s | Summary count |
| [`ProcessBlock`](../interface/ProcessBlock.h) | Separate from the `Run` / `LuminosityBlock` / `Event` hierarchy | Processing metadata |

Begin and end callbacks for a `Run` operate on the same `Run` transition
record. The same applies to `LuminosityBlock`. An `Event` exposes its enclosing
records through `getLuminosityBlock()` and `getRun()`. These accessors do not
copy products into the `Event`. A product written at the end of a `Run` is not
available while processing that `Run`'s `Event`s.

## Product identity

Within a product scope, these four fields uniquely identify an ED product:

| Field | Meaning | Example |
| --- | --- | --- |
| Data type | C++ type of the product | `double` |
| Module label | Configuration label of the producing module instance, not its C++ class name | `"calibrator"` |
| Product instance name | Name declared by the producer for that output; may be empty | `""` |
| Process name | Name of the configured process that produced the product | `"RECO"` |

An `Event` product and a `Run` product can have identical values for all four
fields without referring to the same product. The scope determines which kind
of transition record holds the product.

## Declaring and inserting outputs

A producer declares its outputs with `produces` in its constructor (see
[`ProducerBase`](../interface/ProducerBase.h)). The type may be explicit or
inferred from the destination `edm::EDPutTokenT<T>`. The default transition
record is `Event`; the default product instance name is `""`. A `Run`,
`LuminosityBlock`, or `ProcessBlock` output declaration specifies the producing
transition, and the module base must support production at that transition.

<!-- compile-fragment: produces -->
```cpp
MeasurementOutputs()
    : measurementToken_(produces<double>()),
      uncertaintyToken_(produces("uncertainty")),
      countToken_(produces<unsigned int, edm::TransitionAction::EndRun>("count")) {}
```

The first two members are `edm::EDPutTokenT<double>` and the third is
`edm::EDPutTokenT<unsigned int>`. `put` takes ownership of an existing product
via `std::unique_ptr`; `emplace` constructs the product from its arguments. The
callback uses the token on the transition record that owns the output. This
example uses `edm::global::EDProducer<edm::EndRunProducer>`; the `"count"` value
is a placeholder, not an accumulation across `Event`s.

<!-- compile-fragment: put -->
```cpp
void produce(edm::StreamID, edm::Event& event, edm::EventSetup const&) const override {
  event.emplace(measurementToken_, 42.0);
  event.put(uncertaintyToken_, std::make_unique<double>(0.5));
}

void globalEndRunProduce(edm::Run& run, edm::EventSetup const&) const override {
  run.emplace(countToken_, 0u);
}
```

## Declaring inputs

A consumer declares dependencies with `consumes` in its constructor (see
[`EDConsumerBase`](../interface/EDConsumerBase.h)). The type may be explicit or
inferred from the destination `edm::EDGetTokenT<T>`. An
[`edm::InputTag`](../../Utilities/interface/InputTag.h) supplies the module
label, product instance name, and process name, in that order. An empty process
name requests the most recently produced match rather than an exact product
identity.

`consumes<T>` defaults to an `Event` product. For the other records, the
examples below specify both the product scope (`edm::InLumi`, `edm::InRun`, or
`edm::InProcess`) and the consuming transition. These are separate choices:
`edm::InLumi` with `edm::TransitionAction::Event` declares a `LuminosityBlock`
product read from an `Event` callback.

<!-- compile-fragment: consumes -->
```cpp
MeasurementInputs()
    : measurementToken_(consumes<double>(edm::InputTag{"calibrator", "", "RECO"})),
      uncertaintyToken_(consumes(edm::InputTag{"calibrator", "uncertainty"})),
      luminosityToken_(consumes<double, edm::InLumi, edm::TransitionAction::Event>(
          edm::InputTag{"lumiInfo", "integrated"})),
      countToken_(consumes<unsigned int, edm::InRun, edm::TransitionAction::EndRun>(
          edm::InputTag{"calibrator", "count", "RECO"})),
      versionToken_(consumes<unsigned int, edm::InProcess, edm::TransitionAction::EndProcessBlock>(
          edm::InputTag{"metadata", "version"})) {}
```

The first three members are `edm::EDGetTokenT<double>`. The others are
`edm::EDGetTokenT<unsigned int>`. The `"integrated"` product must already be
available when processing an `Event`, for example from a begin
`LuminosityBlock` producer.

## Retrieving products

Each transition record provides these token-based accessors:

| Accessor | Result | Missing product |
| --- | --- | --- |
| `get(token)` | `T const&` | Throws |
| `getHandle(token)` | `edm::Handle<T>` | Returns an invalid handle; check it before dereferencing |
| `getByToken(token, handle)` | `bool`, with the result in the supplied handle | Returns `false` |

The `Event` callback below reads an `Event` product and a product in its
enclosing `LuminosityBlock`. The two checked retrieval forms permit handling
a missing product without dereferencing an invalid handle.

<!-- compile-fragment: get-event -->
```cpp
void analyze(edm::Event const& event, edm::EventSetup const&) override {
  [[maybe_unused]] double const& measurement = event.get(measurementToken_);
  if (auto uncertainty = event.getHandle(uncertaintyToken_)) {
    [[maybe_unused]] double const& value = *uncertainty;
  }

  edm::Handle<double> luminosity;
  if (event.getLuminosityBlock().getByToken(luminosityToken_, luminosity)) {
    [[maybe_unused]] double const& integrated = *luminosity;
  }
}
```

The `Run` summary and the `ProcessBlock` metadata are read directly from the
records supplied to their respective callbacks. This example uses
`edm::one::EDAnalyzer<edm::one::WatchRuns, edm::WatchProcessBlock>`; the
`"version"` product is assumed to be available in the current `ProcessBlock`
by the time its end callback runs.

<!-- compile-fragment: get-transitions -->
```cpp
void beginRun(edm::Run const&, edm::EventSetup const&) override {}

void endRun(edm::Run const& run, edm::EventSetup const&) override {
  [[maybe_unused]] unsigned int count = run.get(countToken_);
}

void endProcessBlock(edm::ProcessBlock const& processBlock) override {
  [[maybe_unused]] unsigned int version = processBlock.get(versionToken_);
}
```

The fenced C++ examples on this page are extracted and compiled by
`scram b runtests_TestFWCoreFrameworkDocEDDataModel` in a CMSSW development
area. The check compiles the fragments without running `cmsRun`.
