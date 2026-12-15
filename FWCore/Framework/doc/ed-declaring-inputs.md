# Declaring inputs

[ED data model](ed-data-model.md) | [Declaring and inserting outputs](ed-declaring-outputs.md) |
[Retrieving products](ed-retrieving-products.md)

A consumer declares dependencies with `consumes` in its constructor (see
[`EDConsumerBase`](../interface/EDConsumerBase.h)). The call either specifies
the data type explicitly or obtains it from the destination
`edm::EDGetTokenT<T>` member. An
[`edm::InputTag`](../../Utilities/interface/InputTag.h) supplies the module
label, product instance name, and process name, in that order. An empty
process name selects the most recently produced match.

`consumes<T>` defaults to an `Event` product. For the other records shown
below, the declaration supplies both the kind of transition record that holds
the product (`edm::InLumi`, `edm::InRun`, or `edm::InProcess`) and the transition
at which the module reads it. These choices are independent: `edm::InLumi`
with `edm::TransitionAction::Event` declares a `LuminosityBlock` product read
from an `Event` callback.

<!-- compile-fragment: get-other-tokens -->
```cpp
edm::EDGetTokenT<IntegratedLuminosity> const luminosityToken_;
edm::EDGetTokenT<ProcessingVersion> const versionToken_;
```

The other get token members are listed under
[Output declarations](ed-declaring-outputs.md#output-declarations).

<!-- compile-fragment: consumes -->
```cpp
TrackInputs()
    : tracksToken_(consumes<Tracks>(edm::InputTag{"trackProducer", "", "RECO"})),
      seedsToken_(consumes(edm::InputTag{"trackProducer", "seeds"})),
      countToken_(consumes<TrackCount, edm::InRun, edm::TransitionAction::EndRun>(
          edm::InputTag{"trackProducer", "count", "RECO"})),
      luminosityToken_(consumes<IntegratedLuminosity, edm::InLumi, edm::TransitionAction::Event>(
          edm::InputTag{"lumiInfo", "integrated"})),
      versionToken_(consumes<ProcessingVersion, edm::InProcess, edm::TransitionAction::EndProcessBlock>(
          edm::InputTag{"metadata", "version"})) {}
```

An input must be available at the transition that reads it. For example, the
`"integrated"` product can be written at the beginning of `LuminosityBlock`
processing, before the `Event` callback that reads it.
