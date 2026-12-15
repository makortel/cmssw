# Declaring and inserting outputs

[ED data model](ed-data-model.md) | [Declaring inputs](ed-declaring-inputs.md) |
[Retrieving products](ed-retrieving-products.md)

## Output declarations

A producer declares each output with `produces` in its constructor (see
[`ProducerBase`](../interface/ProducerBase.h)). Store the result in an
`edm::EDPutTokenT<T>` member. For an `Event` output, either specify `T` in the
call or let the token member supply it. The product instance name defaults to
`""`.

The examples use [`Tracks`](../test/doc_examples/Tracks.h) and
[`TrackSeeds`](../test/doc_examples/TrackSeeds.h) for collections and
[`TrackCount`](../test/doc_examples/TrackCount.h) for a summary. These are
illustrative data types. A declaration for a `Run`,
`LuminosityBlock`, or `ProcessBlock` output specifies the producing transition.
The module base must support production at that transition. This producer uses
`edm::global::EDProducer<edm::EndRunProducer>`.

<!-- compile-fragment: put-tokens -->
```cpp
edm::EDPutTokenT<Tracks> const tracksToken_;
edm::EDPutTokenT<TrackSeeds> const seedsToken_;
edm::EDPutTokenT<TrackCount> const countToken_;
```

<!-- compile-fragment: produces -->
```cpp
TrackOutputs()
    : tracksToken_(produces<Tracks>()),
      seedsToken_(produces("seeds")),
      countToken_(produces<TrackCount, edm::TransitionAction::EndRun>("count")) {}
```

The corresponding `edm::EDGetTokenT<T>` members belong to the
[consuming module](ed-declaring-inputs.md), not the producer:

<!-- compile-fragment: get-output-tokens -->
```cpp
edm::EDGetTokenT<Tracks> const tracksToken_;
edm::EDGetTokenT<TrackSeeds> const seedsToken_;
edm::EDGetTokenT<TrackCount> const countToken_;
```

## Output insertion

Use the put token on the transition record that owns the output:

- `put(token, product)` takes ownership of an existing product through a
  `std::unique_ptr<T>`.
- `emplace(token, args...)` constructs the product from the supplied arguments.

The following callbacks insert empty collections and a placeholder count. They
do not reconstruct tracks or accumulate a count across `Event` records.

<!-- compile-fragment: put -->
```cpp
void produce(edm::StreamID, edm::Event& event, edm::EventSetup const&) const override {
  event.emplace(tracksToken_);
  event.put(seedsToken_, std::make_unique<TrackSeeds>());
}

void globalEndRunProduce(edm::Run& run, edm::EventSetup const&) const override {
  run.emplace(countToken_, TrackCount{0u});
}
```
