# Retrieving products

[ED data model](ed-data-model.md) | [Declaring and inserting outputs](ed-declaring-outputs.md) |
[Declaring inputs](ed-declaring-inputs.md)

Pass the get token to the transition record that holds the product. Each
transition record provides these token-based accessors:

| Accessor | Result | Missing product |
| --- | --- | --- |
| `get(token)` | `T const&` | Throws |
| `getHandle(token)` | `edm::Handle<T>` | Returns an invalid handle |
| `getByToken(token, handle)` | `bool`, with the result in the supplied handle | Returns `false` |

Use `get` for a required product. With `getHandle` or `getByToken`, check the
result before dereferencing the handle.

## Access from an `Event` callback

This callback reads `Tracks` and `TrackSeeds` from the `Event` and
[`IntegratedLuminosity`](../test/doc_examples/IntegratedLuminosity.h) from its
enclosing `LuminosityBlock`. The `record*` functions represent the module's
analysis code.

<!-- compile-fragment: get-event -->
```cpp
void analyze(edm::Event const& event, edm::EventSetup const&) override {
  Tracks const& tracks = event.get(tracksToken_);
  recordTracks(tracks);
  if (auto seeds = event.getHandle(seedsToken_)) {
    recordSeeds(*seeds);
  }

  edm::Handle<IntegratedLuminosity> luminosity;
  if (event.getLuminosityBlock().getByToken(luminosityToken_, luminosity)) {
    double integrated = luminosity->value;
    recordLuminosity(integrated);
  }
}
```

## Access from `Run` and `ProcessBlock` callbacks

The `Run` summary and `ProcessBlock` metadata are read directly from the
records supplied to the callbacks. This example uses
`edm::one::EDAnalyzer<edm::one::WatchRuns, edm::WatchProcessBlock>`. The token
for `"version"` refers to a
[`ProcessingVersion`](../test/doc_examples/ProcessingVersion.h) product already
available in the current `ProcessBlock` when the end callback runs.

<!-- compile-fragment: get-transitions -->
```cpp
void beginRun(edm::Run const&, edm::EventSetup const&) override {}

void endRun(edm::Run const& run, edm::EventSetup const&) override {
  unsigned int count = run.get(countToken_).value;
  recordCount(count);
}

void endProcessBlock(edm::ProcessBlock const& processBlock) override {
  unsigned int version = processBlock.get(versionToken_).value;
  recordVersion(version);
}
```
