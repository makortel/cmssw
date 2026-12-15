# Writing CMSSW framework modules

This guide is for readers who know basic C++ and can read a `cmsRun`
configuration but are new to writing modules. It follows a measurement from
calibration through event selection and analysis.

1. [ED data model](doc/ed-data-model.md): Where event and other ED products live.
2. [EventSetup data model](doc/event-setup-data-model.md): How modules get conditions valid for their work.
3. [Processing model](doc/processing-model.md): When callbacks run and how Paths and Tasks affect them.
4. [Choosing a module](doc/choosing-a-module.md): Which base class fits the job and its state.

The linked C++ fragments are compile-checked examples, not runnable plugins.
