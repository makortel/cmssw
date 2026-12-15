# Processing model

The framework drives callbacks. The [input source](../interface/InputSource.h)
reports items such as file, run, lumi, and event, plus control items such as
stop. These are not callback names: a run item is not an end-run callback, and
there is no ProcessBlock item. The framework manages the
[transitions](../interface/OccurrenceTraits.h) and dispatches the appropriate
callbacks as it [processes the input](../src/EventProcessor.cc).

## Transition boundaries

This illustration uses one file and one run. It shows nesting, not a serial
ordering guarantee or a complete list of callbacks.

```text
begin job
  open input file
  begin ProcessBlock
    begin run 1
      begin lumi 1
        event A (stream 0)   event B (stream 1)   [can overlap]
      end lumi 1
      begin lumi 2
        event C
      end lumi 2
    end run 1
  end ProcessBlock
end job
```

ProcessBlock boundaries are separate from job boundaries; for example, the
framework can end one block and begin another when it
[changes both input and output files](../src/TransitionProcessors.icc). A
stream processes one event at a time, but events in different streams can
overlap. A stream is a logical event-processing slot, not a thread.

## Scheduling and demand

For a given transition, the framework can call a module only if that module
supports the callback, including any required transition ability, and the
schedule or a product dependency calls for its work.

- **Paths:** A `Path` defines a sequence of modules for event processing. An
  ordinary filter returning `false` [stops its own Path](../src/Path.cc), not
  all Paths. For example, a threshold filter prevents a subsequent analyzer
  from running on the signal Path, but an independent monitoring Path can
  still accept the event.
- **Tasks:** An `EDProducer` or `EDFilter` can run on demand if it belongs to
  an associated [`Task`](../../ParameterSet/python/SequenceTypes.py) and the
  module is not scheduled on a Path or EndPath. For example, a calibrator
  can run when a scheduled module needs its product. Task membership does not
  schedule the calibrator for every event.
- **Output:** An output module can be scheduled on an `EndPath`. `SelectEvents`
  selects events based on Path decisions; `outputCommands` selects products to
  keep. An output module selecting the monitoring Path can write an event even
  if the signal Path rejects it.
