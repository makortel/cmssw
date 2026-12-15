# Processing model

The framework drives callbacks. The [input source](../interface/InputSource.h)
reports items such as file, run, lumi, and event, plus control items such as
stop. These are not callback names: a run item is not an end-run callback, and
there is no ProcessBlock item. The framework manages the
[transitions](../interface/OccurrenceTraits.h) and dispatches the appropriate
callbacks as it [processes the input](../src/EventProcessor.cc).

## One job in outline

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

## Why a callback runs

For a given transition, the framework can call a module only if that module
supports the callback, including any required transition ability, and the
schedule or a product dependency calls for its work.

- **Paths:** Imagine a signal Path that runs the calibrator, then a threshold
  filter, then an analyzer. An ordinary filter returning `false` [stops its own
  Path](../src/Path.cc); the analyzer later on that Path does not run for that
  event. An independent monitoring Path can still accept the event.
- **Tasks:** Instead of listing the calibrator on the Path, associate a `Task`
  containing it. If the calibrator is not scheduled on a Path or EndPath, this
  makes it eligible to run on demand when a scheduled consumer needs its
  product. Merely belonging to [a Task](../../ParameterSet/python/SequenceTypes.py)
  does not make an `EDProducer` or `EDFilter` run for every event.
- **Output:** Put an output module on an `EndPath`, not on the signal `Path`.
  Its `SelectEvents` can choose events by Path decisions, while `outputCommands`
  controls which products it keeps. Rejecting the signal Path does not prevent
  output configured to select the monitoring Path from writing that event.

Next: [Choosing a module](choosing-a-module.md) based on its job, state, and
transition needs.
