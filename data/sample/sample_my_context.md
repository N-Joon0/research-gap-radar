# My research context (generalized sample)

This is a generalized, public description at the level of a problem definition. It contains no
unpublished results or technique details and makes no claims about shortcomings of prior work.

## Current research direction

Runtime automated program repair (runtime APR). The setting is a program that is already deployed and
has been running for a long time when it hits a crash-type bug and raises an exception. The goal is to
repair the fault while the program is running and let it continue, instead of the usual
development-time workflow of failing tests, patch candidates, recompilation and a full restart. The
open questions I care about are: what information available at run time (exception message, call
context, argument values) helps produce a good patch quickly; how a patch can be judged safe, in
particular free of harmful side effects, when no test suite is available and the time budget is small;
and what a program must provide so that a patch can be applied to a live process.

## Ideas in progress

- **Idea A (generalized example):** When an exception occurs in a running program, pause it, generate
  patch candidates for the faulty function from run-time information with a large language model,
  check candidates for side effects without relying on an existing test suite, then apply the
  accepted patch and resume execution from the paused state.

## Papers I already know well

- (none listed in this sample)
