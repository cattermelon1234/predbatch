# Development

## Layout

```text
src/predbatch/
  schema.py       validated prompt and arrival records
  catalog.py      indexed disk-backed prompt storage
  prepare.py      streaming first-turn dataset preparation and synthetic fixtures
  traffic.py      seeded arrival and prompt sampling
  cache.py        physical KV blocks, prefix identities, reference counts, LRU
  policies.py     ordering and causal prediction lookup
  timing.py       batch work descriptors and timing models
  simulator.py    virtual-time execution, admission, preemption, completion
  metrics.py      statistics and portable reports
  learning.py     optional frozen-model collection and MLP train/export
  cli.py          command-line workflows
configs/          explicit analytic timing and capacity assumptions
docs/             architecture, data formats, benchmark interpretation
examples/         invented token records and timing profile schema
scripts/          repeated-load experiment driver
tests/            cache, traffic, preparation, simulator, and CLI checks
```

## Verification

Use `python -m unittest discover -s tests -v`. Core tests need only the standard library. They cover hand-computed timing, arrivals during execution, cache references and eviction, prefix identity, generated-prefix reuse, chunking, no-contention behavior, memory-pressure recomputation, causal prediction availability, reporting windows, and randomized resource/token invariants.

Use the `dev` extra for Ruff and build tools. The optional learning integration test skips when PyTorch/Transformers are unavailable. It uses a tiny randomly initialized local causal model, not a downloaded model or LMSYS content.

## Extension points

- Add ordering policies in `Policy.key`, preserving causal feature availability.
- Add calibrated timing behavior in `BatchTimer` and record its provenance.
- Use `event_sink` to inspect batch decisions without retaining every event in RAM.
- Add distributional/ranking heads behind the existing optional learning commands.
- Add a pinned vLLM adapter separately; do not make the simulator import vLLM.

New artifacts must retain source/model revisions, label conventions, split membership, and completion status. Do not commit downloaded datasets, access tokens, or generated model weights.

