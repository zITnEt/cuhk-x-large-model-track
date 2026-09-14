# Change 2: independent stream cross-attention

Implemented on `experiment/multi-combination-fusion-sequence-ctc025-permutation`,
following the Sequence objective change at `c155390`.

Each decoder block now owns ten separate `nn.MultiheadAttention` modules:
IV2 Depth, Depth_Color, IR, Thermal; V-JEPA Depth, Depth_Color, IR, Thermal;
IMU; and Skeleton. Stream indices 0 through 9 map directly to modules 0 through 9.
All query/key/value projections, output projections and their biases are distinct.
The two blocks have disjoint parameters, giving 20 independent cross-attention
modules instead of 8. Categories continue to use this common decoder with their
existing FiLM/adapters; independence here is across streams and decoder blocks.

The architecture records `cross_attention_sharing="independent_streams"`.
Saved reports record ten unique modules per block. Loading or resuming the old
backbone-shared architecture is rejected explicitly; no automatic weight copying
or conversion occurs. Feature caches need no changes.

At hidden width 256 and two blocks, the extra 12 attention modules add
`12 * (4 * 256 * 256 + 4 * 256) = 3,158,016` parameters. The Trial-8
configuration consequently grows from 6,946,201 to 10,104,217 parameters.

The Sequence objective remains `0.25 * CTC + permutation CE + lambda * pair BCE`.
The fixed Multi/Combination probability mixture remains 0.7/0.3, and inference
decoding, features, fusion layers and scorers retain their existing logic.
Cross-attention independence applies to every category using the decoder.

Tests check module identity and tensor storage independence, gradient isolation
for every stream in both blocks, gradient flow through all active streams,
checkpoint roundtrip and rejection of shared-attention checkpoints, Sequence
loss/diagnostics/resume, Multi probability fusion, and category adapters.
No experiment training was launched; synthetic training only runs within tests.
