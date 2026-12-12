# Architecture and maintenance

The public runtime selects one of two fixed graph backends. Each backend is
compiled from shared kernels, the fixed graph at its configured depth and the
assembly projections. Backend symbols are isolated at compile time; neither graph
can accidentally bind to the other model's kernels.

## Numerical implementation

Quantized matrices use signed **7-bit weights** and dynamically scaled **8-bit
activations**, with integer dot products and FP32 scale/bias application.
The weight restriction prevents saturation in the AVX2 packed multiply path.
DPRNN, dense/grouped projections and eligible 1x1 convolutions use this path.
Other convolutions, normalization, complex filtering and recurrent state
remain FP32. DPRNN gates use the validated fitted degree-5 approximation.

Adjacent DPRNN blocks retain frequency-major features, avoiding repeated
transposes. Matrix tiles use packed 32-byte operands; kernels specialize the
fixed graph's common 64-input projections. Model 2 uses fused four-row
paired projections on both AVX2 and AVX-VNNI; model 8 uses them on AVX-VNNI
only (its original AVX2 tiled reduction benchmarks faster). Model 2 also
uses a 256-input assembly projection. Both models use AVX2 arithmetic
surrounding unchanged scalar libm calls in their generated GRU cells, and share
one recurrent 64-to-192 row kernel with twelve independent accumulators per
pass, enough to hide AVX-VNNI dot-product latency. The intra-frequency GRU
steps both directions together, so each direction's quantization and gates
overlap the other's dot products. Model 8 retains its compiler profile.

The 64-channel pointwise convolutions stay channel-major. One kernel quantizes
each position across its 64 inputs, broadcasts packed weights into the integer
dot products and writes the activated channel-major result, so no layout
transposes surround it; the decoder's transposed-convolution pieces are
interleaved while quantizing. Per position, its quantization, integer sums and
FP32 epilogue are those of the row-major path, which `pointwise_contract`
checks bit for bit. Its inner loops are inline assembly because GCC spills the
sixteen-register AVX-VNNI block. Batch quantization finds every row's range
before deriving parameters eight rows at a time, so the serial range and
division chain of one row does not stall the next.

Model-specific choices in shared C sources are selected by the private
`DPDF_MODEL_SIZE` compile definition. These branches preserve the accepted
operation order of each graph. Do not replace explicit operations with FMA
or change quantization rounding without new numerical and audio evidence.

## Worker-thread schedule

[graph.c](../src/models/graph.c) runs the ERB and deep-filter branches in
parallel during encoding and decoding. Between those stages the caller
combines their embeddings. The helper takes the shorter branch in each
stage so the caller can start the longer one while the helper wakes up.

Branch outputs live in named fields of the same workspace. Each branch writes
only its own fields and caller-owned state slices. Sequential execution reuses
the same scratch for both branches. Parallel execution gives the deep-filter
branch its own scratch. The joins in `branches` complete before the caller
reads either branch's results or reuses scratch.

`common/worker.c` is the handoff. One task is posted per region; the caller
claims it itself if the helper has not, so the result never depends on which
thread runs a lane. `dpdf_worker_begin` and `dpdf_worker_end` bracket each hop
and drive the helper's spin, sleep and cadence-predicted pre-wake. The
helper adopts the caller's MXCSR and returns its exception flags. When the
helper keeps being preempted while holding a task, or keeps missing every
task, `dpdf_worker_begin` returns 0 for a while and `dpdf_model_process`
takes the sequential path. Each hop depends only on its inputs, so the two
paths may alternate; `full_contract` interleaves them.

`full_contract` compares sequential, split-scratch and threaded execution
after poisoning scratch with distinct NaNs before each hop. It checks
in-place and out-of-place state. ThreadSanitizer covers the C handoff and
shared workspace accesses but cannot see the assembly kernels.

## Source boundaries

- `runtime.c`, `backend.h`, and `model_backend.c` implement the public API and
  select the fixed W7A8 configuration.
- `common/int8.c`, `avx2.c`, and assembly perform quantization, projection,
  activation and normalization operations.
- `common/dpdf_dprnn.c` manages the fixed DPRNN blocks; `extended_ops.c` manages
  dense/grouped/convolution storage and graph helpers.
- `src/models/graph.c` defines weight offsets, state layout, normalization
  seeds and execution for both depths. The state offsets follow the streaming
  ONNX layout. Each block keeps frequency-major output through the final
  embedding projection. State writes follow the last read of each input slice.
- `common/worker.c` implements the helper thread; `private/worker.h`
  documents its protocol.
- `private/` holds kernel declarations and namespace mappings. These headers
  are not installed and do not define a consumer ABI.

Independent scalar reference calculations remain in contract tests to check
quantized arithmetic, convolutions and normalization. The production graph
is fixed to W7A8; the only CPU dispatch selects AVX-VNNI or AVX2 kernels.

## Validation expectations

Run release and sanitizer contracts after kernel changes. Preserve guarded
assembly tests: sanitizers cannot instrument the `.S` files. Use the saved
stream hashes to compare every spectrum, full state history and synthesized
PCM across the 65 fixtures, rather than checking only the last frame.

The fixed graphs are paired with `models/*/manifest.json`. A changed model or
weight layout requires new graph generation, manifests and reference outputs.
Source reorganization, symbol changes and new compiler flags require fresh
model-8 PGO training and a latency check on the target machine.

Keep benchmark jobs isolated from builds and correctness tests. Use balanced
process order, equal input/warmup/cadence, and same-session comparisons for
speedup claims. Per-hop samples are not independent experiments. An observed
maximum is a finite measurement, not a worst-case execution-time bound.
