# Performance, memory and output quality

The latency and RSS measurements in this section are **historical** results
from the original fitted W7A8 reference build, with its recommended model-8
compiler profile. They precede the fixed-W7A8 graph simplification and have
not been rerun for that change. They are host-specific observations, not
portable latency or worst-case execution-time guarantees.

## Latency and memory

Intel **Core i7-8700**, GCC 12.2, Linux x86-64 under Docker/WSL2; one unpinned
calling thread, one hop every 10 ms. Inputs are precomputed causal spectra from
six held-out EARS/WHAM 48 kHz speech/noise mixtures. FFT, synthesis, audio I/O,
resampling and context creation are excluded. The algorithmic delay remains
**50 ms**.

| Final model | Mean ± SD / hop ↓ | Median run p99 ↓ | Observed maximum ↓ | Warmed incremental RSS ↓ | Context-owned heap ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dpdfnet2_48khz_hr` | **0.774 ± 0.045 ms** | 0.955 ms | 1.657 ms | **5.201 MiB** | **3.800 MiB** |
| `dpdfnet8_48khz_hr` | **1.670 ± 0.058 ms** | 1.953 ms | 3.530 ms | **6.594 MiB** | **5.077 MiB** |

Each model has **32 fresh-process runs**, with 120 warmup hops and 1,000 timed
hops per run. The same preallocated C benchmark, library and six held-out
spectrum files were used throughout. Twelve previously verified package runs
form the first chronological batch; twenty additional runs form two further
batches of ten per model, with randomized model/input order. Every run is
retained, including slow runs. These are three batches on the same host, not
independent days or machines.

**Mean ± SD** is the arithmetic mean and sample standard deviation (n−1) of
those 32 run means. It describes run-to-run variation; it is not the SD of
individual hops, a confidence interval or a worst-case bound. P99 is the median
of the 32 per-run p99 values; maximum is the largest recorded call. There were
**zero calls over 10 ms and zero late cadence completions across 32,000 timed
calls per model**. Finite observed maxima do not bound future peaks.

RSS is the median resident memory increase above a fresh C worker's baseline
after input/timing/state buffers were allocated and before model creation.
It includes faulted-in state/code, allocator retention and context storage.
Source weight buffers are freed before sampling. Total warmed worker RSS was
**11.041 MiB** for model 2 and **12.445 MiB** for model 8, including preloaded
spectra and ordinary process memory. These totals are not whole-application
memory requirements. RSS differs from exact owned allocations and model files.

The [32-run evidence](../validation/repeated_timing.json) records every run,
per-batch statistics, protocol and input/library identities. It supersedes the
initial 12-run package summary for the overview table.

### Kernel optimization of the fixed graph

A later round of exact kernel changes (direct state writes, channel-major
pointwise convolutions, the pipelined bidirectional recurrence, shorter
quantization chains, normalization and convolution specializations) leaves
every spectrum and state value bit-identical. Interleaved in-process
comparisons against the preceding fixed-W7A8 build, alternating 80 blocks of
speech-like spectra on one pinned core, gave these median per-block changes in
cycles per hop:

| Host and path | `dpdfnet2_48khz_hr` | `dpdfnet8_48khz_hr` |
| --- | ---: | ---: |
| Core i5-12600K, AVX-VNNI, release build | **−22.4%** | **−18.8%** |
| Core i5-12600K, AVX2-only build | **−18.9%** | **−14.5%** |
| Zen 3 VM, AVX2 path of the release build | **−13.7%** | **−10.9%** |

These are same-session relative measurements, not the absolute latencies in
the table above, and the hosts differ from the i7-8700 used there.

### Worker thread

Contexts now run the ERB and DF branches on two threads by default (see
[API.md](API.md#worker-thread)). Outputs are bit-identical. Against a
single-threaded context of the preceding release,
both from PGO release builds on a Core i5-12600K with the process pinned to
two P-cores (CPUs 2 and 4, separate physical cores) on a desktop that was
otherwise in use:

| Schedule | Model | Wall time per hop | Process CPU per hop |
| --- | --- | ---: | ---: |
| Continuous, interleaved blocks | `dpdfnet2_48khz_hr` | **−39.5%** (288.4 → 175.0 µs) | +18.9% |
| Continuous, interleaved blocks | `dpdfnet8_48khz_hr` | **−44.3%** (657.9 → 366.9 µs) | +11.2% |
| One hop every 10 ms, fresh processes | `dpdfnet2_48khz_hr` | **−24% to −33%** (400–427 → 285–305 µs) | +49% to +63% |
| One hop every 10 ms, fresh processes | `dpdfnet8_48khz_hr` | **−38%** (821–824 → 508 µs) | +25% to +29% |

Continuous rows are medians of 60 interleaved 50-hop blocks per model. Paced
rows are two alternating rounds of 2,500 timed hops per process, so they span
a range. Paced hops cost more CPU because the helper wakes ahead of each
expected hop and spins briefly, which keeps its core ready. In the paced runs
the worker's p99 was 450–876 µs against 589–1,122 µs single-threaded; 33 of
10,000 worker hops exceeded 1 ms against 76 single-threaded, but the longest
worker hop (2.5 ms) was longer than the longest single-threaded one (1.8 ms).
On a Zen 3 VM (Ryzen 5 5600X), the same build gave −45.0% (model 8) and
−41.9% (model 2) continuous. A short paced run there (1,000 hops per
process, VM otherwise quiet) gave −52% and −41%, with no worker hop over
1 ms. An earlier paced run, made while other workloads kept that VM busy and
before back-off was added, had 12% of worker hops over 1 ms; that case was
not measured again.

The single-threaded mode of this build matched the previous release within
noise (−0.2% and −0.7%). Two SMT siblings of one core gave about −12% for
+78% CPU. With one allowed CPU at creation, the context runs single-threaded. With a busy-loop process on
each of the two allowed CPUs, the helper is often preempted; the context then
backs off to single-threaded hops (see [API.md](API.md#worker-thread)) and
its mean stayed at single-threaded level, where without back-off it was 6–18%
slower. Other machines, loads and schedulers will differ; measure with
`build/dpdfnet_benchmark 8 models/dpdfnet8_48khz_hr/weights.f32 1000 paced`
and compare with the `paced-single` mode.

### Benchmark history and comparisons

The separate [packaging comparison](../validation/package_timing.json) used
balanced ABBA/BAAB order against the accepted reference binaries, with 12
package runs per model. In that first batch, model-8 reference/package means
were 1.624/1.601 ms and model-2 means were 0.720/0.721 ms. That matched check
supports preservation of the accepted runtime's performance. Its reference
rows must not be paired with the later 32-run aggregate, which includes other
collection batches.

The earlier optimization audit's **32 tests were comparison/control blocks**:
16 per model, four processes per block, 128 processes overall. Each candidate
had 24 comparison runs. The current table instead reports 32 actual package
runs per model; these counts describe different designs.

Earlier audit results used a Python/ctypes caller, with different warmup and
collection runs. Absolute numbers across those methods/sessions are not
directly comparable. The unchanged accepted model-8 reference measured 1.744 ms
in that audit and 1.624 ms in the first C benchmark batch. These records do not
separate caller overhead from machine/session effects. Mean ± SD improves the
description of variability; it does not establish an optimization gain.

For the current fixed-W7A8-only implementation, `dpdfnet_owned_bytes()`
reports **3,834,585 bytes** (model 2) and **5,077,401 bytes** (model 8),
including the 16-byte public API wrapper, private scratch for the helper
thread and its handle. Single-threaded contexts report **3,588,569** and
**4,831,385 bytes**. These exact owned-allocation counts
were checked against both bundled weight files on an x86-64 release build;
they are **not** the historical RSS measurements in the table above. Caller
state requires another 225,744 or 360,912 bytes, plus spectral/audio buffers
and stack. Weight files contain 10,329,776 or 14,532,272 bytes of float32
data; creation repacks them into the optimized representation and temporarily
needs both forms.

This RSS protocol belongs to the C worker and should not be mixed with
imported-Python-runtime memory measurements.

## Output quality

Scores are means over the same **six EARS/WHAM mixtures** with clean references:
`00033`, `00046`, `00084`, `00133`, `00200`, `00364`. These are a small quality
screen, not a full EARS test-set benchmark.

| Final model | PESQ-WB ↑ | STOI ↑ | SI-SNR (48 kHz, dB) ↑ | SIGMOS SIG ↑ | SIGMOS NOISE ↑ | SIGMOS OVRL ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dpdfnet2_48khz_hr` | 2.44130 | 0.935874 | 16.0841 | 3.86312 | 4.61457 | 3.28124 |
| `dpdfnet8_48khz_hr` | 2.52099 | 0.940449 | 16.6446 | 3.84506 | 4.63650 | 3.35663 |

Audio, SI-SNR and **SIGMOS** use native 48 kHz data. PESQ-WB requires resampling
to 16 kHz; STOI internally uses 10 kHz. There is no native-48-kHz PESQ score in
this table. SIGMOS supplies the fullband signal, noise and overall MOS estimates.

The scores are retained from the fitted W7A8 reference evaluation. The rebuilt
package reproduces all scored waveforms byte for byte, so rescoring unchanged
PCM would not evaluate a new output. The [quality record](../validation/quality.json)
contains unrounded means, clip IDs, scorer/model hashes and source-study hashes.

W7A8 quantization and fitted gates change the model relative to original FP32
ONNX. Exact regression here means preservation of the **fitted W7A8 reference**;
it does not imply lossless conversion from ONNX.

## Broader regression and safety checks

Both models reproduce every saved spectrum, complete recurrent-state history
and aligned PCM hash across **65 files per model**: 50 noisy mixtures, ten
approximately -50 dB speech clips, two clean clips, and three two-minute noise
files (white, pink and mechanical). That is **22.3 minutes / 134,332 hops per
model**, including flush hops. Reset replay and independent concurrent contexts
also match. This broader check preserves outputs; its 65 files were not all
scored for perceptual quality.

These fixture results predate the helper thread, and two-thread contexts were
not run against the fixtures. Their exactness rests on the contracts below,
which compare them hop by hop with single-threaded contexts.

The **23 baseline contract tests** cover the public API, both model lifetimes,
weight ownership, reset, in-place processing, graph layouts, scalar numerical
oracles, the channel-major pointwise kernel and guarded assembly
boundaries/FP control modes. They also compare default two-thread contexts with
single-threaded ones bit for bit in all eight FP control modes, with arena
contents scrambled before every hop. When AVX-VNNI is available, seven additional
contracts exercise its specialized kernels. The current kernels pass all 30 in
a VNNI-enabled release build and all 23 in the AVX2-only fallback build. Separate installed shared/static CMake
consumers build and run. The shared kernel consolidation also matches the
accepted per-model C sources after preprocessing.

See [release evidence](../validation/release.json),
[reference hashes](../validation/reference_streams.json), and
[numerical provenance](../validation/provenance.json).

## Measure your application

```sh
build/dpdfnet_benchmark 2 models/dpdfnet2_48khz_hr/weights.f32 1000 paced
build/dpdfnet_benchmark 8 models/dpdfnet8_48khz_hr/weights.f32 1000 paced
```

Without an input file these are deterministic synthetic smoke tests. For real
audio, append a raw little-endian float32 spectrum stream as the sixth argument:
one `[481,2]` frame per hop, using the analysis convention in [API.md](API.md).
The example's `spectra()` helper can produce these frames from 48 kHz mono PCM.
Use `continuous` instead of `paced` to measure back-to-back throughput.

For a repeatable mean ± SD summary in fresh processes:

```sh
python3 tools/benchmark.py --runs 32 --spectra speech_frames.f32
```

This standard-library driver alternates model order and saves all run summaries
under `validation/local/`. Omit `--spectra` for synthetic inputs or pass multiple
spectrum files to rotate real clips. `--model 2` or `--model 8` selects one model.

Run benchmarks without competing builds or tests. Use multiple fresh processes,
balanced order and the same input/warmup/cadence for comparisons. Measure the
complete application pipeline separately when budgeting callback deadlines.
