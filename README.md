# PackTok

PackTok is a Rust tokenizer research project. It compares a flat byte-level BPE tokenizer with one that emits a pair of IDs: a **pack** and a **token within that pack**. Both preserve the original bytes, including text outside the training vocabulary. Neither silently normalizes the input.

The `lexical-v1` router separates text, numbers and structural spans using byte rules. It is not a part-of-speech tagger. Pack/local IDs can be mapped to global IDs for a conventional output layer; a factorized tokenizer does not require a factorized model.

## Try it without a model or GPU

From the repository root, with [rustup](https://rustup.rs/) installed:

```sh
rustup toolchain install 1.85.0 --profile minimal
cargo +1.85.0 run --locked --release -p packtok-cli -- encode "Hi"
# 65535:72 65535:105
cargo +1.85.0 run --locked --release -p packtok-cli -- decode "65535:72 65535:105"
# Hi
```

To learn a small BPE vocabulary instead of using byte fallback alone:

```sh
cargo +1.85.0 run --locked --release -p packtok-cli -- train-bpe fixtures/m1_bpe_corpus.txt target/example.packtok
cargo +1.85.0 run --locked --release -p packtok-cli -- validate target/example.packtok
cargo +1.85.0 run --locked --release -p packtok-cli -- encode --artifact target/example.packtok "Hi"
```

Choose an unused output path. See [CLI examples](docs/development/building.md) for decoding with a trained artifact, pack training and inspection.

## What lives where?

| Path | What you can use |
| --- | --- |
| [`crates/`](crates/) | Token contracts, deterministic BPE training, encoding/decoding, artifact formats, the CLI and CPU evaluation. The root workspace requires Rust 1.85 and does not depend on Candle or CUDA. |
| [`experiments/m5-gpu/`](experiments/m5-gpu/) | Separate Rust/Candle workspace for Transformer experiments, [training checkpoints](docs/milestones/M6.md) and [corpus preparation and indexed token streams](docs/milestones/M7-M8.md). CPU tests run without a GPU. |
| [`docs/`](docs/README.md) | [Architecture](docs/architecture/overview.md), [artifact compatibility](FORMAT.md), [research results](docs/research/results.md) and [testing](docs/development/testing.md). |

## What has been measured?

The project distinguishes **tokenizer efficiency** (e.g. bytes per token) from **model quality** (held-out bits per byte) and **training speed** (tokens per second for a particular model and hardware). A gain in one does not establish a gain in another. The [M4 ablation](M4_ABLATION_BENCHMARK.md) separates tokenizer and model-head effects; the [M5 protocol](M5_GPU_TRANSFORMER.md) fixes the Transformer comparison. These corpus- and schedule-specific experiments do not establish that PackTok generally beats flat BPE.

In the [five-seed M6 replication](experiments/m6/MULTI_SEED_RESULTS.md), the paired comparison used the same Transformer architecture and schedule for both tokenizers. See the [reported per-seed results and limits](experiments/m6/RESEARCH_FINDINGS.md) rather than interpreting a single run as a general ranking.

For reproducible runs, keep input bytes, split assignments, tokenizer identities and model settings fixed. Large training data and model weights are not part of the quickstart. [Storage and recovery](docs/development/storage-and-recovery.md) explains the difference between weights-only and resumable artifacts.

## Test and contribute

```sh
cargo +1.85.0 test --locked --workspace
cargo +1.100.0 test --locked --manifest-path experiments/m5-gpu/Cargo.toml
```

The second command uses its own Rust toolchain (`rustup toolchain install 1.100.0 --profile minimal`). Historical tests that need external, hash-pinned files are separate from regular CPU tests; see [verification gates](docs/development/testing.md).

PackTok is licensed under [Apache-2.0](LICENSE). Third-party sources retain their original notices. See [contributing](docs/development/contributing.md) before changing frozen inputs, formats or experiment results.
