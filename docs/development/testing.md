# Verification gates

Root CPU workspace, from repository root:

```sh
cargo +1.85.0 fmt --all --check
cargo +1.85.0 clippy --workspace --all-targets --all-features -- -D warnings
cargo +1.85.0 test --workspace
cargo +1.85.0 test --workspace --release
cargo +1.85.0 build --release --workspace
```

The maintenance record also verifies Windows with its installed Rust/Cargo 1.98.1.
Tests include arbitrary-byte/Unicode/German/emoji round-trips, malformed artifact
rejection, deterministic IDs and serialization, baseline differentials, mappings,
model contracts and historical compatibility. Compiler output and counts are
retained; an interrupted invocation is not a pass.

M5 on local Ubuntu-24.04, recorded Rust/Cargo 1.99.0 (`+stable` for that installed
toolchain), CPU only:

```sh
cargo +stable fmt --manifest-path experiments/m5-gpu/Cargo.toml --all --check
cargo +stable clippy --locked --manifest-path experiments/m5-gpu/Cargo.toml --all-targets -- -D warnings
cargo +stable test --locked --manifest-path experiments/m5-gpu/Cargo.toml
cargo +stable test --locked --release --manifest-path experiments/m5-gpu/Cargo.toml
cargo +stable build --locked --release --manifest-path experiments/m5-gpu/Cargo.toml --example recover_weights
python3 experiments/m5-gpu/scripts/test-recovery.py
bash experiments/m5-gpu/scripts/test-lifecycle.sh
bash experiments/m5-gpu/scripts/test-transfer.sh
```

[WSL supervision](gpu-colab.md) documents the longer actual-entrypoint tests.
[Storage](storage-and-recovery.md) describes independent Drive readback tests.
[Maintenance evidence](../maintenance/2026-10-08/REPORT.md) records links,
whitespace/security, artifact hashes and scoped self-review. CPU compilation
of CUDA features is not evidence of GPU execution.

## Current corpus and recovery workspace

Use Rust 1.100.0 for the M6 recovery and M7/M8 corpus code in the separate M5 workspace. These are CPU checks; they do not train on a GPU:

```sh
cargo +1.100.0 test --locked --all-targets --manifest-path experiments/m5-gpu/Cargo.toml
cargo +1.100.0 test --locked --all-targets --manifest-path experiments/m5-gpu/Cargo.toml --features checkpoint-ring
```

The frozen M5 sequence test checks six external files against their original hashes. A clean checkout intentionally does not ship them. To run it explicitly, set `PACKTOK_M5_PREPARED_DIR` to an absolute path containing the original prepared-v2 sequences and run:

```sh
cargo +1.100.0 test --locked --manifest-path experiments/m5-gpu/Cargo.toml --lib extended::tests::frozen_configs_recheck_scientific_inputs_and_schedules -- --ignored --exact
```

The synthetic checkpoint/restart and corruption tests remain in the regular suite. Directory flush errors propagate; a successful CPU test does not guarantee persistence through a power failure on every filesystem.
