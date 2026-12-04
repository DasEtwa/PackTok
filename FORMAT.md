# PackTok artifact format

This file is normative for the standalone implementation. M0 version 1 remains
readable and writable. M1 adds version 2 for flat byte-level BPE. M2 adds
version 3 for factorized pack-local BPE.

## Shared encoding rules

- Eight-byte magic: `PACKTOK\0`.
- Integers are little-endian.
- Strings are UTF-8 preceded by a `u32` byte length.
- The fixed 20-byte header contains magic, `u16` version, zero `u16` flags,
  `u16` reserved byte-fallback pack ID, zero `u16` reserved field, and `u32` pack
  count.
- Pack descriptors are sorted by ascending pack ID. Each has `u16` ID, `u32`
  local-token count, then a length-prefixed name.
- Special-token declarations are sorted by `(pack ID, local ID)`. Each contains
  `u16` pack ID, `u32` local ID, then a length-prefixed name.
- Metadata is a sorted map of length-prefixed UTF-8 key/value pairs. It is
  descriptive and does not define runtime behavior.
- The parser rejects unknown versions, nonzero reserved fields, invalid UTF-8,
  noncanonical ordering, invalid references, malformed lengths, trailing bytes,
  and artifacts larger than 16 MiB.

## Version 1 — M0 contracts

After the shared header come pack descriptors, the special-token count and
records, and the metadata count and entries. The artifact ends after metadata.

The byte-fallback pack contains exactly 256 local IDs, `0..=255`, one per byte.
Version 1 contains no learned vocabulary or BPE section. The default byte-fallback
pack ID is `65535`, though a version-1 artifact may declare another ID.

`FORMAT_VERSION` remains a source-compatible constant for version 1. Each parsed
or constructed artifact reports its actual version through `format_version()`.

## Version 2 — M1 flat byte-level BPE

Version 2 keeps the exact shared header and common sections, then appends:

1. `u32` merge count.
2. One 12-byte record per rank, in rank order: `u32 left ID`, `u32 right ID`,
   `u32 result ID`.

The 256 base byte tokens have local IDs `0..=255`. Rank `r` must create result ID
`256 + r`. Both parents must be lower than the result ID, so references are
backward-only and cannot form cycles. A pair may appear only once. The parser
checks all IDs, merge order, expanded byte lengths, and the artifact-size limit.
Each token may expand to at most 1 MiB (`MAX_BPE_TOKEN_BYTES`), including tokens
constructed directly through the Rust API. Lengths are checked from the merge
parents before allocating decoded output. This rejects compact self-doubling
merge tables that would otherwise demand enormous allocations.
No textual display form is stored: each token's bytes are defined by the base
byte or its ordered parent merges.

An M1 registry contains exactly two descriptors: the flat BPE vocabulary at pack
ID `0`, with local count `256 + merge_count`, and a separate 256-ID byte-fallback
descriptor at a different pack ID. The registry has no special tokens. Pack names
are descriptive. M1 runtime IDs use pack `0`; the byte-fallback descriptor keeps
the M0 core contract present, while raw byte representability in M1 comes from
the base IDs `0..=255` of the flat vocabulary.

The BPE merge section is normative. Metadata is not: changing a corpus path or
description can change artifact bytes without changing the vocabulary or runtime
encoding. Trained provenance currently uses `bpe.*` and `corpus.*` keys described
in [M1_BPE.md](M1_BPE.md). The corpus checksum is FNV-1a 64-bit, for identification
and reproducibility only; it is not cryptographic and is not used to validate the
artifact.

Version 2 is the M1 wire contract. Tokenizer training policy and the metadata key
set remain experimental. Version 2 does not add normalization, special-token
semantics, or any factorized-pack behavior.

## Version 3 — M2 factorized pack BPE

Version 3 keeps the exact 20-byte header and shared registry, special-token, and
metadata sections used by versions 1 and 2. After common metadata it appends:

1. A UTF-8 length-prefixed router policy ID. The only accepted ID is
   lexical-v1.
2. A u32 count of specialized merge graphs, bounded at three.
3. For each graph in ascending u16 pack-ID order: pack ID (u16), merge count
   (u32), then ordered merge records.
4. Each merge record is 10 bytes: left SymbolRef, then right SymbolRef.
   A symbol reference is a one-byte tag followed by a little-endian u32 value.
   Tag 0 means Byte(value) and requires value <= 255; tag 1 means
   Local(value) and requires that value be smaller than the current merge
   rank. Other tags are invalid.

The pack ID list may contain only non-empty lexical-v1 specialized graphs:
TEXT (0), NUMBER (1), and STRUCTURE (2). Graphs are serialized in that
order when present. Rank r creates local token ID r; references to Local
symbols resolve only in that same graph. A merge can therefore combine shared
bytes and prior tokens from its own pack, but can never refer to another pack's
local namespace. Duplicate ordered parent pairs in one graph are invalid. The
byte expansion of every learned token is bounded by MAX_BPE_TOKEN_BYTES.

The version-3 registry must contain exactly the declared specialized graphs
plus one shared byte-fallback descriptor. Its ID is the reserved default
65535, its name is BYTE_FALLBACK, and its local IDs are the unchanged byte
values 0..=255. Specialized descriptor names and local counts must match the
router registry and graph merge counts. Special-token declarations are rejected
for this version. Identical byte strings in different packs remain distinct IDs
because a token address is the pair (pack ID, local ID).

Version 3's router and merge graph are normative runtime data. Metadata remains
descriptive and does not affect encoding. M2 training records the target and
realized budget, minimum frequency, tie-break rule, corpus identity, no
normalization, and per-pack corpus/allocation counts as metadata. The training
report and exact metadata vocabulary are described in M2_PACKS.md.

The reader rejects unknown routers, unsupported pack IDs, noncanonical graph
ordering, empty graphs, invalid symbol tags or byte values, forward or
cross-namespace local references, repeated pairs, descriptor/count mismatches,
special tokens, malformed or trailing data, and tokens that exceed the
expansion bound. The artifact-size cap is 16 MiB for both reading and writing;
graph count is at most three. The parser validates all parent ranks and
expansion lengths before runtime use.

Version 3 does not reinterpret versions 1 or 2. The version-1 M0 and version-2
M1 reader/writer paths retain their prior canonical bytes and IDs. The format
reader supports all three versions without implicit migration. The router
registry, wire records, token bounds, and metadata conventions in version 3
are the current M2 experiment contract; changing their runtime meaning requires
a new artifact version.

## Limits and compatibility

All three versions are limited to 16 MiB. Pack, special-token, and metadata collections
are bounded to 65,536 entries. Version 1 serialization remains byte-for-byte
unchanged. The reader supports versions 1, 2, and 3; it does not migrate between them.
Constructors and writers enforce the reader's collection and total-size limits
in every version, so accepted artifacts cannot serialize into an oversized or
over-counted file that this reader would reject. The CLI also bounds bytes read
before parsing, including files that grow while being read.
The 1 MiB per-token bound tightens acceptance of previously loadable oversized
tokens; such artifacts now fail validation. It does not change wire records,
normalization, ID assignment, or the bytes of artifacts within the bound.
Future incompatible model sections require a new version or an explicitly
specified feature extension.

## M3 model parameter format

The M3 experimental neural-model file is separate from tokenizer artifacts; it
does not change tokenizer format versions 1, 2, or 3. The file begins with an
eight-byte magic consisting of the ASCII bytes PACKLM3 followed by one NUL
byte, u16 model-format version 1, one-byte model kind (0 flat, 1 factorized),
and one zero reserved byte. It continues with little-endian u32 hidden size,
u32 context length, u64 initialization seed, u32 pack count, then that many
six-byte descriptors (u16 pack ID, u32 local-token count) in strictly ascending
pack-ID order. A little-endian u64 parameter count follows, then exactly that
many little-endian IEEE-754 f32 parameters.

For a flat model, the only descriptor is pack ID 0; its local IDs are the flat
vocabulary. For a factorized model, every descriptor is an independent local
namespace. The byte fallback is represented by its ordinary descriptor and is
not flattened into the pack output head. The parameter vector is ordered:

1. input embedding rows (flat ID order, or pack-ID then local-ID order);
2. positional embeddings;
3. row-major recurrent matrix and recurrent bias;
4. flat output weights and biases; or, for a factorized model, pack output
   weights and biases followed by all local output weights and biases in
   pack-ID/local-ID order.

The model reader and writer enforce a 64 MiB file limit, hidden size 2–1,024,
context length 1–4,096, at most 1,024 packs, no more than 1,000,000 local rows
per pack or in total, and at most 16,777,216 parameters. The reader rejects
unknown versions or model kinds, nonzero reserved fields, unsorted or duplicate
pack IDs, empty or oversized vocabularies, a flat descriptor other than pack
0, inconsistent parameter counts or byte lengths, non-finite weights, and
trailing bytes. Model format version 1 stores parameters only; Adam moments and
training progress are not serialized. This is an experimental M3 format, not a
stable public model checkpoint contract.

### CPU baseline size and prompt validation (pre-M5 fix)

The existing parameter-v1 encoding is unchanged. Its complete byte size is
`40 + 6 * pack_count + 4 * parameter_count`: the fixed 40 bytes include magic,
version, kind/reserved, dimensions, seed, pack count and parameter count; every
pack declaration has a u16 ID and u32 row count; every parameter is f32.
Flat models have one declaration too. All dynamic multiplications and additions
are checked. Constructor, loader and writer use one canonical calculation and
reject a complete size above 67,108,864 bytes (64 MiB). Construction checks this
before weights or Adam moments are allocated. The independent parameter cap
still applies, but is not itself sufficient to guarantee a serializable model.

Greedy generation rejects an empty prompt, overflowing prompt-plus-continuation
length and a returned length above 4,096 IDs. It then validates every supplied
prompt ID using the same pack/local lookup as inference, before copying or
truncating it. Zero-continuation requests validate IDs too. Valid long prompts
still use only the trailing context for prediction. This changes validation,
not parameter encoding, tokenization, valid-prompt generation or model training.
The fixes, regressions, archived pre-fix evidence and CPU freeze verification
are recorded in [PRE_GPU_CODE_REVIEW.md](PRE_GPU_CODE_REVIEW.md).

## M4 model-side mapping version 1

Tokenizer v1/v2/v3 and M3 parameter version 1 are unchanged. A separate mapping
file is required to retain B/C address semantics without altering historic
model/tokenizer bytes. Its eight magic bytes are hex 50 54 4d 41 50 34 00 01
(PTMAP4, NUL, version 1), followed by little-endian u32 row count, then row-count
records (u16 pack, u32 local), in original global ID order. Counts must be
1..=1000000, <=1024 distinct packs, IDs unique and local domains contiguous
from zero; exact length is 12+6*rows, no trailing bytes. Maximum is 6000012 bytes.
B records original M1 global to synthetic addresses; C records canonical M2
global to original M2 addresses. Full maps are regenerated from retained
tokenizer artifacts before use, not trusted as reinterpretations of other artifacts.
Parameter artifacts contain the actual permuted B embedding weights; mapping
and tokenizer files must accompany them for raw-text use. No Adam resume is added.

## M5 experimental staging and checkpoints

Tokenizer v2/v3, CPU PTLM and M4 mapping encodings remain frozen. M5's separate
workspace owns a staging sequence, not a new tokenizer format: eight-byte magic
`PTM5SEQ` plus byte `01`, then little-endian u64 token count N, then N pairs of
little-endian u32 canonical global model ID and u32 represented raw-byte length.
Complete size is exactly 16+8*N, checked for overflow/truncation. IDs must be below
512 and byte lengths positive. Empty encoding is allowed; scoring requires at
least two tokens and a positive batch. Artifact-derived lengths must sum to the
original raw bytes during CPU preparation. Frozen raw/tokenizer/mapping/sequence
hashes bind staging files to their provenance. Checkpoints use standard Candle
FP32 safetensors, externally bound to the frozen M5 config/source hash. There are
two checkpoint kinds. The preflight runner (`runner.rs`) writes weights-only files
with exactly one tensor per model variable; `Transformer::load` and the CPU
`recover_weights` example read this kind. The extended/pilot runner writes
resumable checkpoints through `ResumableAdamW::save_checkpoint` (`resume.rs`):
3N tensors named `model.*`, `adamw.m.*` and `adamw.v.*`, plus JSON metadata in
the safetensors header (format, model config, input identity, optimizer/training
step, sample cursor, RNG state, schedule and a tensor-state SHA-256).
`ResumableAdamW::load_checkpoint` validates the full optimizer/RNG/cursor state,
while `Transformer::load` and `recover_weights` also accept 3N resumable
checkpoints for weight-only loading. See M5_GPU_TRANSFORMER.md and
experiments/m5-gpu/provenance/CPU_PREPARATION.md.

The M6
training image uses the separate `PKTRN002` magic and a SHA-256 trailer. Its
byte layout, compatibility checks, journal binding and publication protocol
are specified in [M6](docs/milestones/M6.md).
