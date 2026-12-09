use packtok_m5::Result;
use std::path::Path;

#[path = "m7/corpus.rs"]
mod corpus;
#[path = "m7/dedup.rs"]
mod dedup;
#[path = "m7/m8.rs"]
mod m8;
#[path = "m7/source.rs"]
mod source;
#[cfg(test)]
#[path = "m7/tests.rs"]
mod tests;
#[path = "m7/tokens.rs"]
mod tokens;
#[path = "m7/train.rs"]
mod train;

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["fetch", catalog, cache, id, budget] =>
            source::fetch(Path::new(catalog), Path::new(cache), id, budget.parse()?),
        ["build", catalog, cache, output] =>
            corpus::build(Path::new(catalog), Path::new(cache), Path::new(output), None),
        ["build", catalog, cache, output, "--temp-dir", scratch] =>
            corpus::build(Path::new(catalog), Path::new(cache), Path::new(output), Some(Path::new(scratch))),
        ["verify", dataset] => { corpus::verify(Path::new(dataset))?; Ok(()) }
        ["tokenize", dataset, output, sample_bytes] =>
            tokens::prepare(Path::new(dataset), Path::new(output), sample_bytes.parse()?),
        ["verify-tokens", dataset, tokenized] =>
            tokens::verify(Path::new(dataset), Path::new(tokenized)),
        ["prepare-m8", dataset, output, context, vocab, sample, block, options @ ..] => {
            let limit = match options {
                [] => None,
                ["--max-split-bytes", limit] => Some(limit.parse()?),
                _ => return Err("invalid prepare-m8 option".into()),
            };
            m8::prepare(Path::new(dataset), Path::new(output), m8::Config {
                context: context.parse()?,
                vocab: vocab.parse()?,
                sample_bytes: sample.parse()?,
                block_tokens: block.parse()?,
                max_split_bytes: limit,
            })
        }
        ["verify-m8", dataset] => m8::verify(Path::new(dataset)),
        ["bench-m8", dataset, raw_output, batch, iterations, cache, options @ ..] => {
            let context = match options {
                [] => None,
                ["--context", n] => Some(n.parse()?),
                _ => return Err("invalid bench-m8 option".into()),
            };
            m8::bench(Path::new(dataset), Path::new(raw_output), batch.parse()?, iterations.parse()?, cache.parse()?, context)
        }
        ["train-cpu", dataset, tokenized, run, variant, stop] =>
            train::run(Path::new(dataset), Path::new(tokenized), Path::new(run), variant, stop.parse()?, &candle_core::Device::Cpu),
        ["train-l4", dataset, tokenized, run, variant, stop, approval] => {
            if approval.is_empty() || std::env::var("PACKTOK_M7_GPU_APPROVAL").as_deref()!=Ok(*approval) {
                return Err("matching approved M7 L4 run reference is required".into());
            }
            if std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0") {
                return Err("FP32 probe requires NVIDIA_TF32_OVERRIDE=0 before CUDA initialization".into());
            }
            packtok_m5::runner::require_l4()?;
            train::run(Path::new(dataset), Path::new(tokenized), Path::new(run), variant, stop.parse()?, &packtok_m5::runner::cuda()?)
        }
        _ => Err("usage: packtok-m7 fetch CATALOG CACHE SOURCE_ID MAX_BYTES | build CATALOG CACHE NEW_DATASET [--temp-dir DIR] | verify DATASET | tokenize DATASET NEW_TOKENIZED TRAIN_SAMPLE_BYTES | verify-tokens DATASET TOKENIZED | prepare-m8 DATASET OUT CONTEXT VOCAB SAMPLE_BYTES BLOCK_TOKENS [--max-split-bytes N] | verify-m8 M8_DATASET | bench-m8 M8_DATASET NEW_RAW_FILE BATCH ITERATIONS CACHE_BLOCKS [--context N] | train-cpu DATASET TOKENIZED RUN A_OR_C STOP_STEP | train-l4 DATASET TOKENIZED RUN A_OR_C STOP_STEP APPROVAL".into())
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("M7: {error}");
        std::process::exit(1);
    }
}
