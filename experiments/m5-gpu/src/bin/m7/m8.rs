use crate::{
    corpus, source,
    tokens::{encoding_slice, sample},
};
use packtok_m5::{
    Result, hash,
    m8::{
        ARTIFACT_NAME, Codec, Dataset, Language, MANIFEST_NAME, MAPPING_NAME, MAX_BLOCK_TOKENS,
        MAX_CONTEXT, MIN_BLOCK_TOKENS, Manifest, Reader, SPECIAL_COUNT, Split, Stream, Tokenizer,
        Writer,
    },
    model::Rng,
    write_new,
};
use packtok_train::{BpeTrainingConfig, train_bpe_incremental};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path, time::Instant};

pub(super) struct Config {
    pub context: usize,
    pub vocab: usize,
    pub sample_bytes: usize,
    pub block_tokens: usize,
    pub max_split_bytes: Option<u64>,
}

impl Config {
    fn validate(&self) -> Result<()> {
        if !(1..=MAX_CONTEXT).contains(&self.context)
            || !(256 + SPECIAL_COUNT..=usize::from(u16::MAX) + 1).contains(&self.vocab)
            || !(MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&self.block_tokens)
            || self.max_split_bytes == Some(0)
        {
            return Err("invalid M8 preparation dimensions or limit".into());
        }
        Ok(())
    }
}

pub(super) fn prepare(dataset: &Path, out: &Path, config: Config) -> Result<()> {
    config.validate()?;
    let corpus_meta = corpus::verify(dataset)?;
    let (dataset_bytes, dataset_sha256) = source::digest(&dataset.join(corpus::MANIFEST))?;
    let catalog = source::load(&dataset.join("sources.json"))?;
    let langs: BTreeMap<String, (source::Split, String)> = catalog
        .sources
        .into_iter()
        .map(|s| (s.id, (s.split, s.language)))
        .collect();

    let started = Instant::now();
    let bytes = sample(dataset, &corpus_meta, config.sample_bytes, true)?;
    let sample_seconds = started.elapsed().as_secs_f64();
    let sample_sha256 = hash(&bytes);
    let sample_bytes = bytes.len();
    let started = Instant::now();
    let artifact = train_bpe_incremental(
        &bytes,
        BpeTrainingConfig {
            target_vocab_size: u32::try_from(config.vocab - SPECIAL_COUNT)?,
            max_merges: u32::try_from(config.vocab - SPECIAL_COUNT - 256)?,
            min_pair_frequency: 2,
        },
    )?;
    let fit_seconds = started.elapsed().as_secs_f64();
    drop(bytes);
    let artifact_bytes = artifact.to_bytes()?;
    let tokenizer = Tokenizer::new(artifact)?;
    let mapping = tokenizer.mapping_bytes();

    let pending = corpus::stage(out)?;
    write_new(&pending.join(ARTIFACT_NAME), &artifact_bytes)?;
    write_new(&pending.join(MAPPING_NAME), &mapping)?;

    struct Encode<'a> {
        dataset: &'a Path,
        pending: &'a Path,
        corpus_meta: &'a corpus::Manifest,
        langs: &'a BTreeMap<String, (source::Split, String)>,
        tokenizer: &'a Tokenizer,
        config: &'a Config,
    }
    impl Encode<'_> {
        fn split(&self, split: source::Split) -> Result<Stream> {
            let path = self.pending.join(format!("{}.m8", split.name()));
            let mut writer = Writer::create(&path, Codec::Zstd, self.config.block_tokens)?;
            let mut languages = BTreeMap::<String, Language>::new();
            let n_languages = self
                .langs
                .values()
                .filter_map(|(source_split, language)| (*source_split == split).then_some(language))
                .collect::<std::collections::BTreeSet<_>>()
                .len();
            let language_cap = self
                .config
                .max_split_bytes
                .map(|cap| cap / n_languages.max(1) as u64);
            let mut raw_bytes = 0u64;
            let mut source_bytes = 0u64;
            for shard in self.corpus_meta.shards.iter().filter(|s| s.split == split) {
                source_bytes = source_bytes
                    .checked_add(shard.text_bytes)
                    .ok_or("M8 corpus byte count overflow")?;
                corpus::walk_checked(self.dataset, shard, |doc| {
                    let size = doc.text.len() as u64;
                    let next = raw_bytes
                        .checked_add(size)
                        .ok_or("M8 raw byte count overflow")?;
                    let (_, language) = self
                        .langs
                        .get(&doc.source)
                        .ok_or("missing source language")?;
                    let stats = languages.entry(language.clone()).or_default();
                    if language_cap.is_some_and(|limit| {
                        stats.raw_bytes.checked_add(size).is_none_or(|n| n > limit)
                    }) {
                        return Ok(());
                    }
                    stats.documents += 1;
                    stats.raw_bytes += size;
                    raw_bytes = next;
                    let mut rest = doc.text.as_str();
                    writer.extend(&[self.tokenizer.bos()])?;
                    while !rest.is_empty() {
                        let width = encoding_slice(rest);
                        let text = &rest.as_bytes()[..width];
                        let ids = self.tokenizer.encode(text)?;
                        if self.tokenizer.decode(&ids)? != text {
                            return Err("M8 byte-exact encoding mismatch".into());
                        }
                        stats.lexical_tokens += ids.len() as u64;
                        writer.extend(&ids)?;
                        rest = &rest[width..];
                    }
                    writer.extend(&[self.tokenizer.eos()])?;
                    Ok(())
                })?;
            }
            if self.config.max_split_bytes.is_none() && raw_bytes != source_bytes {
                return Err("M8 encoded split disagrees with source bytes".into());
            }
            let tokens = writer.finish()?;
            if tokens <= self.config.context as u64 {
                return Err(format!(
                    "M8 {} has no complete context+1 training window",
                    split.name()
                )
                .into());
            }
            let (encoded_bytes, sha256) = source::digest(&path)?;
            Ok(Stream {
                sha256,
                encoded_bytes,
                tokens,
                raw_bytes,
                languages,
            })
        }
    }

    let encode = Encode {
        dataset,
        pending: &pending,
        corpus_meta: &corpus_meta,
        langs: &langs,
        tokenizer: &tokenizer,
        config: &config,
    };
    let started = Instant::now();
    let manifest = Manifest {
        version: 1,
        dataset_sha256: dataset_sha256.clone(),
        artifact_sha256: hash(&artifact_bytes),
        mapping_sha256: hash(&mapping),
        sample_sha256,
        sample_bytes,
        requested_vocab: config.vocab,
        context: config.context,
        block_tokens: config.block_tokens,
        codec: Codec::Zstd,
        max_split_bytes: config.max_split_bytes,
        train: encode.split(source::Split::Train)?,
        validation: encode.split(source::Split::Validation)?,
        test: encode.split(source::Split::Test)?,
    };
    let encode_seconds = started.elapsed().as_secs_f64();
    corpus::write_json(&pending.join(MANIFEST_NAME), &manifest)?;
    if source::digest(&dataset.join(corpus::MANIFEST))? != (dataset_bytes, dataset_sha256) {
        return Err("M8 source manifest changed during preparation".into());
    }
    let started = Instant::now();
    verify(&pending)?;
    let verify_seconds = started.elapsed().as_secs_f64();
    corpus::publish(&pending, out)?;
    println!(
        "{}",
        serde_json::json!({
            "sample_bytes": sample_bytes,
            "requested_vocab": config.vocab,
            "actual_vocab": tokenizer.vocab_size(),
            "sample_seconds": sample_seconds,
            "fit_seconds": fit_seconds,
            "encode_seconds": encode_seconds,
            "verify_seconds": verify_seconds
        })
    );
    Ok(())
}

pub(super) fn verify(input: &Path) -> Result<()> {
    let dataset = Dataset::open(input)?;
    for split in Split::ALL {
        let mut reader = dataset.reader(split, 1)?;
        reader.verify()?;
    }
    Ok(())
}

pub(super) fn bench(
    input: &Path,
    raw: &Path,
    batch: usize,
    iterations: usize,
    cache: usize,
    alternate_context: Option<usize>,
) -> Result<()> {
    let dataset = Dataset::open(input)?;
    let context = alternate_context.unwrap_or(dataset.manifest.context);
    if !(1..=MAX_CONTEXT).contains(&context)
        || batch == 0
        || batch.checked_mul(context + 1).is_none_or(|n| n > 1 << 22)
        || !(1..=100_000).contains(&iterations)
    {
        return Err("invalid benchmark limits".into());
    }
    // Build an independent raw u16 control from the same verified token sequence.
    let mut reader = dataset.reader(Split::Train, cache)?.with_context(context)?;
    let mut writer = Writer::create(raw, Codec::Raw, reader.block_tokens())?;
    for start in (0..reader.tokens()).step_by(reader.block_tokens()) {
        let count = (reader.tokens() - start).min(reader.block_tokens() as u64) as usize;
        writer.extend(&reader.read_tokens(start, count)?)?;
    }
    if writer.finish()? != reader.tokens() {
        return Err("raw benchmark token count disagreement".into());
    }
    let n = reader.windows();
    if n == 0 {
        return Err("empty benchmark windows".into());
    }
    let mut lines = Vec::new();
    for shuffled in [false, true] {
        let mut a = dataset.reader(Split::Train, cache)?.with_context(context)?;
        let mut b = Reader::open(raw, context, dataset.tokenizer.vocab_size(), cache)?;
        let mut rng = Rng::new(19);
        let mut cursor = 0;
        let mut compressed = std::time::Duration::ZERO;
        let mut uncompressed = std::time::Duration::ZERO;
        let mut result = Sha256::new();
        for i in 0..iterations {
            let indices: Vec<_> = (0..batch)
                .map(|_| {
                    if shuffled {
                        (rng.next_u64() - 1) % n
                    } else {
                        let index = cursor;
                        cursor = (cursor + 1) % n;
                        index
                    }
                })
                .collect();
            let timed = |reader: &mut Reader, duration: &mut std::time::Duration| {
                let started = Instant::now();
                let read = reader.read_batch(&indices);
                *duration += started.elapsed();
                read
            };
            let (x, y) = if i % 2 == 0 {
                let x = timed(&mut a, &mut compressed)?;
                let y = timed(&mut b, &mut uncompressed)?;
                (x, y)
            } else {
                let y = timed(&mut b, &mut uncompressed)?;
                let x = timed(&mut a, &mut compressed)?;
                (x, y)
            };
            if x != y {
                return Err("M8 batch benchmark byte-for-byte mismatch".into());
            }
            for value in x {
                result.update(value.to_le_bytes());
            }
        }
        let words = batch as f64 * iterations as f64 * context as f64;
        lines.push(serde_json::json!({
            "shuffled": shuffled,
            "digest": format!("{:x}", result.finalize()),
            "compressed_seconds": compressed.as_secs_f64(),
            "raw_seconds": uncompressed.as_secs_f64(),
            "compressed_targets_per_second": words / compressed.as_secs_f64(),
            "raw_targets_per_second": words / uncompressed.as_secs_f64(),
            "compressed_block_reads": a.cache_stats().block_reads,
            "raw_block_reads": b.cache_stats().block_reads,
            "cache_hits": a.cache_stats().cache_hits
        }));
    }
    println!(
        "{}",
        serde_json::json!({
            "dataset_sha256": dataset.manifest.dataset_sha256,
            "manifest_sha256": dataset.manifest_sha256(),
            "batch_windows": batch,
            "batch_iterations": iterations,
            "cache_blocks": cache,
            "context": context,
            "compressed_bytes": dataset.manifest.train.encoded_bytes,
            "raw_bytes": std::fs::metadata(raw)?.len(),
            "results": lines
        })
    );
    Ok(())
}
