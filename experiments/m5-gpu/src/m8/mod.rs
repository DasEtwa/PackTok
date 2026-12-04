//! Versioned tokenizer artifacts and indexed corpus input.
use crate::{Result, hash};
use packtok_core::TokenId;
use packtok_format::{Artifact, FLAT_BPE_PACK_ID, FlatBpeModel};
use packtok_model::{IdMapping, PackVocabulary};
use packtok_tokenizer::{BpeTokenizer, Tokenizer as _};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek},
    path::{Path, PathBuf},
};

mod stream;
pub use stream::{CacheStats, Codec, Reader, Writer};
pub use stream::{MAX_BLOCK_TOKENS, MIN_BLOCK_TOKENS};

pub const MANIFEST_NAME: &str = "m8.json";
pub const ARTIFACT_NAME: &str = "tokenizer.packtok";
pub const MAPPING_NAME: &str = "tokenizer.mapping";
pub const SPECIAL_COUNT: usize = 3;
const MAPPING_MAGIC: &[u8; 8] = b"PTM8MAP1";
const MAX_MANIFEST_BYTES: u64 = 1 << 20;
const MAX_TOKENIZER_BYTES: u64 = 64 << 20;
pub const MAX_CONTEXT: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Validation,
    Test,
}

impl Split {
    pub const ALL: [Self; 3] = [Self::Train, Self::Validation, Self::Test];

    pub fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

pub struct Tokenizer {
    artifact: Artifact,
    engine: BpeTokenizer,
    mapping: IdMapping,
    vocab_size: usize,
}

impl Tokenizer {
    /// V1 uses the canonical Flat BPE control. Virtual tags extend its mapped IDs.
    pub fn new(artifact: Artifact) -> Result<Self> {
        let flat = artifact
            .flat_bpe()
            .ok_or("M8 requires a Flat BPE artifact")?;
        let vocab_size = usize::try_from(flat.vocabulary_size())? + SPECIAL_COUNT;
        if vocab_size > usize::from(u16::MAX) + 1 {
            return Err("M8 vocabulary exceeds the u16 token format".into());
        }
        let mapping = IdMapping::flatten(vec![PackVocabulary {
            pack_id: FLAT_BPE_PACK_ID,
            token_count: flat.vocabulary_size(),
        }])?;
        Ok(Self {
            engine: BpeTokenizer::from_artifact(&artifact)?,
            artifact,
            mapping,
            vocab_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn bos(&self) -> u32 {
        (self.vocab_size - SPECIAL_COUNT) as u32
    }

    pub fn eos(&self) -> u32 {
        self.bos() + 1
    }

    pub fn pad(&self) -> u32 {
        self.bos() + 2
    }

    pub fn mapping_bytes(&self) -> Vec<u8> {
        let mut bytes = MAPPING_MAGIC.to_vec();
        for special in [self.bos(), self.eos(), self.pad()] {
            bytes.extend_from_slice(&special.to_le_bytes());
        }
        bytes.extend(self.mapping.to_bytes());
        bytes
    }

    pub fn encode(&self, input: &[u8]) -> Result<Vec<u32>> {
        self.engine
            .encode_bytes(input)?
            .into_iter()
            .map(|id| self.mapping.to_global(id).map_err(Into::into))
            .collect()
    }

    /// Decode raw tokenizer IDs. Virtual BOS/EOS/PAD are explicitly rejected.
    pub fn decode(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let local = ids
            .iter()
            .map(|&id| self.mapping.to_packed(id))
            .collect::<std::result::Result<Vec<TokenId>, _>>()?;
        Ok(self.engine.decode_bytes(&local)?)
    }

    /// Decode model output and explicitly omit virtual tags. Reject all unknown IDs.
    pub fn decode_text(&self, ids: &[u32]) -> Result<Vec<u8>> {
        let local = ids
            .iter()
            .filter(|&&id| id != self.bos() && id != self.eos() && id != self.pad())
            .map(|&id| self.mapping.to_packed(id))
            .collect::<std::result::Result<Vec<TokenId>, _>>()?;
        Ok(self.engine.decode_bytes(&local)?)
    }

    pub fn token_bytes(&self, id: u32) -> Result<usize> {
        if [self.bos(), self.eos(), self.pad()].contains(&id) {
            return Ok(0);
        }
        let token = self.mapping.to_packed(id)?;
        self.artifact
            .flat_bpe()
            .and_then(|model: &FlatBpeModel| model.byte_length(token.local))
            .ok_or_else(|| "unknown token byte length".into())
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Language {
    pub documents: u64,
    pub raw_bytes: u64,
    pub lexical_tokens: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stream {
    pub sha256: String,
    pub encoded_bytes: u64,
    /// Includes the two virtual document tags.
    pub tokens: u64,
    pub raw_bytes: u64,
    pub languages: BTreeMap<String, Language>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub version: u32,
    pub dataset_sha256: String,
    pub artifact_sha256: String,
    pub mapping_sha256: String,
    pub sample_sha256: String,
    pub sample_bytes: usize,
    pub requested_vocab: usize,
    pub context: usize,
    pub block_tokens: usize,
    pub codec: Codec,
    pub max_split_bytes: Option<u64>,
    pub train: Stream,
    pub validation: Stream,
    pub test: Stream,
}

impl Manifest {
    pub fn stream(&self, split: Split) -> &Stream {
        match split {
            Split::Train => &self.train,
            Split::Validation => &self.validation,
            Split::Test => &self.test,
        }
    }
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(limit + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err("oversized M8 metadata or tokenizer artifact".into());
    }
    Ok(bytes)
}

pub fn digest_file(path: &Path) -> Result<(u64, String)> {
    digest_reader(&mut File::open(path)?)
}

fn digest_reader(file: &mut File) -> Result<(u64, String)> {
    file.rewind()?;
    let mut digest = Sha256::new();
    let bytes = std::io::copy(file, &mut digest)?;
    file.rewind()?;
    Ok((bytes, format!("{:x}", digest.finalize())))
}

pub struct Dataset {
    pub manifest: Manifest,
    pub tokenizer: Tokenizer,
    root: PathBuf,
    manifest_sha256: String,
}

impl Dataset {
    pub fn open(root: &Path) -> Result<Self> {
        let bytes = read_bounded(&root.join(MANIFEST_NAME), MAX_MANIFEST_BYTES)?;
        let manifest: Manifest = serde_json::from_slice(&bytes)?;
        if manifest.version != 1
            || !(1..=MAX_CONTEXT).contains(&manifest.context)
            || !(MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&manifest.block_tokens)
            || !(256 + SPECIAL_COUNT..=usize::from(u16::MAX) + 1)
                .contains(&manifest.requested_vocab)
            || manifest.sample_bytes == 0
        {
            return Err("unsupported M8 dataset dimensions or version".into());
        }
        for digest in [
            &manifest.dataset_sha256,
            &manifest.artifact_sha256,
            &manifest.mapping_sha256,
            &manifest.sample_sha256,
        ] {
            if !valid_sha256(digest) {
                return Err("invalid M8 provenance digest".into());
            }
        }
        for split in Split::ALL {
            let data = manifest.stream(split);
            let (bytes, tokens) = data
                .languages
                .values()
                .try_fold((0_u64, 0_u64), |(bytes, tokens), stats| {
                    Some((
                        bytes.checked_add(stats.raw_bytes)?,
                        tokens
                            .checked_add(stats.lexical_tokens)?
                            .checked_add(stats.documents.checked_mul(2)?)?,
                    ))
                })
                .ok_or("M8 language counters overflow")?;
            if !valid_sha256(&data.sha256)
                || data.encoded_bytes == 0
                || (data.raw_bytes, data.tokens) != (bytes, tokens)
                || manifest.max_split_bytes.is_some_and(|limit| bytes > limit)
            {
                return Err("invalid M8 stream counters".into());
            }
        }
        let data = read_bounded(&root.join(ARTIFACT_NAME), MAX_TOKENIZER_BYTES)?;
        let mapping = read_bounded(&root.join(MAPPING_NAME), MAX_TOKENIZER_BYTES)?;
        let tokenizer = Tokenizer::new(Artifact::from_bytes(&data)?)?;
        if hash(&data) != manifest.artifact_sha256
            || hash(&mapping) != manifest.mapping_sha256
            || mapping != tokenizer.mapping_bytes()
            || tokenizer.vocab_size() > manifest.requested_vocab
        {
            return Err("M8 tokenizer or mapping identity mismatch".into());
        }
        Ok(Self {
            manifest,
            tokenizer,
            root: root.to_path_buf(),
            manifest_sha256: hash(&bytes),
        })
    }

    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn reader(&self, split: Split, cache_blocks: usize) -> Result<Reader> {
        let meta = self.manifest.stream(split);
        let file = self.root.join(format!("{}.m8", split.name()));
        let mut file = File::open(file)?;
        if digest_reader(&mut file)? != (meta.encoded_bytes, meta.sha256.clone()) {
            return Err("M8 stream length or integrity mismatch".into());
        }
        let reader = Reader::from_file(
            file,
            self.manifest.context,
            self.tokenizer.vocab_size(),
            cache_blocks,
        )?;
        if reader.tokens() != meta.tokens
            || reader.block_tokens() != self.manifest.block_tokens
            || reader.codec() != self.manifest.codec
        {
            return Err("M8 stream header disagrees with manifest".into());
        }
        Ok(reader)
    }
}

fn valid_sha256(digest: &str) -> bool {
    digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit())
}

#[cfg(test)]
mod tests;
