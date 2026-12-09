use super::MAX_CONTEXT;
use crate::Result;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    fs::{File, OpenOptions},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

const MAGIC: &[u8; 8] = b"PTM8Z001";
const HEADER: u64 = 32;
pub const MIN_BLOCK_TOKENS: usize = 64;
pub const MAX_BLOCK_TOKENS: usize = 1 << 18;
const MAX_CACHE_BLOCKS: usize = 128;
const MAX_BATCH_TOKENS: usize = 1 << 22;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codec {
    Raw,
    Zstd,
}

impl Codec {
    fn flag(self) -> u32 {
        match self {
            Self::Raw => 0,
            Self::Zstd => 1,
        }
    }
}

fn read<const N: usize>(read: &mut impl Read) -> Result<[u8; N]> {
    let mut data = [0; N];
    read.read_exact(&mut data)?;
    Ok(data)
}

/// Immutable token stream assembled from independent blocks.
pub struct Writer {
    path: PathBuf,
    output: BufWriter<File>,
    block_tokens: usize,
    tokens: u64,
    pending: Vec<u8>,
    codec: Codec,
    compressor: Option<zstd::bulk::Compressor<'static>>,
}

impl Writer {
    pub fn create(path: &Path, codec: Codec, block_tokens: usize) -> Result<Self> {
        check_block_tokens(block_tokens)?;
        let mut output =
            BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
        output.write_all(MAGIC)?;
        output.write_all(&codec.flag().to_le_bytes())?;
        output.write_all(&(block_tokens as u32).to_le_bytes())?;
        output.write_all(&[0; 16])?;
        let compressor = if codec == Codec::Zstd {
            let mut compressor = zstd::bulk::Compressor::new(3)?;
            compressor.set_parameter(zstd::zstd_safe::CParameter::ChecksumFlag(true))?;
            Some(compressor)
        } else {
            None
        };
        Ok(Self {
            path: path.to_path_buf(),
            output,
            block_tokens,
            tokens: 0,
            pending: Vec::with_capacity(block_tokens * 2),
            codec,
            compressor,
        })
    }

    pub fn extend(&mut self, tokens: &[u32]) -> Result<()> {
        for &token in tokens {
            self.pending
                .extend_from_slice(&u16::try_from(token)?.to_le_bytes());
            if self.pending.len() == self.block_tokens * 2 {
                self.block()?;
            }
        }
        Ok(())
    }

    fn block(&mut self) -> Result<()> {
        let compressed;
        let bytes = if let Some(codec) = &mut self.compressor {
            compressed = codec.compress(&self.pending)?;
            compressed.as_slice()
        } else {
            &self.pending
        };
        self.output
            .write_all(&u32::try_from(bytes.len())?.to_le_bytes())?;
        self.output.write_all(bytes)?;
        self.tokens = self
            .tokens
            .checked_add((self.pending.len() / 2) as u64)
            .ok_or("M8 token count overflow")?;
        self.pending.clear();
        Ok(())
    }

    /// The caller publishes its directory only after all streams and manifests verify.
    pub fn finish(mut self) -> Result<u64> {
        if !self.pending.is_empty() {
            self.block()?;
        }
        self.output.flush()?;
        let footer = self.output.stream_position()?;
        let mut scan = File::open(&self.path)?;
        let blocks = self.tokens.div_ceil(self.block_tokens as u64);
        let mut cursor = HEADER;
        // Keep the footer on disk on both write and read. No full seek index is allocated.
        for block in 0..blocks {
            scan.seek(SeekFrom::Start(cursor))?;
            let size = u64::from(u32::from_le_bytes(read(&mut scan)?));
            check_payload(
                self.codec,
                size,
                decoded_len(self.tokens, self.block_tokens, block),
            )?;
            self.output.write_all(&cursor.to_le_bytes())?;
            cursor = cursor.checked_add(4 + size).ok_or("M8 block overflow")?;
        }
        if cursor != footer {
            return Err("M8 index assembly disagreement".into());
        }
        self.output.seek(SeekFrom::Start(16))?;
        self.output.write_all(&self.tokens.to_le_bytes())?;
        self.output.write_all(&footer.to_le_bytes())?;
        self.output.flush()?;
        self.output.get_ref().sync_all()?;
        Ok(self.tokens)
    }
}

fn check_block_tokens(block: usize) -> Result<()> {
    if !(MIN_BLOCK_TOKENS..=MAX_BLOCK_TOKENS).contains(&block) {
        return Err("invalid M8 block token count".into());
    }
    Ok(())
}

fn decoded_len(tokens: u64, block_tokens: usize, block: u64) -> usize {
    (tokens - block * block_tokens as u64).min(block_tokens as u64) as usize * 2
}

fn check_payload(codec: Codec, size: u64, expected: usize) -> Result<()> {
    let valid = match codec {
        Codec::Raw => size == expected as u64,
        Codec::Zstd => (1..=zstd::zstd_safe::compress_bound(expected) as u64).contains(&size),
    };
    if !valid {
        return Err("invalid M8 block payload length".into());
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub block_reads: u64,
    pub cache_hits: u64,
}

pub struct Reader {
    file: File,
    codec: Codec,
    context: usize,
    vocabulary: usize,
    tokens: u64,
    block_tokens: usize,
    footer: u64,
    cache_blocks: usize,
    cache: VecDeque<(u64, Vec<u16>)>,
    decompressor: Option<zstd::bulk::Decompressor<'static>>,
    stats: CacheStats,
}

impl Reader {
    pub fn open(
        path: &Path,
        context: usize,
        vocabulary: usize,
        cache_blocks: usize,
    ) -> Result<Self> {
        Self::from_file(File::open(path)?, context, vocabulary, cache_blocks)
    }

    pub(super) fn from_file(
        mut file: File,
        context: usize,
        vocabulary: usize,
        cache_blocks: usize,
    ) -> Result<Self> {
        if !(1..=MAX_CONTEXT).contains(&context)
            || !(1..=usize::from(u16::MAX) + 1).contains(&vocabulary)
            || !(1..=MAX_CACHE_BLOCKS).contains(&cache_blocks)
        {
            return Err("M8 reader dimensions or cache budget".into());
        }
        if &read::<8>(&mut file)? != MAGIC {
            return Err("unknown M8 stream format".into());
        }
        let codec = match u32::from_le_bytes(read(&mut file)?) {
            0 => Codec::Raw,
            1 => Codec::Zstd,
            _ => return Err("unknown M8 codec".into()),
        };
        let block_tokens = u32::from_le_bytes(read(&mut file)?) as usize;
        check_block_tokens(block_tokens)?;
        let tokens = u64::from_le_bytes(read(&mut file)?);
        let footer = u64::from_le_bytes(read(&mut file)?);
        let len = file.metadata()?.len();
        let blocks = tokens.div_ceil(block_tokens as u64);
        if footer < HEADER
            || footer > len
            || blocks.checked_mul(8).and_then(|n| footer.checked_add(n)) != Some(len)
        {
            return Err("invalid M8 seek index size".into());
        }
        let mut reader = Self {
            file,
            codec,
            context,
            vocabulary,
            tokens,
            block_tokens,
            footer,
            cache_blocks,
            cache: VecDeque::new(),
            decompressor: if codec == Codec::Zstd {
                Some(zstd::bulk::Decompressor::new()?)
            } else {
                None
            },
            stats: CacheStats::default(),
        };
        let mut expected_offset = HEADER;
        for block in 0..blocks {
            let (offset, size) = reader.extent(block)?;
            if offset != expected_offset {
                return Err("non-contiguous M8 seek index".into());
            }
            expected_offset = offset + 4 + size;
        }
        if expected_offset != footer {
            return Err("M8 seek index has unreferenced payload".into());
        }
        Ok(reader)
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    pub fn tokens(&self) -> u64 {
        self.tokens
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn windows(&self) -> u64 {
        self.tokens.saturating_sub(1) / self.context as u64
    }

    /// Re-window the same immutable tokens for storage benchmarks. A training
    /// integration should use the context bound to its verified manifest.
    pub fn with_context(mut self, context: usize) -> Result<Self> {
        if !(1..=MAX_CONTEXT).contains(&context) {
            return Err("M8 context outside supported range".into());
        }
        self.context = context;
        Ok(self)
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.stats
    }

    fn extent(&mut self, block: u64) -> Result<(u64, u64)> {
        if block >= self.tokens.div_ceil(self.block_tokens as u64) {
            return Err("M8 block index out of range".into());
        }
        self.file.seek(SeekFrom::Start(self.footer + block * 8))?;
        let offset = u64::from_le_bytes(read(&mut self.file)?);
        if offset < HEADER || offset.checked_add(4).is_none_or(|n| n > self.footer) {
            return Err("M8 offset outside block data".into());
        }
        self.file.seek(SeekFrom::Start(offset))?;
        let size = u64::from(u32::from_le_bytes(read(&mut self.file)?));
        check_payload(
            self.codec,
            size,
            decoded_len(self.tokens, self.block_tokens, block),
        )?;
        if offset.checked_add(4 + size).is_none_or(|n| n > self.footer) {
            return Err("M8 payload outside block data".into());
        }
        Ok((offset, size))
    }

    fn block(&mut self, block: u64) -> Result<&[u16]> {
        if let Some(pos) = self.cache.iter().position(|(key, _)| *key == block) {
            let cache = self.cache.remove(pos).unwrap();
            self.cache.push_front(cache);
            self.stats.cache_hits = self.stats.cache_hits.saturating_add(1);
            return Ok(&self.cache.front().unwrap().1);
        }
        let (_, size) = self.extent(block)?;
        let mut data = vec![0; usize::try_from(size)?];
        self.file.read_exact(&mut data)?;
        let wanted = decoded_len(self.tokens, self.block_tokens, block);
        let raw = if let Some(codec) = &mut self.decompressor {
            codec.decompress(&data, wanted)?
        } else {
            data
        };
        if raw.len() != wanted {
            return Err("M8 decoded block length mismatch".into());
        }
        let mut tokens = Vec::with_capacity(raw.len() / 2);
        for bytes in raw.as_chunks::<2>().0 {
            let token = u16::from_le_bytes(*bytes);
            if usize::from(token) >= self.vocabulary {
                return Err("M8 token outside the mapped vocabulary".into());
            }
            tokens.push(token);
        }
        self.stats.block_reads = self.stats.block_reads.saturating_add(1);
        if self.cache.len() == self.cache_blocks {
            self.cache.pop_back();
        }
        self.cache.push_front((block, tokens));
        Ok(&self.cache.front().unwrap().1)
    }

    /// Read and check every block, including the partial tail excluded from full windows.
    pub fn verify(&mut self) -> Result<()> {
        for block in 0..self.tokens.div_ceil(self.block_tokens as u64) {
            self.block(block)?;
        }
        Ok(())
    }

    pub fn read_tokens(&mut self, start: u64, count: usize) -> Result<Vec<u32>> {
        let end = start
            .checked_add(count as u64)
            .ok_or("M8 token extent overflow")?;
        if count > MAX_BATCH_TOKENS || end > self.tokens {
            return Err("M8 token extent or budget exceeded".into());
        }
        let mut out = Vec::with_capacity(count);
        let mut next = start;
        let width = self.block_tokens as u64;
        while next < end {
            let offset = (next % width) as usize;
            let n = (end - next).min(width - offset as u64) as usize;
            out.extend(
                self.block(next / width)?[offset..offset + n]
                    .iter()
                    .map(|&x| u32::from(x)),
            );
            next += n as u64;
        }
        Ok(out)
    }

    /// Returns rows of `context + 1` tokens in caller order. Sorting the block work
    /// allows one decompression per touched block even for shuffled, duplicated rows.
    pub fn read_batch(&mut self, indices: &[u64]) -> Result<Vec<u32>> {
        let row = self.context + 1;
        let size = indices
            .len()
            .checked_mul(row)
            .filter(|&n| n <= MAX_BATCH_TOKENS)
            .ok_or("M8 batch exceeds token budget")?;
        let mut work = Vec::new();
        let width = self.block_tokens as u64;
        for (batch, &index) in indices.iter().enumerate() {
            if index >= self.windows() {
                return Err("M8 window index out of range".into());
            }
            let mut pos = index * self.context as u64;
            let end = pos + row as u64;
            let mut destination = batch * row;
            while pos < end {
                let offset = pos % width;
                let n = (end - pos).min(width - offset);
                work.push((pos / width, offset as usize, n as usize, destination));
                pos += n;
                destination += n as usize;
            }
        }
        work.sort_unstable();
        let mut out = vec![0; size];
        for (block, offset, n, dest) in work {
            let data = self.block(block)?;
            for (out, &id) in out[dest..dest + n]
                .iter_mut()
                .zip(&data[offset..offset + n])
            {
                *out = u32::from(id);
            }
        }
        Ok(out)
    }
}
