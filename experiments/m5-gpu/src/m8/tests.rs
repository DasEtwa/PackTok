use super::*;
use packtok_train::{BpeTrainingConfig, train_bpe_incremental};
use std::{
    fs::{self, OpenOptions},
    io::{SeekFrom, Write},
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("packtok-m8-{}-{ns}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn mapping_and_virtual_ids_are_strict_and_binary_safe() {
    let bytes = (0u8..=255).cycle().take(1024).collect::<Vec<_>>();
    let artifact = train_bpe_incremental(&bytes, BpeTrainingConfig::default()).unwrap();
    let restored = Artifact::from_bytes(&artifact.to_bytes().unwrap()).unwrap();
    let left = Tokenizer::new(artifact).unwrap();
    let right = Tokenizer::new(restored).unwrap();
    assert_eq!(left.mapping_bytes(), right.mapping_bytes());
    let ids = left.encode(&bytes).unwrap();
    let mut tagged = vec![left.bos()];
    tagged.extend(&ids);
    tagged.push(left.eos());
    assert_eq!(left.decode(&ids).unwrap(), bytes);
    assert_eq!(right.decode_text(&tagged).unwrap(), bytes);
    assert!(left.encode(b"").unwrap().is_empty());
    assert_eq!(left.decode(&[]).unwrap(), b"");
    assert!(left.decode(&tagged).is_err());
    assert!(left.decode_text(&[left.vocab_size() as u32]).is_err());
    assert_eq!(
        ids.iter()
            .map(|&id| left.token_bytes(id).unwrap())
            .sum::<usize>(),
        bytes.len()
    );
    assert_eq!(left.token_bytes(left.pad()).unwrap(), 0);
}

#[test]
fn windows_cross_blocks_and_shuffles_preserve_order_and_overlap() {
    let dir = Scratch::new();
    let path = dir.0.join("train.m8");
    let ids: Vec<u32> = (0..343).collect();
    let mut writer = Writer::create(&path, Codec::Zstd, 64).unwrap();
    for chunk in ids.chunks(17) {
        writer.extend(chunk).unwrap();
    }
    assert_eq!(writer.finish().unwrap(), 343);
    let mut stream = Reader::open(&path, 31, 512, 1).unwrap();
    let windows = [10, 2, 0, 3, 2];
    let wanted: Vec<_> = windows
        .iter()
        .flat_map(|&i| &ids[i * 31..=i * 31 + 31])
        .copied()
        .collect();
    assert_eq!(
        stream.read_batch(&windows.map(|i| i as u64)).unwrap(),
        wanted
    );
    assert_eq!(stream.cache_stats().block_reads, 4);
    let cache_hits = stream.cache_stats().cache_hits;
    assert_eq!(stream.read_tokens(341, 2).unwrap(), [341, 342]);
    assert_eq!(stream.cache_stats().cache_hits, cache_hits + 1);
    assert_eq!(stream.read_tokens(0, 1).unwrap(), [0]);
    assert_eq!(stream.cache_stats().block_reads, 5);
    assert!(stream.read_batch(&[u64::MAX]).is_err());
    assert!(stream.read_tokens(342, 2).is_err());
    assert_eq!(stream.windows(), 11);
}

#[test]
fn corruption_bad_extent_and_vocabulary_fail_closed() {
    let dir = Scratch::new();
    let path = dir.0.join("train.m8");
    let mut writer = Writer::create(&path, Codec::Zstd, 64).unwrap();
    writer.extend(&[7; 140]).unwrap();
    writer.finish().unwrap();
    assert!(Reader::open(&path, 32, 7, 1).unwrap().verify().is_err());
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.seek(SeekFrom::Start(36)).unwrap();
    // Corrupt the magic of the first Zstandard frame without changing its declared extent.
    file.write_all(&[0; 4]).unwrap();
    assert!(Reader::open(&path, 32, 8, 1).unwrap().verify().is_err());
    let len = file.metadata().unwrap().len();
    file.set_len(len - 1).unwrap();
    assert!(Reader::open(&path, 32, 8, 1).is_err());
}
