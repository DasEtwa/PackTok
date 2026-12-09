//! Streaming SHA-256 shared by the checkpoint codec and whole-file verification.

use std::io::{self, Write};

#[cfg(not(feature = "checkpoint-ring"))]
use sha2::{Digest, Sha256};

#[derive(Clone)]
pub struct CheckpointSha256 {
    #[cfg(not(feature = "checkpoint-ring"))]
    hash: Sha256,
    #[cfg(feature = "checkpoint-ring")]
    hash: ring::digest::Context,
}

impl Default for CheckpointSha256 {
    fn default() -> Self {
        Self {
            #[cfg(not(feature = "checkpoint-ring"))]
            hash: Sha256::new(),
            #[cfg(feature = "checkpoint-ring")]
            hash: ring::digest::Context::new(&ring::digest::SHA256),
        }
    }
}

impl CheckpointSha256 {
    #[must_use]
    pub fn digest(bytes: &[u8]) -> [u8; 32] {
        let mut hash = Self::default();
        hash.update(bytes);
        hash.finish()
    }

    pub fn update(&mut self, bytes: &[u8]) {
        self.hash.update(bytes);
    }

    #[must_use]
    pub fn finish(self) -> [u8; 32] {
        #[cfg(not(feature = "checkpoint-ring"))]
        {
            self.hash.finalize().into()
        }
        #[cfg(feature = "checkpoint-ring")]
        {
            self.hash
                .finish()
                .as_ref()
                .try_into()
                .expect("SHA-256 is 32 bytes")
        }
    }
}

impl Write for CheckpointSha256 {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn stream_matches_sha256_for_split_padding_and_cloned_prefixes() -> io::Result<()> {
        let data: Vec<_> = (0..131_101_u32).map(|n| n.wrapping_mul(97) as u8).collect();
        for size in [
            0,
            1,
            55,
            56,
            63,
            64,
            65,
            119,
            120,
            128,
            8191,
            8192,
            8193,
            data.len(),
        ] {
            let input = &data[..size];
            let prefix = size / 2;
            let mut streamed = CheckpointSha256::default();
            for chunk in input[..prefix].chunks(67) {
                streamed.update(chunk);
            }
            let expected_prefix: [u8; 32] = Sha256::digest(&input[..prefix]).into();
            assert_eq!(streamed.clone().finish(), expected_prefix);
            streamed.write_all(&input[prefix..])?;
            let expected: [u8; 32] = Sha256::digest(input).into();
            assert_eq!(streamed.finish(), expected);
        }
        let mut abc = CheckpointSha256::default();
        abc.update(b"abc");
        let hex: String = abc
            .finish()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(
            hex,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        Ok(())
    }
}
