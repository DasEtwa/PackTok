use super::{BYTE_FALLBACK_TOKEN_COUNT, BpeTrainingConfig, MAX_BPE_TOKEN_BYTES, TrainingError};
use packtok_format::{FlatBpeMerge, FlatBpeModel};
use std::{
    cmp::Reverse,
    collections::{BTreeSet, BinaryHeap, HashMap, HashSet},
};

type Pair = (u32, u32);
type Occurrences = HashMap<Pair, BTreeSet<u32>>;
type Candidate = (usize, Reverse<Pair>);
const END: u32 = u32::MAX;

struct Node {
    token: u32,
    prev: u32,
    next: u32,
}

fn remove_edge(occ: &mut Occurrences, touched: &mut HashSet<Pair>, pair: Pair, at: u32) {
    if let Some(positions) = occ.get_mut(&pair) {
        positions.remove(&at);
        if positions.is_empty() {
            occ.remove(&pair);
        }
        touched.insert(pair);
    }
}

fn add_edge(occ: &mut Occurrences, touched: &mut HashSet<Pair>, pair: Pair, at: u32) {
    occ.entry(pair).or_default().insert(at);
    touched.insert(pair);
}

fn candidates(occ: &Occurrences) -> BinaryHeap<Candidate> {
    occ.iter()
        .map(|(&pair, positions)| (positions.len(), Reverse(pair)))
        .collect()
}

/// Reproduces the reference flat trainer's overlapping counts, lexical tie-break
/// and left-to-right non-overlapping replacements without rescanning each rank.
pub fn train_model_incremental(
    corpus: &[u8],
    config: BpeTrainingConfig,
) -> Result<FlatBpeModel, TrainingError> {
    let config = config.validate()?;
    if config.max_merges == 0 || corpus.len() < 2 {
        return Ok(FlatBpeModel::new(Vec::new())?);
    }
    let n = u32::try_from(corpus.len()).map_err(|_| TrainingError::LengthOverflow)?;
    let mut nodes = Vec::new();
    nodes
        .try_reserve_exact(corpus.len())
        .map_err(|_| TrainingError::AllocationFailed)?;
    let mut occ = Occurrences::new();
    for i in 0..n {
        let token = u32::from(corpus[i as usize]);
        let prev = i.checked_sub(1).unwrap_or(END);
        let next = if i + 1 == n { END } else { i + 1 };
        nodes.push(Node { token, prev, next });
        if next != END {
            occ.entry((token, u32::from(corpus[next as usize])))
                .or_default()
                .insert(i);
        }
    }
    let mut heap = candidates(&occ);
    let mut lengths = vec![1; BYTE_FALLBACK_TOKEN_COUNT as usize];
    let mut merges = Vec::new();
    let mut touched = HashSet::new();
    while merges.len() < config.max_merges as usize {
        let Some((count, Reverse(pair))) = heap.pop() else {
            break;
        };
        if (count as u64) < config.min_pair_frequency {
            break;
        }
        let length = lengths[pair.0 as usize] + lengths[pair.1 as usize];
        if length > MAX_BPE_TOKEN_BYTES
            || occ
                .get(&pair)
                .is_none_or(|positions| positions.len() != count)
        {
            continue;
        }
        let Some(positions) = occ.remove(&pair) else {
            continue;
        };
        let result = BYTE_FALLBACK_TOKEN_COUNT
            .checked_add(u32::try_from(merges.len()).map_err(|_| TrainingError::LengthOverflow)?)
            .ok_or(TrainingError::LengthOverflow)?;
        lengths.push(length);
        merges.push(FlatBpeMerge {
            left: pair.0,
            right: pair.1,
            result,
        });
        touched.clear();
        for at in positions {
            let node = &nodes[at as usize];
            let right = node.next;
            if right == END || (node.token, nodes[right as usize].token) != pair {
                continue;
            }
            let prev = node.prev;
            let next = nodes[right as usize].next;
            if prev != END {
                let token = nodes[prev as usize].token;
                remove_edge(&mut occ, &mut touched, (token, pair.0), prev);
                add_edge(&mut occ, &mut touched, (token, result), prev);
            }
            if next != END {
                let token = nodes[next as usize].token;
                remove_edge(&mut occ, &mut touched, (pair.1, token), right);
                add_edge(&mut occ, &mut touched, (result, token), at);
                nodes[next as usize].prev = at;
            }
            nodes[at as usize].token = result;
            nodes[at as usize].next = next;
            nodes[right as usize].next = END;
        }
        // Each affected pair enters the heap once per rank. Rebuild to bound stale entries.
        for candidate in touched.drain() {
            if let Some(positions) = occ.get(&candidate) {
                heap.push((positions.len(), Reverse(candidate)));
            }
        }
        if heap.len() > occ.len().saturating_mul(4).saturating_add(1024) {
            heap = candidates(&occ);
        }
    }
    Ok(FlatBpeModel::new(merges)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{train_bpe, train_bpe_incremental};

    #[test]
    fn matches_reference_artifact_for_overlaps_ties_and_binary() {
        let mut rng = 97u64;
        let mut fixtures = vec![
            vec![],
            b"a".to_vec(),
            b"aaaaaaaaaaaaaaaaabbbaabbaaaabababbbbccc".to_vec(),
            (0u8..=255).cycle().take(4096).collect(),
            "äußere Wörter, 🙂 und ☂".as_bytes().repeat(40),
        ];
        for alphabet in [2, 3, 7, 32, 255] {
            for len in [31, 57, 194, 813] {
                let text = (0..len)
                    .map(|_| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        (rng % alphabet) as u8
                    })
                    .collect();
                fixtures.push(text);
            }
        }
        for data in fixtures {
            for frequency in [1, 2, 8] {
                let config = BpeTrainingConfig {
                    min_pair_frequency: frequency,
                    ..BpeTrainingConfig::default()
                };
                assert_eq!(
                    train_bpe(&data, config).unwrap().to_bytes().unwrap(),
                    train_bpe_incremental(&data, config)
                        .unwrap()
                        .to_bytes()
                        .unwrap()
                );
            }
        }
    }
}
