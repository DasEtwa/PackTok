//! Full training images. The version fixes FP32 tensor order, optimizer and sampler semantics.
use super::{AdamWConfig, CheckpointSha256, Identity, ResumableAdamW, validate_named_vars};
use crate::{
    Result,
    model::{ModelConfig, Rng, Transformer},
};
use candle_core::{DType, Device, Tensor, Var};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Read, Seek, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

const MAGIC: &[u8; 8] = b"PKTRN002";
const NAMED_MAGIC: &[u8; 8] = b"PKNAM001";
const MAX_HEADER: usize = 16 << 20;
const CHUNK: usize = 65536;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct TrainingSpec {
    pub identity: Identity,
    pub tokenizer_artifact_sha256: String,
    pub tokenizer_mapping_sha256: String,
    pub model: ModelConfig,
    pub schedule: AdamWConfig,
    pub batch_size: usize,
    pub train_tokens: usize,
    pub first_target: u64,
    pub target_limit: u64,
    pub backend: String,
}

/// A model-independent run description for a fixed-width sampled training sequence.
/// The caller owns model construction and supplies a versioned architecture descriptor.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NamedSpec {
    pub identity: Identity,
    pub tokenizer_artifact_sha256: String,
    pub tokenizer_mapping_sha256: String,
    pub model: serde_json::Value,
    pub schedule: AdamWConfig,
    pub microbatch: usize,
    pub accumulation_steps: usize,
    pub context: usize,
    pub train_records: u64,
    pub backend: String,
    pub compute_dtype: String,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Timing {
    pub training_seconds: f64,
    pub pipeline_seconds: f64,
    pub wall_seconds: f64,
    pub peak_vram_mib: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    pub step: usize,
    pub cursor: u64,
    pub rng_state: u64,
    pub timing: Timing,
    pub journal: Option<JournalPrefix>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JournalPrefix {
    pub bytes: u64,
    pub sha256: [u8; 32],
}
impl JournalPrefix {
    pub fn read(file: &mut File, bytes: u64) -> Result<Self> {
        file.rewind()?;
        let mut sha = CheckpointSha256::default();
        if std::io::copy(&mut file.take(bytes), &mut sha)? != bytes {
            return Err("metrics journal truncated before checkpoint".into());
        }
        Ok(Self {
            bytes,
            sha256: sha.finish(),
        })
    }
}

/// Publication errors release their own temporary. A killed process leaves a recognizable pending name.
struct Pending(PathBuf);
impl Drop for Pending {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

impl TrainingSpec {
    pub(crate) fn validate(&self, p: Position) -> Result<()> {
        self.model.validate()?;
        self.schedule.validate()?;
        if [
            p.timing.training_seconds,
            p.timing.pipeline_seconds,
            p.timing.wall_seconds,
        ]
        .iter()
        .any(|s| !s.is_finite() || *s < 0.0)
        {
            return Err("invalid checkpoint timing".into());
        }
        let id = &self.identity;
        for digest in [
            &id.config_sha256,
            &id.corpus_sha256,
            &id.tokenizer_sha256,
            &id.train_sequence_sha256,
            &self.tokenizer_artifact_sha256,
            &self.tokenizer_mapping_sha256,
        ] {
            if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err("invalid training identity SHA-256".into());
            }
        }
        if self.batch_size == 0
            || self.train_tokens <= self.model.context
            || !["cpu", "cuda"].contains(&self.backend.as_str())
            || p.rng_state == 0
            || p.step > self.schedule.total_steps
        {
            return Err("invalid training checkpoint configuration or position".into());
        }
        let width = self
            .batch_size
            .checked_mul(self.model.context)
            .ok_or("batch width overflow")?;
        let offset = p.step.checked_mul(width).ok_or("cursor overflow")? as u64;
        let cursor = match id.regime.as_str() {
            "T" if self.first_target == 0 && self.target_limit == self.train_tokens as u64 => {
                offset
            }
            "B" if self.first_target > 0
                && self.first_target < self.target_limit
                && self.target_limit <= self.train_tokens as u64 =>
            {
                let length = self.target_limit - self.first_target;
                let required_steps = length.div_ceil(width as u64);
                if required_steps > self.schedule.total_steps as u64
                    || p.step as u64 > required_steps
                    || p.rng_state != Rng::new(id.seed ^ 0xa341316c9e3779b9).state()
                {
                    return Err("invalid sequential sampler state".into());
                }
                self.first_target + length.min(offset)
            }
            _ => return Err("invalid training sampler bounds".into()),
        };
        if cursor != p.cursor {
            return Err("checkpoint step and sampling position disagree".into());
        }
        Ok(())
    }
}

impl NamedSpec {
    pub fn validate(&self, position: Position) -> Result<()> {
        self.schedule.validate()?;
        let id = &self.identity;
        for digest in [
            &id.config_sha256,
            &id.corpus_sha256,
            &id.tokenizer_sha256,
            &id.train_sequence_sha256,
            &self.tokenizer_artifact_sha256,
            &self.tokenizer_mapping_sha256,
        ] {
            if digest.len() != 64 || !digest.bytes().all(|c| c.is_ascii_hexdigit()) {
                return Err("invalid training identity SHA-256".into());
            }
        }
        if id.variant.is_empty()
            || id.regime.is_empty()
            || !self.model.is_object()
            || self.microbatch == 0
            || self.accumulation_steps == 0
            || self.context == 0
            || self.train_records == 0
            || !matches!(self.backend.as_str(), "cpu" | "cuda")
            || !matches!(self.compute_dtype.as_str(), "f32" | "bf16")
            || position.rng_state == 0
            || i32::try_from(self.schedule.total_steps).is_err()
            || position.step > self.schedule.total_steps
            || [
                position.timing.training_seconds,
                position.timing.pipeline_seconds,
                position.timing.wall_seconds,
            ]
            .iter()
            .any(|seconds| !seconds.is_finite() || *seconds < 0.0)
        {
            return Err("invalid named checkpoint configuration or position".into());
        }
        let target_slots = u64::try_from(self.microbatch)?
            .checked_mul(u64::try_from(self.accumulation_steps)?)
            .and_then(|n| n.checked_mul(self.context as u64))
            .ok_or("training step target slots overflow")?;
        target_slots
            .checked_mul(self.schedule.total_steps as u64)
            .ok_or("training target slots exceed the cursor range")?;
        if target_slots.checked_mul(position.step as u64) != Some(position.cursor) {
            return Err("checkpoint step and sampling position disagree".into());
        }
        if position.step > 0 && position.journal.is_none_or(|prefix| prefix.bytes == 0) {
            return Err("named checkpoint requires a committed metrics journal prefix".into());
        }
        if self.backend == "cuda" && std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0") {
            return Err("CUDA recovery requires NVIDIA_TF32_OVERRIDE=0 at process start".into());
        }
        Ok(())
    }
}
#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Header {
    spec: TrainingSpec,
    position: Position,
    precision: String,
    math: String,
    accumulation_steps: u32,
    sampler: String,
    layout: Vec<(String, Vec<usize>)>,
}
impl Header {
    fn new(spec: &TrainingSpec, model: &Transformer, position: Position) -> Result<Self> {
        spec.validate(position)?;
        if model.config != spec.model {
            return Err("checkpoint model configuration mismatch".into());
        }
        let mut layout = Vec::new();
        if spec.backend == "cuda" && std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() != Ok("0") {
            return Err(
                "CUDA FP32 recovery requires NVIDIA_TF32_OVERRIDE=0 at process start".into(),
            );
        }
        for (name, var) in model.named_vars() {
            let backend = if var.device().is_cpu() {
                "cpu"
            } else if var.device().is_cuda() {
                "cuda"
            } else {
                "unsupported"
            };
            if var.dtype() != DType::F32 || backend != spec.backend {
                return Err("checkpoint backend or precision mismatch".into());
            }
            layout.push((name, var.dims().to_vec()));
        }
        Ok(Self {
            spec: spec.clone(),
            position,
            precision: "fp32-le".into(),
            math: if spec.backend == "cuda" {
                "candle-0.9.1-cuda-tf32-off"
            } else {
                "candle-0.9.1-cpu"
            }
            .into(),
            accumulation_steps: 1,
            sampler: "xorshift64-13-7-17/m5-v1".into(),
            layout,
        })
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct NamedHeader {
    spec: NamedSpec,
    position: Position,
    precision: String,
    math: String,
    layout: Vec<(String, Vec<usize>)>,
}

impl NamedHeader {
    fn new(spec: &NamedSpec, vars: &BTreeMap<String, Var>, position: Position) -> Result<Self> {
        spec.validate(position)?;
        validate_named_vars(vars)?;
        let mut layout = Vec::with_capacity(vars.len());
        for (name, var) in vars {
            let matches = match spec.backend.as_str() {
                "cpu" => var.device().is_cpu(),
                "cuda" => var.device().is_cuda(),
                _ => false,
            };
            if !matches {
                return Err("named checkpoint backend mismatch".into());
            }
            layout.push((name.clone(), var.dims().to_vec()));
        }
        Ok(Self {
            spec: spec.clone(),
            position,
            precision: "fp32-le".into(),
            math: if spec.backend == "cuda" {
                "candle-0.9.1-cuda-tf32-off"
            } else {
                "candle-0.9.1-cpu"
            }
            .into(),
            layout,
        })
    }
}

fn filename(step: usize) -> String {
    format!("step-{step:020}.ptc")
}

/// Caller holds the exclusive run writer lock. Only remove regular files named by this writer.
pub fn clear_abandoned_writes(dir: &Path) -> Result<()> {
    for entry in dir.read_dir()? {
        let entry = entry?;
        let name = entry.file_name();
        let Some((pid, nonce)) = name
            .to_str()
            .and_then(|s| s.strip_prefix(".pending-"))
            .and_then(|s| s.split_once('-'))
        else {
            continue;
        };
        if pid.parse::<u32>().is_ok()
            && nonce.parse::<u128>().is_ok()
            && entry.file_type()?.is_file()
        {
            fs::remove_file(entry.path())?;
        }
    }
    Ok(())
}

/// Committed generations only. An unreadable newest generation is an error on load.
pub fn latest(dir: &Path) -> Result<Option<(usize, PathBuf)>> {
    let mut latest = None;
    for entry in dir.read_dir()? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.ends_with(".ptc") {
            continue;
        }
        let step: usize = name
            .strip_prefix("step-")
            .and_then(|s| s.strip_suffix(".ptc"))
            .ok_or("invalid published checkpoint filename")?
            .parse()?;
        if name != filename(step) || !entry.file_type()?.is_file() {
            return Err("invalid published checkpoint entry".into());
        }
        if latest.as_ref().is_none_or(|(prior, _)| *prior < step) {
            latest = Some((step, entry.path()));
        }
    }
    Ok(latest)
}

fn hash_body(file: &mut File) -> Result<[u8; 32]> {
    let size = file
        .metadata()?
        .len()
        .checked_sub(32)
        .ok_or("truncated checkpoint")?;
    file.rewind()?;
    let mut hasher = CheckpointSha256::default();
    if std::io::copy(&mut (&mut *file).take(size), &mut hasher)? != size {
        return Err("truncated checkpoint body".into());
    }
    let digest = hasher.finish();
    let mut stored = [0; 32];
    file.read_exact(&mut stored)?;
    if digest != stored {
        return Err("training checkpoint SHA-256 mismatch".into());
    }
    file.rewind()?;
    Ok(digest)
}

fn valid_value(x: f32, second_moment: bool) -> bool {
    x.is_finite() && (!second_moment || x >= 0.0)
}

struct CheckedReader<R> {
    inner: R,
    sha: CheckpointSha256,
}
impl<R: Read> Read for CheckedReader<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(bytes)?;
        self.sha.update(&bytes[..n]);
        Ok(n)
    }
}

impl ResumableAdamW {
    /// Call only between successful complete optimizer updates.
    pub fn publish(
        &self,
        model: &Transformer,
        spec: &TrainingSpec,
        p: Position,
        dir: &Path,
    ) -> Result<PathBuf> {
        if self.state != super::UpdateState::Complete
            || p.step != self.step
            || self.config != spec.schedule
        {
            return Err("optimizer checkpoint mismatch".into());
        }
        let header = serde_json::to_vec(&Header::new(spec, model, p)?)?;
        self.publish_image(MAGIC, &header, &model.named_vars(), p.step, dir)
    }

    /// Publish one named-model generation after syncing its metrics journal.
    /// The caller coordinates exclusion between writers to the same directory.
    pub fn publish_named(
        &self,
        vars: &BTreeMap<String, Var>,
        spec: &NamedSpec,
        p: Position,
        dir: &Path,
    ) -> Result<PathBuf> {
        if self.state != super::UpdateState::Complete
            || p.step != self.step
            || self.config != spec.schedule
            || self.first.len() != vars.len()
            || self.second.len() != vars.len()
        {
            return Err("optimizer checkpoint mismatch".into());
        }
        let header = serde_json::to_vec(&NamedHeader::new(spec, vars, p)?)?;
        self.publish_image(NAMED_MAGIC, &header, vars, p.step, dir)
    }

    fn publish_image(
        &self,
        magic: &[u8; 8],
        header: &[u8],
        vars: &BTreeMap<String, Var>,
        step: usize,
        dir: &Path,
    ) -> Result<PathBuf> {
        if header.len() > MAX_HEADER {
            return Err("checkpoint layout too large".into());
        }
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let temp = dir.join(format!(".pending-{}-{nonce}", std::process::id()));
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temp)?;
        let pending = Pending(temp);
        let mut writer = BufWriter::new(&mut file);
        let mut digest = CheckpointSha256::default();
        let mut write = |bytes: &[u8]| -> Result<()> {
            writer.write_all(bytes)?;
            digest.update(bytes);
            Ok(())
        };
        write(magic)?;
        write(&(header.len() as u32).to_le_bytes())?;
        write(header)?;
        let mut bytes = Vec::with_capacity(CHUNK * 4);
        for (name, var) in vars {
            for (i, t) in [
                var.as_tensor(),
                self.first.get(name).ok_or("missing first moment")?,
                self.second.get(name).ok_or("missing second moment")?,
            ]
            .into_iter()
            .enumerate()
            {
                if t.dims() != var.dims() || t.dtype() != DType::F32 {
                    return Err("checkpoint moment layout mismatch".into());
                }
                let flat = t.detach().flatten_all()?;
                for start in (0..flat.elem_count()).step_by(CHUNK) {
                    let n = CHUNK.min(flat.elem_count() - start);
                    let slice = flat.narrow(0, start, n)?;
                    // Candle copies the underlying storage on device transfer, even for narrow views.
                    let chunk = if slice.device().is_cpu() {
                        slice
                    } else {
                        slice.force_contiguous()?
                    };
                    let values = chunk.to_vec1::<f32>()?;
                    bytes.clear();
                    for x in values {
                        if !valid_value(x, i == 2) {
                            return Err("invalid FP32 optimizer/model tensor".into());
                        }
                        bytes.extend_from_slice(&x.to_le_bytes());
                    }
                    write(&bytes)?;
                }
            }
        }
        writer.write_all(&digest.finish())?;
        writer.flush()?;
        drop(writer);
        file.sync_all()?;
        hash_body(&mut file)?;
        let destination = dir.join(filename(step));
        // link(2) atomically creates a name and refuses to replace an existing generation.
        fs::hard_link(&pending.0, &destination)?;
        crate::sync_directory(dir)?;
        Ok(destination)
    }

    /// Construct privately so an I/O/device error cannot expose a partially restored model.
    pub fn restore(
        path: &Path,
        spec: &TrainingSpec,
        device: &Device,
        expected_step: usize,
    ) -> Result<(Transformer, Self, Position)> {
        let (reader, header): (_, Header) = read_header(path, MAGIC)?;
        let p = header.position;
        if p.step != expected_step || header.spec != *spec {
            return Err("training checkpoint configuration or step mismatch".into());
        }
        spec.validate(p)?;
        let model = Transformer::new(spec.model.clone(), spec.identity.seed, device)?;
        if header != Header::new(spec, &model, p)? {
            return Err("training checkpoint configuration, layout or step mismatch".into());
        }
        let (optimizer, _) =
            Self::restore_image(reader, &model.named_vars(), &spec.schedule, p.step)?;
        Ok((model, optimizer, p))
    }

    /// The factory must construct a private model and return handles to its named masters.
    /// An incompatible header is rejected before the factory can allocate a model.
    pub fn restore_named<M>(
        path: &Path,
        spec: &NamedSpec,
        expected_step: usize,
        create_model: impl FnOnce() -> Result<(M, BTreeMap<String, Var>)>,
    ) -> Result<(M, Self, Position)> {
        let (model, optimizer, position, _) =
            Self::restore_named_with_body_sha256(path, spec, expected_step, create_model)?;
        Ok((model, optimizer, position))
    }

    /// Return the verified body digest from the same reader that restored the tensors.
    /// The digest covers the magic, header, and tensor stream, excluding the SHA-256 footer.
    pub fn restore_named_with_body_sha256<M>(
        path: &Path,
        spec: &NamedSpec,
        expected_step: usize,
        create_model: impl FnOnce() -> Result<(M, BTreeMap<String, Var>)>,
    ) -> Result<(M, Self, Position, [u8; 32])> {
        let (reader, header): (_, NamedHeader) = read_header(path, NAMED_MAGIC)?;
        let p = header.position;
        if p.step != expected_step || header.spec != *spec {
            return Err("training checkpoint configuration or step mismatch".into());
        }
        spec.validate(p)?;
        let (model, vars) = create_model()?;
        if header != NamedHeader::new(spec, &vars, p)? {
            return Err("training checkpoint configuration, layout or step mismatch".into());
        }
        let (optimizer, digest) = Self::restore_image(reader, &vars, &spec.schedule, p.step)?;
        Ok((model, optimizer, p, digest))
    }

    fn restore_image(
        mut reader: CheckedReader<BufReader<File>>,
        vars: &BTreeMap<String, Var>,
        schedule: &AdamWConfig,
        step: usize,
    ) -> Result<(Self, [u8; 32])> {
        let mut first = BTreeMap::new();
        let mut second = BTreeMap::new();
        let mut bytes = vec![0; CHUNK * 4];
        // Allocate at most one parameter-sized host tensor, then transfer directly into its live slot.
        for (name, var) in vars {
            for slot in 0..3 {
                let mut values = Vec::with_capacity(var.elem_count());
                for start in (0..var.elem_count()).step_by(CHUNK) {
                    let n = CHUNK.min(var.elem_count() - start);
                    reader.read_exact(&mut bytes[..4 * n])?;
                    for raw in bytes[..4 * n].as_chunks::<4>().0 {
                        let x = f32::from_le_bytes(*raw);
                        if !valid_value(x, slot == 2) {
                            return Err("invalid checkpoint tensor".into());
                        }
                        values.push(x);
                    }
                }
                let tensor = Tensor::from_vec(values, var.shape(), var.device())?;
                match slot {
                    0 => var.set(&tensor)?,
                    1 => {
                        first.insert(name.clone(), tensor);
                    }
                    _ => {
                        second.insert(name.clone(), tensor);
                    }
                }
            }
        }
        let mut stored = [0; 32];
        reader.inner.read_exact(&mut stored)?;
        let digest = reader.sha.finish();
        if digest != stored || reader.inner.read(&mut [0; 1])? != 0 {
            return Err("checkpoint integrity or payload length mismatch".into());
        }
        Ok((
            Self {
                state: super::UpdateState::Complete,
                config: schedule.clone(),
                step,
                first,
                second,
            },
            digest,
        ))
    }
}

fn read_header<T: DeserializeOwned>(
    path: &Path,
    expected: &[u8; 8],
) -> Result<(CheckedReader<BufReader<File>>, T)> {
    let mut reader = CheckedReader {
        inner: BufReader::new(File::open(path)?),
        sha: CheckpointSha256::default(),
    };
    let mut magic = [0; 8];
    reader.read_exact(&mut magic)?;
    if &magic != expected {
        return Err("unsupported training checkpoint format".into());
    }
    let mut len = [0; 4];
    reader.read_exact(&mut len)?;
    let len = u32::from_le_bytes(len) as usize;
    if len > MAX_HEADER {
        return Err("oversized training checkpoint header".into());
    }
    let mut bytes = vec![0; len];
    reader.read_exact(&mut bytes)?;
    let header = serde_json::from_slice(&bytes)?;
    Ok((reader, header))
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::cell::Cell;

    fn spec() -> NamedSpec {
        NamedSpec {
            identity: Identity {
                config_sha256: "1".repeat(64),
                corpus_sha256: "2".repeat(64),
                tokenizer_sha256: "3".repeat(64),
                train_sequence_sha256: "4".repeat(64),
                variant: "tiny".into(),
                regime: "fixed-records".into(),
                seed: 19,
            },
            tokenizer_artifact_sha256: "5".repeat(64),
            tokenizer_mapping_sha256: "6".repeat(64),
            model: serde_json::json!({"version": 1, "weight_width": 3}),
            schedule: AdamWConfig {
                warmup_steps: 1,
                total_steps: 3,
                ..AdamWConfig::default()
            },
            microbatch: 2,
            accumulation_steps: 3,
            context: 2,
            train_records: 7,
            backend: "cpu".into(),
            compute_dtype: "f32".into(),
        }
    }

    fn vars() -> Result<(Var, BTreeMap<String, Var>)> {
        let weight = Var::from_tensor(&Tensor::new(&[0.2f32, -0.7, 1.1], &Device::Cpu)?)?;
        Ok((
            weight.clone(),
            BTreeMap::from([("token.weight".into(), weight)]),
        ))
    }

    fn update(optimizer: &mut ResumableAdamW, variables: &BTreeMap<String, Var>) -> Result<()> {
        let grad = (variables["token.weight"].as_tensor() * 0.125)?.detach();
        let grads = BTreeMap::from([("token.weight".into(), grad)]);
        optimizer.apply_named(variables, &grads)
    }

    #[test]
    fn named_resume_restores_weights_moments_and_position_bitwise() -> Result<()> {
        let root = std::env::temp_dir().join(format!(
            "packtok-named-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        fs::create_dir(&root)?;
        let complete_dir = root.join("complete");
        let resume_dir = root.join("resume");
        fs::create_dir(&complete_dir)?;
        fs::create_dir(&resume_dir)?;
        let mut journal = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(root.join("metrics.jsonl"))?;
        journal.write_all(b"{\"step\":1}\n")?;
        journal.sync_all()?;
        let length = journal.metadata()?.len();
        let spec = spec();
        let p1 = Position {
            step: 1,
            cursor: 12,
            rng_state: 21,
            timing: Timing::default(),
            journal: Some(JournalPrefix::read(&mut journal, length)?),
        };
        let (_, complete) = vars()?;
        let mut uninterrupted = ResumableAdamW::from_named_vars(&complete, spec.schedule.clone())?;
        update(&mut uninterrupted, &complete)?;
        let first = uninterrupted.publish_named(&complete, &spec, p1, &resume_dir)?;
        assert!(
            uninterrupted
                .publish_named(&complete, &spec, p1, &resume_dir)
                .is_err()
        );
        assert!(read_header::<Header>(&first, MAGIC).is_err());

        let did_allocate = Cell::new(false);
        let mut wrong = spec.clone();
        wrong.compute_dtype = "bf16".into();
        let rejected = ResumableAdamW::restore_named(&first, &wrong, 1, || {
            did_allocate.set(true);
            vars()
        });
        assert!(rejected.is_err());
        assert!(!did_allocate.get());
        assert!(spec.validate(Position { cursor: 11, ..p1 }).is_err());
        assert!(
            spec.validate(Position {
                journal: None,
                ..p1
            })
            .is_err()
        );

        let (resumed_weight, mut resumed, position) =
            ResumableAdamW::restore_named(&first, &spec, 1, vars)?;
        assert_eq!(position, p1);
        let resumed_variables = BTreeMap::from([("token.weight".into(), resumed_weight)]);
        update(&mut uninterrupted, &complete)?;
        update(&mut resumed, &resumed_variables)?;
        journal.write_all(b"{\"step\":2}\n")?;
        journal.sync_all()?;
        let length = journal.metadata()?.len();
        let p2 = Position {
            step: 2,
            cursor: 24,
            rng_state: 31,
            journal: Some(JournalPrefix::read(&mut journal, length)?),
            ..p1
        };
        let full = uninterrupted.publish_named(&complete, &spec, p2, &complete_dir)?;
        let restored = resumed.publish_named(&resumed_variables, &spec, p2, &resume_dir)?;
        assert_eq!(fs::read(full)?, fs::read(&restored)?);
        let mut corrupted = fs::read(restored)?;
        *corrupted.last_mut().unwrap() ^= 1;
        let bad_path = root.join("corrupt.ptc");
        fs::write(&bad_path, corrupted)?;
        assert!(ResumableAdamW::restore_named(&bad_path, &spec, 2, vars).is_err());
        drop(journal);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn named_tensor_codec_preserves_finite_bits_and_rejects_resealed_invalid_values() -> Result<()>
    {
        let root = std::env::temp_dir().join(format!(
            "packtok-named-values-{}-{}",
            std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
        ));
        fs::create_dir(&root)?;
        let rejected = root.join("rejected");
        fs::create_dir(&rejected)?;
        let spec = spec();
        let position = Position {
            step: 0,
            cursor: 0,
            rng_state: 19,
            timing: Timing::default(),
            journal: None,
        };
        let (_, variables) = vars()?;
        let name = "token.weight";
        let mut optimizer = ResumableAdamW::from_named_vars(&variables, spec.schedule.clone())?;
        let tiny = f32::from_bits(1);
        let expected = [[-0.0, tiny, -tiny], [0.0, -tiny, tiny], [-0.0, tiny, 1.0]];
        let tensor = |values: &[f32; 3]| Tensor::new(values, &Device::Cpu);
        variables[name].set(&tensor(&expected[0])?)?;
        optimizer.first.insert(name.into(), tensor(&expected[1])?);
        optimizer.second.insert(name.into(), tensor(&expected[2])?);
        let published = optimizer.publish_named(&variables, &spec, position, &root)?;
        let (weight, restored, _, body_sha) =
            ResumableAdamW::restore_named_with_body_sha256(&published, &spec, 0, vars)?;
        for (actual, expected) in [
            weight.as_tensor(),
            &restored.first[name],
            &restored.second[name],
        ]
        .into_iter()
        .zip(expected)
        {
            let bits: Vec<_> = actual
                .to_vec1::<f32>()?
                .into_iter()
                .map(f32::to_bits)
                .collect();
            assert_eq!(bits, expected.map(f32::to_bits));
        }

        let original = fs::read(&published)?;
        let payload = 12 + u32::from_le_bytes(original[8..12].try_into()?) as usize;
        let body = original.len() - 32;
        assert_eq!(body_sha.as_slice(), &original[body..]);
        let bad = rejected.join("resealed.ptc");
        for (slot, value) in [
            (0, f32::NAN),
            (0, f32::INFINITY),
            (1, f32::NEG_INFINITY),
            (2, -tiny),
        ] {
            let mut bytes = original[..body].to_vec();
            let index = payload + slot * expected[0].len() * 4;
            bytes[index..index + 4].copy_from_slice(&value.to_le_bytes());
            bytes.extend_from_slice(&Sha256::digest(&bytes));
            fs::write(&bad, bytes)?;
            let error = ResumableAdamW::restore_named(&bad, &spec, 0, vars)
                .err()
                .expect("recomputed SHA-256 cannot make invalid floats acceptable");
            assert_eq!(error.to_string(), "invalid checkpoint tensor");
        }
        fs::remove_file(bad)?;

        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -tiny] {
            optimizer
                .second
                .insert(name.into(), tensor(&[invalid, 0.0, 0.0])?);
            let error = optimizer
                .publish_named(&variables, &spec, position, &rejected)
                .expect_err("invalid weights or moments must prevent publication");
            assert_eq!(error.to_string(), "invalid FP32 optimizer/model tensor");
            assert_eq!(rejected.read_dir()?.count(), 0);
            assert_eq!(latest(&root)?, Some((0, published.clone())));
        }
        assert_eq!(fs::read(published)?, original);
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn named_optimizer_rejects_aliases_and_broadcast_gradients() -> Result<()> {
        let (weight, variables) = vars()?;
        let schedule = spec().schedule;
        let mut aliases = variables.clone();
        aliases.insert("head.weight".into(), weight);
        assert!(ResumableAdamW::from_named_vars(&aliases, schedule.clone()).is_err());
        let mut optimizer = ResumableAdamW::from_named_vars(&variables, schedule)?;
        let grads =
            BTreeMap::from([("token.weight".into(), Tensor::new(&[0.5f32], &Device::Cpu)?)]);
        assert!(optimizer.apply_named(&variables, &grads).is_err());
        assert_eq!(optimizer.step_count(), 0);
        update(&mut optimizer, &variables)?;
        assert_eq!(optimizer.step_count(), 1);
        Ok(())
    }
}
