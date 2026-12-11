//! Pack planning: what a checkpoint becomes when it is written as a slab.

use std::path::{Path, PathBuf};

use crate::config::ModelConfig;
use crate::error::{IoError, Result};
use crate::safetensors::SafetensorsHeader;
use crate::slab::{
    Capability, ExpertRecord, ExpertSlice, Packing, PleCachePlan, PlePacked, Quant, RECORD_ALIGN,
    Residency, SlabDType, SlabIndex, SlabTensor, checksum,
};

/// One tensor's place in the plan.
#[derive(Debug, Clone)]
pub struct PackEntry {
    /// Tensor name from the checkpoint.
    pub name: String,
    /// Storage type the pack will use.
    pub dtype: SlabDType,
    /// Bytes the tensor occupies, packed size as it sits on disk.
    pub bytes: u64,
    /// Where the tensor is expected to live at run time.
    pub residency: Residency,
    /// Expert slot number when the tensor is streamed.
    pub slot: Option<u16>,
    /// Affine tier in bits, absent for tensors kept at checkpoint dtype.
    pub bits: Option<u8>,
    /// Byte offset inside the packed payload.
    pub offset: u64,
    /// Checkpoint tensor shape, needed to rebuild tables from the slab alone.
    pub shape: Vec<u32>,
}

/// A dry plan for one checkpoint, computed without writing anything.
#[derive(Debug)]
pub struct PackPlan {
    /// Model label from the config.
    pub model: String,
    /// Short structure digest for the manifest.
    pub structure: String,
    /// Hot tier bits.
    pub bits: u8,
    /// Cold tier bits.
    pub cold_bits: u8,
    /// Group size taken from the config.
    pub group_size: u32,
    /// Every tensor, resident groups first and streamed groups last.
    pub entries: Vec<PackEntry>,
    /// Expert count parsed from the config.
    pub experts: usize,
    /// Vision or audio tensors left out of the slab.
    pub vision_tensors: usize,
    /// Bytes in the excluded tensors.
    pub vision_bytes: u64,
    /// Payload length after alignment.
    pub data_bytes: u64,
    /// Manifest the pack would write, as pretty JSON.
    pub manifest: String,
}

impl PackPlan {
    /// Bytes planned for one residency class.
    #[must_use]
    pub fn bytes_for(&self, residency: Residency) -> u64 {
        self.entries
            .iter()
            .filter(|entry| entry.residency == residency)
            .map(|entry| entry.bytes)
            .sum()
    }
}

/// Build a plan for a checkpoint directory.
///
/// # Errors
///
/// Fails when the config, a shard header or a dtype is unreadable.
pub fn plan(checkpoint: &Path, bits: Option<u8>, cold_bits: Option<u8>) -> Result<PackPlan> {
    let config = ModelConfig::from_dir(checkpoint)?;
    let quant = config.quantization.as_ref();
    let bits = bits.or(quant.map(|q| q.bits)).unwrap_or(4);
    let cold_bits = cold_bits.unwrap_or(2);
    let group_size = quant.map_or(64, |q| q.group_size as u32);

    let mut entries = Vec::new();
    let mut vision_tensors = 0_usize;
    let mut vision_bytes = 0_u64;
    for shard in shards(checkpoint)? {
        let header = SafetensorsHeader::read_from(&shard)?;
        // Every text tensor in the header joins the plan with its on-disk size.
        for (name, info) in header.tensors() {
            // The vision tower stays out of the slab: 1.0.0 is text only.
            if crate::config::is_vision_tensor(name) {
                vision_tensors += 1;
                vision_bytes += info.byte_len() as u64;
                continue;
            }
            let dtype = slab_dtype(&info.dtype)?;
            let residency = residency_of(name);
            let slot = slot_of(name);
            // Slotted tensors ride the cold tier; streamed copies keep theirs.
            let tier = tier_for(dtype, slot, bits, cold_bits);
            // Shapes ride along so a slab can rebuild tables without shards.
            let shape = info
                .shape
                .iter()
                .map(|dim| u32::try_from(*dim))
                .collect::<std::result::Result<Vec<u32>, _>>()
                .map_err(|_| IoError::Config(format!("tensor {name} dimension overflows u32")))?;
            entries.push(PackEntry {
                name: name.clone(),
                dtype,
                bytes: info.byte_len() as u64,
                residency,
                slot,
                bits: tier,
                offset: 0,
                shape,
            });
        }
    }
    if entries.is_empty() {
        let reason = if vision_tensors > 0 {
            "only vision or audio tensors found"
        } else {
            "no safetensors found"
        };
        return Err(IoError::Config(format!(
            "{}: {reason}",
            checkpoint.display()
        )));
    }
    order_entries(&mut entries);

    let (tensors, data_bytes) = layout(&entries, bits, cold_bits, group_size)?;
    // Layout keeps entry order, so offsets map back one to one.
    for (entry, tensor) in entries.iter_mut().zip(tensors.iter()) {
        entry.offset = tensor.offset;
    }
    let structure = format!(
        "{:016x}",
        checksum(
            format!(
                "{}/{}/{}L/{}H",
                config.model_type,
                config.hidden_size,
                config.num_hidden_layers,
                config.num_attention_heads
            )
            .as_bytes()
        )
    );
    let mut index = SlabIndex::new(config.model_type.clone(), data_bytes, tensors);
    index.experts = expert_records(&index.tensors);
    index.expert_slices = expert_slices(&index.tensors, config.experts());
    index.ple_cache = ple_cache_plan(&entries);
    index.structure.clone_from(&structure);
    index.slot_bits.insert("hot".into(), bits);
    index.slot_bits.insert("cold".into(), cold_bits);
    index.capabilities.insert(
        "apple9".into(),
        Capability {
            layout: "row-major".into(),
            dtypes: vec!["f16".into(), "bf16".into()],
            written: true,
        },
    );
    index.capabilities.insert(
        "apple10".into(),
        Capability {
            layout: "reserved".into(),
            dtypes: Vec::new(),
            written: false,
        },
    );
    let manifest = String::from_utf8_lossy(&index.manifest()?).into_owned();

    Ok(PackPlan {
        model: config.model_type.clone(),
        structure,
        bits,
        cold_bits,
        group_size,
        entries,
        experts: config.experts(),
        vision_tensors,
        vision_bytes,
        data_bytes,
        manifest,
    })
}

/// Writes a slab for a checkpoint, copying 2/4/8-bit tensors verbatim.
///
/// # Errors
/// Refuses a tier change (that needs a repack), a missing tensor, or a write
/// failure.
pub fn write(
    checkpoint: &Path,
    out: &Path,
    bits: Option<u8>,
    cold_bits: Option<u8>,
) -> Result<PackPlan> {
    let plan = plan(checkpoint, bits, cold_bits)?;
    let config = ModelConfig::from_dir(checkpoint)?;
    let source_bits = config.quantization.as_ref().map(|quant| quant.bits);
    if source_bits.is_some() && source_bits != Some(plan.bits) {
        return Err(IoError::Config(format!(
            "repacking {} to {} bits needs the quantizer; copy {} verbatim or pass --bits {}",
            checkpoint.display(),
            plan.bits,
            source_bits.unwrap_or(0),
            source_bits.unwrap_or(0)
        )));
    }

    let shards = shards(checkpoint)?
        .iter()
        .map(crate::safetensors::Shard::open)
        .collect::<Result<Vec<_>>>()?;
    let mut payload = vec![0u8; plan.data_bytes as usize];
    let mut tensors = Vec::with_capacity(plan.entries.len());
    // Every record is a verbatim copy at the offset the layout chose.
    for entry in &plan.entries {
        let tensor = shards
            .iter()
            .find_map(|shard| shard.tensor(&entry.name))
            .ok_or_else(|| IoError::Config(format!("missing tensor {}", entry.name)))?;
        let bytes = tensor.bytes();
        if bytes.len() as u64 != entry.bytes {
            return Err(IoError::Config(format!(
                "{}: {} bytes, plan says {}",
                entry.name,
                bytes.len(),
                entry.bytes
            )));
        }
        let start = entry.offset as usize;
        payload[start..start + bytes.len()].copy_from_slice(bytes);
        tensors.push(SlabTensor {
            name: entry.name.clone(),
            offset: entry.offset,
            len: entry.bytes,
            checksum: checksum(bytes),
            dtype: entry.dtype,
            quant: quant_for(entry, plan.bits, plan.cold_bits, plan.group_size)?,
            residency: entry.residency,
            slot: entry.slot,
            shape: entry.shape.clone(),
        });
    }

    // Row-packed PLE copies ride at the payload tail so a row is one pread.
    let mut ple_packed = Vec::new();
    for entry in &plan.entries {
        if !entry.name.contains(".ple.ple_embedding.ngram_embedding.")
            || !entry.name.ends_with(".weight")
        {
            continue;
        }
        let prefix = entry.name.strip_suffix(".weight").unwrap_or(&entry.name);
        let (Some(&rows), Some(&words)) = (entry.shape.first(), entry.shape.get(1)) else {
            continue;
        };
        let rows = u64::from(rows);
        let cols = u64::from(words) * 8;
        let packed_len = (cols / 8) * 4;
        let side = |suffix: &str| {
            plan.entries
                .iter()
                .find(|candidate| candidate.name == format!("{prefix}.{suffix}"))
                .ok_or_else(|| IoError::Config(format!("missing {prefix}.{suffix}")))
        };
        let scales = side("scales")?;
        let biases = side("biases")?;
        if rows == 0 || scales.bytes % rows != 0 {
            return Err(IoError::Config(format!(
                "{}: side bytes {} do not divide over {rows} rows",
                scales.name, scales.bytes
            )));
        }
        let side_len = scales.bytes / rows;
        let stride = packed_len + 2 * side_len;
        let region_offset = (payload.len() as u64).div_ceil(8) * 8;
        payload.resize(region_offset as usize, 0);
        // Interleave one row at a time out of the verbatim copies already loaded.
        let mut region = Vec::with_capacity((rows * stride) as usize);
        for row in 0..rows {
            let weight_at = (entry.offset + row * packed_len) as usize;
            let scales_at = (scales.offset + row * side_len) as usize;
            let biases_at = (biases.offset + row * side_len) as usize;
            let packed_end = weight_at + packed_len as usize;
            let scales_end = scales_at + side_len as usize;
            let biases_end = biases_at + side_len as usize;
            region.extend_from_slice(&payload[weight_at..packed_end]);
            region.extend_from_slice(&payload[scales_at..scales_end]);
            region.extend_from_slice(&payload[biases_at..biases_end]);
        }
        payload.extend_from_slice(&region);
        ple_packed.push(PlePacked {
            name: prefix.to_string(),
            offset: region_offset,
            rows,
            stride,
            packed_len,
            side_len,
            cols: u32::try_from(cols).unwrap_or(u32::MAX),
            group: plan.group_size,
        });
    }

    let mut experts = expert_records(&tensors);
    // The plan carries zero checksums; a real write hashes the copied bytes.
    for record in &mut experts {
        let start = record.offset as usize;
        record.checksum = checksum(&payload[start..start + record.len as usize]);
    }
    let mut index = SlabIndex::new(plan.model.clone(), payload.len() as u64, tensors);
    index.ple_packed = ple_packed;
    index.experts = experts;
    index.expert_slices = expert_slices(&index.tensors, plan.experts);
    index.ple_cache = plan_cache(&plan);
    index.structure.clone_from(&plan.structure);
    index.slot_bits.insert("hot".into(), plan.bits);
    index.slot_bits.insert("cold".into(), plan.cold_bits);
    index.capabilities.insert(
        "apple9".into(),
        Capability {
            layout: "row-major".into(),
            dtypes: vec!["f16".into(), "bf16".into()],
            written: true,
        },
    );
    index.capabilities.insert(
        "apple10".into(),
        Capability {
            layout: "reserved".into(),
            dtypes: Vec::new(),
            written: false,
        },
    );
    index.write(out, &payload)?;
    Ok(plan)
}

/// Sizes the PLE row cache from the n-gram head count in the plan.
fn ple_cache_plan(entries: &[PackEntry]) -> Option<PleCachePlan> {
    let mut heads = std::collections::BTreeSet::new();
    for entry in entries {
        let Some((_, rest)) = entry.name.split_once(".ple_embedding.ngram_embedding.") else {
            continue;
        };
        let Some(head) = rest.strip_suffix(".weight") else {
            continue;
        };
        if !head.is_empty() && head.chars().all(|c| c.is_ascii_digit()) {
            heads.insert(head.to_string());
        }
    }
    let rows = u32::try_from(heads.len()).ok()?;
    if rows == 0 {
        return None;
    }
    Some(PleCachePlan {
        rows_per_token: rows,
        floor_rows: rows,
        cap_rows: rows.saturating_mul(256),
    })
}

fn plan_cache(plan: &PackPlan) -> Option<PleCachePlan> {
    ple_cache_plan(&plan.entries)
}

/// Shard paths in a checkpoint directory, sorted.
fn shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    let read = std::fs::read_dir(dir).map_err(|error| IoError::io(dir, error))?;
    for entry in read {
        let entry = entry.map_err(|error| IoError::io(dir, error))?;
        let path = entry.path();
        // Only safetensors shards carry weights.
        if path.extension().is_some_and(|ext| ext == "safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}

/// Slab storage type for a safetensors dtype.
fn slab_dtype(name: &str) -> Result<SlabDType> {
    SlabDType::from_wire(&name.to_ascii_lowercase())
        .ok_or_else(|| IoError::Dtype(format!("unsupported tensor dtype {name}")))
}

/// Sorts entries into bind order: resident, spillable, stream-only, streamed.
fn order_entries(entries: &mut [PackEntry]) {
    entries.sort_by(|a, b| {
        a.residency
            .rank()
            .cmp(&b.residency.rank())
            .then_with(|| a.name.cmp(&b.name))
    });
}

/// Residency class implied by a tensor name.
fn residency_of(name: &str) -> Residency {
    if name.contains(".ple.") || name.starts_with("ple.") {
        return Residency::StreamOnly;
    }
    if name.contains("experts.") || stacked_expert(name) {
        return Residency::Streamed;
    }
    Residency::Resident
}

/// True when a name is the routed stacked payload of one layer.
fn stacked_expert(name: &str) -> bool {
    let Some(rest) = name.split_once(".switch_mlp.").map(|(_, rest)| rest) else {
        return false;
    };
    let routed = rest.starts_with("gate_proj.")
        || rest.starts_with("up_proj.")
        || rest.starts_with("down_proj.");
    routed && (name.ends_with(".weight") || name.ends_with(".scales") || name.ends_with(".biases"))
}

/// Expert slot from a layer index, None for everything that is not an expert.
fn slot_of(name: &str) -> Option<u16> {
    // Expert records are the only ones read one at a time, so only they take a slot.
    expert_key(name).map(|(layer, _)| layer)
}

/// Layer and expert index parsed from an expert tensor name.
fn expert_key(name: &str) -> Option<(u16, u16)> {
    let rest = name.split_once("experts.")?.1;
    let expert = rest.split('.').next()?.parse().ok()?;
    let layer = name
        .split_once("layers.")?
        .1
        .split('.')
        .next()?
        .parse()
        .ok()?;
    Some((layer, expert))
}

/// Assign offsets and build the slab tensor records.
fn layout(
    entries: &[PackEntry],
    bits: u8,
    cold_bits: u8,
    group_size: u32,
) -> Result<(Vec<SlabTensor>, u64)> {
    let mut offset = 0_u64;
    let mut tensors = Vec::with_capacity(entries.len());
    let mut previous = None;
    // Only the first tensor of an expert gets a page boundary; the rest stay packed.
    for entry in entries {
        let key = expert_key(&entry.name);
        let align = if key.is_some() && key != previous {
            RECORD_ALIGN
        } else {
            8
        };
        previous = key;
        offset = align_to(offset, align);
        let quant = quant_for(entry, bits, cold_bits, group_size)?;
        tensors.push(SlabTensor {
            name: entry.name.clone(),
            offset,
            len: entry.bytes,
            checksum: 0,
            dtype: entry.dtype,
            quant,
            residency: entry.residency,
            slot: entry.slot,
            shape: entry.shape.clone(),
        });
        offset += entry.bytes;
    }
    Ok((tensors, offset))
}

/// Groups the tensors of one expert into one record, in name order.
fn switch_layer(name: &str) -> Option<u16> {
    // Only the routed projection payload is split; router tensors stay dense.
    if !stacked_expert(name) {
        return None;
    }
    name.split_once("layers.")?
        .1
        .split('.')
        .next()?
        .parse()
        .ok()
}

/// Splits a stacked expert tensor into per-expert slices without moving bytes.
fn expert_slices(tensors: &[SlabTensor], experts: usize) -> Vec<ExpertSlice> {
    let mut slices = Vec::new();
    if experts <= 1 {
        return slices;
    }
    for tensor in tensors {
        let Some(layer) = switch_layer(&tensor.name) else {
            continue;
        };
        let len = tensor.len / experts as u64;
        if len == 0 || tensor.len % experts as u64 != 0 {
            continue;
        }
        for expert in 0..experts as u16 {
            slices.push(ExpertSlice {
                layer,
                expert,
                offset: tensor.offset + u64::from(expert) * len,
                len,
                bits: tensor.quant.map_or(0, |quant| quant.bits),
            });
        }
    }
    slices
}

fn expert_records(tensors: &[SlabTensor]) -> Vec<ExpertRecord> {
    let mut records: Vec<ExpertRecord> = Vec::new();
    for tensor in tensors {
        let Some((layer, expert)) = expert_key(&tensor.name) else {
            continue;
        };
        let start = tensor.offset;
        let end = tensor.end().unwrap_or(start);
        match records.last_mut() {
            // The same expert continues, so it grows the open record.
            Some(record) if record.layer == layer && record.expert == expert => {
                record.len = end.saturating_sub(record.offset);
            }
            _ => records.push(ExpertRecord {
                layer,
                expert,
                offset: start,
                len: tensor.len,
                checksum: 0,
            }),
        }
    }
    records
}

/// Tier for one tensor: packed checkpoints keep their config tier, 16-bit stays 16-bit.
fn tier_for(dtype: SlabDType, slot: Option<u16>, bits: u8, cold_bits: u8) -> Option<u8> {
    // Only packed 32-bit words carry an affine tier; 16-bit tensors stay as they are.
    if dtype != SlabDType::U32 {
        return None;
    }
    // Slotted records ride the cold tier; streamed records are verbatim copies, so they keep their tier.
    if slot.is_some() {
        Some(cold_bits)
    } else {
        Some(bits)
    }
}

/// Affine description for a packed tensor, absent when it stays 16-bit.
fn quant_for(entry: &PackEntry, bits: u8, cold_bits: u8, group_size: u32) -> Result<Option<Quant>> {
    let Some(tier) = tier_for(entry.dtype, entry.slot, bits, cold_bits) else {
        return Ok(None);
    };
    let quant = Quant {
        bits: tier,
        group_size,
        packing: if tier == 6 {
            Packing::OxideSixBit
        } else {
            Packing::MlxWord
        },
    };
    quant.validate(&entry.name)?;
    Ok(Some(quant))
}

/// Round up to a boundary.
fn align_to(value: u64, align: u64) -> u64 {
    if align == 0 {
        return value;
    }
    value.div_ceil(align) * align
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dtype_names_map_to_storage_types() {
        assert_eq!(slab_dtype("BF16").expect("bf16"), SlabDType::Bf16);
        assert_eq!(slab_dtype("U32").expect("u32"), SlabDType::U32);
        assert!(slab_dtype("F64").is_err());
    }

    #[test]
    fn residency_follows_the_name() {
        assert_eq!(
            residency_of("model.layers.1.ple.embedding.weight"),
            Residency::StreamOnly
        );
        assert_eq!(
            residency_of("model.layers.3.experts.7.down_proj.weight"),
            Residency::Streamed
        );
        assert_eq!(
            residency_of("model.layers.3.mlp.switch_mlp.gate_proj.weight"),
            Residency::Streamed
        );
        assert_eq!(
            residency_of("model.layers.3.mlp.switch_mlp.router.weight"),
            Residency::Resident
        );
        assert_eq!(
            residency_of("model.layers.3.self_attn.q_proj.weight"),
            Residency::Resident
        );
    }

    #[test]
    fn only_experts_take_slots() {
        assert_eq!(slot_of("model.layers.17.mlp.down_proj.weight"), None);
        assert_eq!(
            slot_of("model.layers.3.experts.7.down_proj.weight"),
            Some(3)
        );
        assert_eq!(slot_of("model.embed_tokens.weight"), None);
    }

    #[test]
    fn expert_records_land_on_page_boundaries() {
        assert_eq!(align_to(0, RECORD_ALIGN), 0);
        assert_eq!(align_to(1, RECORD_ALIGN), RECORD_ALIGN);
        assert_eq!(align_to(RECORD_ALIGN, RECORD_ALIGN), RECORD_ALIGN);
        assert_eq!(align_to(5, 8), 8);
    }

    #[test]
    fn one_page_aligned_record_holds_each_expert() {
        let entry = |name: &str| PackEntry {
            name: name.into(),
            dtype: SlabDType::U32,
            bytes: 32,
            residency: if name.contains("experts.") {
                Residency::Streamed
            } else {
                Residency::Resident
            },
            slot: slot_of(name),
            bits: Some(4),
            offset: 0,
            shape: Vec::new(),
        };
        let entries: Vec<PackEntry> = vec![
            entry("model.layers.0.mlp.down_proj.weight"),
            entry("model.layers.0.mlp.experts.0.down_proj.weight"),
            entry("model.layers.0.mlp.experts.0.gate_proj.weight"),
            entry("model.layers.0.mlp.experts.1.down_proj.weight"),
            entry("model.layers.0.mlp.experts.1.gate_proj.weight"),
        ];
        let (tensors, _) = layout(&entries, 4, 2, 64).expect("layout");
        let records = expert_records(&tensors);
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].expert, 0);
        assert_eq!(records[0].len, 64);
        assert_eq!(records[1].expert, 1);
        assert_eq!(records[0].offset % RECORD_ALIGN, 0);
        assert_eq!(records[1].offset % RECORD_ALIGN, 0);
        // The second tensor of an expert stays packed after the first.
        assert_ne!(tensors[2].offset % RECORD_ALIGN, 0);
        assert!(records[0].offset <= tensors[1].offset);
        assert!(records[0].end().unwrap() <= records[1].offset);
    }

    #[test]
    fn stacked_switch_mlp_splits_by_expert() {
        let tensor = |name: &str, offset: u64| SlabTensor {
            name: name.into(),
            offset,
            len: 128,
            checksum: 0,
            dtype: SlabDType::U32,
            quant: Some(Quant {
                bits: 4,
                group_size: 64,
                packing: Packing::MlxWord,
            }),
            residency: Residency::Resident,
            slot: None,
            shape: Vec::new(),
        };
        let tensors = vec![
            tensor("model.layers.4.mlp.switch_mlp.gate_proj.weight", 0),
            tensor("model.layers.4.mlp.switch_mlp.up_proj.weight", 128),
        ];
        let slices = expert_slices(&tensors, 2);
        assert_eq!(slices.len(), 4);
        assert_eq!(
            slices[0],
            ExpertSlice {
                layer: 4,
                expert: 0,
                offset: 0,
                len: 64,
                bits: 4
            }
        );
        assert_eq!(
            slices[1],
            ExpertSlice {
                layer: 4,
                expert: 1,
                offset: 64,
                len: 64,
                bits: 4
            }
        );
        assert_eq!(slices[2].offset, 128);
        assert_eq!(slices[3].offset, 192);
    }

    #[test]
    fn a_tied_checkpoint_stores_one_embedding_record() {
        let entry = PackEntry {
            name: "model.embed_tokens.weight".into(),
            dtype: SlabDType::U32,
            bytes: 32,
            residency: Residency::Resident,
            slot: None,
            bits: Some(4),
            offset: 0,
            shape: Vec::new(),
        };
        // Tied checkpoints ship no lm_head tensor, so the slab carries one copy.
        let (tensors, bytes) = layout(&[entry], 4, 2, 64).expect("layout");
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors[0].name, "model.embed_tokens.weight");
        assert!(
            !tensors
                .iter()
                .any(|tensor| tensor.name.starts_with("lm_head"))
        );
        assert_eq!(bytes, 32);
    }

    #[test]
    fn resident_groups_bind_before_streamed_ones() {
        let entry = |name: &str, residency: Residency| PackEntry {
            name: name.into(),
            dtype: SlabDType::U32,
            bytes: 8,
            residency,
            slot: None,
            bits: Some(4),
            offset: 0,
            shape: Vec::new(),
        };
        let mut entries = vec![
            entry(
                "model.layers.0.mlp.experts.0.gate_proj.weight",
                Residency::Streamed,
            ),
            entry(
                "model.layers.0.ple.ple_embedding.0.weight",
                Residency::StreamOnly,
            ),
            entry("model.norm.weight", Residency::Resident),
        ];
        order_entries(&mut entries);
        let names: Vec<_> = entries.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "model.norm.weight",
                "model.layers.0.ple.ple_embedding.0.weight",
                "model.layers.0.mlp.experts.0.gate_proj.weight",
            ]
        );
    }

    #[test]
    fn ple_cache_sizes_from_head_count() {
        let entry = |name: &str| PackEntry {
            name: name.into(),
            dtype: SlabDType::U32,
            bytes: 0,
            residency: Residency::StreamOnly,
            slot: None,
            bits: Some(4),
            offset: 0,
            shape: Vec::new(),
        };
        let entries = vec![
            entry("model.layers.5.ple.ple_embedding.ngram_embedding.0.weight"),
            entry("model.layers.5.ple.ple_embedding.ngram_embedding.1.weight"),
            entry("model.layers.5.ple.ple_embedding.ngram_embedding.0.scales"),
        ];
        let plan = ple_cache_plan(&entries).expect("plan");
        assert_eq!(plan.rows_per_token, 2);
        assert_eq!(plan.floor_rows, 2);
        assert_eq!(plan.cap_rows, 512);
        assert!(ple_cache_plan(&[]).is_none());
    }

    #[test]
    fn a_16_bit_tensor_carries_no_tier() {
        let entry = PackEntry {
            name: "norm.weight".into(),
            dtype: SlabDType::Bf16,
            bytes: 8,
            residency: Residency::Resident,
            slot: None,
            bits: None,
            offset: 0,
            shape: Vec::new(),
        };
        assert!(quant_for(&entry, 4, 2, 64).expect("ok").is_none());
    }

    #[test]
    fn a_streamed_verbatim_tensor_keeps_its_tier() {
        // PLE rows copy 4-bit bytes verbatim, so the record must say 4-bit, not the cold tier.
        let entry = PackEntry {
            name: "layer.ple.ple_embedding.ngram_embedding.0.weight".into(),
            dtype: SlabDType::U32,
            bytes: 8,
            residency: Residency::StreamOnly,
            slot: None,
            bits: None,
            offset: 0,
            shape: Vec::new(),
        };
        let quant = quant_for(&entry, 4, 2, 64).expect("ok").expect("tiered");
        assert_eq!(quant.bits, 4);
        // A slotted expert row really is re-quantized cold.
        let slotted = PackEntry {
            slot: Some(3),
            ..PackEntry {
                bits: None,
                ..entry
            }
        };
        let quant = quant_for(&slotted, 4, 2, 64).expect("ok").expect("tiered");
        assert_eq!(quant.bits, 2);
    }
}
