//! Shared zero-dependency ML primitives for all Hoard pure-Rust models.
//!
//! Provides the 12-byte cache-friendly `FlatNode`, `FlatEnsemble` traversal,
//! bounds validation, little-endian readers, and numerically stable sigmoid.

use std::mem::size_of;

/// 12-byte cache-friendly flat decision tree node.
#[derive(Debug, Clone, Copy)]
#[repr(C)]
pub struct FlatNode {
    pub feature: u8, // 255 = leaf
    pub flags: u8,   // bit 0 = default_left (NaN direction)
    pub left: u16,   // relative index within tree
    pub right: u16,  // relative index within tree
    pub _pad: u16,
    pub value: f32, // threshold or leaf value
}

#[derive(Debug, Clone)]
pub struct FlatEnsemble {
    pub tree_offsets: Vec<u32>,
    pub nodes: Vec<FlatNode>,
}

impl FlatEnsemble {
    #[inline]
    pub fn predict_raw(&self, features: &[f32]) -> f64 {
        let mut acc = 0.0f64;
        for &base_u32 in &self.tree_offsets {
            let base = base_u32 as usize;
            let mut idx = 0usize;
            loop {
                let node = &self.nodes[base + idx];
                if node.feature == 255 {
                    acc += node.value as f64;
                    break;
                }
                let x = features[node.feature as usize];
                if x.is_nan() {
                    idx = if (node.flags & 1) != 0 {
                        node.left as usize
                    } else {
                        node.right as usize
                    };
                } else if x <= node.value {
                    idx = node.left as usize;
                } else {
                    idx = node.right as usize;
                }
            }
        }
        acc
    }

    pub fn memory_bytes(&self) -> usize {
        self.tree_offsets.len() * size_of::<u32>() + self.nodes.len() * size_of::<FlatNode>()
    }
}

#[allow(dead_code)]
#[inline]
pub fn sigmoid_f64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let z = x.exp();
        z / (1.0 + z)
    }
}

// ---- binary container readers

pub fn read_u16(bytes: &[u8], off: &mut usize) -> Result<u16, String> {
    if *off + 2 > bytes.len() {
        return Err("unexpected EOF reading u16".into());
    }
    let v = u16::from_le_bytes([bytes[*off], bytes[*off + 1]]);
    *off += 2;
    Ok(v)
}

pub fn read_u32(bytes: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > bytes.len() {
        return Err("unexpected EOF reading u32".into());
    }
    let v = u32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

#[allow(dead_code)]
pub fn read_f32(bytes: &[u8], off: &mut usize) -> Result<f32, String> {
    if *off + 4 > bytes.len() {
        return Err("unexpected EOF reading f32".into());
    }
    let v = f32::from_le_bytes(bytes[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

pub fn read_ensemble(
    bytes: &[u8],
    off: &mut usize,
    num_trees: usize,
    num_nodes: usize,
) -> Result<FlatEnsemble, String> {
    let mut tree_offsets = Vec::with_capacity(num_trees);
    for _ in 0..num_trees {
        tree_offsets.push(read_u32(bytes, off)?);
    }
    let mut nodes = Vec::with_capacity(num_nodes);
    for _ in 0..num_nodes {
        if *off + 12 > bytes.len() {
            return Err("unexpected EOF reading FlatNode".into());
        }
        let feature = bytes[*off];
        let flags = bytes[*off + 1];
        let left = u16::from_le_bytes([bytes[*off + 2], bytes[*off + 3]]);
        let right = u16::from_le_bytes([bytes[*off + 4], bytes[*off + 5]]);
        let _pad = u16::from_le_bytes([bytes[*off + 6], bytes[*off + 7]]);
        let value = f32::from_le_bytes(bytes[*off + 8..*off + 12].try_into().unwrap());
        *off += 12;
        nodes.push(FlatNode {
            feature,
            flags,
            left,
            right,
            _pad,
            value,
        });
    }
    Ok(FlatEnsemble {
        tree_offsets,
        nodes,
    })
}

/// Validates every tree node feature index and child offset so a corrupt binary can never panic.
pub fn validate_ensemble(ens: &FlatEnsemble, max_features: usize) -> Result<(), String> {
    for (ti, &base_u32) in ens.tree_offsets.iter().enumerate() {
        let base = base_u32 as usize;
        let end = ens
            .tree_offsets
            .get(ti + 1)
            .map(|&v| v as usize)
            .unwrap_or(ens.nodes.len());
        if base >= ens.nodes.len() || end > ens.nodes.len() || base >= end {
            return Err("corrupt tree offset bounds in model".into());
        }
        let tree_len = end - base;
        for n in &ens.nodes[base..end] {
            if n.feature != 255
                && ((n.feature as usize) >= max_features
                    || (n.left as usize) >= tree_len
                    || (n.right as usize) >= tree_len)
            {
                return Err("corrupt node feature/child index in model".into());
            }
        }
    }
    Ok(())
}
