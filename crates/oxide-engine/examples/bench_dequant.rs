use std::sync::Arc;
use std::time::Instant;
#[inline(never)]
fn dequant_row_into(
    packed: &[u8],
    scale: &[u8],
    bias: &[u8],
    cols: usize,
    group: usize,
    out: &mut Vec<f32>,
) {
    let words = cols / 8;
    out.clear();
    out.resize(cols, 0.0);
    let groups = cols / group;
    if group == 64 {
        for g in 0..groups {
            let at = g * 2;
            let s = f32::from_bits(u32::from(u16::from_le_bytes([scale[at], scale[at + 1]])) << 16);
            let b = f32::from_bits(u32::from(u16::from_le_bytes([bias[at], bias[at + 1]])) << 16);
            let base_word = g * 8;
            for w in 0..8 {
                let word = base_word + w;
                let base = word * 4;
                let raw = u32::from_le_bytes([
                    packed[base],
                    packed[base + 1],
                    packed[base + 2],
                    packed[base + 3],
                ]);
                let index = word * 8;
                let mut shift = 0u32;
                for nibble in 0..8 {
                    let code = ((raw >> shift) & 0xf) as f32;
                    out[index + nibble] = code * s + b;
                    shift += 4;
                }
            }
        }
    }
}
fn main() {
    let vocab = 10_000_019usize;
    let cols = 128usize;
    let group = 64usize;
    let words = cols / 8;
    let mut tables = Vec::new();
    for t in 0..16 {
        let mut weight = vec![0u8; vocab * words * 4];
        for b in weight.iter_mut().step_by(4096) {
            *b = (t as u8).wrapping_add(1);
        }
        let scales = vec![0x3cu8; vocab * (cols / group) * 2];
        let biases = vec![0x3cu8; vocab * (cols / group) * 2];
        tables.push(Arc::new((weight, scales, biases)));
    }
    println!("allocated");
    let ids: Vec<usize> = (0..1800).map(|i| (i * 987654321usize) % vocab).collect();
    let start = Instant::now();
    std::thread::scope(|scope| {
        for (t, table) in tables.iter().enumerate() {
            let table = Arc::clone(table);
            let ids = &ids;
            scope.spawn(move || {
                let (weight, scales, biases) = table.as_ref();
                let mut fetched: Vec<(usize, Vec<f32>)> = Vec::with_capacity(ids.len());
                for &id in ids {
                    let id2 = (id + t * 7919) % vocab;
                    let at = id2 * words * 4;
                    let side = id2 * (cols / group) * 2;
                    let mut out = Vec::new();
                    dequant_row_into(
                        &weight[at..at + words * 4],
                        &scales[side..side + 4],
                        &biases[side..side + 4],
                        cols,
                        group,
                        &mut out,
                    );
                    fetched.push((id2, out));
                }
                std::hint::black_box(&fetched);
            });
        }
    });
    println!(
        "16x1800 rows {:?} ({:.1} us/row/thread)",
        start.elapsed(),
        start.elapsed().as_secs_f64() * 1e6 / 1800.0
    );
}
