//! Stages one Qwen4 expert from a slab into the host arena.

use std::env;

use oxide_engine::{ExpertArena, ExpertCache, ExpertStore};
use oxide_io::SlabIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: qwen4_stage <slab> [layer] [expert]")?;
    let layer = args.next().map_or(Ok(0u16), |value| value.parse())?;
    let expert = args.next().map_or(Ok(0u16), |value| value.parse())?;

    let (index, reader) = SlabIndex::open(path.as_ref())?;
    let bytes = index.read_expert(&reader, layer, expert)?;
    let mut cache = ExpertCache::new(1 << 20);
    let cached = cache.load(&index, &reader, layer, expert)?;
    assert_eq!(bytes, cached, "cache returned different bytes");

    // One arena slot holds one whole expert, so its slot index is a kernel row region.
    let arena = ExpertArena::with_slot_bytes(4, bytes.len());
    let mut store = ExpertStore::from_index(&index, arena, 1 << 20)?;
    for staged in 0..4u16 {
        let placement = store.stage(&index, &reader, layer, staged)?;
        println!(
            "slab {} layer {} expert {} bytes {} first {} slots {} slot_bytes {}",
            path,
            layer,
            staged,
            bytes.len(),
            placement.first,
            placement.slots,
            store.arena().slot_bytes()
        );
        assert_eq!(placement.slots, 1);
        assert_eq!(placement.first, u32::from(staged));
        assert_eq!(store.slot_of(layer, staged), Some(placement.first));
    }
    println!("cache {:?}", cache.stats());
    store.clear();
    for staged in 0..4u16 {
        assert_eq!(store.slot_of(layer, staged), None);
    }
    Ok(())
}
