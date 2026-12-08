//! The slab accepts the tier and group pair the packing can actually read.

use oxide_io::slab::{Packing, Quant};

#[test]
fn six_bit_groups_are_multiples_of_five() {
    let quant = Quant {
        bits: 6,
        group_size: 60,
        packing: Packing::OxideSixBit,
    };
    assert!(
        quant.validate("blk.0.weight").is_ok(),
        "group 60 is five whole 6-bit words"
    );
}

#[test]
fn six_bit_with_a_word_packing_is_refused() {
    let quant = Quant {
        bits: 6,
        group_size: 64,
        packing: Packing::MlxWord,
    };
    let error = quant.validate("blk.0.weight").expect_err("refused");
    assert!(format!("{error}").contains("blk.0.weight"), "{error}");
    assert!(format!("{error}").contains("oxide-6bit"), "{error}");
}

#[test]
fn six_bit_with_a_power_of_two_group_is_refused() {
    let quant = Quant {
        bits: 6,
        group_size: 64,
        packing: Packing::OxideSixBit,
    };
    let error = quant.validate("blk.0.weight").expect_err("refused");
    assert!(format!("{error}").contains("group_size 64"), "{error}");
}

#[test]
fn four_bit_keeps_power_of_two_groups() {
    assert!(
        Quant {
            bits: 4,
            group_size: 128,
            packing: Packing::MlxWord
        }
        .validate("w")
        .is_ok()
    );
    assert!(
        Quant {
            bits: 4,
            group_size: 60,
            packing: Packing::MlxWord
        }
        .validate("w")
        .is_err()
    );
}
