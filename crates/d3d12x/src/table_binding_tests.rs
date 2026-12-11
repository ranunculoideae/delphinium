use super::{Built, Counts, LASTS_SHIFT, Lasts, OWED};

fn table(slots: usize) -> Built {
    let entries = (0..slots as u32)
        .map(|slot| {
            let lasts = match slot % 4 {
                0 => Lasts::Counts,
                1 => Lasts::Opening,
                _ => Lasts::List,
            };
            slot | (lasts as u32) << LASTS_SHIFT
        })
        .collect();
    let mut table = Built {
        entries,
        words: vec![0; slots],
        ..Built::default()
    };
    table.owe();
    table
}

#[test]
fn invalidating_descriptor_reads_preserves_unrelated_work() {
    let mut table = table(67);
    table.entries[66] |= OWED;
    table.owe();
    for (buffers, textures, objects) in [(0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)] {
        table.update_counts(Counts {
            buffers,
            textures,
            objects,
            ..Counts::default()
        });
        let mut expected = 0;
        for slot in 0..67 {
            let owed = slot == 66
                || (slot % 4 == 0 && buffers + textures > 0)
                || (slot % 4 == 1 && objects > 0);
            assert_eq!(table.owes(slot as u32), owed);
            assert_eq!(table.entries[slot] & OWED != 0, owed);
            expected += u32::from(owed);
        }
        let expected = expected;
        assert_eq!(table.owed, expected);
    }
}

#[test]
fn read_only_textures_survive_writable_texture_invalidation() {
    let entries = vec![
        0 | (Lasts::Counts as u32) << LASTS_SHIFT,
        1 | (Lasts::ReadOnly as u32) << LASTS_SHIFT,
        2 | (Lasts::List as u32) << LASTS_SHIFT,
    ];
    let mut table = Built {
        entries,
        words: vec![0; 3],
        ..Built::default()
    };
    table.owe();
    assert_eq!(table.owed, 0);

    // Writable texture / buffer invalidation must re-owe slot 0 only, not ReadOnly slot 1.
    table.update_counts(Counts { textures: 1, buffers: 1, ..Counts::default() });
    assert!(table.owes(0));
    assert!(!table.owes(1));
    assert!(!table.owes(2));
    assert_eq!(table.owed, 1);

    // Only a read-only texture write re-owes slot 1.
    table.update_counts(Counts { textures: 1, buffers: 1, ro_textures: 1, ..Counts::default() });
    assert!(table.owes(0));
    assert!(table.owes(1));
    assert!(!table.owes(2));
    assert_eq!(table.owed, 2);
}
