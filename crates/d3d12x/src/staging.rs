//! Delphinium's device and submission clock for memmap's immutable upload snapshots.
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

pub(crate) use memmap::staging::{Made, Piece};
pub(crate) type Staging = memmap::staging::Staging<Device>;
pub(crate) type Want = memmap::staging::Want<Device>;

pub(crate) struct Device;
// SAFETY: upload_buffer returns a persistent CPU mapping and finished() is the
// runtime's retirement watermark for all submissions that took arena pieces.
unsafe impl memmap::staging::UploadDevice for Device {
    fn finished() -> u64 {
        crate::host::finished()
    }

    fn allocate(bytes: u64, arena_name: Option<&'static str>) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = crate::host::host()?.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if let Some(name) = arena_name {
            crate::host::name(&buffer, || name.into());
        }
        Some((buffer, data))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn draining_all_cuts_protects_only_the_arenas_used_by_that_submission() {
        const MIB: u64 = 1 << 20;
        let mut staging = Staging::new("drain test", |_, _| {});
        let cut = |staging: &mut Staging| match staging.cut(4 * MIB) {
            Ok(piece) => piece,
            Err(want) => staging.cut_with(4 * MIB, want.make().unwrap()).ok().unwrap(),
        };
        let first = cut(&mut staging);
        for _ in 0..3 {
            assert_eq!(cut(&mut staging).arena, first.arena);
        }
        let second = cut(&mut staging);
        assert_ne!(first.arena, second.arena);
        staging.take_all(10);
        assert!(staging.trim(9, 0).is_empty());
        assert!(staging.trim(9, 5000).is_empty());
        assert_eq!(cut(&mut staging).arena, second.arena);
        staging.take_all(20);
        assert!(staging.trim(10, 5000).is_empty());
        assert_eq!(staging.trim(10, 10000).as_slice(), &[first.buffer]);
    }

    #[test]
    #[ignore = "requires D3D12 upload buffers"]
    fn trimming_a_spare_preserves_the_indices_of_queued_uploads() {
        let mut staging = Staging::new("test upload", |_, _| {});
        const ARENA_PIECE_MOST: u64 = 4 << 20;
        const ARENA: u64 = 16 << 20;
        const IDLE_MS: u64 = 5000;
        let make = || Staging::new("test upload", |_, _| {}).cut(ARENA_PIECE_MOST).err().unwrap().make().unwrap();
        let first = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        for _ in 1..ARENA / ARENA_PIECE_MOST {
            let piece = staging.cut(ARENA_PIECE_MOST).ok().unwrap();
            staging.taken(piece.arena, 7);
        }
        let active = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(first.arena, Some(0));
        assert_eq!(active.arena, Some(1));

        assert!(staging.trim(7, IDLE_MS).is_empty());
        staging.taken(first.arena, 8);
        assert!(staging.trim(7, IDLE_MS * 2).is_empty());
        assert!(staging.trim(8, IDLE_MS * 3).is_empty());
        let released = staging.trim(8, IDLE_MS * 4);
        assert_eq!(released.as_slice(), &[first.buffer]);

        staging.taken(active.arena, 9);
        let replacement = staging.cut_with(ARENA_PIECE_MOST, make()).ok().unwrap();
        assert_eq!(replacement.arena, active.arena);
        assert!(staging.trim(8, IDLE_MS * 5).is_empty());
    }
}
