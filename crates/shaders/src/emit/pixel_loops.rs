/// Allow up to 256 passes for counted pixel loops that process a record
/// range or sample sequence. Other pixel loops retain the shorter watchdog.
/// Look for a backward SCC branch before inspecting either end of its loop.
pub fn extended_pixel_loop(code: &[u8]) -> Option<(usize, u32)> {
    // Build a bit mask of backward s_cbranch_scc0/1 instructions.
    // LLVM can compare groups of words together on the common no-match path.
    for (group, words) in code.as_chunks::<4>().0.chunks(32).enumerate() {
        let mut branches = words.iter().enumerate().fold(0u32, |bits, (i, &w)| {
            bits | (u32::from(u32::from_le_bytes(w) & 0xfffe8000 == 0xbf848000) << i)
        });
        while branches != 0 {
            let i = branches.trailing_zeros() as usize;
            branches &= branches - 1;
            let branch = u32::from_le_bytes(words[i]);
            let end = group * 128 + i * 4;
            let Some(start) = (end + 4).checked_add_signed(branch as i16 as isize * 4) else {
                continue;
            };
            if start + 24 <= end && counted_range(code, start, end, branch >> 16 == 0xbf84) {
                return Some((start, 256));
            }
        }
    }
    None
}

fn counted_range(code: &[u8], start: usize, end: usize, scalar_exit: bool) -> bool {
    let head = |offset| at(code, start + offset);
    let tail = |offset| at(code, end - offset);
    let increment = |reg: u32| 0x81008100 | reg << 16 | reg;
    if scalar_exit {
        // s_add_i32 address, base, index / v_mov / v_med3_u32 / readfirstlane.
        // The same index is incremented and compared against the record count.
        let index = tail(4) & 255;
        let address = (head(0) >> 16) & 127;
        return tail(4) & 0xffff0000 == 0xbf090000
            && tail(8) == increment(index)
            && head(0) & 0xff80ff00 == 0x81000000 | index << 8
            && head(4) & 0xfe01ffff == 0x7e000200 | index
            && head(8) & 0xffffff00 == 0xd5590000
            && head(12) & 0x3ffff == 128 << 9 | address
            && head(16) == 0x7e000500 | address << 17 | (head(8) & 255);
    }

    // Restore the active lanes at the header and remove finished lanes
    // with s_andn2_b64 after v_cmpx_eq_u32 at the back edge.
    let mask = (head(0) >> 8) & 255;
    if head(0) >> 16 != 0x87fe || tail(4) != 0x8a807e00 | mask << 16 | mask {
        return false;
    }
    let compare = if tail(8) == 0xbf800000 {
        tail(12)
    } else {
        tail(8)
    };
    if compare & 0xfffe0000 != 0x7da40000 {
        return false;
    }
    let index = compare & 255;
    if compare & 256 == 0 {
        // Convert the sample number to float and reverse its bits for
        // the second coordinate of a low-discrepancy sequence.
        return head(8) & 0xfe01ffff == 0x7e000c00 | index
            && head(12) & 0xff80ffff == 0xbe800b00 | index
            && tail(16) == increment(index);
    }

    // Two adjacent dwords of each record are loaded by the same VGPR
    // before advancing that index by one.
    let mut pc = start + 4;
    while pc < end && at(code, pc) == 0xbf800000 {
        pc += 4;
    }
    pc + 16 < end
        && at(code, pc) == 0xe0302000
        && at(code, pc + 8) == 0xe0302004
        && at(code, pc + 4) & 255 == index
        && at(code, pc + 12) & 255 == index
        && (pc + 16..end)
            .step_by(4)
            .any(|p| at(code, p) == 0x4a000081 | index << 17 | index << 9)
}

fn at(code: &[u8], pc: usize) -> u32 {
    u32::from_le_bytes(code[pc..pc + 4].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(words: &mut [u32], change: usize) {
        let limit = |w: &[u32]| {
            extended_pixel_loop(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        };
        assert_eq!(limit(words), Some((0, 256)));
        words[change] ^= 1;
        assert_eq!(limit(words), None);
        words[change] ^= 1;
        *words.last_mut().unwrap() = 0xbf858000;
        assert_eq!(limit(words), None);
    }

    #[test]
    fn record_address_uses_the_loop_counter() {
        check(
            &mut [
                0x81245e49, 0x7e3a025e, 0xd559000c, 0x01210024, 0x7e48050c, 0x815e815e, 0xbf092b5e,
                0xbf84fff8,
            ],
            5,
        );
    }

    #[test]
    fn sample_number_is_reversed_and_incremented() {
        check(
            &mut [
                0x87fe1800, 0xbf800000, 0x7e560c25, 0xbe800b25, 0x81258125, 0xbe80047e, 0x7da41425,
                0x8a987e18, 0xbf85fff7,
            ],
            3,
        );
    }

    #[test]
    fn paired_loads_advance_the_compared_index() {
        check(
            &mut [
                0x87fe1608, 0xbf800000, 0xe0302000, 0x80010801, 0xe0302004, 0x80011101, 0x4a020281,
                0x7da40901, 0xbf800000, 0x8a967e16, 0xbf85fff5,
            ],
            5,
        );
    }
}
