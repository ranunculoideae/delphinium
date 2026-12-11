pub const COUNT: usize = 64;

#[inline]
pub fn index(slot: u32) -> usize {
    slot as usize & (COUNT - 1)
}
