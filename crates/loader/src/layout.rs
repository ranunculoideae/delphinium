//! Field locations used when preparing a copy of a PE32+ image for Windows.

use std::mem::{offset_of, size_of};

use object::pe::{
    ImageDataDirectory, ImageDosHeader, ImageFileHeader, ImageOptionalHeader64, ImageTlsDirectory64,
};

const DOS_E_LFANEW: usize = offset_of!(ImageDosHeader, e_lfanew);
const NT_SIGNATURE_SIZE: usize = size_of::<u32>();
const FILE_HEADER_SIZE: usize = size_of::<ImageFileHeader>();
const FILE_HEADER_SIZE_OF_OPTIONAL_HEADER: usize =
    offset_of!(ImageFileHeader, size_of_optional_header);
pub const FILE_HEADER_CHARACTERISTICS: usize = offset_of!(ImageFileHeader, characteristics);
pub const OPT_ADDRESS_OF_ENTRY_POINT: usize =
    offset_of!(ImageOptionalHeader64, address_of_entry_point);
pub const OPT_CHECKSUM: usize = offset_of!(ImageOptionalHeader64, check_sum);
pub const OPT_DLL_CHARACTERISTICS: usize = offset_of!(ImageOptionalHeader64, dll_characteristics);
const OPT_NUMBER_OF_RVA_AND_SIZES: usize =
    offset_of!(ImageOptionalHeader64, number_of_rva_and_sizes);
const OPT_DATA_DIRECTORY: usize = size_of::<ImageOptionalHeader64>();
pub const DATA_DIRECTORY_SIZE: usize = size_of::<ImageDataDirectory>();
pub const TLS64_ADDRESS_OF_CALLBACKS: usize =
    offset_of!(ImageTlsDirectory64, address_of_call_backs);

/// Offset of the optional header from the start of the file.
pub fn optional_header_offset(data: &[u8]) -> Option<usize> {
    let lfanew = read_u32(data, DOS_E_LFANEW)? as usize;
    lfanew.checked_add(NT_SIGNATURE_SIZE + FILE_HEADER_SIZE)
}

/// Offset of the file header from the start of the file.
pub fn file_header_offset(data: &[u8]) -> Option<usize> {
    let lfanew = read_u32(data, DOS_E_LFANEW)? as usize;
    lfanew.checked_add(NT_SIGNATURE_SIZE)
}

/// Offset of data directory `index` from the start of the file.
pub fn data_directory_offset(data: &[u8], index: usize) -> Option<usize> {
    let file = file_header_offset(data)?;
    let size_of_opt =
        read_u16(data, file.checked_add(FILE_HEADER_SIZE_OF_OPTIONAL_HEADER)?)? as usize;
    let opt = optional_header_offset(data)?;
    let count = read_u32(data, opt.checked_add(OPT_NUMBER_OF_RVA_AND_SIZES)?)? as usize;
    if index >= count {
        return None;
    }
    let rel = OPT_DATA_DIRECTORY.checked_add(index.checked_mul(DATA_DIRECTORY_SIZE)?)?;
    if rel.checked_add(DATA_DIRECTORY_SIZE)? > size_of_opt {
        return None;
    }
    let at = opt.checked_add(rel)?;
    if at.checked_add(DATA_DIRECTORY_SIZE)? > data.len() {
        return None;
    }
    Some(at)
}

pub fn read_u16(data: &[u8], at: usize) -> Option<u16> {
    let end = at.checked_add(2)?;
    Some(u16::from_le_bytes(data.get(at..end)?.try_into().ok()?))
}

pub fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    let end = at.checked_add(4)?;
    Some(u32::from_le_bytes(data.get(at..end)?.try_into().ok()?))
}

pub fn read_u64(data: &[u8], at: usize) -> Option<u64> {
    let end = at.checked_add(8)?;
    Some(u64::from_le_bytes(data.get(at..end)?.try_into().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_pe_header(size_of_opt: u16, num_rva_and_sizes: u32, total_len: usize) -> Vec<u8> {
        let mut buf = vec![0u8; total_len];
        let lfanew: u32 = 0x40;
        buf[DOS_E_LFANEW..DOS_E_LFANEW + 4].copy_from_slice(&lfanew.to_le_bytes());
        let file = lfanew as usize + NT_SIGNATURE_SIZE;
        buf[file + 16..file + 18].copy_from_slice(&size_of_opt.to_le_bytes());
        let opt = file + FILE_HEADER_SIZE;
        buf[opt + OPT_NUMBER_OF_RVA_AND_SIZES..opt + OPT_NUMBER_OF_RVA_AND_SIZES + 4]
            .copy_from_slice(&num_rva_and_sizes.to_le_bytes());
        buf
    }

    #[test]
    fn returns_valid_in_bounds_data_directory_offset() {
        let size_of_opt = (OPT_DATA_DIRECTORY + 16 * DATA_DIRECTORY_SIZE) as u16;
        let opt = 0x40 + NT_SIGNATURE_SIZE + FILE_HEADER_SIZE;
        let buf = minimal_pe_header(size_of_opt, 16, opt + size_of_opt as usize);
        assert_eq!(
            data_directory_offset(&buf, object::pe::IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT),
            Some(
                opt + OPT_DATA_DIRECTORY
                    + object::pe::IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT * DATA_DIRECTORY_SIZE
            )
        );
    }

    #[test]
    fn rejects_directory_past_size_of_optional_header() {
        // Only 6 data directories fit inside SizeOfOptionalHeader (112 + 6*8 = 160),
        // even though NumberOfRvaAndSizes claims 16 and the buffer is larger (section table follows).
        let size_of_opt = (OPT_DATA_DIRECTORY + 6 * DATA_DIRECTORY_SIZE) as u16;
        let buf = minimal_pe_header(size_of_opt, 16, 0x200);
        assert!(data_directory_offset(&buf, object::pe::IMAGE_DIRECTORY_ENTRY_BASERELOC).is_some());
        assert_eq!(
            data_directory_offset(&buf, object::pe::IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT),
            None
        );
    }

    #[test]
    fn rejects_directory_past_end_of_buffer() {
        // Buffer ends immediately after NumberOfRvaAndSizes (0x40 + 4 + 20 + 112 = 0xC8).
        let size_of_opt = (OPT_DATA_DIRECTORY + 16 * DATA_DIRECTORY_SIZE) as u16;
        let buf = minimal_pe_header(size_of_opt, 16, 0xC8);
        assert_eq!(
            data_directory_offset(&buf, object::pe::IMAGE_DIRECTORY_ENTRY_IMPORT),
            None
        );
        assert_eq!(
            data_directory_offset(&buf, object::pe::IMAGE_DIRECTORY_ENTRY_BOUND_IMPORT),
            None
        );
    }
}
