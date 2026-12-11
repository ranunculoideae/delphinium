use super::*;

fn device_address(b: &Buffer) -> Result<Handle> {
    if b.kind == Kind::Device {
        Ok(b.p)
    } else {
        Ok(b.alias()?.base)
    }
}
fn launch(f: Handle, s: &Stream, blocks: usize, args: &mut [Handle]) -> Result<()> {
    launch_group(f, s, blocks, 256, args)
}
fn launch_group(
    f: Handle,
    s: &Stream,
    blocks: usize,
    threads: u32,
    args: &mut [Handle],
) -> Result<()> {
    check(
        unsafe {
            hipModuleLaunchKernel(
                f,
                blocks as u32,
                1,
                1,
                threads,
                1,
                1,
                0,
                s.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        },
        "scatter launch",
    )
}

pub struct Indexed {
    _owner: Publisher,
    function: Handle,
    tiled: Handle,
    short: Handle,
    bitmap: Handle,
    writer: Handle,
}
impl Indexed {
    pub fn load() -> Result<Self> {
        let owner = Publisher::load()?;
        let find = |name: &CStr| {
            let mut f = ptr::null_mut();
            check(
                unsafe { hipModuleGetFunction(&mut f, owner.module, name.as_ptr()) },
                "scatter symbol",
            )?;
            Ok::<_, String>(f)
        };
        let function = find(c"copy_indexed")?;
        let tiled = find(c"copy_tiles")?;
        let short = find(c"copy_short_rows")?;
        let bitmap = find(c"copy_dirty_bitmap")?;
        let writer = find(c"mirror_writer")?;
        Ok(Self {
            _owner: owner,
            function,
            tiled,
            short,
            bitmap,
            writer,
        })
    }
    pub fn mirror_writer(
        &self,
        stream: &Stream,
        mirrors: (&Buffer, Option<&Buffer>),
        records: (&Buffer, usize),
        dispatch: [u32; 4],
    ) -> Result<()> {
        let [count, mut stride, mut width, mut seed] = dispatch;
        let (local, host) = mirrors;
        let pages = local.len / 65536;
        if !pages.is_power_of_two()
            || host.is_some_and(|h| local.len != h.len)
            || (host.is_none() && width != 16384)
            || !local.len.is_multiple_of(65536)
            || pages > 65536
            || records.1 + count as usize > records.0.len / 4
            || count == 0
            || count as usize > pages
            || stride & 1 == 0
            || !(1..=16384).contains(&width)
        {
            return Err("invalid mirror writer geometry".into());
        }
        let mut page_mask = (pages - 1) as u32;
        let mut local = device_address(local)?;
        let mut host = host
            .map(device_address)
            .transpose()?
            .unwrap_or(ptr::null_mut());
        let mut records = device_address(records.0)?.wrapping_byte_add(records.1 * 4);
        let blocks = count as usize * width.div_ceil(1024) as usize;
        let mut args = [
            ptr::addr_of_mut!(local).cast(),
            ptr::addr_of_mut!(host).cast(),
            ptr::addr_of_mut!(records).cast(),
            ptr::addr_of_mut!(page_mask).cast(),
            ptr::addr_of_mut!(stride).cast(),
            ptr::addr_of_mut!(width).cast(),
            ptr::addr_of_mut!(seed).cast(),
        ];
        launch(self.writer, stream, blocks, &mut args)
    }
    pub fn copy_dirty_bitmap(
        &self,
        stream: &Stream,
        mirrors: (&Buffer, &Buffer),
        metadata: (&Buffer, &Buffer),
    ) -> Result<()> {
        let (dst, src) = mirrors;
        let (mask, returned) = metadata;
        let pages = src.len / 65536;
        if dst.len != src.len
            || !src.len.is_multiple_of(65536)
            || !pages.is_multiple_of(128)
            || pages == 0
            || pages > 2048
        {
            return Err("unsupported bitmap mirror geometry".into());
        }
        let bitmap_bytes = pages * 2;
        if mask.len < bitmap_bytes || returned.len < bitmap_bytes {
            return Err("undersized dirty bitmap allocation".into());
        }
        let mut d = device_address(dst)?;
        let mut s = device_address(src)?;
        let mut input = device_address(mask)?;
        let mut output = device_address(returned)?;
        let mut args = [
            ptr::addr_of_mut!(d).cast(),
            ptr::addr_of_mut!(s).cast(),
            ptr::addr_of_mut!(input).cast(),
            ptr::addr_of_mut!(output).cast(),
        ];
        launch_group(self.bitmap, stream, pages * 16, 64, &mut args)
    }
    pub fn copy(
        &self,
        s: &Stream,
        dst: &Buffer,
        src: &Buffer,
        list: (&Buffer, usize),
        width: usize,
        rows: usize,
    ) -> Result<()> {
        let (list, first) = list;
        assert!(width.is_multiple_of(16) && (first + rows) * 4 <= list.len);
        let mut d = device_address(dst)?;
        let mut p = device_address(src)?;
        let mut ids = device_address(list)?.wrapping_byte_add(first * 4);
        let mut w = (width / 16) as u32;
        let mut total = w * rows as u32;
        let mut args = [
            ptr::addr_of_mut!(d).cast(),
            ptr::addr_of_mut!(p).cast(),
            ptr::addr_of_mut!(ids).cast(),
            ptr::addr_of_mut!(w).cast(),
            ptr::addr_of_mut!(total).cast(),
        ];
        launch(self.function, s, (total as usize).div_ceil(256), &mut args)
    }
    pub fn tuned(
        &self,
        s: &Stream,
        dst: (&Buffer, usize),
        src: (&Buffer, usize),
        list: Option<(&Buffer, usize)>,
        shape: (usize, usize, usize),
    ) -> Result<()> {
        let (width, pitch, rows) = shape;
        let mut d = device_address(dst.0)?.wrapping_byte_add(dst.1);
        let mut p = device_address(src.0)?.wrapping_byte_add(src.1);
        assert!(
            width <= pitch
                && dst.1 + pitch * rows <= dst.0.len
                && src.1 + width * rows <= src.0.len
        );
        if width <= 64 {
            assert!(list.is_none());
            let (mut w, mut stride, mut count) = (width as u32, pitch as u32, rows as u32);
            let mut args = [
                ptr::addr_of_mut!(d).cast(),
                ptr::addr_of_mut!(p).cast(),
                ptr::addr_of_mut!(w).cast(),
                ptr::addr_of_mut!(stride).cast(),
                ptr::addr_of_mut!(count).cast(),
            ];
            launch(self.short, s, rows.div_ceil(16), &mut args)
        } else {
            assert!(width.is_power_of_two() && pitch.is_power_of_two());
            let mut ids = match list {
                Some((b, first)) => {
                    assert!((first + rows) * 4 <= b.len);
                    device_address(b)?.wrapping_byte_add(first * 4)
                }
                None => ptr::null_mut(),
            };
            let mut row_shift = (width / 16).trailing_zeros();
            let mut pitch_shift = (pitch / 16).trailing_zeros();
            let mut count = (width / 16 * rows) as u32;
            let mut args = [
                ptr::addr_of_mut!(d).cast(),
                ptr::addr_of_mut!(p).cast(),
                ptr::addr_of_mut!(ids).cast(),
                ptr::addr_of_mut!(row_shift).cast(),
                ptr::addr_of_mut!(pitch_shift).cast(),
                ptr::addr_of_mut!(count).cast(),
            ];
            launch_group(self.tiled, s, (count as usize).div_ceil(256), 64, &mut args)
        }
    }
}
