//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and settings, [`build`]),
//! and by the rules by hash that apply to the container's program
//! (`shaders::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through a rebuild, and a rule by hash edited, added or removed translates
//! again only the programs it applies to. A translator's entries are one
//! pack of `shaders` (`shaders::cache`), named by the translator; an entry that
//! does not read back is translated again. A program
//! translated for a mesh pipeline whose stages exchange only what its pixel program
//! reads (`shaders::emit::feeding`) is keyed by that too.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use shaders::{Cache, CacheKey};
use shaders::emit::{HostShader, StaticSampler, UserData};
use shaders::resource::RootIndexedView;
use shaders::{HwStage, RootType};

static DIR: OnceLock<PathBuf> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// This translator's pack in the folder, opened at the first translation (the
/// host is made by then, [`build`]).
fn cache() -> Option<&'static Cache> {
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    let dir = DIR.get()?;
    CACHE
        .get_or_init(|| {
            let name = &blake3::Hash::from_bytes(*build()).to_hex()[..16];
            Cache::open(dir, name)
                .inspect_err(
                    |e| tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
                )
                .ok()
        })
        .as_ref()
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies this translator: the BLAKE3 of its sources
/// (`shaders::sources`: the rules by hash are not among them, each
/// program's key takes its own, [`cached`]), of this file (the entries' encoding), of
/// the package version, and of the host facts a translation depends on (the view heap's
/// null slot and the end of the title's slots there, the host's wave size).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let mut hash = blake3::Hasher::new();
        for source in shaders::sources().iter().copied().chain([include_str!("shader_cache.rs")]) {
            hash.update(&(source.len() as u64).to_le_bytes());
            hash.update(source.as_bytes());
        }
        hash.update(env!("CARGO_PKG_VERSION").as_bytes());
        // So are the view heap's null slot (it differs by host GPU) and the
        // null slot that ends the title's slots there (it follows from the
        // host's own regions, `descriptor/host.rs`): a translation cached
        // with another clamp must not be served.
        crate::descriptor::host::probe_view_limit();
        hash.update(&shaders::emit::view_heap_limit().to_le_bytes());
        hash.update(&shaders::emit::view_title_limit().to_le_bytes());
        // And whether the host runs waves of 32 (wave64 programs are made
        // for them then): known once the host is made, as it is now.
        hash.update(&[u8::from(shaders::emit::host_uses_wave32()), u8::from(shaders::emit::nvidia_wine()), u8::from(shaders::emit::transposed_gradients())]);
        *hash.finalize().as_bytes()
    })
}

/// The translation of a console shader container, from the cache when
/// there is one; `link`: as `shaders::emit::feeding` takes it.
pub(crate) fn host_shader(container: &[u8], link: Option<u128>) -> Result<HostShader, String> {
    let translate = |c: &[u8]| shaders::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", link, translate)
}

/// The quad mask variant of a pixel program's translation
/// (`shaders::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8], link: Option<u128>) -> Result<HostShader, String> {
    let translate = |c: &[u8]| shaders::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", link, translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    link: Option<u128>,
    translate: impl Fn(&[u8]) -> Result<HostShader, String>,
) -> Result<HostShader, String> {
    let translate = |c: &[u8]| shaders::emit::feeding(link, || translate(c));
    match cache() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            shaders::emit::host_uses_wave32(),
            &shaders::emit::rules_for(container),
            link,
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// `rules`: the digest of the rules by hash that apply to the
/// container's program (`shaders::emit::rules_for`); `link`: what `translate` translates
/// the program to exchange (`shaders::emit::feeding`), part of its key.
#[allow(clippy::too_many_arguments)]
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    rules: &[u8; 32],
    link: Option<u128>,
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String>,
) -> Result<HostShader, String> {
    let wave = [u8::from(wave32)];
    let link = link.map_or(vec![0], |l| [&[1][..], &l.to_le_bytes()].concat());
    // Version 1 did not distinguish translations made for 32-lane hosts; version 2 had a
    // diagnostics mark in its key.
    let key = CacheKey::new(id, 3, &[build, &wave, rules, &link, container]);
    if let Some(shader) = cache.get(&key).and_then(|bytes| decode(&bytes)) {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(shader);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let shader = translate(container)?;
    if let Err(e) = cache.put(&key, &encode(&shader)) {
        tracing::debug!(error = %e, "shader cache: a translation is not kept");
    }
    Ok(shader)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.constant_views.len() as u32);
    for &(slot, dword, end) in &s.constant_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
        word(&mut out, end);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    // VSH1 reserved field. Earlier writers stored 16-byte diagnostic records here.
    word(&mut out, 0);
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let half_views = (0..n).map(|_| Some((u8::try_from(r.word()?).ok()?, r.word()?))).collect::<Option<Vec<_>>>()?;
    let n = r.word()? as usize;
    let constant_views = (0..n).map(|_| Some((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?))).collect::<Option<Vec<_>>>()?;
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    r.take(n.checked_mul(16)?)?;
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        constant_views,
        half_accesses,
        lds_meetings,
        slot_views,
    })
}

#[cfg(test)]
#[path = "../../shaders/tests/page_boundaries/dispatch.rs"]
mod page_boundary;

#[cfg(test)]
#[test]
#[ignore = "requires D3D12 with shader model 6.6"]
fn page_boundary_shader_cache_replays_dispatch() {
    use shaders::emit::{self, host::Host};

    let host = Host::new().expect("D3D12 host");
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("shaders-boundary-{}-{unique}", std::process::id()));
    let cache = Cache::open(&dir, "test").expect("create empty shader cache");
    let lookup = |cache: &Cache, container: &[u8], translate: fn(&[u8]) -> Result<HostShader, String>| {
        let build = build();
        cached(
            cache,
            "shader.dxil",
            build,
            emit::host_uses_wave32(),
            &emit::rules_for(container),
            None,
            container,
            translate,
        )
        .expect("load shader translation")
    };

    let before = counts();
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |bytes| emit::translate(bytes).map_err(|e| e.to_string()))
    });
    assert_eq!(counts(), (before.0, before.1 + 1), "cold dispatch must translate");

    let cache = Cache::open(&dir, "test").expect("reopen populated shader cache");
    page_boundary::resident_boundary_load(&host, |container| {
        lookup(&cache, container, |_| panic!("disk cache did not serve the translation"))
    });
    assert_eq!(counts(), (before.0 + 1, before.1 + 1), "warm dispatch must load from disk");
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}

/// A program translated for a mesh pipeline whose stages exchange only what its pixel
/// program reads is an entry of its own for each set of reads.
#[cfg(test)]
#[test]
fn a_translation_is_cached_by_what_its_pipeline_exchanges() {
    let dir = std::env::temp_dir().join(format!("shaders-link-{}", std::process::id()));
    let cache = Cache::open(&dir, "test").expect("create empty shader cache");
    let container = page_boundary::boundary_shader(page_boundary::Operation::GlobalLoad, 2, true);
    let translated = std::sync::atomic::AtomicUsize::new(0);
    for link in [None, Some(0), Some(1), None, Some(0), Some(1)] {
        let translate = |c: &[u8]| {
            translated.fetch_add(1, Ordering::Relaxed);
            shaders::emit::translate(c).map_err(|e| e.to_string())
        };
        cached(&cache, "shader.dxil", build(), true, &[0; 32], link, &container, translate).expect("translates");
    }
    assert_eq!(translated.load(Ordering::Relaxed), 3);
    std::fs::remove_dir_all(dir).expect("remove test shader cache");
}
