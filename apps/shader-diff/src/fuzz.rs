//! Worlds a fuzz guided by the reference's coverage makes: copies of a program's worlds
//! with dwords drawn anew, each kept if it takes more of the program ([`fuzzed`]), for
//! programs that random worlds leave short of their branches (a gate on a texel, a count, a
//! tile's place, an attribute). And what of the program worlds take ([`coverage`]).

use std::time::{Duration, Instant};

use crate::diff::{self, Prepared, Shape, Shaped, Verdict, World};

/// The copies of worlds the fuzz tries ([`fuzzed`]), how many at once, and the wave
/// instructions they may run in all ([`STEPS`]), so that a program's seeds make the same worlds
/// however fast the machine and its sampler ([`crate::oracle`]); for how long at most, a stop
/// for safety alone that the verdict tells of ([`Fuzzed::cut`]); the fewest wave instructions a
/// copy may run.
const FUZZ: usize = 2048;
pub(crate) const BATCH: usize = 8;
const FUZZ_STEPS: u64 = 1 << 28;
const FUZZ_TIME: Duration = Duration::from_secs(600);
const COPY_STEPS: u64 = 1 << 22;

thread_local! {
    /// The wave instructions a fuzz on this thread may run in all ([`FUZZ_STEPS`]; a test's fewer).
    pub(crate) static STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(FUZZ_STEPS) };
}

/// What a fuzz made: the worlds it started from and those it kept, the copies it tried, and
/// whether [`FUZZ_TIME`] stopped it short of its budget (so that another run may make others).
pub struct Fuzzed {
    pub worlds: Vec<World>,
    pub copies: usize,
    pub cut: bool,
}

/// The worlds `start`, then copies of them, each with one to four dwords drawn anew: one
/// the reference read in the world it copies, in a buffer but `kept`'s (and not on a cube's
/// face edge); one of the draw's
/// inputs ([`places`]); or (one in four) a root constant; or (half of them, as cmplog) one
/// near an operand of a compare it made moved toward the other ([`copy`]); half of them of the
/// worlds kept, if any. Of [`FUZZ`] copies, made
/// [`BATCH`] at a time until their wave instructions (a copy's own, or if it stopped the world's it
/// copies) are [`STEPS`], each to at most four times the wave
/// instructions of the longest world of `start` or [`COPY_STEPS`] (so that one whose loop
/// runs away is dropped soon, not at the reference's budget), those in which the reference takes an
/// instruction, a step from one to the next or a compare's other way (so that it may
/// meet a second that gates a branch with the first), writes within a buffer or image by a store
/// that had not, or reads a buffer that no world before did (a texel of an image, say, that
/// it read out of before), and reads no dword of the view heap, a table or the sampler heap
/// the world it copies did not but of a descriptor the world made, through the address of the
/// one that holds it (so that it picks only views the world made, as they are read). A copy's seed is 1000
/// and its place.
pub fn fuzzed(native: &shaders::NativeProgram, shape: &Shape, start: Vec<World>, kept: &(dyn Fn(&World) -> Vec<usize> + Sync)) -> Fuzzed {
    steered(native, shape, start, kept, &|_| true)
}

/// [`fuzzed`], steered (as cmplog) only by the compares at the bytes of the code `by` takes.
pub(crate) fn steered(
    native: &shaders::NativeProgram,
    shape: &Shape,
    start: Vec<World>,
    kept: &(dyn Fn(&World) -> Vec<usize> + Sync),
    by: &(dyn Fn(u32) -> bool + Sync),
) -> Fuzzed {
    let took = |w: &World| {
        let mut t = diff::took(native, shape, w).ok()?;
        t.compared.retain(|&at, _| by(at));
        Some(t)
    };
    let mut pool: Vec<_> = start.iter().filter_map(|w| Some((w.clone(), took(w)?, None))).collect();
    // A retained world's reads and protected buffers never change. Build its
    // mutation sites once, leaving the choice of compare and value to each copy.
    let mut all = diff::Took::default();
    pool.iter().for_each(|p| all.add(&p.1));
    let steps = pool.iter().map(|p| 4 * p.1.length).max().unwrap_or(0).clamp(COPY_STEPS, crate::interp::STEP_BUDGET);
    let (mut rng, began, mut out, first) = (diff::Rng::new(0), Instant::now(), start, pool.len());
    let (budget, mut spent, mut copies, mut cut) = (STEPS.with(std::cell::Cell::get), 0, 0, false);
    // (and a copy still running then refused, past its samples' time)
    crate::oracle::until(Some(began + FUZZ_TIME));
    while copies < FUZZ && !pool.is_empty() && spent < budget {
        if began.elapsed() > FUZZ_TIME {
            cut = true;
            break;
        }
        copies += BATCH;
        let made: Vec<(usize, World)> = (0..BATCH)
            .map(|_| {
                // Half the time of the worlds kept, as they took what no other did.
                let from = if pool.len() > first && rng.below(2) == 0 { first } else { 0 };
                let k = from + rng.below((pool.len() - from) as u32) as usize;
                let (w, took, sites) = &mut pool[k];
                let places = sites.get_or_insert_with(|| places(w, took, &kept(w), shape));
                (k, copy(w, took, places, &all, &mut rng))
            })
            .collect();
        let run = |w: &World| {
            diff::STEPS.with(|s| s.set(steps));
            took(w)
        };
        let runs = diff::parallel(made.len(), |k| std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&made[k].1))).ok().flatten());
        for ((k, mut w), t) in made.into_iter().zip(runs) {
            spent += t.as_ref().map_or(pool[k].1.length, |t| t.length);
            if let Some(t) = t
                && all.new_in(&t) > 0
                && pool[k].1.heap_within(&t)
            {
                all.add(&t);
                w.seed = 1000 + out.len() as u64;
                out.push(w.clone());
                pool.push((w, t, None));
            }
        }
    }
    crate::oracle::until(None);
    Fuzzed { worlds: out, copies, cut }
}

/// A dword, or the same pixel input at all three vertices.
#[derive(Clone, Copy)]
pub(crate) struct Place {
    buffer: usize,
    at: usize,
    stride: usize,
}

impl Place {
    fn write(self, w: &mut World, value: u32) {
        let bytes = std::sync::Arc::make_mut(&mut w.buffers[self.buffer].bytes);
        for i in 0..if self.stride == 0 { 1 } else { 3 } {
            let at = self.at + i * self.stride;
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// Mutable dwords the parent read, excluding protected buffers and cube edges.
pub(crate) fn places(w: &World, took: &diff::Took, kept: &[usize], shape: &Shape) -> Vec<Place> {
    let mut places: Vec<Place> = took
        .read
        .iter()
        .filter_map(|&a| {
            let k = w.buffers.iter().position(|b| (b.address..b.address + b.bytes.len() as u64).contains(&a))?;
            let at = (a - w.buffers[k].address) as usize;
            let edge = w.buffers[k].image.is_some_and(|d| d.ty == 11 && (at..at + 4).any(|b| diff::cube_edge(&d, b).1));
            (!kept.contains(&k) && !edge && at + 4 <= w.buffers[k].bytes.len()).then_some(Place { buffer: k, at, stride: 0 })
        })
        .collect();
    let (Some(d), Some(draw)) = (&shape.draw, w.drawn) else { return places };
    let (buffer, stride) = (draw.vertices, draw.stride as usize);
    let len = w.buffers[buffer].bytes.len();
    if let Some(p) = &d.pixel {
        // Change all three vertices alike, preserving position and clip/cull distances.
        for v in (0..len).step_by(3 * stride) {
            for (i, item) in p.item.iter().enumerate() {
                if !item.1 && i / 4 != d.position_row as usize {
                    places.push(Place { buffer, at: v + 4 * i, stride });
                }
            }
        }
    } else {
        places.extend((0..len).step_by(4).map(|at| Place { buffer, at, stride: 0 }));
    }
    places
}

/// Draw one to four dwords anew, guided by compares and coverage so far.
pub(crate) fn copy(w: &World, took: &diff::Took, places: &[Place], seen: &diff::Took, rng: &mut diff::Rng) -> World {
    let mut w = w.clone();
    // Half the copies of a world that compared, as cmplog: one of its compares (half the time
    // of those no world kept has seen come out both ways, if any: the one that gates a branch
    // with another may have, in other worlds) made to come out the other way (a gate on a size,
    // a texel, a tile). Its operand fewer places of the world hold (a dword it read, of its
    // draw's inputs or root constants, or a half or a byte of one: a packed x and y, a texel),
    // the other likely the program's own, moved in one of those as far as it is from the other,
    // give or take one; else (or one time in four) one of the four dwords nearest it, as
    // floats or by a dword, half or byte.
    let open = |at: &u32| !(seen.turned.contains(&(*at, true)) && seen.turned.contains(&(*at, false)));
    let mut pairs: Vec<(u32, u32)> = took.compared.iter().filter(|(at, _)| open(at)).map(|(_, p)| *p).collect();
    if pairs.is_empty() || rng.below(2) == 0 {
        pairs = took.compared.values().copied().collect();
    }
    if !pairs.is_empty() && rng.below(2) == 0 {
        let word = |bytes: &[u8], at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        // Each dword: its value and its place, or its root constant.
        let mut dwords: Vec<(u32, usize, usize)> = places.iter().enumerate().map(|(n, p)| (word(&w.buffers[p.buffer].bytes, p.at), n, usize::MAX)).collect();
        dwords.extend(w.constants.iter().enumerate().flat_map(|(i, c)| c.1.iter().enumerate().map(move |(j, &v)| (v, i, j))));
        let fields = [(0, !0), (0, 0xFFFF), (16, 0xFFFF), (0, 0xFF), (8, 0xFF), (16, 0xFF), (24, 0xFF)];
        // The dwords with a field that holds `a`, and its shift.
        let holding = |a: u32| -> Vec<(u32, usize, usize, u32)> {
            dwords.iter().flat_map(|&(v, n, j)| fields.iter().filter(move |&&(s, m)| a <= m && v >> s & m == a).map(move |&(s, _)| (v, n, j, s))).collect()
        };
        let (x, y) = pairs[rng.below(pairs.len() as u32) as usize];
        let (hx, hy) = (holding(x), holding(y));
        let swap = if (hx.is_empty() && hy.is_empty()) || rng.below(4) == 0 { rng.below(2) == 0 } else { hx.is_empty() || (!hy.is_empty() && hy.len() < hx.len()) };
        let ((a, b), held) = if swap { ((y, x), hy) } else { ((x, y), hx) };
        let d = rng.below(3);
        let by = b.wrapping_sub(a).wrapping_add(d).wrapping_sub(1);
        let to = if !held.is_empty() && rng.below(4) != 0 {
            let (v, n, j, s) = held[rng.below(held.len() as u32) as usize];
            Some((v.wrapping_add(by << s), n, j))
        } else {
            let (shift, mask) = fields[rng.below(fields.len() as u32) as usize];
            let f = |x: u32| f64::from(f32::from_bits(x));
            let floats = f(a).is_finite() && f(b).is_finite() && rng.below(2) == 0;
            let far = |v: u32| if floats { (f(v) - f(a)).abs() } else { f64::from((v >> shift & mask).abs_diff(a)) };
            let moved = |v: u32| if floats { ((f(v) + f(b) - f(a)) as f32).to_bits().wrapping_add(d).wrapping_sub(1) } else { v.wrapping_add(by << shift) };
            dwords.sort_by(|x, y| far(x.0).total_cmp(&far(y.0)));
            dwords.get(rng.below(dwords.len().min(4) as u32) as usize).map(|&(v, n, j)| (moved(v), n, j))
        };
        match to {
            Some((to, n, usize::MAX)) => places[n].write(&mut w, to),
            Some((to, i, j)) => w.constants[i].1[j] = to,
            None => {}
        }
        return w;
    }
    let constants: Vec<(usize, usize)> = w.constants.iter().enumerate().flat_map(|(i, c)| (0..c.1.len()).map(move |j| (i, j))).collect();
    for _ in 0..1 + rng.below(4) {
        // A plausible dword (as `shader-diff` draws data), or a float from 1/512 to 8 in size
        // with any sign and mantissa: any bits but its exponent's, for a word read as bits.
        let x = match rng.below(2) {
            0 => rng.dword(diff::ELEMENTS),
            _ => rng.next_u64() as u32 & 0x807F_FFFF | (118 + rng.below(12)) << 23,
        };
        if !constants.is_empty() && (places.is_empty() || rng.below(4) == 0) {
            let (i, j) = constants[rng.below(constants.len() as u32) as usize];
            w.constants[i].1[j] = x;
        } else if !places.is_empty() {
            places[rng.below(places.len() as u32) as usize].write(&mut w, x);
        }
    }
    w
}

/// Of `native`'s instructions, how many `took` ran with a lane on; of its conditional
/// branches, how many it took both ways; of its stores to memory (and atomics), how many
/// wrote within a buffer or image: ran, instructions, both ways, branches, wrote, stores.
pub fn coverage(native: &shaders::NativeProgram, took: &diff::Took) -> [usize; 6] {
    let code = shaders::gfx10::decode(&native.patched_code()).unwrap_or_default();
    let ran = code.iter().filter(|i| took.ran.contains(&(i.offset as u32))).count();
    let branches: Vec<_> = code.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("s_cbranch_"))).collect();
    let both = branches.iter().filter(|i| {
        let next = i.offset + 4 * i.words.len();
        let target = next as i64 + 4 * i64::from(i.words[0] as u16 as i16);
        [next as i64, target].iter().all(|&to| took.steps.contains(&(i.offset as u32, to as u32)))
    });
    let memory = ["buffer_", "tbuffer_", "image_", "global_", "flat_"];
    let stores: Vec<_> = code
        .iter()
        .filter(|i| i.name().is_some_and(|n| memory.iter().any(|m| n.starts_with(m)) && (n.contains("_store") || n.contains("_atomic"))))
        .collect();
    let wrote = stores.iter().filter(|i| took.stored.contains(&(i.offset as u32))).count();
    [ran, code.len(), both.count(), branches.len(), wrote, stores.len()]
}

/// [`diff::prepare`] in the worlds of `seeds` and those [`fuzzed`] makes of them, what
/// of the program they take ([`coverage`]), and whether [`FUZZ_TIME`] cut the fuzz short.
pub fn prepare(container: &[u8], seeds: &[u64]) -> Result<(Prepared, [usize; 6], bool), Verdict> {
    prepare_shaped(diff::shaped(container).map_err(Verdict::Skipped)?, seeds)
}

/// Run the reference after the caller has inspected the translation's wave size.
pub fn prepare_shaped(program: Shaped, seeds: &[u64]) -> Result<(Prepared, [usize; 6], bool), Verdict> {
    let Shaped { native, shader, shape } = program;
    let start = diff::test_seeds(&native.code, &shape, seeds).iter().map(|&seed| diff::world(&native, &shape, seed)).collect();
    let Fuzzed { worlds, cut, .. } = fuzzed(&native, &shape, start, &|_| Vec::new());
    let all: Vec<u64> = (0..worlds.len() as u64).collect();
    let runs = diff::reference_runs(&all, |k| worlds[k as usize].clone(), |w| diff::reference(&native, &shape, w, false));
    let mut took = diff::Took::default();
    runs.iter().filter_map(|r| r.1.as_ref().ok()).for_each(|c| took.add(&c.took));
    let taken = coverage(&native, &took);
    if !diff::any_clean(&runs) {
        return Err(diff::judge_runs(&runs, |_| Err("not run".to_owned()), |_| Default::default(), shape.tolerance()));
    }
    Ok((Prepared { native, shader, shape, runs }, taken, cut))
}
