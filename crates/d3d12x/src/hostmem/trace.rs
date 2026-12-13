//! Optional startup and gameplay VRAM timeline. Memory columns are bytes.
//! DXGI and the pool counters are not an atomic snapshot. Keep signed gaps.
use super::{POOLS, Place};
use crate::host::Host;
use std::io::{self, Write};
use std::sync::{OnceLock, atomic::Ordering::Relaxed, mpsc};
use std::time::{Duration, Instant};

struct Row {
    ms: u64,
    gap: i64,
    columns: String,
}

static TRACE: OnceLock<(Instant, mpsc::Sender<Row>)> = OnceLock::new();

pub(crate) fn start(host: &Host) {
    let Some(dir) = std::env::var_os("DELPHINIUM_VRAM_TRACE").filter(|s| !s.is_empty()) else { return };
    let dir = std::path::PathBuf::from(dir);
    let path = dir.join(format!(
        "vram-{}-{}.csv",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs()
    ));
    let result = std::fs::create_dir_all(dir).and_then(|_| std::fs::File::create_new(&path)).and_then(|file| {
        let (tx, rx) = mpsc::channel();
        std::thread::Builder::new().name("VRAM timeline".into()).spawn(move || {
            if let Err(error) = write(file, rx) {
                tracing::warn!(%error, "VRAM timeline stopped");
            }
        })?;
        let _ = TRACE.set((Instant::now(), tx));
        event(host, "device");
        Ok(())
    });
    if let Err(error) = result {
        tracing::warn!(%error, ?path, "cannot start VRAM timeline");
    }
}

pub(crate) fn event(host: &Host, name: &str) {
    if TRACE.get().is_some()
        && let Some([local, shared]) = host.video_memory_groups()
    {
        mark(name, local[1], shared[1]);
    }
}

pub(crate) fn mark(name: &str, local: u64, shared: u64) {
    let Some((start, tx)) = TRACE.get() else { return };
    let _ = tx.send(snapshot(start, name, local, shared));
}

fn snapshot(start: &Instant, name: &str, local: u64, shared: u64) -> Row {
    use std::fmt::Write;
    let ms = start.elapsed().as_millis() as u64;
    let a = super::now();
    let named = a.total(Place::Card);
    let gap = local as i64 - named as i64;
    let frame = crate::frame::current();
    let lists = crate::host::ALIVE[0].load(Relaxed);
    let allocators = crate::allocators::alive();
    let [made, loaded, making, waiting] = crate::pipeline::host_counts();
    let [graphics, compute, released] = crate::pipeline::dispositions();
    let mut columns = format!(
        "{frame},\"{}\",{local},{shared},{named},{lists},{allocators},{made},{loaded},{making},{waiting},{graphics},{compute},{released},{},{},{}",
        name.replace('"', "\"\""),
        super::UNTAGGED.load(Relaxed),
        a.free[0],
        a.streamed_free
    );
    for pool in a.pools {
        write!(columns, ",{}", pool[0]).unwrap();
    }
    Row { ms, gap, columns }
}

fn due(elapsed: u64, delta: i64) -> bool {
    elapsed >= 1000 || delta.unsigned_abs() >= 16 << 20
}

fn write(mut file: std::fs::File, rx: mpsc::Receiver<Row>) -> io::Result<()> {
    write!(
        file,
        "ms,gap,delta,frame,event,local,shared,named,lists,allocators,made,loaded,making,waiting,kept_graphics,kept_compute,released,untagged,free,streamed_free"
    )?;
    for pool in POOLS {
        write!(file, ",{pool:?}")?;
    }
    writeln!(file)?;
    let mut last = None;
    loop {
        let (row, explicit) = match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(row) => (row, true),
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let Some((start, _)) = TRACE.get() else { continue };
                let Some([local, shared]) = crate::host::host_if_initialized().and_then(Host::video_memory_groups) else {
                    continue;
                };
                (snapshot(start, "sample", local[1], shared[1]), false)
            }
        };
        let (ms, gap) = last.unwrap_or((row.ms, row.gap));
        let delta = row.gap - gap;
        if explicit || due(row.ms.saturating_sub(ms), delta) {
            writeln!(file, "{},{},{delta},{}", row.ms, row.gap, row.columns)?;
            last = Some((row.ms, row.gap));
        }
    }
}

#[test]
fn threshold_and_heartbeat() {
    assert!(!due(999, (16 << 20) - 1));
    assert!(due(1000, 0));
    assert!(due(1, 16 << 20));
    assert!(due(1, -(16 << 20)));
}
