//! What the host can still give: total RAM and memory available without
//! swapping (macOS: free + inactive + speculative + purgeable pages, as
//! Activity Monitor counts it; Linux: `MemAvailable`).

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct HostMemory {
    pub total: u64,
    pub available: u64,
    /// Kernel memory pressure: 1 normal, 2 warning, 4 critical (macOS
    /// `kern.memorystatus_vm_pressure_level`; Linux: 2 below 10 % available).
    /// Under pressure nothing new is loaded, whatever `available` says.
    pub pressure: u8,
}

impl HostMemory {
    pub fn under_pressure(&self) -> bool {
        self.pressure >= 2
    }
}

/// Swap-ins per second above which the host is thrashing: 2 000 pages/s
/// (8 MB/s) freezes the plan, 10 000 (40 MB/s) unloads idle models. A model
/// that "fits" on paper but is paged in from swap does not fit.
pub const SWAPIN_WARN: f64 = 2_000.0;
pub const SWAPIN_CRITICAL: f64 = 10_000.0;

static LAST_SWAPINS: std::sync::Mutex<Option<(u64, std::time::Instant)>> = std::sync::Mutex::new(None);

/// Pressure level from the swap-in rate since the previous call.
fn swap_pressure(swapins: Option<u64>) -> u8 {
    let Some(now_count) = swapins else { return 1 };
    let mut last = LAST_SWAPINS.lock().unwrap();
    let level = match *last {
        Some((c, t)) if t.elapsed().as_secs_f64() >= 1.0 => {
            let rate = now_count.saturating_sub(c) as f64 / t.elapsed().as_secs_f64();
            if rate >= SWAPIN_CRITICAL {
                4
            } else if rate >= SWAPIN_WARN {
                2
            } else {
                1
            }
        }
        Some(_) => return 1,
        None => 1,
    };
    *last = Some((now_count, std::time::Instant::now()));
    level
}

fn counter(s: &str, key: &str) -> Option<u64> {
    s.lines().find(|l| l.trim_start().starts_with(key)).and_then(|l| {
        l.split(|c: char| c == ':' || c.is_whitespace()).filter(|t| !t.is_empty()).last()?.trim_end_matches('.').parse().ok()
    })
}

pub fn host_memory() -> std::io::Result<HostMemory> {
    #[cfg(target_os = "macos")]
    {
        let run = |cmd: &str, args: &[&str]| -> std::io::Result<String> {
            let o = std::process::Command::new(cmd).args(args).output()?;
            Ok(String::from_utf8_lossy(&o.stdout).into_owned())
        };
        let total: u64 = run("/usr/sbin/sysctl", &["-n", "hw.memsize"])?.trim().parse().unwrap_or(0);
        let vm = run("/usr/bin/vm_stat", &[])?;
        let available = parse_vm_stat(&vm).unwrap_or(0);
        let kernel: u8 = run("/usr/sbin/sysctl", &["-n", "kern.memorystatus_vm_pressure_level"])?.trim().parse().unwrap_or(1);
        let pressure = kernel.max(swap_pressure(counter(&vm, "Swapins")));
        Ok(HostMemory { total, available, pressure })
    }
    #[cfg(not(target_os = "macos"))]
    {
        let s = std::fs::read_to_string("/proc/meminfo")?;
        let kb = |key: &str| -> u64 {
            s.lines()
                .find(|l| l.starts_with(key))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
        };
        let (total, available) = (kb("MemTotal:") * 1024, kb("MemAvailable:") * 1024);
        let vmstat = std::fs::read_to_string("/proc/vmstat").unwrap_or_default();
        let low = if available < total / 10 { 2 } else { 1 };
        Ok(HostMemory { total, available, pressure: low.max(swap_pressure(counter(&vmstat, "pswpin"))) })
    }
}

/// Bytes available according to `vm_stat` output.
pub fn parse_vm_stat(s: &str) -> Option<u64> {
    let page: u64 = s
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |key: &str| -> u64 {
        s.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split(':').nth(1))
            .map(|v| v.trim().trim_end_matches('.'))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    };
    Some(page * (pages("Pages free") + pages("Pages inactive") + pages("Pages speculative") + pages("Pages purgeable")))
}

pub fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vm_stat_is_parsed() {
        let s = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n\
                 Pages free:                                5150.\n\
                 Pages active:                           1738724.\n\
                 Pages inactive:                         1720878.\n\
                 Pages speculative:                        15141.\n\
                 Pages purgeable:                              6.\n";
        assert_eq!(parse_vm_stat(s), Some(4096 * (5150 + 1720878 + 15141 + 6)));
    }

    #[test]
    fn counters_are_read_from_vm_stat_and_proc_vmstat() {
        assert_eq!(counter("Pages free: 5.\nSwapins:          1488470012.\n", "Swapins"), Some(1488470012));
        assert_eq!(counter("pgpgin 10\npswpin 42\n", "pswpin"), Some(42));
    }

    #[test]
    fn host_memory_is_sane() {
        let m = host_memory().unwrap();
        assert!(m.total > 0 && m.available <= m.total);
    }
}
