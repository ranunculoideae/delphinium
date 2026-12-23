//! Which console the title runs on. Titles pick settings (resolution,
//! memory budgets) by it, so the user chooses; Series X unless told.

use std::sync::atomic::{AtomicU8, Ordering};

const GIB: usize = 1 << 30;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Console {
    #[default]
    SeriesX = 0,
    SeriesS = 1,
    Ps5 = 2,
    Ps5Pro = 3,
    Max = 4,
}

impl Console {
    pub const ALL: [Self; 5] = [Self::SeriesX, Self::SeriesS, Self::Ps5, Self::Ps5Pro, Self::Max];

    /// Title memory in bytes: (GPU-optimal, standard). Series X in the
    /// advanced configuration (also used for PS5, PS5 Pro, and Max profiles);
    /// Series S has one range, counted as standard (7,776 MiB, the published
    /// console-mode figure).
    // shortcut: later system updates gave Series S titles more (amount not
    // published here); the title sizes nothing from this figure
    // (it goes by the device type), so update it if a title does.
    pub const fn title_memory(self) -> (usize, usize) {
        match self {
            Console::SeriesX | Console::Ps5 | Console::Ps5Pro | Console::Max => (10 * GIB, 7 * GIB / 2),
            Console::SeriesS => (0, 7_776 << 20),
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Console::SeriesX => "Xbox Series X",
            Console::SeriesS => "Xbox Series S",
            Console::Ps5 => "PlayStation 5",
            Console::Ps5Pro => "PlayStation 5 Pro",
            Console::Max => "Max",
        }
    }

    /// The Xbox platform form string reported to the Xbox title via
    /// `XSystemGetAnalyticsInfo`: PS5, PS5 Pro, and Max run on the Series X
    /// platform identity with profile-specific graphics/upscaler defaults.
    pub const fn xbox_form(self) -> &'static str {
        match self {
            Console::SeriesS => "Xbox Series S",
            Console::SeriesX | Console::Ps5 | Console::Ps5Pro | Console::Max => "Xbox Series X",
        }
    }

    pub const fn slug(self) -> &'static str {
        match self {
            Console::SeriesX => "series-x",
            Console::SeriesS => "series-s",
            Console::Ps5 => "ps5",
            Console::Ps5Pro => "ps5-pro",
            Console::Max => "max",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "series-x" => Some(Self::SeriesX),
            "series-s" => Some(Self::SeriesS),
            "ps5" => Some(Self::Ps5),
            "ps5-pro" => Some(Self::Ps5Pro),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }

    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::SeriesS,
            2 => Self::Ps5,
            3 => Self::Ps5Pro,
            4 => Self::Max,
            _ => Self::SeriesX,
        }
    }
}

static CONSOLE: AtomicU8 = AtomicU8::new(Console::SeriesX as u8);

/// Set before the title starts.
pub fn set(console: Console) {
    CONSOLE.store(console as u8, Ordering::Relaxed);
}

pub fn current() -> Console {
    Console::from_u8(CONSOLE.load(Ordering::Relaxed))
}
