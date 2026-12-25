//! Pads sent by a program on this machine, such as a remote desktop host,
//! for machines that cannot make a virtual controller, such as containers:
//! `DELPHINIUM_GAMEPAD_UDP=127.0.0.1:<port>` listens for them.
//!
//! A packet is "UPAD", the slot, 1 while connected, two zero bytes and an
//! `XINPUT_GAMEPAD`, repeated while nothing changes. Motor speeds go back as
//! "UPAD", the slot, three zero bytes, low and high frequency.

use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::UI::Input::XboxController::XINPUT_GAMEPAD;

use super::{KeyState, PADS, Packets, PadState, Rumbler, Source, host, lock};

/// A pad not heard from for this long is gone (a sender repeats several times a second).
const SILENCE: Duration = Duration::from_secs(2);

struct Remote {
    inner: Box<dyn Source>,
    socket: Arc<UdpSocket>,
    /// Who sent each connected pad, for its motors.
    senders: Arc<Mutex<[Option<SocketAddr>; PADS]>>,
    pads: [Option<(PadState, Instant)>; PADS],
    packets: Packets,
    count: u32,
}

/// The slot and, while connected, the pad of a packet.
fn parse(packet: &[u8]) -> Option<(usize, Option<XINPUT_GAMEPAD>)> {
    let p: &[u8; 20] = packet.try_into().ok()?;
    let slot = usize::from(p[4]);
    if &p[..4] != b"UPAD" || slot >= PADS {
        return None;
    }
    let stick = |at: usize| i16::from_le_bytes([p[at], p[at + 1]]);
    let pad = XINPUT_GAMEPAD {
        wButtons: u16::from_le_bytes([p[8], p[9]]),
        bLeftTrigger: p[10],
        bRightTrigger: p[11],
        sThumbLX: stick(12),
        sThumbLY: stick(14),
        sThumbRX: stick(16),
        sThumbRY: stick(18),
    };
    Some((slot, (p[5] == 1).then_some(pad)))
}

impl Remote {
    fn new(inner: Box<dyn Source>, socket: UdpSocket) -> Self {
        Self {
            inner,
            socket: Arc::new(socket),
            senders: Arc::default(),
            pads: [None; PADS],
            packets: Packets::default(),
            count: 0,
        }
    }

    fn receive(&mut self) {
        let mut packet = [0; 64];
        // Bounded, so that a flood cannot hold up the readings. An error can
        // be an earlier answer's (its sender gone); the next read goes on.
        for _ in 0..64 {
            let (length, from) = match self.socket.recv_from(&mut packet) {
                Ok(read) => read,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(_) => continue,
            };
            let Some((slot, pad)) = parse(&packet[..length]).filter(|_| from.ip().is_loopback()) else {
                continue;
            };
            lock(&self.senders)[slot] = pad.is_some().then_some(from);
            self.pads[slot] = pad.map(|pad| {
                let state = host::convert(&pad);
                let down = u32::from(pad.wButtons)
                    | (u32::from(pad.bLeftTrigger >= 128) << 16)
                    | (u32::from(pad.bRightTrigger >= 128) << 17);
                self.count = self.count.wrapping_add(1);
                self.packets.read(slot, self.count, down, &state);
                (state, Instant::now())
            });
        }
    }
}

impl Source for Remote {
    fn pad(&mut self, slot: usize) -> Option<PadState> {
        if slot == 0 {
            self.receive();
        }
        match self.pads[slot] {
            Some((pad, heard)) if heard.elapsed() < SILENCE => Some(pad),
            _ => {
                self.pads[slot] = None;
                lock(&self.senders)[slot] = None;
                self.packets.gone(slot);
                self.inner.pad(slot)
            }
        }
    }

    fn keys(&mut self) -> Vec<KeyState> {
        self.inner.keys()
    }

    fn rumbler(&self) -> Rumbler {
        let (socket, senders) = (self.socket.clone(), self.senders.clone());
        let mut inner = self.inner.rumbler();
        Box::new(move |slot, low, high| {
            let Some(to) = lock(&senders)[slot] else {
                return inner(slot, low, high);
            };
            let mut packet = *b"UPAD\0\0\0\0\0\0\0\0";
            packet[4] = slot as u8;
            packet[8..10].copy_from_slice(&low.to_le_bytes());
            packet[10..].copy_from_slice(&high.to_le_bytes());
            let _ = socket.send_to(&packet, to);
        })
    }
}

/// `inner` with the remote pads before its own; `inner` alone when
/// `DELPHINIUM_GAMEPAD_UDP` is unset or its address cannot be used.
pub(super) fn wrap(inner: Box<dyn Source>) -> Box<dyn Source> {
    let Some(address) = std::env::var("DELPHINIUM_GAMEPAD_UDP").ok().filter(|a| !a.is_empty()) else {
        return inner;
    };
    match listen(&address) {
        Ok(socket) => {
            tracing::info!(address, "remote pads: listening");
            Box::new(Remote::new(inner, socket))
        }
        Err(e) => {
            tracing::warn!(address, %e, "remote pads: cannot listen, none are read");
            inner
        }
    }
}

fn listen(address: &str) -> std::io::Result<UdpSocket> {
    let socket = UdpSocket::bind(address)?;
    socket.set_nonblocking(true)?;
    Ok(socket)
}

#[cfg(test)]
mod tests {
    use super::super::{A, RIGHT};
    use super::*;

    /// A pad in slot 0, another in slot 1; notes its motors.
    struct Inner(Arc<Mutex<Vec<(usize, u16, u16)>>>);

    impl Source for Inner {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            (slot < 2).then(PadState::default)
        }
        fn keys(&mut self) -> Vec<KeyState> {
            Vec::new()
        }
        fn rumbler(&self) -> Rumbler {
            let felt = self.0.clone();
            Box::new(move |slot, low, high| lock(&felt).push((slot, low, high)))
        }
    }

    #[test]
    fn a_remote_pad_takes_its_slot_and_its_motors_until_it_goes() {
        let felt = Arc::default();
        let mut remote = Remote::new(Box::new(Inner(Arc::clone(&felt))), listen("127.0.0.1:0").unwrap());
        let mut rumble = remote.rumbler();
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        sender.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        sender.connect(remote.socket.local_addr().unwrap()).unwrap();
        let mut poll = |want: &dyn Fn(Option<PadState>) -> bool| {
            let until = Instant::now() + Duration::from_secs(2);
            while !want(remote.pad(0)) {
                assert!(Instant::now() < until);
                std::thread::sleep(Duration::from_millis(1));
            }
            remote.pad(1)
        };

        // A, right, right trigger, left
        // stick up and left, right stick down.
        let mut packet = *b"UPAD\0\x01\0\0\x08\x10\0\xff\x01\x80\xff\x7f\0\0\x01\x80";
        sender.send(&packet).unwrap();
        let wanted = PadState {
            buttons: A | RIGHT,
            right_trigger: 1.0,
            left_x: -1.0,
            left_y: 1.0,
            right_y: -1.0,
            ..Default::default()
        };
        assert_eq!(poll(&|pad| pad == Some(wanted)), Some(PadState::default()));

        rumble(0, 0x1234, 0x5678);
        rumble(1, 1, 2);
        let mut answer = [0; 64];
        let length = sender.recv(&mut answer).unwrap();
        assert_eq!(&answer[..length], b"UPAD\0\0\0\0\x34\x12\x78\x56");
        assert_eq!(*lock(&felt), [(1, 1, 2)]);

        // Unplugged: the slot is the machine's own again.
        packet[5] = 0;
        sender.send(&packet).unwrap();
        poll(&|pad| pad == Some(PadState::default()));
        rumble(0, 3, 4);
        assert_eq!(*lock(&felt), [(1, 1, 2), (0, 3, 4)]);
    }

    #[test]
    fn other_packets_are_not_pads() {
        assert!(parse(b"UPAD\0\x01\0\0").is_none());
        assert!(parse(&[0; 20]).is_none());
        assert!(parse(b"UPAD\x04\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\0").is_none());
    }
}
