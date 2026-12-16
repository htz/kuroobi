//! The connection to GGS.

use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use socket2::{SockRef, TcpKeepalive};

/// GGS drops silent connections (reported 2026-11: minutes to an hour); the OS waits two hours.
pub fn keep_alive(stream: &TcpStream) -> std::io::Result<()> {
    let ka = TcpKeepalive::new()
        .with_time(Duration::from_secs(60))
        .with_interval(Duration::from_secs(15));
    SockRef::from(stream).set_tcp_keepalive(&ka)
}

enum Event {
    Bytes(Vec<u8>),
    Closed,
    Woken,
}

/// Ends the wait of whichever link is open, so a move found meanwhile is sent at once.
#[derive(Clone, Default)]
pub struct Waker(Arc<Mutex<Option<Sender<Event>>>>);

impl Waker {
    pub fn wake(&self) {
        if let Some(tx) = &*self.0.lock().unwrap() {
            let _ = tx.send(Event::Woken);
        }
    }
}

pub struct Link {
    stream: TcpStream,
    events: Receiver<Event>,
    closed: bool,
}

impl Link {
    pub fn open(stream: TcpStream, waker: &Waker) -> std::io::Result<Link> {
        // A move is one small write; Nagle would hold it until the server acknowledged the last one.
        stream.set_nodelay(true)?;
        let (tx, events) = mpsc::channel();
        *waker.0.lock().unwrap() = Some(tx.clone());
        let mut reader = stream.try_clone()?;
        std::thread::spawn(move || {
            let mut chunk = [0u8; 8192];
            loop {
                let event = match reader.read(&mut chunk) {
                    Ok(n) if n > 0 => Event::Bytes(chunk[..n].to_vec()),
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    _ => Event::Closed,
                };
                let last = matches!(event, Event::Closed);
                if tx.send(event).is_err() || last {
                    return;
                }
            }
        });
        Ok(Link {
            stream,
            events,
            closed: false,
        })
    }

    /// Waits up to `wait` for bytes or a wake and adds what came to `raw`; false once the
    /// connection is gone and all it sent has been handed over.
    pub fn read(&mut self, raw: &mut Vec<u8>, wait: Duration) -> bool {
        if self.closed {
            return false;
        }
        let had = raw.len();
        let mut next = match self.events.recv_timeout(wait) {
            Ok(e) => Some(e),
            Err(RecvTimeoutError::Timeout) => None,
            Err(RecvTimeoutError::Disconnected) => Some(Event::Closed),
        };
        while let Some(e) = next {
            match e {
                Event::Bytes(b) => raw.extend_from_slice(&b),
                Event::Woken => {}
                Event::Closed => {
                    self.closed = true;
                    return raw.len() > had;
                }
            }
            next = self.events.try_recv().ok();
        }
        true
    }

    pub fn send_line(&mut self, line: &str) {
        let _ = self.stream.write_all(format!("{line}\n").as_bytes());
    }
}

impl Drop for Link {
    /// The reader holds the socket too, and only this ends its wait.
    fn drop(&mut self) {
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn keep_alive_is_on_after_setup() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        assert!(!SockRef::from(&stream).keepalive().unwrap());
        keep_alive(&stream).unwrap();
        assert!(SockRef::from(&stream).keepalive().unwrap());
    }

    fn pair(waker: &Waker) -> (Link, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stream = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let link = Link::open(stream, waker).unwrap();
        (link, listener.accept().unwrap().0)
    }

    const LONG: Duration = Duration::from_secs(20);

    #[test]
    fn a_wake_ends_the_wait_with_nothing_from_the_server() {
        let waker = Waker::default();
        let (mut link, _server) = pair(&waker);
        let other = waker.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            other.wake();
        });
        let t = std::time::Instant::now();
        let mut raw = Vec::new();
        assert!(link.read(&mut raw, LONG));
        assert!(raw.is_empty() && t.elapsed() < LONG / 2);
    }

    #[test]
    fn the_last_words_before_a_close_are_read() {
        let (mut link, mut server) = pair(&Waker::default());
        server.write_all(b"bye\n").unwrap();
        drop(server);
        let mut raw = Vec::new();
        while link.read(&mut raw, LONG) {}
        assert_eq!(raw, b"bye\n");
    }

    #[test]
    fn a_dropped_link_closes_the_connection() {
        let (mut link, mut server) = pair(&Waker::default());
        link.send_line("quit");
        drop(link);
        server.set_read_timeout(Some(LONG)).unwrap();
        let mut got = String::new();
        server.read_to_string(&mut got).unwrap();
        assert_eq!(got, "quit\n");
    }
}
