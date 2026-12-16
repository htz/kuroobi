//! The control socket's stand-in on Windows, where std has no Unix sockets: a named pipe only
//! this user can open, and never from another machine.

use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::Path;

#[repr(C)]
struct SecurityAttributes {
    length: u32,
    descriptor: *mut c_void,
    inherit: i32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn CreateNamedPipeW(
        name: *const u16,
        open_mode: u32,
        pipe_mode: u32,
        max_instances: u32,
        out_buffer: u32,
        in_buffer: u32,
        default_timeout: u32,
        security: *const SecurityAttributes,
    ) -> *mut c_void;
    fn ConnectNamedPipe(pipe: *mut c_void, overlapped: *mut c_void) -> i32;
    fn LocalFree(mem: *mut c_void) -> *mut c_void;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
        sddl: *const u16,
        revision: u32,
        descriptor: *mut *mut c_void,
        size: *mut u32,
    ) -> i32;
}

const PIPE_ACCESS_DUPLEX: u32 = 3;
const FILE_FLAG_FIRST_PIPE_INSTANCE: u32 = 0x0008_0000;
const PIPE_REJECT_REMOTE_CLIENTS: u32 = 8;
const PIPE_UNLIMITED_INSTANCES: u32 = 255;
const ERROR_PIPE_CONNECTED: i32 = 535;
/// Full access for the pipe's owner and nobody else; the default would let every user read.
const OWNER_ONLY: &str = "D:P(A;;GA;;;OW)";

pub struct Listener {
    name: Vec<u16>,
    next: Option<OwnedHandle>,
}

impl Listener {
    /// Fails when another process already serves `name`.
    pub fn bind(name: &Path) -> io::Result<Listener> {
        let name: Vec<u16> = name.as_os_str().encode_wide().chain([0]).collect();
        let first = instance(&name, FILE_FLAG_FIRST_PIPE_INSTANCE)?;
        Ok(Listener {
            name,
            next: Some(first),
        })
    }

    /// Waits for a client. The next instance exists before this one is handed over, so the name never vanishes.
    pub fn accept(&mut self) -> io::Result<File> {
        let pipe = match self.next.take() {
            Some(p) => p,
            None => instance(&self.name, 0)?,
        };
        // SAFETY: the handle is open and not overlapped.
        let connected = unsafe { ConnectNamedPipe(pipe.as_raw_handle(), std::ptr::null_mut()) };
        let err = io::Error::last_os_error();
        self.next = instance(&self.name, 0).ok();
        if connected == 0 && err.raw_os_error() != Some(ERROR_PIPE_CONNECTED) {
            return Err(err);
        }
        Ok(File::from(pipe))
    }
}

fn instance(name: &[u16], first: u32) -> io::Result<OwnedHandle> {
    let sddl: Vec<u16> = OWNER_ONLY.encode_utf16().chain([0]).collect();
    let mut descriptor = std::ptr::null_mut();
    // SAFETY: both strings end in NUL; the descriptor is freed once the pipe has copied it.
    unsafe {
        if ConvertStringSecurityDescriptorToSecurityDescriptorW(
            sddl.as_ptr(),
            1,
            &mut descriptor,
            std::ptr::null_mut(),
        ) == 0
        {
            return Err(io::Error::last_os_error());
        }
        let security = SecurityAttributes {
            length: std::mem::size_of::<SecurityAttributes>() as u32,
            descriptor,
            inherit: 0,
        };
        let h = CreateNamedPipeW(
            name.as_ptr(),
            PIPE_ACCESS_DUPLEX | first,
            PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_UNLIMITED_INSTANCES,
            4096,
            4096,
            0,
            &security,
        );
        let err = io::Error::last_os_error();
        LocalFree(descriptor);
        if h as isize == -1 {
            return Err(err);
        }
        Ok(OwnedHandle::from_raw_handle(h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};

    #[test]
    fn clients_are_answered_in_turn_and_the_name_has_one_server_at_a_time() {
        let name = format!(r"\\.\pipe\kuroobi-test-{}", std::process::id());
        let name = std::path::PathBuf::from(name);
        let mut l = Listener::bind(&name).unwrap();
        assert!(Listener::bind(&name).is_err());
        let server = std::thread::spawn(move || {
            for _ in 0..3 {
                let s = l.accept().unwrap();
                let mut line = String::new();
                BufReader::new(&s).read_line(&mut line).unwrap();
                write!(&s, "got {line}").unwrap();
                s.sync_all().unwrap();
            }
        });
        for i in 0..3 {
            let mut c = File::options().read(true).write(true).open(&name).unwrap();
            writeln!(c, "{i}").unwrap();
            let mut line = String::new();
            BufReader::new(&c).read_line(&mut line).unwrap();
            assert_eq!(line, format!("got {i}\n"));
        }
        server.join().unwrap();
        assert!(Listener::bind(&name).is_ok());
    }
}
