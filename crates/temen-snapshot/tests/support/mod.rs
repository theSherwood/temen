//! Test-only legacy `temen-interp::Host` bridge for `temen_fs::MemFsHandle` while `temen-snapshot`
//! still tests the legacy `interp` codec (removed in Stage 3c-B3).

use std::sync::{Arc, Mutex};
use temen_fs::{FsSeed, MemFsHandle};
use temen_interp::{
    CapState, ForkedProc, GuestMem as InterpGuestMem, Host, HostProc, HostProcFork, HostProcGrant,
    NamedCapGrant, NodeRef, ProcHandler, RegionMinter,
};
use temen_kernel::{GuestMem as KernelGuestMem, PageProt, PageRun, Trap as KernelTrap};

struct InterpAsKernel<'a>(Mutex<&'a mut dyn InterpGuestMem>);

// SAFETY: only alive for one synchronous `dispatch` call on the calling thread.
unsafe impl Send for InterpAsKernel<'_> {}
unsafe impl Sync for InterpAsKernel<'_> {}

impl KernelGuestMem for InterpAsKernel<'_> {
    fn window_size(&self) -> u64 {
        self.0.lock().unwrap().window_size()
    }
    fn reserved_size(&self) -> u64 {
        self.window_size()
    }
    fn page_size(&self) -> u64 {
        4096
    }
    fn read_bytes(&self, offset: u64, out: &mut [u8]) -> Result<(), KernelTrap> {
        let bytes = self
            .0
            .lock()
            .unwrap()
            .read_bytes(offset, out.len() as u64)
            .ok_or(KernelTrap::MemoryFault)?;
        out.copy_from_slice(&bytes);
        Ok(())
    }
    fn read_vec(&self, offset: u64, len: u64) -> Result<Vec<u8>, KernelTrap> {
        self.0
            .lock()
            .unwrap()
            .read_bytes(offset, len)
            .ok_or(KernelTrap::MemoryFault)
    }
    fn write_bytes(&self, offset: u64, src: &[u8]) -> Result<(), KernelTrap> {
        self.0
            .lock()
            .unwrap()
            .write_bytes(offset, src)
            .ok_or(KernelTrap::MemoryFault)
    }
    fn protect(&self, _: u64, _: u64, _: PageProt) -> Result<(), KernelTrap> {
        Err(KernelTrap::MemoryFault)
    }
    fn grow(&self, _: u64) -> Result<u64, KernelTrap> {
        Err(KernelTrap::MemoryFault)
    }
    fn page_runs(&self) -> Vec<PageRun> {
        Vec::new()
    }
}

fn cap_state(fs: &MemFsHandle) -> CapState {
    let (c, r) = (fs.clone(), fs.clone());
    CapState::Captured {
        capture: Box::new(move || c.capture_state()),
        restore: Box::new(move |b| {
            let restored = r.restore_state(b);
            debug_assert!(restored.is_ok(), "memfs state restore: {restored:?}");
        }),
    }
}

fn vm_fs_handler(fs: &MemFsHandle) -> HostProc {
    let fs = fs.clone();
    Box::new(
        move |_slot_op: u32,
              args: &[i64],
              out: &mut [i64],
              mem: Option<&mut dyn InterpGuestMem>,
              _minter: Option<&mut dyn RegionMinter>| {
            let (op, rest) = args
                .split_first()
                .map(|(o, r)| (*o as u32, r))
                .unwrap_or((0, &[][..]));
            let adapter = mem.map(|m| InterpAsKernel(Mutex::new(m)));
            let r = fs.dispatch(op, rest, adapter.as_ref().map(|a| a as &dyn KernelGuestMem));
            temen_interp::put_results(out, &[r])
        },
    )
}

fn vm_fs_fork(fs: &MemFsHandle) -> HostProcFork {
    let fs = fs.clone();
    Arc::new(move |_pid| {
        Some(ForkedProc::shared(
            ProcHandler::Sync(vm_fs_handler(&fs)),
            cap_state(&fs),
        ))
    })
}

pub fn grant_vm_fs(host: &mut Host, seed: Option<&FsSeed>) -> i32 {
    let fs = match seed {
        Some((files, dirs)) => MemFsHandle::seeded(files, dirs),
        None => MemFsHandle::new(false),
    };
    let h = host.grant_host_proc(
        HostProcGrant::new(ProcHandler::Sync(vm_fs_handler(&fs)), cap_state(&fs))
            .forkable(vm_fs_fork(&fs)),
    );
    host.register_cap_name("vm_fs", h);
    h
}

pub fn regrant_vm_fs(name: &str, state: &[u8], _payer: &NodeRef) -> Option<NamedCapGrant> {
    let fs = (name == "vm_fs")
        .then(|| MemFsHandle::from_state(state).ok())
        .flatten()?;
    Some(NamedCapGrant {
        grant: HostProcGrant::new(ProcHandler::Sync(vm_fs_handler(&fs)), cap_state(&fs))
            .forkable(vm_fs_fork(&fs)),
        process: None,
    })
}
