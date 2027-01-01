"""Landlock (Linux 5.13+): a process gives up access to every file outside the paths it names, and (Linux 6.7+)
every TCP connection but to the ports it names, for itself and its children, for good. The sandbox of an agent's
code applies it before the code runs, so the code cannot read the model's API key or files outside the session's,
nor send them anywhere. Through the kernel's three syscalls (x86_64 and aarch64), no dependency."""
import ctypes
import os
import platform

SYSCALLS = {"x86_64": (444, 445, 446), "aarch64": (444, 445, 446)}
MIN_ABI = 4                                      # Linux 6.7+: both filesystem and TCP port confinement
CREATE_VERSION = 1 << 0
RULE_PATH_BENEATH, RULE_NET_PORT = 1, 2
PR_SET_NO_NEW_PRIVS = 38

EXECUTE, WRITE_FILE, READ_FILE, READ_DIR = 1 << 0, 1 << 1, 1 << 2, 1 << 3
CHANGE = sum(1 << b for b in range(4, 13))       # remove and make files, dirs, devices, sockets, fifos, links
MAKE_SYM = 1 << 12                               # withheld from `write` and `devices` (restrict says why)
REFER, TRUNCATE, IOCTL_DEV = 1 << 13, 1 << 14, 1 << 15
READ = EXECUTE | READ_FILE | READ_DIR
NET_BIND, NET_CONNECT = 1 << 0, 1 << 1


class _Ruleset(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPort(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


def _fs_rights(abi):
    """Every filesystem right this kernel's Landlock knows."""
    rights = READ | WRITE_FILE | CHANGE
    if abi >= 2:
        rights |= REFER
    if abi >= 3:
        rights |= TRUNCATE
    if abi >= 5:
        rights |= IOCTL_DEV
    return rights


def abi():
    """This kernel's Landlock version, 0 if it has none (or on another system)."""
    calls = SYSCALLS.get(platform.machine())
    if platform.system() != "Linux" or calls is None:
        return 0
    libc = ctypes.CDLL(None, use_errno=True)
    version = libc.syscall(calls[0], None, ctypes.c_size_t(0), ctypes.c_uint32(CREATE_VERSION))
    return max(version, 0)


def restrict(read=(), write=(), devices=(), network=False, ports=()):
    """Give up every file but `read` (read and run), `write` (anything inside but making a symbolic link, which a
    process outside, the harness server, would follow out of these paths) and `devices` (read, write and ioctl: /dev
    for the GPU), and with network False every TCP bind and every connect but to `ports` (TCP only: Landlock leaves
    UDP and Unix sockets alone). Paths that do not exist are left out. Returns the Landlock version applied, or 0
    when the kernel has none (nothing is restricted then)."""
    version = abi()
    if not version:
        return 0
    create, add, restrict_self = SYSCALLS[platform.machine()]
    libc = ctypes.CDLL(None, use_errno=True)
    fs = _fs_rights(version)
    attr = _Ruleset(fs, (NET_BIND | NET_CONNECT) if version >= 4 and not network else 0)
    size = ctypes.sizeof(_Ruleset) if version >= 4 else ctypes.sizeof(ctypes.c_uint64)
    ruleset = libc.syscall(create, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "landlock_create_ruleset")
    try:
        changes = fs & ~MAKE_SYM
        for paths, rights in ((read, READ), (write, changes), (devices, changes | (IOCTL_DEV if version >= 5 else 0))):
            for path in paths:
                if not os.path.exists(path):
                    continue
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    allowed = rights & fs if os.path.isdir(path) else rights & fs & (READ_FILE | WRITE_FILE |
                                                                                   EXECUTE | TRUNCATE | IOCTL_DEV)
                    rule = _PathBeneath(allowed, fd)
                    if libc.syscall(add, ruleset, RULE_PATH_BENEATH, ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                        raise OSError(ctypes.get_errno(), f"landlock_add_rule {path}")
                finally:
                    os.close(fd)
        for port in ports if version >= 4 and not network else ():
            rule = _NetPort(NET_CONNECT, port)
            if libc.syscall(add, ruleset, RULE_NET_PORT, ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                raise OSError(ctypes.get_errno(), f"landlock_add_rule port {port}")
        if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) < 0:
            raise OSError(ctypes.get_errno(), "prctl(PR_SET_NO_NEW_PRIVS)")
        if libc.syscall(restrict_self, ruleset, ctypes.c_uint32(0)) < 0:
            raise OSError(ctypes.get_errno(), "landlock_restrict_self")
    finally:
        os.close(ruleset)
    return version
