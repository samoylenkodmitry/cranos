// Guest I/O port (IN/OUT/INS/OUTS) VMEXIT emulation and post-I/O reset/IRQ handling.

mod dispatch;
mod port_dispatch;
mod post_io;
mod string_io;
