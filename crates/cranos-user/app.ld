ENTRY(_start)
PHDRS {
    code PT_LOAD FLAGS(5);
    data PT_LOAD FLAGS(6);
}
SECTIONS {
    . = 0x8000200000;
    .text : ALIGN(4096) { KEEP(*(.text.boot)) *(.text .text.* .ltext .ltext.*) } :code
    .rodata : ALIGN(4096) { *(.rodata .rodata.* .lrodata .lrodata.*) } :code
    . = ALIGN(4096) + 4096;
    .data : ALIGN(4096) { *(.data .data.* .ldata .ldata.* .got .got.*) } :data
    .bss : ALIGN(4096) { *(.bss .bss.* .lbss .lbss.*) *(COMMON) } :data
    /DISCARD/ : { *(.eh_frame*) *(.note*) *(.comment*) }
}
