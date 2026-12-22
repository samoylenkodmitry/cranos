ENTRY(_start)

SECTIONS {
    . = 0xFFFFFFFF80000000;

    .text : ALIGN(4096) {
        KEEP(*(.text.boot))
        *(.text .text.*)
    }

    .rodata : ALIGN(4096) {
        *(.rodata .rodata.*)
        . = ALIGN(8);
        __cranos_tls_meta = .;
        QUAD(ADDR(.tdata));
        QUAD(SIZEOF(.tdata));
        QUAD((ADDR(.tbss) + SIZEOF(.tbss)) - ADDR(.tdata));
        QUAD(MAX(ALIGNOF(.tdata), ALIGNOF(.tbss)));
    }

    .data : ALIGN(4096) {
        *(.data .data.*)
    }

    .tdata : ALIGN(64) {
        *(.tdata .tdata.*)
    }

    .tbss : ALIGN(64) {
        *(.tbss .tbss.*)
        *(.tcommon)
    }

    .bss : ALIGN(4096) {
        __bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        __bss_end = .;
    }

    /DISCARD/ : {
        *(.eh_frame*)
        *(.note*)
        *(.comment*)
    }
}
