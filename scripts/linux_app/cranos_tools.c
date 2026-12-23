/* The guest tools without libraries, in one program. The name of the call selects the tool. So the
 * archive has one copy of the C library and not five. `guest_tools.py` renames each `main`. */
#include <stdio.h>
#include <string.h>

#define TOOLS(tool) tool(guest_tools) tool(vfs_ro) tool(cranos_init) tool(cranos_snap_wait) tool(cranos_zygote)

#define DECLARE(name) int name##_main(int argc, char **argv);
TOOLS(DECLARE)

int main(int argc, char **argv) {
    const char *call = argc > 0 ? argv[0] : "", *slash = strrchr(call, '/');
    if (slash) call = slash + 1;
#define RUN(name) if (!strcmp(call, #name)) return name##_main(argc, argv);
    TOOLS(RUN)
    fprintf(stderr, "cranos_tools has no tool %s\n", call);
    return 127;
}
