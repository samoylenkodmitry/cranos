/* The guest tools without libraries, in one program. The name of the call selects the tool. So the
 * archive has one copy of the C library. `guest_tools.py` renames each `main`. */
#include <string.h>

#define TOOLS(tool) tool(guest_tools) tool(vfs_ro) tool(cranos_root) tool(cranos_init) tool(cranos_snap_wait) \
    tool(cranos_zygote) tool(xdg_open) tool(net) tool(xkbcomp_cache)

#define DECLARE(name) int name##_main(int argc, char **argv);
TOOLS(DECLARE)
DECLARE(cranos_commands)

int main(int argc, char **argv) {
    const char *call = argc > 0 ? argv[0] : "", *slash = strrchr(call, '/');
    if (slash) call = slash + 1;
    /* Other programs know this name with its sign. */
    if (!strcmp(call, "xdg-open")) call = "xdg_open";
    if (!strcmp(call, "xkbcomp")) call = "xkbcomp_cache";
#define RUN(name) if (!strcmp(call, #name)) return name##_main(argc, argv);
    TOOLS(RUN)
    return cranos_commands_main(argc, argv);
}
