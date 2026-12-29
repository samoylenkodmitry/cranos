/* The guest tools without libraries, in one program. The name of the call selects the tool. So the
 * archive has one copy of the C library. `guest_tools.py` renames each `main`. */
#include <string.h>
#include <unistd.h>

#define TOOLS(tool) tool(guest_tools) tool(vfs_ro) tool(cranos_root) tool(cranos_init) tool(cranos_snap_wait) \
    tool(cranos_zygote) tool(xdg_open) tool(net) tool(xkbcomp_cache)

#define DECLARE(name) int name##_main(int argc, char **argv);
TOOLS(DECLARE)
DECLARE(cranos_commands)

/* `sh -c` for the X server of the common Linux (x_server.h). The server starts `xkbcomp` with it. The command has
 * words and double quotes. A command with other signs of a shell does not start. */
static int run_command(int argc, char **argv) {
    char *words[32];
    size_t count = 0;
    if (argc != 3 || strcmp(argv[1], "-c") || strpbrk(argv[2], "\\$`'")) return 126;
    for (char *from = argv[2], *to = from; *from;) {
        while (*from == ' ') from++;
        if (!*from) break;
        if (count == sizeof(words) / sizeof(words[0]) - 1) return 126;
        words[count++] = to;
        int quoted = 0;
        for (; *from && (quoted || *from != ' '); from++) {
            if (*from == '"') quoted = !quoted;
            else if (!quoted && strchr("|&;<>()*?[]~#\t\n", *from)) return 126;
            else *to++ = *from;
        }
        if (quoted) return 126;
        if (*from) from++;
        *to++ = 0;
    }
    if (!count) return 126;
    words[count] = NULL;
    execv(words[0], words);
    return 127;
}

int main(int argc, char **argv) {
    const char *call = argc > 0 ? argv[0] : "", *slash = strrchr(call, '/');
    if (slash) call = slash + 1;
    /* Other programs know this name with its sign. */
    if (!strcmp(call, "xdg-open")) call = "xdg_open";
    if (!strcmp(call, "xkbcomp")) call = "xkbcomp_cache";
    if (!strcmp(call, "sh")) return run_command(argc, argv);
#define RUN(name) if (!strcmp(call, #name)) return name##_main(argc, argv);
    TOOLS(RUN)
    return cranos_commands_main(argc, argv);
}
