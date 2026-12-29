/* The start and the end of the X server of the common Linux with the real code (test_x_server.py). */
#define main cranos_snap_wait_main
#include "../linux_app/cranos_snap_wait.c"
#undef main

int main(int argc, char **argv) {
    pid_t number;
    if (argc != 2) return 64;
    if (!strcmp(argv[1], "start")) {
        /* The server stays after the end of this program, as in a guest. */
        pid_t server = start_x_server();
        printf("%d\n", (int)server);
        return server > 0 ? 0 : 1;
    }
    if (!strcmp(argv[1], "find")) {
        int server = open_x_server(&number);
        printf("%d\n", server < 0 ? -1 : (int)number);
        return 0;
    }
    if (strcmp(argv[1], "end")) return 64;
    end_x_server();
    return 0;
}
