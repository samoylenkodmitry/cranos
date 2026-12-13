// Loopback fixture for a stable HTTP origin in an offline application guest.
// All requests receive the same fixed test page. No path comes from a client.
#include <netinet/in.h>
#include <signal.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

int main(void) {
    char page[16384];
    FILE *file = fopen("/mnt/storage.html", "r");
    if (!file)
        return 1;
    size_t len = fread(page, 1, sizeof(page), file);
    if (!len || !feof(file))
        return 2;
    fclose(file);
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in address = {.sin_family = AF_INET, .sin_port = htons(8123),
                                  .sin_addr.s_addr = htonl(INADDR_LOOPBACK)};
    if (sock < 0 || bind(sock, (struct sockaddr *)&address, sizeof(address)) || listen(sock, 8))
        return 3;
    signal(SIGPIPE, SIG_IGN);
    for (;;) {
        int client = accept(sock, NULL, NULL);
        if (client < 0)
            return 4;
        struct timeval timeout = {.tv_sec = 2};
        char request[8192];
        if (!setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) &&
            read(client, request, sizeof(request)) > 0) {
            dprintf(client, "HTTP/1.0 200 OK\r\nContent-Type: text/html\r\n"
                    "Cache-Control: no-store\r\nContent-Length: %zu\r\n\r\n%.*s",
                    len, (int)len, page);
        }
        close(client);
    }
}
