/*
 * Messages of the programs in this guest for the person.
 *
 * `cranos_notify --start-bus <socket>` makes the socket of the session bus and returns. The bus
 * itself starts with the first program that connects, so a session without D-Bus has no daemon.
 * `cranos_notify` owns org.freedesktop.Notifications. The bus starts it for the first message. It
 * gives each message to the desktop with one frame of `guest_request.h`.
 * `cranos_notify --opened <number>` tells the program that the person clicked its message.
 *
 * The desktop knows the name of the program. The name in the message has no effect.
 */
#define _GNU_SOURCE
#include <dbus/dbus.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <png.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include "guest_request.h"
#include "open_inbox.h"

#ifndef CRANOS_BUS_DAEMON
#define CRANOS_BUS_DAEMON "/usr/bin/dbus-daemon"
#endif
#ifndef CRANOS_BUS_CONFIG
#define CRANOS_BUS_CONFIG "/mnt/cranos/bus.conf"
#endif
#define NAME "org.freedesktop.Notifications"
#define OBJECT "/org/freedesktop/Notifications"
#define CLICKS "org.cranos.Notifications"
#define MAX_TITLE 400
#define MAX_TEXT 2000
#define PICTURE_SIDE 64
#define MAX_SOURCE_SIDE 2048

static const char INTERFACES[] =
    "<!DOCTYPE node PUBLIC \"-//freedesktop//DTD D-BUS Object Introspection 1.0//EN\" "
    "\"http://www.freedesktop.org/standards/dbus/1.0/introspect.dtd\"><node><interface name=\"" NAME "\">"
    "<method name=\"GetCapabilities\"><arg type=\"as\" direction=\"out\"/></method>"
    "<method name=\"Notify\"><arg type=\"s\" direction=\"in\"/><arg type=\"u\" direction=\"in\"/>"
    "<arg type=\"s\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/><arg type=\"s\" direction=\"in\"/>"
    "<arg type=\"as\" direction=\"in\"/><arg type=\"a{sv}\" direction=\"in\"/><arg type=\"i\" direction=\"in\"/>"
    "<arg type=\"u\" direction=\"out\"/></method>"
    "<method name=\"CloseNotification\"><arg type=\"u\" direction=\"in\"/></method>"
    "<method name=\"GetServerInformation\"><arg type=\"s\" direction=\"out\"/><arg type=\"s\" direction=\"out\"/>"
    "<arg type=\"s\" direction=\"out\"/><arg type=\"s\" direction=\"out\"/></method>"
    "<signal name=\"NotificationClosed\"><arg type=\"u\"/><arg type=\"u\"/></signal>"
    "<signal name=\"ActionInvoked\"><arg type=\"u\"/><arg type=\"s\"/></signal></interface></node>";

/* The last messages. A click needs to know if the program wants it. */
static struct sent {
    uint32_t number;
    int wants_click, stays;
} sent[64];

static struct sent *sent_place(uint32_t number) {
    return &sent[number % (sizeof(sent) / sizeof(sent[0]))];
}

static int start_bus(const char *path) {
    struct sockaddr_un at = {.sun_family = AF_UNIX};
    if (access(CRANOS_BUS_DAEMON, X_OK) != 0 || access(CRANOS_BUS_CONFIG, R_OK) != 0) return 1;
    if (strlen(path) >= sizeof(at.sun_path)) return 1;
    strcpy(at.sun_path, path);
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return 1;
    if (bind(fd, (struct sockaddr *)&at, sizeof(at)) != 0) return errno != EADDRINUSE;
    pid_t pid = listen(fd, 64) == 0 ? fork() : -1;
    if (pid < 0) {
        (void)unlink(path);
        return 1;
    }
    if (pid > 0) return 0;
    /* The display process and the caller wait for the end of files that this process inherits. */
    setsid();
    int null = open("/dev/null", O_RDWR);
    for (int i = 0; i < 3; i++) (void)dup2(null, i);
    if (dup2(fd, 3) != 3) _exit(1);
#ifdef SYS_close_range
    if (syscall(SYS_close_range, 4U, UINT_MAX, 0U) != 0)
#endif
        for (int i = 4; i < 1024; i++) close(i);
    struct pollfd first = {.fd = 3, .events = POLLIN};
    while (poll(&first, 1, -1) < 0 && errno == EINTR) {}
    char self[16];
    snprintf(self, sizeof(self), "%ld", (long)getpid());
    setenv("LISTEN_FDS", "1", 1);
    setenv("LISTEN_PID", self, 1);
    execl(CRANOS_BUS_DAEMON, "dbus-daemon", "--config-file", CRANOS_BUS_CONFIG, "--address", "systemd:",
          "--nofork", "--nopidfile", "--nosyslog", (char *)NULL);
    _exit(127);
}

/* Cuts a text between two letters. */
static size_t text_len(const char *text, size_t max) {
    size_t len = strlen(text);
    if (len <= max) return len;
    len = max;
    while (len && ((unsigned char)text[len] & 0xc0) == 0x80) len--;
    return len;
}

/* Makes a picture of at most PICTURE_SIDE by PICTURE_SIDE points. Each point is the middle of the
 * points below it. A clear point has no colour. Returns the length of the field, or 0. */
static size_t shrink(const unsigned char *in, size_t len, int64_t w, int64_t h, int64_t stride, int channels,
                     unsigned char *out) {
    if (w < 1 || h < 1 || w > MAX_SOURCE_SIDE || h > MAX_SOURCE_SIDE || (channels != 3 && channels != 4) ||
        stride < w * channels || stride > INT32_MAX || (uint64_t)(stride * (h - 1) + w * channels) > len)
        return 0;
    int64_t longest = w > h ? w : h;
    int64_t nw = longest > PICTURE_SIDE ? (w * PICTURE_SIDE + longest - 1) / longest : w;
    int64_t nh = longest > PICTURE_SIDE ? (h * PICTURE_SIDE + longest - 1) / longest : h;
    cranos_put16(out, (size_t)nw);
    cranos_put16(out + 2, (size_t)nh);
    unsigned char *to = out + 4;
    for (int64_t y = 0; y < nh; y++) {
        for (int64_t x = 0; x < nw; x++, to += 4) {
            uint64_t sum[3] = {0}, alpha = 0, points = 0;
            for (int64_t v = y * h / nh; v < (y + 1) * h / nh; v++) {
                for (int64_t u = x * w / nw; u < (x + 1) * w / nw; u++) {
                    const unsigned char *p = in + v * stride + u * channels;
                    unsigned a = channels == 4 ? p[3] : 255;
                    for (int c = 0; c < 3; c++) sum[c] += (uint64_t)p[c] * a;
                    alpha += a;
                    points++;
                }
            }
            for (int c = 0; c < 3; c++) to[c] = alpha ? (unsigned char)(sum[c] / alpha) : 0;
            to[3] = (unsigned char)(alpha / points);
        }
    }
    return (size_t)(to - out);
}

static size_t picture_of_file(const char *path, unsigned char *out) {
    if (!strncmp(path, "file://", 7)) path += 7;
    if (path[0] != '/') return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    struct stat about;
    FILE *file = fd >= 0 && fstat(fd, &about) == 0 && S_ISREG(about.st_mode) ? fdopen(fd, "rb") : NULL;
    if (!file) {
        if (fd >= 0) close(fd);
        return 0;
    }
    size_t len = 0;
    png_image image = {.version = PNG_IMAGE_VERSION};
    if (png_image_begin_read_from_stdio(&image, file) && image.width <= MAX_SOURCE_SIDE &&
        image.height <= MAX_SOURCE_SIDE) {
        image.format = PNG_FORMAT_RGBA;
        size_t size = PNG_IMAGE_SIZE(image);
        unsigned char *points = malloc(size);
        if (points && png_image_finish_read(&image, NULL, points, 0, NULL))
            len = shrink(points, size, image.width, image.height, (int64_t)image.width * 4, 4, out);
        free(points);
    }
    png_image_free(&image);
    fclose(file);
    return len;
}

/* The value has the type (iiibiiay): width, height, stride, alpha, bits, channels, points. */
static size_t picture_of_points(DBusMessageIter *value, unsigned char *out) {
    char *type = dbus_message_iter_get_signature(value);
    int known = type && !strcmp(type, "(iiibiiay)");
    dbus_free(type);
    if (!known) return 0;
    DBusMessageIter at, points;
    dbus_message_iter_recurse(value, &at);
    dbus_int32_t numbers[5] = {0};
    dbus_bool_t alpha = 0;
    for (int i = 0, n = 0; i < 6; i++, dbus_message_iter_next(&at)) {
        if (i == 3) dbus_message_iter_get_basic(&at, &alpha);
        else dbus_message_iter_get_basic(&at, &numbers[n++]);
    }
    dbus_message_iter_recurse(&at, &points);
    const unsigned char *bytes = NULL;
    int len = 0;
    dbus_message_iter_get_fixed_array(&points, &bytes, &len);
    if (!bytes || len <= 0 || numbers[3] != 8) return 0;
    return shrink(bytes, (size_t)len, numbers[0], numbers[1], numbers[2], numbers[4], out);
}

/* The supervisor of a group gives each program a number. */
static uint32_t launch_of(DBusConnection *bus, const char *sender) {
    DBusMessage *ask = dbus_message_new_method_call(DBUS_SERVICE_DBUS, DBUS_PATH_DBUS, DBUS_INTERFACE_DBUS,
                                                    "GetConnectionUnixProcessID");
    if (!ask) return 0;
    dbus_uint32_t pid = 0;
    if (sender && dbus_message_append_args(ask, DBUS_TYPE_STRING, &sender, DBUS_TYPE_INVALID)) {
        DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, ask, 1000, NULL);
        if (reply) {
            if (!dbus_message_get_args(reply, NULL, DBUS_TYPE_UINT32, &pid, DBUS_TYPE_INVALID)) pid = 0;
            dbus_message_unref(reply);
        }
    }
    dbus_message_unref(ask);
    char path[32];
    snprintf(path, sizeof(path), "/proc/%u/environ", pid);
    FILE *file = pid ? fopen(path, "re") : NULL;
    if (!file) return 0;
    static const char key[] = "CRANOS_LAUNCH_ID=";
    uint32_t launch = 0;
    char *entry = NULL;
    size_t cap = 0;
    while (getdelim(&entry, &cap, '\0', file) > 0)
        if (!strncmp(entry, key, sizeof(key) - 1)) launch = (uint32_t)strtoul(entry + sizeof(key) - 1, NULL, 10);
    free(entry);
    fclose(file);
    return launch;
}

static void signal_program(DBusConnection *bus, const char *signal, uint32_t number, const char *action,
                           uint32_t reason) {
    DBusMessage *m = dbus_message_new_signal(OBJECT, NAME, signal);
    dbus_bool_t full = m && (action ? dbus_message_append_args(m, DBUS_TYPE_UINT32, &number, DBUS_TYPE_STRING,
                                                              &action, DBUS_TYPE_INVALID)
                                    : dbus_message_append_args(m, DBUS_TYPE_UINT32, &number, DBUS_TYPE_UINT32,
                                                              &reason, DBUS_TYPE_INVALID));
    if (full) (void)dbus_connection_send(bus, m, NULL);
    if (m) dbus_message_unref(m);
}

static DBusMessage *notify(DBusConnection *bus, DBusMessage *m) {
    static struct cranos_request request;
    static unsigned char picture[4 + PICTURE_SIDE * PICTURE_SIDE * 4];
    static uint32_t last;
    if (!dbus_message_has_signature(m, "susssasa{sv}i"))
        return dbus_message_new_error(m, DBUS_ERROR_INVALID_ARGS, "Notify needs susssasa{sv}i");
    const char *icon, *title, *text, *file = NULL;
    dbus_uint32_t number = 0;
    DBusMessageIter at, list;
    dbus_message_iter_init(m, &at);
    dbus_message_iter_next(&at);
    dbus_message_iter_get_basic(&at, &number);
    dbus_message_iter_next(&at);
    dbus_message_iter_get_basic(&at, &icon);
    dbus_message_iter_next(&at);
    dbus_message_iter_get_basic(&at, &title);
    dbus_message_iter_next(&at);
    dbus_message_iter_get_basic(&at, &text);
    dbus_message_iter_next(&at);
    int wants_click = 0, stays = 0;
    dbus_message_iter_recurse(&at, &list);
    for (int i = 0; dbus_message_iter_get_arg_type(&list) == DBUS_TYPE_STRING; i++, dbus_message_iter_next(&list)) {
        const char *action;
        dbus_message_iter_get_basic(&list, &action);
        /* Each action is a key with a label after it. */
        if (i % 2 == 0 && !strcmp(action, "default")) wants_click = 1;
    }
    dbus_message_iter_next(&at);
    size_t picture_len = 0;
    dbus_message_iter_recurse(&at, &list);
    for (; dbus_message_iter_get_arg_type(&list) == DBUS_TYPE_DICT_ENTRY; dbus_message_iter_next(&list)) {
        DBusMessageIter entry, value;
        const char *key;
        dbus_message_iter_recurse(&list, &entry);
        dbus_message_iter_get_basic(&entry, &key);
        dbus_message_iter_next(&entry);
        dbus_message_iter_recurse(&entry, &value);
        int type = dbus_message_iter_get_arg_type(&value);
        if (!strcmp(key, "image-data") || !strcmp(key, "image_data") || !strcmp(key, "icon_data")) {
            if (!picture_len) picture_len = picture_of_points(&value, picture);
        } else if ((!strcmp(key, "image-path") || !strcmp(key, "image_path")) && type == DBUS_TYPE_STRING) {
            dbus_message_iter_get_basic(&value, &file);
        } else if (!strcmp(key, "resident") && type == DBUS_TYPE_BOOLEAN) {
            dbus_bool_t resident;
            dbus_message_iter_get_basic(&value, &resident);
            stays = resident;
        }
    }
    if (!picture_len) picture_len = picture_of_file(file ? file : icon, picture);
    if (number == 0) number = ++last ? last : ++last;
    unsigned char launch[4];
    cranos_put32(launch, launch_of(bus, dbus_message_get_sender(m)));
    cranos_request_begin(&request, CRANOS_REQUEST_NOTICE, number);
    (void)cranos_request_field(&request, CRANOS_FIELD_LAUNCH, launch, sizeof(launch));
    (void)cranos_request_field(&request, CRANOS_FIELD_TITLE, title, text_len(title, MAX_TITLE));
    (void)cranos_request_field(&request, CRANOS_FIELD_TEXT, text, text_len(text, MAX_TEXT));
    if (picture_len) (void)cranos_request_field(&request, CRANOS_FIELD_PICTURE, picture, picture_len);
    /* A program must not stop because the person wants no messages now. It gets a number always. */
    (void)cranos_request_send(&request);
    *sent_place(number) = (struct sent){.number = number, .wants_click = wants_click, .stays = stays};
    DBusMessage *reply = dbus_message_new_method_return(m);
    if (reply) (void)dbus_message_append_args(reply, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID);
    return reply;
}

static DBusMessage *take_back(DBusConnection *bus, DBusMessage *m) {
    static struct cranos_request request;
    dbus_uint32_t number;
    if (!dbus_message_get_args(m, NULL, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID))
        return dbus_message_new_error(m, DBUS_ERROR_INVALID_ARGS, "CloseNotification needs a number");
    cranos_request_begin(&request, CRANOS_REQUEST_NOTICE_BACK, number);
    (void)cranos_request_send(&request);
    sent_place(number)->wants_click = 0;
    signal_program(bus, "NotificationClosed", number, NULL, 3);
    return dbus_message_new_method_return(m);
}

static DBusMessage *opened(DBusConnection *bus, DBusMessage *m) {
    dbus_uint32_t number;
    if (!dbus_message_get_args(m, NULL, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID))
        return dbus_message_new_error(m, DBUS_ERROR_INVALID_ARGS, "Opened needs a number");
    struct sent *place = sent_place(number);
    if (place->number == number && number != 0) {
        if (place->wants_click) signal_program(bus, "ActionInvoked", number, "default", 0);
        if (!place->stays) {
            signal_program(bus, "NotificationClosed", number, NULL, 2);
            *place = (struct sent){0};
        }
    }
    return dbus_message_new_method_return(m);
}

static DBusHandlerResult on_message(DBusConnection *bus, DBusMessage *m, void *unused) {
    (void)unused;
    DBusMessage *reply;
    if (dbus_message_is_method_call(m, NAME, "Notify")) {
        reply = notify(bus, m);
    } else if (dbus_message_is_method_call(m, NAME, "CloseNotification")) {
        reply = take_back(bus, m);
    } else if (dbus_message_is_method_call(m, CLICKS, "Opened")) {
        reply = opened(bus, m);
    } else if (dbus_message_is_method_call(m, NAME, "GetCapabilities")) {
        /* A click on the message is the action "default". Some browsers send nothing to a desktop
         * without "actions". The desktop shows no buttons for other actions. */
        static const char *const names[] = {"body", "actions"};
        const char *const *all = names;
        reply = dbus_message_new_method_return(m);
        if (reply)
            (void)dbus_message_append_args(reply, DBUS_TYPE_ARRAY, DBUS_TYPE_STRING, &all, 2, DBUS_TYPE_INVALID);
    } else if (dbus_message_is_method_call(m, NAME, "GetServerInformation")) {
        const char *name = "CranOS", *version = "1", *spec = "1.2";
        reply = dbus_message_new_method_return(m);
        if (reply)
            (void)dbus_message_append_args(reply, DBUS_TYPE_STRING, &name, DBUS_TYPE_STRING, &name, DBUS_TYPE_STRING,
                                           &version, DBUS_TYPE_STRING, &spec, DBUS_TYPE_INVALID);
    } else if (dbus_message_is_method_call(m, DBUS_INTERFACE_INTROSPECTABLE, "Introspect")) {
        const char *text = INTERFACES;
        reply = dbus_message_new_method_return(m);
        if (reply) (void)dbus_message_append_args(reply, DBUS_TYPE_STRING, &text, DBUS_TYPE_INVALID);
    } else {
        return DBUS_HANDLER_RESULT_NOT_YET_HANDLED;
    }
    if (!reply) return DBUS_HANDLER_RESULT_NEED_MEMORY;
    if (!dbus_message_get_no_reply(m)) (void)dbus_connection_send(bus, reply, NULL);
    dbus_message_unref(reply);
    return DBUS_HANDLER_RESULT_HANDLED;
}

static int serve(void) {
    /* An older desktop shows no messages. Many programs then show their own. */
    static struct cranos_request ask;
    cranos_request_begin(&ask, CRANOS_REQUEST_NOTICE_ASK, 0);
    if (cranos_request_send(&ask) != CRANOS_ANSWER_TAKEN) {
        fputs("cranos_notify: this desktop shows no messages of programs\n", stderr);
        return 1;
    }
    DBusConnection *bus = dbus_bus_get(DBUS_BUS_SESSION, NULL);
    if (!bus || !dbus_connection_add_filter(bus, on_message, NULL, NULL)) return 1;
    if (dbus_bus_request_name(bus, NAME, DBUS_NAME_FLAG_DO_NOT_QUEUE, NULL) != DBUS_REQUEST_NAME_REPLY_PRIMARY_OWNER)
        return 1;
    /* The display process asks for clicks from now on. */
    int marker = open(CRANOS_NOTICE_MARKER, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
    if (marker >= 0) close(marker);
    while (dbus_connection_read_write_dispatch(bus, -1)) {}
    return 0;
}

static int tell_opened(const char *text) {
    char *end;
    errno = 0;
    unsigned long value = strtoul(text, &end, 10);
    if (text[0] < '0' || text[0] > '9' || *end || errno || value > UINT32_MAX) return 64;
    dbus_uint32_t number = (dbus_uint32_t)value;
    DBusConnection *bus = dbus_bus_get(DBUS_BUS_SESSION, NULL);
    DBusMessage *m = dbus_message_new_method_call(NAME, OBJECT, CLICKS, "Opened");
    if (!bus || !m) return 1;
    dbus_message_set_auto_start(m, FALSE);
    if (!dbus_message_append_args(m, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID)) return 1;
    DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, m, 5000, NULL);
    dbus_message_unref(m);
    if (!reply) return 1;
    dbus_message_unref(reply);
    return 0;
}

int main(int argc, char **argv) {
    /* A guest asks a new copy of this program if it starts with the libraries of its image. */
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return 0;
    if (argc == 3 && !strcmp(argv[1], "--start-bus")) return start_bus(argv[2]);
    if (argc == 3 && !strcmp(argv[1], "--opened")) return tell_opened(argv[2]);
    return argc == 1 ? serve() : 64;
}
