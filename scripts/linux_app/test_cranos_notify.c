/* Sends messages through a real session bus and checks what the desktop gets.
 *
 * The bus starts this program again as the service. The service writes each frame to a file. */
#define CRANOS_REQUEST_TEST 1
#include <stdint.h>
static char bus_config[96];
#define CRANOS_BUS_CONFIG bus_config
#define main notify_main
#include "cranos_notify.c"
#undef main

#include <assert.h>
#include <signal.h>
#include <sys/wait.h>
#include <time.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d: %s\n", __LINE__, #x); exit(1); } } while (0)

static uint64_t cranos_request_send(struct cranos_request *r) {
    const char *answer = getenv("TEST_ANSWER");
    FILE *file = fopen(getenv("TEST_FRAMES"), "ab");
    CHECK(file && fwrite(r->bytes, 1, r->len, file) == r->len && fclose(file) == 0);
    return answer ? strtoull(answer, NULL, 10) : CRANOS_ANSWER_TAKEN;
}

static char folder[64], frames[96], address[128];

static void write_text(const char *name, const char *text) {
    char path[160];
    snprintf(path, sizeof(path), "%s/%s", folder, name);
    FILE *file = fopen(path, "w");
    CHECK(file && fputs(text, file) >= 0 && fclose(file) == 0);
}

/* Reads the next frame. Returns the start of its fields. */
static const unsigned char *next_frame(unsigned kind, uint32_t number, size_t *len) {
    static unsigned char bytes[1 << 20];
    static size_t at;
    FILE *file = fopen(frames, "rb");
    CHECK(file);
    size_t size = fread(bytes, 1, sizeof(bytes), file);
    fclose(file);
    if (kind == 0) {
        at = 0;
        CHECK(size == 0 || truncate(frames, 0) == 0);
        return NULL;
    }
    CHECK(size >= at + 16 && !memcmp(bytes + at, "GRQ1\1\0", 6) && bytes[at + 6] == kind);
    uint32_t got;
    memcpy(&got, bytes + at + 8, 4);
    CHECK(got == number);
    memcpy(&got, bytes + at + 12, 4);
    *len = got;
    const unsigned char *fields = bytes + at + 16;
    at += 16 + got;
    CHECK(size >= at);
    return fields;
}

static const unsigned char *field(const unsigned char *fields, size_t len, unsigned tag, size_t *size) {
    for (size_t at = 0; at + 4 <= len;) {
        *size = fields[at + 2] | (size_t)fields[at + 3] << 8;
        if (fields[at] == tag) return fields + at + 4;
        at += 4 + *size;
    }
    return NULL;
}

struct extra {
    const char *action, *path, *icon;
    int points_w, points_h, stays;
};

static uint32_t send_notice(DBusConnection *bus, uint32_t replaces, const char *title, const char *text,
                            struct extra extra) {
    DBusMessage *m = dbus_message_new_method_call(NAME, OBJECT, NAME, "Notify");
    const char *app = "A name that nobody believes", *icon = extra.icon ? extra.icon : "", *label = "Open";
    dbus_int32_t expire = -1;
    dbus_uint32_t number = replaces;
    DBusMessageIter at, list, entry, value, parts, points;
    dbus_message_iter_init_append(m, &at);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &app);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_UINT32, &number);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &icon);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &title);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_STRING, &text);
    dbus_message_iter_open_container(&at, DBUS_TYPE_ARRAY, "s", &list);
    if (extra.action) {
        dbus_message_iter_append_basic(&list, DBUS_TYPE_STRING, &extra.action);
        dbus_message_iter_append_basic(&list, DBUS_TYPE_STRING, &label);
    }
    dbus_message_iter_close_container(&at, &list);
    dbus_message_iter_open_container(&at, DBUS_TYPE_ARRAY, "{sv}", &list);
    if (extra.points_w) {
        const char *key = "image-data";
        dbus_int32_t w = extra.points_w, h = extra.points_h, stride = w * 3 + 5, bits = 8, channels = 3;
        dbus_bool_t alpha = 0;
        size_t size = (size_t)(stride * h);
        unsigned char *bytes = malloc(size);
        /* The left half is red. The right half is blue. */
        for (int y = 0; y < h; y++)
            for (int x = 0; x < stride; x++) bytes[y * stride + x] = x < w * 3 && x % 3 == (x / 3 < w / 2 ? 0 : 2) ? 200 : 0;
        dbus_message_iter_open_container(&list, DBUS_TYPE_DICT_ENTRY, NULL, &entry);
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key);
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "(iiibiiay)", &value);
        dbus_message_iter_open_container(&value, DBUS_TYPE_STRUCT, NULL, &parts);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_INT32, &w);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_INT32, &h);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_INT32, &stride);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_BOOLEAN, &alpha);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_INT32, &bits);
        dbus_message_iter_append_basic(&parts, DBUS_TYPE_INT32, &channels);
        dbus_message_iter_open_container(&parts, DBUS_TYPE_ARRAY, "y", &points);
        dbus_message_iter_append_fixed_array(&points, DBUS_TYPE_BYTE, &bytes, (int)size);
        dbus_message_iter_close_container(&parts, &points);
        dbus_message_iter_close_container(&value, &parts);
        dbus_message_iter_close_container(&entry, &value);
        dbus_message_iter_close_container(&list, &entry);
        free(bytes);
    }
    if (extra.path) {
        const char *key = "image-path";
        dbus_message_iter_open_container(&list, DBUS_TYPE_DICT_ENTRY, NULL, &entry);
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key);
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "s", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_STRING, &extra.path);
        dbus_message_iter_close_container(&entry, &value);
        dbus_message_iter_close_container(&list, &entry);
    }
    if (extra.stays) {
        const char *key = "resident";
        dbus_bool_t yes = 1;
        dbus_message_iter_open_container(&list, DBUS_TYPE_DICT_ENTRY, NULL, &entry);
        dbus_message_iter_append_basic(&entry, DBUS_TYPE_STRING, &key);
        dbus_message_iter_open_container(&entry, DBUS_TYPE_VARIANT, "b", &value);
        dbus_message_iter_append_basic(&value, DBUS_TYPE_BOOLEAN, &yes);
        dbus_message_iter_close_container(&entry, &value);
        dbus_message_iter_close_container(&list, &entry);
    }
    dbus_message_iter_close_container(&at, &list);
    dbus_message_iter_append_basic(&at, DBUS_TYPE_INT32, &expire);
    DBusError error = DBUS_ERROR_INIT;
    DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, m, 10000, &error);
    dbus_message_unref(m);
    if (!reply) {
        dbus_error_free(&error);
        return 0;
    }
    CHECK(dbus_message_get_args(reply, NULL, DBUS_TYPE_UINT32, &number, DBUS_TYPE_INVALID));
    dbus_message_unref(reply);
    return number;
}

/* Waits for a signal of the service. A NULL name means that no signal may come. */
static void expect_signal(DBusConnection *bus, const char *name, uint32_t number, const char *action, uint32_t reason) {
    for (int i = 0; i < (name ? 100 : 4); i++) {
        DBusMessage *m;
        dbus_connection_read_write(bus, 50);
        while ((m = dbus_connection_pop_message(bus))) {
            if (dbus_message_get_type(m) == DBUS_MESSAGE_TYPE_SIGNAL && dbus_message_has_interface(m, NAME)) {
                dbus_uint32_t got = 0, why = 0;
                const char *text = "";
                CHECK(name && dbus_message_has_member(m, name));
                if (action) CHECK(dbus_message_get_args(m, NULL, DBUS_TYPE_UINT32, &got, DBUS_TYPE_STRING, &text, DBUS_TYPE_INVALID) && !strcmp(text, action));
                else CHECK(dbus_message_get_args(m, NULL, DBUS_TYPE_UINT32, &got, DBUS_TYPE_UINT32, &why, DBUS_TYPE_INVALID) && why == reason);
                CHECK(got == number);
                dbus_message_unref(m);
                return;
            }
            dbus_message_unref(m);
        }
    }
    CHECK(!name);
}

static void click(const char *self, const char *number, int code) {
    pid_t pid = fork();
    if (pid == 0) {
        execl(self, self, "--opened", number, (char *)NULL);
        _exit(99);
    }
    int status;
    CHECK(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == code);
}

static pid_t bus_with(const char *program) {
    char text[1024];
    snprintf(text, sizeof(text), "[D-BUS Service]\nName=%s\nExec=%s\n", NAME, program);
    write_text("service/test.service", text);
    snprintf(address, sizeof(address), "unix:path=%s/bus", folder);
    (void)unlink(address + 10);
#ifdef __linux__
    /* This is the way of the guest. */
    CHECK(start_bus(address + 10) == 0 && start_bus(address + 10) == 0);
    setenv("DBUS_SESSION_BUS_ADDRESS", address, 1);
    return 0;
#else
    pid_t pid = fork();
    if (pid == 0) {
        execl(CRANOS_BUS_DAEMON, "dbus-daemon", "--config-file", bus_config, "--address", address, "--nofork", "--nopidfile", (char *)NULL);
        _exit(99);
    }
    for (int i = 0; i < 200 && access(address + 10, F_OK) != 0; i++) nanosleep(&(struct timespec){0, 10000000}, NULL);
    setenv("DBUS_SESSION_BUS_ADDRESS", address, 1);
    return pid;
#endif
}

static void stop(DBusConnection *bus, pid_t daemon) {
    dbus_uint32_t pid = 0;
    DBusMessage *m = dbus_message_new_method_call(DBUS_SERVICE_DBUS, DBUS_PATH_DBUS, DBUS_INTERFACE_DBUS, "GetConnectionUnixProcessID");
    const char *name = DBUS_SERVICE_DBUS;
    dbus_message_append_args(m, DBUS_TYPE_STRING, &name, DBUS_TYPE_INVALID);
    DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, m, 5000, NULL);
    if (reply) CHECK(dbus_message_get_args(reply, NULL, DBUS_TYPE_UINT32, &pid, DBUS_TYPE_INVALID));
    dbus_connection_close(bus);
    dbus_connection_unref(bus);
    if (!pid) pid = (dbus_uint32_t)daemon;
    CHECK(pid > 1 && kill((pid_t)pid, SIGTERM) == 0);
    if (daemon) CHECK(waitpid(daemon, NULL, 0) == daemon);
}

static DBusConnection *join(void) {
    DBusError error = DBUS_ERROR_INIT;
    DBusConnection *bus = dbus_bus_get_private(DBUS_BUS_SESSION, &error);
    if (!bus) fprintf(stderr, "%s\n", error.message);
    CHECK(bus);
    dbus_connection_set_exit_on_disconnect(bus, FALSE);
    dbus_bus_add_match(bus, "type='signal',interface='" NAME "'", NULL);
    return bus;
}

int main(int argc, char **argv) {
    if (argc == 3) return notify_main(argc, argv);
    if (getenv("TEST_FRAMES")) return notify_main(argc, argv);
    CHECK(argc == 1);
    char self[PATH_MAX];
    CHECK(realpath(argv[0], self));
    /* The service reads the variables that a program had at its start. */
    if (!getenv("CRANOS_LAUNCH_ID")) {
        setenv("CRANOS_LAUNCH_ID", "7", 1);
        execv(self, argv);
        CHECK(0);
    }

    /* The size of a picture that a program sends is not always true. */
    static unsigned char small[4 + PICTURE_SIDE * PICTURE_SIDE * 4], source[12] = {9, 9, 9, 0, 40, 60, 80, 255};
    CHECK(shrink(source, 8, 2, 1, 8, 4, small) == 12 && !memcmp(small, "\2\0\1\0\0\0\0\0\50\74\120\377", 12));
    CHECK(shrink(source, 7, 2, 1, 8, 4, small) == 0 && shrink(source, 12, 2, 1, 7, 4, small) == 0);
    CHECK(shrink(source, 12, -1, 1, 8, 4, small) == 0 && shrink(source, 12, 1, 1, 8, 2, small) == 0);
    CHECK(shrink(source, 12, INT32_MAX, INT32_MAX, INT32_MAX, 4, small) == 0);
    CHECK(shrink(source, 12, 1, 3, -4, 4, small) == 0 && text_len("ab\xc3\xa9", 3) == 2);

    char path[160];
    snprintf(folder, sizeof(folder), "/tmp/cranos-notify-XXXXXX");
    CHECK(mkdtemp(folder));
    snprintf(path, sizeof(path), "%s/service", folder);
    CHECK(mkdir(path, 0700) == 0);
    snprintf(path, sizeof(path), "%s/other", folder);
    CHECK(mkdir(path, 0700) == 0);
    snprintf(frames, sizeof(frames), "%s/frames", folder);
    write_text("frames", "");
    char config[1024];
    snprintf(config, sizeof(config),
             "<!DOCTYPE busconfig PUBLIC \"-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN\" "
             "\"http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd\"><busconfig><type>session</type>"
             "<listen>unix:tmpdir=/tmp</listen><servicedir>%s/service</servicedir><servicedir>%s/other</servicedir>"
             "<policy context=\"default\"><allow send_destination=\"*\"/><allow receive_sender=\"*\"/>"
             "<allow own=\"*\"/></policy></busconfig>", folder, folder);
    write_text("bus.conf", config);
    snprintf(bus_config, sizeof(bus_config), "%s/bus.conf", folder);
    /* A package can bring its own service with this name. */
    write_text("other/package.service", "[D-BUS Service]\nName=" NAME "\nExec=/bin/false\n");
    setenv("TEST_FRAMES", frames, 1);

    pid_t daemon = bus_with(self);
    DBusConnection *bus = join();
    size_t len, size;
    const unsigned char *fields, *f;
    CHECK(send_notice(bus, 0, "Title", "Text & <b>more</b>", (struct extra){.action = "default"}) == 1);
    (void)next_frame(CRANOS_REQUEST_NOTICE_ASK, 0, &len);
    fields = next_frame(CRANOS_REQUEST_NOTICE, 1, &len);
    CHECK((f = field(fields, len, CRANOS_FIELD_TITLE, &size)) && size == 5 && !memcmp(f, "Title", 5));
    CHECK((f = field(fields, len, CRANOS_FIELD_TEXT, &size)) && size == 18 && !memcmp(f, "Text & <b>more</b>", 18));
    CHECK((f = field(fields, len, CRANOS_FIELD_LAUNCH, &size)) && size == 4);
#ifdef __linux__
    CHECK(f[0] == 7);
#endif
    CHECK(!field(fields, len, CRANOS_FIELD_PICTURE, &size));

    /* A click reaches the program once. */
    click(self, "1", 0);
    expect_signal(bus, "ActionInvoked", 1, "default", 0);
    expect_signal(bus, "NotificationClosed", 1, NULL, 2);
    click(self, "1", 0);
    click(self, "99", 0);
    click(self, "1x", 64);
    expect_signal(bus, NULL, 0, NULL, 0);

    /* A large picture gets smaller. A message with a known number replaces the first one. */
    static char title[1000], text[9000];
    memset(title, 'a', sizeof(title) - 1);
    for (size_t i = 0; i + 2 < sizeof(text); i += 2) memcpy(text + i, "\xc3\xa9", 2);
    CHECK(send_notice(bus, 0, title, text, (struct extra){.points_w = 200, .points_h = 100, .stays = 1, .action = "default"}) == 2);
    fields = next_frame(CRANOS_REQUEST_NOTICE, 2, &len);
    CHECK(field(fields, len, CRANOS_FIELD_TITLE, &size) && size == MAX_TITLE);
    CHECK(field(fields, len, CRANOS_FIELD_TEXT, &size) && size == MAX_TEXT);
    f = field(fields, len, CRANOS_FIELD_PICTURE, &size);
    CHECK(f && size == 4 + 64 * 32 * 4 && !memcmp(f, "\100\0\40\0\310\0\0\377", 8));
    CHECK(!memcmp(f + size - 4, "\0\0\310\377", 4));
    CHECK(send_notice(bus, 2, "again", "", (struct extra){.stays = 1, .action = "default"}) == 2);
    (void)next_frame(CRANOS_REQUEST_NOTICE, 2, &len);
    click(self, "2", 0);
    expect_signal(bus, "ActionInvoked", 2, "default", 0);
    click(self, "2", 0);
    expect_signal(bus, "ActionInvoked", 2, "default", 0);

    /* A picture can also come as a file. */
    png_image image = {.version = PNG_IMAGE_VERSION, .width = 3, .height = 2, .format = PNG_FORMAT_RGBA};
    unsigned char points[24] = {1, 2, 3, 255};
    snprintf(path, sizeof(path), "%s/icon.png", folder);
    CHECK(png_image_write_to_file(&image, path, 0, points, 0, NULL));
    CHECK(send_notice(bus, 0, "file", "", (struct extra){.path = path}) == 3);
    fields = next_frame(CRANOS_REQUEST_NOTICE, 3, &len);
    CHECK((f = field(fields, len, CRANOS_FIELD_PICTURE, &size)) && size == 28 && !memcmp(f, "\3\0\2\0\1\2\3\377", 8));
    snprintf(path, sizeof(path), "file://%s/icon.png", folder);
    CHECK(send_notice(bus, 0, "file", "", (struct extra){.icon = path}) == 4);
    fields = next_frame(CRANOS_REQUEST_NOTICE, 4, &len);
    CHECK(field(fields, len, CRANOS_FIELD_PICTURE, &size));
    CHECK(send_notice(bus, 0, "name", "", (struct extra){.icon = "mail-unread"}) == 5);
    fields = next_frame(CRANOS_REQUEST_NOTICE, 5, &len);
    CHECK(!field(fields, len, CRANOS_FIELD_PICTURE, &size));
    CHECK(send_notice(bus, 0, "folder", "", (struct extra){.path = folder}) == 6);
    (void)next_frame(CRANOS_REQUEST_NOTICE, 6, &len);

    /* The program takes a message back. No click comes after that. */
    CHECK(send_notice(bus, 0, "gone", "", (struct extra){.action = "default"}) == 7);
    (void)next_frame(CRANOS_REQUEST_NOTICE, 7, &len);
    DBusMessage *m = dbus_message_new_method_call(NAME, OBJECT, NAME, "CloseNotification");
    dbus_uint32_t seven = 7;
    dbus_message_append_args(m, DBUS_TYPE_UINT32, &seven, DBUS_TYPE_INVALID);
    dbus_message_set_no_reply(m, TRUE);
    CHECK(dbus_connection_send(bus, m, NULL));
    dbus_message_unref(m);
    expect_signal(bus, "NotificationClosed", 7, NULL, 3);
    (void)next_frame(CRANOS_REQUEST_NOTICE_BACK, 7, &len);
    click(self, "7", 0);
    expect_signal(bus, "NotificationClosed", 7, NULL, 2);

    /* A wrong call gets an error, and the service lives on. */
    m = dbus_message_new_method_call(NAME, OBJECT, NAME, "Notify");
    CHECK(!dbus_connection_send_with_reply_and_block(bus, m, 5000, NULL));
    dbus_message_unref(m);
    m = dbus_message_new_method_call(NAME, OBJECT, NAME, "GetCapabilities");
    DBusMessage *reply = dbus_connection_send_with_reply_and_block(bus, m, 5000, NULL);
    dbus_message_unref(m);
    char **names;
    int count;
    CHECK(reply && dbus_message_get_args(reply, NULL, DBUS_TYPE_ARRAY, DBUS_TYPE_STRING, &names, &count, DBUS_TYPE_INVALID));
    CHECK(count == 2 && !strcmp(names[0], "body") && !strcmp(names[1], "actions"));
    dbus_free_string_array(names);
    dbus_message_unref(reply);
    m = dbus_message_new_method_call(NAME, OBJECT, DBUS_INTERFACE_INTROSPECTABLE, "Introspect");
    CHECK((reply = dbus_connection_send_with_reply_and_block(bus, m, 5000, NULL)));
    dbus_message_unref(m);
    dbus_message_unref(reply);
    stop(bus, daemon);

    /* The desktop of an older image refuses the first frame. The program then gets an error and can
     * show its own message. */
    (void)next_frame(0, 0, NULL);
    setenv("TEST_ANSWER", "18446744073709551615", 1);
    daemon = bus_with(self);
    bus = join();
    CHECK(send_notice(bus, 0, "Title", "", (struct extra){0}) == 0);
    (void)next_frame(CRANOS_REQUEST_NOTICE_ASK, 0, &len);
    stop(bus, daemon);

    const char *const made[] = {"service/test.service", "other/package.service", "bus.conf", "frames", "icon.png", "bus", "service", "other", ""};
    for (size_t i = 0; i < sizeof(made) / sizeof(made[0]); i++) {
        snprintf(path, sizeof(path), "%s/%s", folder, made[i]);
        (void)remove(path);
    }
    puts("test_cranos_notify: all assertions passed");
    return 0;
}
