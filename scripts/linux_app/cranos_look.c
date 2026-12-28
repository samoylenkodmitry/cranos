/*
 * Tells the programs of this guest if the desktop is dark or light.
 *
 * `cranos_look` owns org.freedesktop.portal.Desktop on the session bus and answers its interface
 * Settings. GTK 4, Qt, Chromium and Firefox read the color scheme there and follow a change. The bus
 * starts this program for the first question.
 * `cranos_look --backend` is for an image with a portal of its own. That portal keeps its name and asks
 * this program for the settings.
 *
 * GTK 4 takes all settings of the desktop from the portal as soon as one answers. This program thus also
 * gives the settings of GNOME from GSettings and those of a settings.ini in the home. A value of the
 * person comes before a value of CranOS.
 *
 * GTK 3 asks no portal. It follows the settings of dconf. guest_tools.c writes those and starts
 * `cranos_look --changed`. This sends the message of dconf for a change and ends.
 */
#include <gio/gio.h>
#include <string.h>
#include "wine_registry_sync.h"

#define OBJECT "/org/freedesktop/portal/desktop"
#define PORTAL "org.freedesktop.portal.Settings"
#define BACKEND "org.freedesktop.impl.portal.Settings"
#define LOOK "org.freedesktop.appearance"
#define GNOME "org.gnome.desktop.interface"
#define WINDOWS "org.gnome.desktop.wm.preferences"
#define SCHEME "color-scheme"
#define THEME "gtk-theme"

enum { UNKNOWN, DARK, LIGHT };

/* guest_tools.c writes one digit into this file at the start of the guest and at each change. */
#ifdef CRANOS_TEST
#define LOOK_FILE g_getenv("CRANOS_TEST_LOOK")
#else
#define LOOK_FILE "/tools/look"
#endif

static guint read_look(void) {
    g_autofree char *text = NULL;
    if (!g_file_get_contents(LOOK_FILE, &text, NULL, NULL)) return UNKNOWN;
    return *text == '1' ? DARK : *text == '2' ? LIGHT : UNKNOWN;
}

static const char XML[] =
    "<node><interface name='" PORTAL "'>"
    "<method name='Read'><arg type='s' direction='in'/><arg type='s' direction='in'/><arg type='v' direction='out'/></method>"
    "<method name='ReadOne'><arg type='s' direction='in'/><arg type='s' direction='in'/><arg type='v' direction='out'/></method>"
    "<method name='ReadAll'><arg type='as' direction='in'/><arg type='a{sa{sv}}' direction='out'/></method>"
    "<signal name='SettingChanged'><arg type='s'/><arg type='s'/><arg type='v'/></signal>"
    "<property name='version' type='u' access='read'/></interface>"
    "<interface name='" BACKEND "'>"
    "<method name='Read'><arg type='s' direction='in'/><arg type='s' direction='in'/><arg type='v' direction='out'/></method>"
    "<method name='ReadAll'><arg type='as' direction='in'/><arg type='a{sa{sv}}' direction='out'/></method>"
    "<signal name='SettingChanged'><arg type='s'/><arg type='s'/><arg type='v'/></signal>"
    "<property name='version' type='u' access='read'/></interface></node>";

/* GTK 4 reads these schemas from a portal. */
static const char *const SCHEMAS[] = {
    GNOME, WINDOWS, "org.gnome.desktop.sound", "org.gnome.desktop.privacy", "org.gnome.desktop.peripherals.mouse",
    "org.gnome.desktop.a11y", "org.gnome.desktop.a11y.interface"};
/* Without a value from the portal GTK 4 uses its own one, and some of those are wrong for this desktop. An
 * image can lack the schemas, so these values stand here. */
static const struct { const char *space, *key, *value; } DEFAULTS[] = {
    {WINDOWS, "button-layout", "':appmenu'"},
    {GNOME, "text-scaling-factor", "1.0"},
    {GNOME, "font-antialiasing", "'grayscale'"},
    {GNOME, "font-hinting", "'slight'"},
    {GNOME, "font-rgba-order", "'rgb'"}};
/* The person can choose these in ~/.config/gtk-4.0/settings.ini. */
static const struct { const char *name, *space, *key, *type; } OWN[] = {
    {"gtk-decoration-layout", WINDOWS, "button-layout", "s"},
    {"gtk-theme-name", GNOME, THEME, "s"},
    {"gtk-icon-theme-name", GNOME, "icon-theme", "s"},
    {"gtk-cursor-theme-name", GNOME, "cursor-theme", "s"},
    {"gtk-cursor-theme-size", GNOME, "cursor-size", "i"},
    {"gtk-font-name", GNOME, "font-name", "s"},
    {"gtk-enable-animations", GNOME, "enable-animations", "b"},
    {"gtk-cursor-blink", GNOME, "cursor-blink", "b"},
    {"gtk-enable-primary-paste", GNOME, "gtk-enable-primary-paste", "b"}};

static GSettings *opened[G_N_ELEMENTS(SCHEMAS)];
static GKeyFile *own;
static guint look;
static GDBusConnection *bus;
static const char *interface = PORTAL;

static GSettings *settings_of(const char *space) {
    for (gsize i = 0; i < G_N_ELEMENTS(SCHEMAS); i++)
        if (opened[i] && !strcmp(SCHEMAS[i], space)) return opened[i];
    return NULL;
}

static gboolean has_key(GSettings *settings, const char *key) {
    g_autoptr(GSettingsSchema) schema = NULL;
    if (settings) g_object_get(settings, "settings-schema", &schema, NULL);
    return schema && g_settings_schema_has_key(schema, key);
}

/* The value that the person chose in the home, or NULL. */
static GVariant *chosen(const char *space, const char *key) {
    GSettings *settings = settings_of(space);
    GVariant *value = has_key(settings, key) ? g_settings_get_user_value(settings, key) : NULL;
    for (gsize i = 0; !value && i < G_N_ELEMENTS(OWN); i++) {
        if (strcmp(OWN[i].space, space) || strcmp(OWN[i].key, key)) continue;
        g_autoptr(GError) bad = NULL;
        if (*OWN[i].type == 's') {
            g_autofree char *text = g_key_file_get_string(own, "Settings", OWN[i].name, &bad);
            if (text) value = g_variant_ref_sink(g_variant_new_string(text));
        } else if (*OWN[i].type == 'i') {
            int number = g_key_file_get_integer(own, "Settings", OWN[i].name, &bad);
            if (!bad) value = g_variant_ref_sink(g_variant_new_int32(number));
        } else {
            gboolean yes = g_key_file_get_boolean(own, "Settings", OWN[i].name, &bad);
            if (!bad) value = g_variant_ref_sink(g_variant_new_boolean(yes));
        }
    }
    return value;
}

/* Returns 1 for dark, 2 for light or 0, as the portal numbers them. */
static guint32 scheme(void) {
    g_autoptr(GVariant) value = chosen(GNOME, SCHEME);
    if (!value) return look;
    const char *text = g_variant_get_string(value, NULL);
    return !strcmp(text, "prefer-dark") ? DARK : !strcmp(text, "prefer-light") ? LIGHT : UNKNOWN;
}

static GVariant *read_one(const char *space, const char *key) {
    if (!strcmp(space, LOOK) && !strcmp(key, SCHEME)) return g_variant_ref_sink(g_variant_new_uint32(scheme()));
    GVariant *value = chosen(space, key);
    if (value) return value;
    if (!strcmp(space, GNOME) && !strcmp(key, SCHEME))
        return g_variant_ref_sink(g_variant_new_string(look == DARK ? "prefer-dark" : "default"));
    GSettings *settings = settings_of(space);
    if (has_key(settings, key)) {
        value = g_settings_get_value(settings, key);
        /* The theme of GTK has two names. It must fit a color scheme of the person. */
        if (!strcmp(space, GNOME) && !strcmp(key, THEME) && g_str_has_prefix(g_variant_get_string(value, NULL), "Adwaita")) {
            g_variant_unref(value);
            value = g_variant_ref_sink(g_variant_new_string(scheme() == DARK ? "Adwaita-dark" : "Adwaita"));
        }
        return value;
    }
    for (gsize i = 0; i < G_N_ELEMENTS(DEFAULTS); i++)
        if (!strcmp(DEFAULTS[i].space, space) && !strcmp(DEFAULTS[i].key, key))
            return g_variant_ref_sink(g_variant_new_parsed(DEFAULTS[i].value));
    return NULL;
}

/* An empty list asks for everything. A name can end with a star. */
static gboolean wanted(const char *space, char **names) {
    if (!names[0]) return TRUE;
    for (; *names; names++) {
        gsize len = strlen(*names);
        if (!len || !strcmp(*names, space) || ((*names)[len - 1] == '*' && !strncmp(*names, space, len - 1)))
            return TRUE;
    }
    return FALSE;
}

static void add(GVariantBuilder *keys, const char *space, const char *key) {
    g_autoptr(GVariant) value = read_one(space, key);
    if (value) g_variant_builder_add(keys, "{sv}", key, value);
}

static GVariant *read_all(char **names) {
    GVariantBuilder all, keys;
    g_variant_builder_init(&all, G_VARIANT_TYPE("a{sa{sv}}"));
    if (wanted(LOOK, names)) {
        g_variant_builder_init(&keys, G_VARIANT_TYPE("a{sv}"));
        add(&keys, LOOK, SCHEME);
        g_variant_builder_add(&all, "{sa{sv}}", LOOK, &keys);
    }
    for (gsize i = 0; i < G_N_ELEMENTS(SCHEMAS); i++) {
        if (!wanted(SCHEMAS[i], names)) continue;
        g_autoptr(GSettingsSchema) schema = NULL;
        g_auto(GStrv) list = NULL;
        if (opened[i]) g_object_get(opened[i], "settings-schema", &schema, NULL);
        if (schema) list = g_settings_schema_list_keys(schema);
        g_variant_builder_init(&keys, G_VARIANT_TYPE("a{sv}"));
        for (char **key = list; key && *key; key++) add(&keys, SCHEMAS[i], *key);
        for (gsize d = 0; d < G_N_ELEMENTS(DEFAULTS); d++)
            if (!strcmp(DEFAULTS[d].space, SCHEMAS[i]) && !(list && g_strv_contains((const char *const *)list, DEFAULTS[d].key)))
                add(&keys, SCHEMAS[i], DEFAULTS[d].key);
        if (!schema)
            for (gsize o = 0; o < G_N_ELEMENTS(OWN); o++)
                if (!strcmp(OWN[o].space, SCHEMAS[i]) && strcmp(OWN[o].key, "button-layout"))
                    add(&keys, SCHEMAS[i], OWN[o].key);
        g_variant_builder_add(&all, "{sa{sv}}", SCHEMAS[i], &keys);
    }
    return g_variant_new("(a{sa{sv}})", &all);
}

static void call(GDBusConnection *from, const char *sender, const char *path, const char *face, const char *method,
                 GVariant *args, GDBusMethodInvocation *question, void *unused) {
    (void)from, (void)sender, (void)path, (void)unused;
    if (!strcmp(method, "ReadAll")) {
        g_auto(GStrv) names = NULL;
        g_variant_get(args, "(^as)", &names);
        g_dbus_method_invocation_return_value(question, read_all(names));
        return;
    }
    const char *space, *key;
    g_variant_get(args, "(&s&s)", &space, &key);
    g_autoptr(GVariant) value = read_one(space, key);
    if (!value) {
        g_dbus_method_invocation_return_dbus_error(question, "org.freedesktop.portal.Error.NotFound",
                                                   "Requested setting not found");
        return;
    }
    /* The old method of the portal puts the value into two variants. */
    GVariant *shown = !strcmp(face, PORTAL) && !strcmp(method, "Read") ? g_variant_new_variant(value) : value;
    g_dbus_method_invocation_return_value(question, g_variant_new("(v)", shown));
}

static GVariant *property(GDBusConnection *from, const char *sender, const char *path, const char *face,
                          const char *name, GError **bad, void *unused) {
    (void)from, (void)sender, (void)path, (void)name, (void)bad, (void)unused;
    return g_variant_new_uint32(!strcmp(face, PORTAL) ? 2 : 1);
}

static void tell(const char *space, const char *key) {
    g_autoptr(GVariant) value = read_one(space, key);
    if (value)
        (void)g_dbus_connection_emit_signal(bus, NULL, OBJECT, interface, "SettingChanged",
                                            g_variant_new("(ssv)", space, key, value), NULL);
}

static void on_setting(GSettings *settings, const char *key, void *space) {
    (void)settings;
    tell(space, key);
    if (!strcmp(space, GNOME) && !strcmp(key, SCHEME)) {
        tell(LOOK, SCHEME);
        tell(GNOME, THEME);
    }
}

/* This program sleeps until the file changes. */
static void on_file(GFileMonitor *monitor, GFile *file, GFile *other, GFileMonitorEvent event, void *unused) {
    (void)monitor, (void)file, (void)other, (void)event, (void)unused;
    guint now = read_look();
    if (now == UNKNOWN || now == look) return;
    guint32 before = scheme();
    look = now;
    if (scheme() != before) {
        tell(LOOK, SCHEME);
        tell(GNOME, SCHEME);
        tell(GNOME, THEME);
    }
}

static void lost(GDBusConnection *from, const char *name, void *loop) {
    (void)from, (void)name;
    g_main_loop_quit(loop);
}

/* The profile of dconf names the database "cranos_look" (guest_tools.py). */
static int tell_dconf(void) {
    static const char *const keys[] = {SCHEME, THEME, NULL};
    g_autoptr(GDBusConnection) programs = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, NULL);
    return !programs ||
           !g_dbus_connection_emit_signal(programs, NULL, "/ca/desrt/dconf/cranos_look", "ca.desrt.dconf.Writer", "Notify",
                                          g_variant_new("(s^ass)", "/org/gnome/desktop/interface/", keys, "cranos"), NULL) ||
           !g_dbus_connection_flush_sync(programs, NULL, NULL);
}

static unsigned read_scale_for_wine(void) {
    const char *test_scale = getenv("CRANOS_TEST_SCALE");
    if (test_scale && test_scale[0]) {
        int fd = open(test_scale, O_RDONLY | O_CLOEXEC);
        if (fd >= 0) {
            char buf[32];
            ssize_t n = read(fd, buf, sizeof(buf) - 1U);
            close(fd);
            if (n > 0) {
                buf[n] = '\0';
                return wine_sync_parse_scale_text(buf);
            }
        }
        return WINE_SYNC_SCALE_UNKNOWN;
    }
#if defined(__x86_64__) && !defined(CRANOS_TEST)
    uint64_t answer = 0xC4A00005ULL;
    __asm__ volatile("vmmcall" : "+a"(answer) : "b"(0ULL), "c"(3ULL) : "memory", "cc");
    if (answer >= WINE_SYNC_SCALE_ONE && answer <= WINE_SYNC_SCALE_MAX)
        return (unsigned)answer;
#endif
    return WINE_SYNC_SCALE_UNKNOWN;
}

int main(int argc, char **argv) {
    /* A guest asks a new copy of this program if it starts with the libraries of its image. */
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return 0;
    if (argc == 2 && !strcmp(argv[1], "--changed")) return tell_dconf();
    if (argc == 2 && !strcmp(argv[1], "--sync-wine")) {
        const char *prefix = getenv("WINEPREFIX");
        if (!prefix || !prefix[0]) return 0;
        (void)wine_registry_sync_prefix(prefix, (unsigned)read_look(), read_scale_for_wine());
        return 0;
    }
    const char *name = "org.freedesktop.portal.Desktop";
    if (argc == 2 && !strcmp(argv[1], "--backend")) {
        name = "org.freedesktop.impl.portal.desktop.cranos";
        interface = BACKEND;
    } else if (argc != 1) {
        return 64;
    }
    /* An older desktop makes no such file. The programs then keep the settings that they had. */
    g_autoptr(GError) bad = NULL;
    g_autoptr(GFile) source_file = g_file_new_for_path(LOOK_FILE);
    g_autoptr(GFileMonitor) monitor = g_file_monitor_file(source_file, G_FILE_MONITOR_NONE, NULL, &bad);
    /* The program watches the file before it reads it, so it misses no change. */
    if (!monitor || (look = read_look()) == UNKNOWN) return 1;
    g_signal_connect(monitor, "changed", G_CALLBACK(on_file), NULL);
    bus = g_bus_get_sync(G_BUS_TYPE_SESSION, NULL, &bad);
    if (!bus) {
        g_printerr("cranos_look: %s\n", bad->message);
        return 1;
    }
    own = g_key_file_new();
    g_autofree char *file = g_build_filename(g_get_user_config_dir(), "gtk-4.0", "settings.ini", NULL);
    (void)g_key_file_load_from_file(own, file, G_KEY_FILE_NONE, NULL);
    GSettingsSchemaSource *source = g_settings_schema_source_get_default();
    for (gsize i = 0; i < G_N_ELEMENTS(SCHEMAS); i++) {
        g_autoptr(GSettingsSchema) schema = source ? g_settings_schema_source_lookup(source, SCHEMAS[i], TRUE) : NULL;
        if (!schema) continue;
        opened[i] = g_settings_new(SCHEMAS[i]);
        g_signal_connect(opened[i], "changed", G_CALLBACK(on_setting), (void *)SCHEMAS[i]);
    }
    g_autoptr(GDBusNodeInfo) node = g_dbus_node_info_new_for_xml(XML, &bad);
    static const GDBusInterfaceVTable answers = {.method_call = call, .get_property = property};
    if (!node || !g_dbus_connection_register_object(bus, OBJECT, g_dbus_node_info_lookup_interface(node, interface),
                                                    &answers, NULL, NULL, &bad)) {
        g_printerr("cranos_look: %s\n", bad->message);
        return 1;
    }
    g_autoptr(GMainLoop) loop = g_main_loop_new(NULL, FALSE);
    g_bus_own_name_on_connection(bus, name, G_BUS_NAME_OWNER_FLAGS_DO_NOT_QUEUE, NULL, lost, loop, NULL);
    g_main_loop_run(loop);
    return 0;
}
