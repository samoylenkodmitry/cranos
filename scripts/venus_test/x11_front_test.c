// Run on a private Xvfb of 320x200. Several programs share the display with the real bridge. Each key of
// the person must go to the window in front and to no other one.
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>

static uint64_t call(uint64_t, uintptr_t, uint64_t, uint64_t);
#define CRANOS_X11_CALL_TEST
#include "../linux_app/x11.c"

enum { TAKES_KEYBOARD = 1, MODAL = 2, REFUSES = 4, ASKS = 8, MENU = 16, LOW = 32 };

static uint64_t queue[1024];
static atomic_uint sent, taken, rounds;
static Display *watch;
static unsigned code; // the key "a"

static uint64_t call(uint64_t op, uintptr_t ptr, uint64_t dims, uint64_t stride) {
    (void)ptr, (void)dims, (void)stride;
    if (op != 0xc4a00002ULL)
        return 0;
    if (taken != sent)
        return queue[taken++ % 1024];
    ++rounds;
    return 0;
}

static void *bridge(void *unused) {
    (void)unused;
    exit(run_x11(NULL, NULL) + 100);
}

static void host(uint64_t kind, uint64_t a, uint64_t b) {
    while (sent - taken > 1000)
        usleep(100);
    queue[sent % 1024] = kind << 48 | a << 24 | b;
    ++sent;
}

static void settle(void) {
    while (sent != taken)
        usleep(200);
    for (unsigned until = rounds + 8; (int)(until - rounds) > 0;)
        usleep(200);
}

static void press(void) {
    host(3, code - 8, 1);
    host(3, code - 8, 0);
}

static void click(int x, int y) {
    host(1, (uint64_t)x, (uint64_t)y);
    host(2, 272, 1);
    host(2, 272, 0);
    settle();
}

static Window create(Display *d, Window owner, int x, int y, int w, int h, int how) {
    XSetWindowAttributes at = {.background_pixel = 0x1122cc, .override_redirect = !!(how & MENU),
                               .event_mask = KeyPressMask | StructureNotifyMask};
    Window win = XCreateWindow(d, DefaultRootWindow(d), x, y, (unsigned)w, (unsigned)h, 0, CopyFromParent, InputOutput,
                               CopyFromParent, CWBackPixel | CWOverrideRedirect | CWEventMask, &at);
    if (owner)
        XSetTransientForHint(d, win, owner);
    if (how & MODAL) {
        Atom modal = XInternAtom(d, "_NET_WM_STATE_MODAL", False);
        XChangeProperty(d, win, XInternAtom(d, "_NET_WM_STATE", False), XA_ATOM, 32, PropModeReplace, (unsigned char *)&modal, 1);
    }
    XWMHints hints = {.flags = InputHint, .input = !(how & (REFUSES | ASKS))};
    XSetWMHints(d, win, &hints);
    if (how & ASKS)
        XSetWMProtocols(d, win, &(Atom){XInternAtom(d, "WM_TAKE_FOCUS", False)}, 1);
    if (how & LOW)
        XLowerWindow(d, win);
    XMapWindow(d, win);
    for (XEvent ev; XWindowEvent(d, win, StructureNotifyMask, &ev), ev.type != MapNotify;)
        ;
    if (how & TAKES_KEYBOARD)
        XSetInputFocus(d, win, RevertToParent, CurrentTime);
    XSync(d, False);
    return win;
}

static Window open_window(Display *d, Window owner, int w, int h, int how) {
    Window win = create(d, owner, 0, 0, w, h, how);
    settle();
    return win;
}

static Display *program(void) {
    Display *d = XOpenDisplay(NULL);
    assert(d);
    return d;
}

// Returns the number of the keys of this window since the last call.
static int keys_of(Display *d, Window w) {
    XEvent ev;
    int n = 0;
    XSync(d, False);
    while (XCheckTypedWindowEvent(d, w, KeyPress, &ev))
        ++n;
    return n;
}

static int is_above(Window a, Window b) {
    Window r, p, *children;
    unsigned n;
    int at = -1, bt = -1;
    assert(XQueryTree(watch, DefaultRootWindow(watch), &r, &p, &children, &n));
    for (unsigned i = 0; i < n; ++i)
        at = children[i] == a ? (int)i : at, bt = children[i] == b ? (int)i : bt;
    XFree(children);
    assert(at >= 0 && bt >= 0);
    return at > bt;
}

#define EXPECT(d, w, n, text) do { \
    int got = keys_of(d, w); \
    if (got != (n)) { printf("FAIL %s: line %d, %d keys in place of %d\n", text, __LINE__, got, n); exit(1); } \
} while (0)

static atomic_int stealing;
static Window stolen;
static atomic_uint steals;

static void *steal(void *unused) {
    (void)unused;
    Display *d = program();
    while (stealing) {
        XSetInputFocus(d, stolen, RevertToParent, CurrentTime);
        XSync(d, False);
        ++steals;
    }
    XCloseDisplay(d);
    return NULL;
}

// A program in processes of its own. As in a guest, its first process is a script that starts the real program.
struct process {
    pid_t first;
    int orders, answers;
};

static void run_program(int orders, int answers) {
    Display *d = program();
    Window last = None;
    unsigned long answer;
    for (char order; read(orders, &order, 1) == 1;) {
        if (order == 'o')
            answer = last = create(d, None, 0, 0, 200, 150, 0);
        else
            answer = (unsigned long)keys_of(d, last);
        assert(write(answers, &answer, sizeof(answer)) == sizeof(answer));
    }
    exit(0);
}

static struct process start_program(void) {
    int orders[2], answers[2];
    assert(!pipe(orders) && !pipe(answers));
    pid_t first = fork();
    assert(first >= 0);
    if (!first) {
        close(orders[1]), close(answers[0]);
        setsid();
        pid_t real = fork();
        if (!real)
            run_program(orders[0], answers[1]);
        exit(waitpid(real, NULL, 0) != real);
    }
    close(orders[0]), close(answers[1]);
    return (struct process){first, orders[1], answers[0]};
}

static unsigned long order(const struct process *p, char what) {
    unsigned long answer = 0;
    assert(write(p->orders, &what, 1) == 1);
    assert(read(p->answers, &answer, sizeof(answer)) == sizeof(answer));
    settle();
    return answer;
}

static void expect_keys(const struct process *front, const struct process *behind, const char *text) {
    press(), settle();
    unsigned long in_front = order(front, 'k'), other = order(behind, 'k');
    if (in_front != 1 || other) {
        printf("FAIL %s: %lu keys for the program in front, %lu for the other one\n", text, in_front, other);
        exit(1);
    }
}

static void test_show(const struct process *one, const struct process *two) {
    Window old = order(one, 'o'), last = order(one, 'o'), b = order(two, 'o');
    expect_keys(two, one, "a new program");
    host(CRANOS_EV_SHOW, (uint64_t)one->first, 1), settle();
    expect_keys(one, two, "the person shows a program behind");
    assert(is_above(last, b) && is_above(b, old));
    host(CRANOS_EV_SHOW, (uint64_t)one->first, 1), settle();
    expect_keys(one, two, "the person shows the program in front");
    // A program that has no window yet, and a program that has ended.
    host(CRANOS_EV_SHOW, (uint64_t)getppid(), 1), settle();
    host(CRANOS_EV_SHOW, 0, 1), settle();
    expect_keys(one, two, "the person shows a program without a window");
    // The first process can end before its program.
    assert(!kill(two->first, SIGKILL) && waitpid(two->first, NULL, 0) == two->first);
    host(CRANOS_EV_SHOW, (uint64_t)two->first, 2), settle();
    expect_keys(two, one, "the person shows a program without its first process");
    close(one->orders), close(two->orders);
    waitpid(one->first, NULL, 0);
    settle();
    puts("PASS a person shows a program that runs behind another one");
}

static void test(void) {
    Display *first = program(), *second = program();
    Window a = open_window(first, None, 200, 150, TAKES_KEYBOARD);
    press(), settle();
    EXPECT(first, a, 1, "the only program");

    Window b = open_window(second, None, 200, 150, 0);
    press(), settle();
    EXPECT(second, b, 1, "a new window gets the keys");
    EXPECT(first, a, 0, "a new window gets the keys");
    puts("PASS a new window gets the keys, also when the program below it has taken the keyboard");

    XSetInputFocus(first, a, RevertToParent, CurrentTime);
    XSync(first, False);
    press(), settle();
    EXPECT(second, b, 1, "a program behind takes the keyboard");
    EXPECT(first, a, 0, "a program behind takes the keyboard");
    pthread_t thief;
    stolen = a, stealing = 1;
    assert(!pthread_create(&thief, NULL, steal, NULL));
    for (int i = 0; i < 400; ++i) {
        press();
        if (i % 20 == 0)
            settle();
    }
    settle();
    unsigned count = steals;
    stealing = 0;
    pthread_join(thief, NULL);
    EXPECT(first, a, 0, "a program behind takes the keyboard all the time");
    EXPECT(second, b, 400, "a program behind takes the keyboard all the time");
    printf("PASS no key of 400 goes to a program behind that takes the keyboard %u times\n", count);

    // A window can open below the others, for example when its program shows it again.
    Window low = open_window(first, None, 200, 150, LOW);
    press(), settle();
    EXPECT(first, low, 1, "a window that opens below the others");
    assert(is_above(low, b));
    XDestroyWindow(first, low);
    XSync(first, False);
    press(), settle();
    EXPECT(second, b, 1, "the end of a window");
    puts("PASS a window that opens below the others comes to the front");

    Window dialog = open_window(first, a, 100, 80, TAKES_KEYBOARD);
    press(), settle();
    EXPECT(second, b, 1, "a dialog of a program behind");
    EXPECT(first, dialog, 0, "a dialog of a program behind");
    assert(is_above(b, dialog) && is_above(dialog, a));
    puts("PASS a dialog of a program behind stays with its program");

    host(8, 0, 1), settle();
    assert(is_above(a, b) && is_above(dialog, a));
    press(), settle();
    EXPECT(first, dialog, 1, "the next window");
    EXPECT(second, b, 0, "the next window");
    click(5, 5);
    press(), settle();
    EXPECT(first, a, 1, "a click on the program window");
    EXPECT(first, dialog, 0, "a click on the program window");
    assert(is_above(dialog, a));
    click(160, 100);
    press(), settle();
    EXPECT(first, dialog, 1, "a click on the dialog");
    puts("PASS the next window and a click choose the window for the keys");

    // The window ends between two keys. The bridge has no time in between.
    press();
    while (sent != taken)
        usleep(100);
    XSync(first, False);
    EXPECT(first, dialog, 1, "a key before the end of the dialog");
    XDestroyWindow(first, dialog);
    XSync(first, False);
    press(), settle();
    EXPECT(first, a, 1, "the end of a dialog between two keys");
    EXPECT(second, b, 0, "the end of a dialog between two keys");
    XUnmapWindow(first, a);
    XSync(first, False);
    press(), settle();
    EXPECT(second, b, 1, "a hidden window between two keys");
    EXPECT(first, a, 0, "a hidden window between two keys");
    puts("PASS after the end of a window its keys go to the window that had them before");

    XMapWindow(first, a);
    XSync(first, False);
    settle();
    dialog = open_window(first, a, 100, 80, MODAL);
    click(5, 5);
    press(), settle();
    EXPECT(first, dialog, 1, "a modal dialog");
    EXPECT(first, a, 0, "a modal dialog");
    Window question = open_window(first, dialog, 80, 70, 0);
    press(), settle();
    EXPECT(first, question, 1, "a dialog of a dialog");
    assert(is_above(question, dialog));
    XDestroyWindow(first, question);
    XDestroyWindow(first, dialog);
    XSync(first, False);
    puts("PASS a modal dialog keeps the keys of its program");

    XRaiseWindow(second, b);
    XSync(second, False);
    press(), settle();
    EXPECT(second, b, 1, "a program raises its window");
    EXPECT(first, a, 0, "a program raises its window");
    puts("PASS a window that its program raises gets the keys");

    // The parts of a window. The program chooses one of them.
    Window field = XCreateSimpleWindow(second, b, 0, 0, 20, 20, 0, 0, 0);
    XSelectInput(second, field, KeyPressMask);
    XMapWindow(second, field);
    XSync(second, False);
    XSetInputFocus(second, field, RevertToParent, CurrentTime);
    XSync(second, False);
    press(), settle();
    EXPECT(second, field, 1, "a part of the window");
    Window menu = create(second, None, 10, 10, 90, 90, MENU | TAKES_KEYBOARD);
    press(), settle();
    EXPECT(second, menu, 1, "a menu");
    XDestroyWindow(second, menu);
    XSync(second, False);
    press(), settle();
    assert(keys_of(second, b) + keys_of(second, field) == 1);
    puts("PASS the program in front gives the keyboard to a part of its window or to its menu");

    Window clock = open_window(first, None, 200, 150, REFUSES);
    press(), settle();
    EXPECT(first, clock, 0, "a window without input");
    EXPECT(second, b, 0, "a window without input");
    XDestroyWindow(first, clock);
    XSync(first, False);
    Window asks = open_window(first, None, 200, 150, ASKS);
    XEvent ev;
    assert(XCheckTypedWindowEvent(first, asks, ClientMessage, &ev));
    assert((Atom)ev.xclient.data.l[0] == XInternAtom(first, "WM_TAKE_FOCUS", False));
    press(), settle();
    EXPECT(first, asks, 1, "a window that takes the keyboard itself");
    puts("PASS no window behind gets the keys of a window without input");

    // Hold a key while the window ends. The repeated key must not go on in the next window.
    host(3, code - 8, 1), settle();
    usleep(900000);
    int held = keys_of(first, asks);
    XCloseDisplay(first);
    settle();
    usleep(300000);
    int leaked = keys_of(second, b) + keys_of(second, field);
    host(3, code - 8, 0), settle();
    printf("a held key: %d times in the first window, %d times in the next one\n", held, leaked);
    assert(held && !leaked);
    press(), settle();
    assert(keys_of(second, b) + keys_of(second, field) == 1);
    puts("PASS a held key ends with its window");

    XCloseDisplay(second);
    settle();
    Window focus;
    int revert;
    XGetInputFocus(watch, &focus, &revert);
    assert(focus == PointerRoot);
    puts("PASS a display without a window gives the keys to the pointer");
}

int main(void) {
    struct process one = start_program(), two = start_program(); // before the first thread
    XInitThreads();
    setvbuf(stdout, NULL, _IOLBF, 0);
    watch = XOpenDisplay(NULL);
    assert(watch);
    code = XKeysymToKeycode(watch, XK_a);
    pthread_t thread;
    assert(!pthread_create(&thread, NULL, bridge, NULL));
    settle();
    test_show(&one, &two);
    test();
    return 0;
}
