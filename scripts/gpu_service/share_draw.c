/* A program that draws without a screen through OpenGL ES, until somebody ends it. After SIGUSR1 it prints the
 * frame times since the last SIGUSR1.
 *   share_draw FPS DRAWS WORK    FPS 0: the next frame starts at once. WORK: loops of the shader for a pixel. */
#define _GNU_SOURCE
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static int up(const void *a, const void *b) { return (*(float *)a > *(float *)b) - (*(float *)a < *(float *)b); }
static GLuint shader(GLenum kind, const char *text) {
    GLuint s = glCreateShader(kind);
    glShaderSource(s, 1, &text, NULL);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[500]; glGetShaderInfoLog(s, 500, NULL, log); fprintf(stderr, "%s\n", log); exit(1); }
    return s;
}

static volatile sig_atomic_t asked;
static void on_ask(int number) { (void)number; asked = 1; }

int main(int count, char **argument) {
    if (count != 4) return 2;
    double fps = atof(argument[1]);
    int draws = atoi(argument[2]), work = atoi(argument[3]);
    sigaction(SIGUSR1, &(struct sigaction){.sa_handler = on_ask}, NULL);
    setvbuf(stdout, NULL, _IOLBF, 0);
    PFNEGLQUERYDEVICESEXTPROC devices = (void *)eglGetProcAddress("eglQueryDevicesEXT");
    PFNEGLGETPLATFORMDISPLAYEXTPROC platform = (void *)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDeviceEXT list[8];
    EGLint n = 0;
    if (!devices || !devices(8, list, &n)) return 1;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext context = EGL_NO_CONTEXT;
    for (int i = 0; i < n; i++) {
        display = platform(EGL_PLATFORM_DEVICE_EXT, list[i], NULL);
        if (!eglInitialize(display, NULL, NULL)) continue;
        eglBindAPI(EGL_OPENGL_ES_API);
        EGLConfig config;
        EGLint found, want[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
        if (!eglChooseConfig(display, want, &config, 1, &found) || !found) continue;
        context = eglCreateContext(display, config, EGL_NO_CONTEXT, (EGLint[]){EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE});
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context)) continue;
        if (strstr((const char *)glGetString(GL_RENDERER), "NVIDIA")) break;
        context = EGL_NO_CONTEXT;
    }
    if (!context) { fprintf(stderr, "no NVIDIA card\n"); return 1; }
    GLuint texture, target;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1920, 1080);
    glGenFramebuffers(1, &target);
    glBindFramebuffer(GL_FRAMEBUFFER, target);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, texture, 0);
    glViewport(0, 0, 1920, 1080);
    GLuint p = glCreateProgram();
    glAttachShader(p, shader(GL_VERTEX_SHADER, "#version 300 es\nout vec2 at;void main(){vec2 v=vec2(gl_VertexID%2*4-1,"
        "gl_VertexID/2*4-1);at=v;gl_Position=vec4(v,0,1);}"));
    glAttachShader(p, shader(GL_FRAGMENT_SHADER, "#version 300 es\nprecision highp float;in vec2 at;uniform int work;"
        "uniform float frame;out vec4 color;void main(){vec2 z=at+frame*.001;for(int i=0;i<work;i++)"
        "z=sin(z*1.7+z.yx);color=vec4(z,.5,.1);}"));
    glLinkProgram(p);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "work"), work);
    GLint frame_at = glGetUniformLocation(p, "frame");
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    static float times[100000];
    double since = now(), next = since;
    int frame = 0, frames = 0, late = 0;
    while (!glGetError()) {
        if (fps > 0) {
            next += 1 / fps;
            double rest = next - now();
            if (rest > 0) nanosleep(&(struct timespec){0, rest * 1e9}, NULL);
            else next = now();
        }
        double start = now();
        glUniform1f(frame_at, frame++);
        for (int i = 0; i < draws; i++) glDrawArrays(GL_TRIANGLES, 0, 3);
        GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        GLenum result = glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, 3000000000);
        glDeleteSync(fence);
        double end = now();
        if (result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED) {
            printf("draw: a frame does not end\n");
            return 1;
        }
        if (frames < 100000) times[frames++] = (end - start) * 1e3;
        late += fps > 0 && end - start > 1 / fps;
        if (asked) {
            asked = 0;
            qsort(times, frames, sizeof *times, up);
            printf("draw: %.0f frames per second, %.2f / %.2f / %.2f ms, late %d\n", frames / (end - since),
                   times[frames / 2], times[frames * 99 / 100], times[frames - 1], late);
            since = end;
            frames = late = 0;
        }
    }
    printf("draw: the card is lost\n");
    return 1;
}
