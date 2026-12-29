/* The GLX part of the X server in the common Linux (`build.py`). It takes the place of `glxdriswrast.c`.
 *
 * The usual file loads a driver of Mesa. Since 2024 this driver gives only a list of picture formats, because the
 * programs draw with their own drivers. The list here is the one of `dril_target.c` in Mesa 26.3. So this server
 * opens no driver, and it can start before the image of a program is there. */
#ifdef HAVE_DIX_CONFIG_H
#include <dix-config.h>
#endif

#include <stdlib.h>
#include <string.h>
#include <GL/gl.h>
#include <GL/glxtokens.h>

#include "scrnintstr.h"
#include "globals.h"
#include "extinit.h"
#include "glxserver.h"
#include "glxutil.h"
#include "extension_string.h"

/* The bits of red, green, blue and alpha. `swapped` puts red into the lowest bits. */
struct color {
    unsigned char red, green, blue, alpha, swapped;
};

/* The formats with blue in the lowest bits come first. The library of a program compares only the numbers of bits
 * and takes the first format. */
static const struct color colors[] = {
    {8, 8, 8, 8, 0}, {8, 8, 8, 0, 0}, {8, 8, 8, 8, 1}, {8, 8, 8, 0, 1},
    {10, 10, 10, 2, 0}, {10, 10, 10, 0, 0}, {10, 10, 10, 2, 1}, {10, 10, 10, 0, 1},
    {5, 6, 5, 0, 0}, {5, 5, 5, 1, 0}, {5, 5, 5, 0, 0}, {4, 4, 4, 4, 0}, {4, 4, 4, 0, 0},
    {5, 6, 5, 0, 1}, {5, 5, 5, 1, 1}, {5, 5, 5, 0, 1}, {4, 4, 4, 4, 1}, {4, 4, 4, 0, 1},
};

static const struct {
    unsigned char depth, stencil;
} depths[] = {{0, 8}, {24, 8}, {24, 0}, {16, 0}, {0, 0}};

static GLuint
mask(unsigned bits, unsigned shift)
{
    return ((1U << bits) - 1) << shift;
}

static Bool
server_has_depth(int depth)
{
    for (int i = 0; i < screenInfo.numPixmapFormats; i++)
        if (screenInfo.formats[i].depth == depth)
            return TRUE;
    return FALSE;
}

static __GLXconfig *
new_format(const struct color *color, int zs, Bool twice, int visual)
{
    __GLXconfig *format = calloc(1, sizeof(*format));
    unsigned first = color->swapped ? color->red : color->blue;

    if (!format)
        return NULL;
    format->doubleBufferMode = twice;
    format->redBits = color->red;
    format->greenBits = color->green;
    format->blueBits = color->blue;
    format->alphaBits = color->alpha;
    format->rgbBits = color->red + color->green + color->blue + color->alpha;
    format->redMask = mask(color->red, color->swapped ? 0 : first + color->green);
    format->greenMask = mask(color->green, first);
    format->blueMask = mask(color->blue, color->swapped ? first + color->green : 0);
    format->alphaMask = mask(color->alpha, color->red + color->green + color->blue);
    format->depthBits = depths[zs].depth;
    format->stencilBits = depths[zs].stencil;
    format->visualType = visual;
    format->visualRating = GLX_NONE;
    format->transparentPixel = GLX_NONE;
    format->transparentRed = format->transparentGreen = GLX_DONT_CARE;
    format->transparentBlue = format->transparentAlpha = GLX_DONT_CARE;
    format->renderType = GLX_RGBA_BIT;
    format->drawableType = GLX_WINDOW_BIT;
    if (server_has_depth(format->rgbBits))
        format->drawableType |= GLX_PIXMAP_BIT | GLX_PBUFFER_BIT;
    format->swapMethod = GLX_SWAP_UNDEFINED_OML;
    format->bindToTextureRgb = GL_TRUE;
    format->bindToTextureRgba = GL_TRUE;
    format->bindToTextureTargets = GLX_TEXTURE_1D_BIT_EXT | GLX_TEXTURE_2D_BIT_EXT | GLX_TEXTURE_RECTANGLE_BIT_EXT;
    format->yInverted = GL_TRUE;
    return format;
}

static Bool
add_formats(__GLXconfig ***end, int visual, Bool composite)
{
    for (size_t i = 0; i < ARRAY_SIZE(colors); i++) {
        const struct color *color = &colors[i];

        if (composite && (color->red != 8 || color->alpha != 8))
            continue;
        for (size_t zs = 0; zs < ARRAY_SIZE(depths); zs++) {
            for (int twice = 0; twice < 2; twice++) {
                __GLXconfig *format = new_format(color, zs, twice, visual);

                if (!format)
                    return FALSE;
#ifdef COMPOSITE
                format->duplicatedForComp = composite;
#endif
                **end = format;
                *end = &format->next;
            }
        }
    }
    return TRUE;
}

static void
destroy_drawable(__GLXdrawable *drawable)
{
    __glXDrawableRelease(drawable);
    free(drawable);
}

/* Only the server can draw through these two, and it never does. */
static GLboolean
swap_buffers(ClientPtr client, __GLXdrawable *drawable)
{
    return GL_FALSE;
}

static void
copy_sub_buffer(__GLXdrawable *drawable, int x, int y, int w, int h)
{
}

static __GLXdrawable *
create_drawable(ClientPtr client, __GLXscreen *screen, DrawablePtr draw, XID draw_id, int type, XID glx_id,
                __GLXconfig *format)
{
    __GLXdrawable *drawable = calloc(1, sizeof(*drawable));

    if (!drawable)
        return NULL;
    if (!__glXDrawableInit(drawable, screen, draw, type, glx_id, format)) {
        free(drawable);
        return NULL;
    }
    drawable->destroy = destroy_drawable;
    drawable->swapBuffers = swap_buffers;
    drawable->copySubBuffer = copy_sub_buffer;
    return drawable;
}

/* A program that lets the server draw gets an error, as from the driver of Mesa. */
static __GLXcontext *
create_context(__GLXscreen *screen, __GLXconfig *format, __GLXcontext *shared, unsigned count,
               const uint32_t *attributes, int *error)
{
    if (error)
        *error = BadAlloc;
    return NULL;
}

static void
destroy_screen(__GLXscreen *screen)
{
    __glXScreenDestroy(screen);
    free(screen);
}

static __GLXscreen *
probe(ScreenPtr pScreen)
{
    static const char *const names[] = {
        "GLX_MESA_copy_sub_buffer", "GLX_EXT_no_config_context", "GLX_ARB_create_context",
        "GLX_ARB_create_context_no_error", "GLX_ARB_create_context_profile", "GLX_EXT_create_context_es_profile",
        "GLX_EXT_create_context_es2_profile", "GLX_EXT_framebuffer_sRGB", "GLX_ARB_fbconfig_float",
        "GLX_EXT_fbconfig_packed_float", "GLX_EXT_texture_from_pixmap", "GLX_ARB_context_flush_control",
    };
    __GLXscreen *screen = calloc(1, sizeof(*screen));
    __GLXconfig **end;

    if (!screen)
        return NULL;
    end = &screen->fbconfigs;
    if (!add_formats(&end, GLX_TRUE_COLOR, FALSE) || !add_formats(&end, GLX_DIRECT_COLOR, FALSE)
#ifdef COMPOSITE
        || (!noCompositeExtension && !add_formats(&end, GLX_TRUE_COLOR, TRUE))
#endif
        ) {
        while (screen->fbconfigs) {
            __GLXconfig *format = screen->fbconfigs;

            screen->fbconfigs = format->next;
            free(format);
        }
        free(screen);
        return NULL;
    }
    screen->destroy = destroy_screen;
    screen->createContext = create_context;
    screen->createDrawable = create_drawable;
    screen->pScreen = pScreen;
    __glXInitExtensionEnableBits(screen->glx_enable_bits);
    for (size_t i = 0; i < ARRAY_SIZE(names); i++)
        __glXEnableExtension(screen->glx_enable_bits, names[i]);
    screen->glvnd = strdup("mesa");
    __glXScreenInit(screen, pScreen);
    return screen;
}

__GLXprovider __glXDRISWRastProvider = {probe, "CRANOS", NULL};
