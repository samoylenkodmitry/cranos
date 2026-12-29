/* The X server starts before the image of a program is there. Most programs draw their letters without the server, and
 * the lists of the fonts cost a start 25 ms. So the server reads the font folders of the image at the first request
 * for a font. `build.py` leads these requests through this file. */
#ifdef HAVE_DIX_CONFIG_H
#include <dix-config.h>
#endif

#include <string.h>

#include "dix.h"
#include "dixfont.h"
#include "globals.h"

/* The folders of the X server of Arch Linux. The server skips a missing one and adds its own fonts. */
#define FONTS "/usr/share/fonts/"
#define FOLDERS FONTS "misc," FONTS "TTF," FONTS "OTF," FONTS "Type1," FONTS "100dpi," FONTS "75dpi"

int __real_OpenFont(ClientPtr, XID, Mask, unsigned, const char *);
int __real_ListFonts(ClientPtr, unsigned char *, unsigned, unsigned);
int __real_StartListFontsWithInfo(ClientPtr, int, unsigned char *, int);
int __real_GetFontPath(ClientPtr, int *, int *, unsigned char **);
int __real_SetFontPath(ClientPtr, int, unsigned char *);

static void
use_folders(Bool now)
{
    static Bool used;

    if (used)
        return;
    used = TRUE;
    /* A program can go back to this path (`xset fp default`). */
    defaultFontPath = FOLDERS;
    if (now)
        (void) SetDefaultFontPath(defaultFontPath);
}

int
__wrap_OpenFont(ClientPtr client, XID id, Mask flags, unsigned length, const char *name)
{
    /* The server has the usual font of the pointers inside. */
    if (client != serverClient && (length != strlen("cursor") || strncasecmp(name, "cursor", length)))
        use_folders(TRUE);
    return __real_OpenFont(client, id, flags, length, name);
}

int
__wrap_ListFonts(ClientPtr client, unsigned char *pattern, unsigned length, unsigned most)
{
    use_folders(TRUE);
    return __real_ListFonts(client, pattern, length, most);
}

int
__wrap_StartListFontsWithInfo(ClientPtr client, int length, unsigned char *pattern, int most)
{
    use_folders(TRUE);
    return __real_StartListFontsWithInfo(client, length, pattern, most);
}

int
__wrap_GetFontPath(ClientPtr client, int *count, int *length, unsigned char **result)
{
    use_folders(TRUE);
    return __real_GetFontPath(client, count, length, result);
}

int
__wrap_SetFontPath(ClientPtr client, int count, unsigned char *paths)
{
    use_folders(FALSE);
    return __real_SetFontPath(client, count, paths);
}
