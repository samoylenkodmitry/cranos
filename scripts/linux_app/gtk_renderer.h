/* The renderer of GTK 4 in a container without a graphics card. */
#ifndef CRANOS_GTK_RENDERER_H
#define CRANOS_GTK_RENDERER_H

#include <stdlib.h>

/* GTK 4 looks for Vulkan and OpenGL at its start. Without a card it finds the drivers of Mesa that draw with the
 * processor. They start slowly and need more work for each picture than the own renderer of GTK for the processor.
 * A value of the image or the program stays. An OpenGL area of a program works with each renderer. */
static inline void draw_gtk_without_opengl(void) { setenv("GSK_RENDERER", "cairo", 0); }

#endif
