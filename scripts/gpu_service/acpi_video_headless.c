// SPDX-License-Identifier: GPL-2.0
#include <linux/module.h>
#include <acpi/video.h>

enum acpi_backlight_type __acpi_video_get_backlight_type(bool native,
							 bool *auto_detect)
{
	(void)native;
	if (auto_detect)
		*auto_detect = false;
	return acpi_backlight_none;
}
EXPORT_SYMBOL(__acpi_video_get_backlight_type);

void acpi_video_register_backlight(void)
{
}
EXPORT_SYMBOL(acpi_video_register_backlight);

MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("Headless ACPI video backlight stub for acpi=off GPU-service VM");
