# I2C touchpad

The kernel binds a Synaptics 06cb:cd64 precision touchpad on the AMD DesignWare I2CD controller. The firmware resource check accepts one known configuration. It checks the serial bus resource and active-low GPIO signal before any I2C transfer. The probe leaves other controllers alone. This initial driver uses the firmware clock settings.

The controller reads the device descriptor and checks its product ID. It powers up the device and waits for a reset acknowledgment. It selects precision mode using feature report 4. The boot log records the input report length. The input loop reads a report only when the interrupt pin is low. Repeated invalid reports stop the driver and release the buttons.

The decoder tracks contact IDs. A finger replacement resets the reference point. One finger moves the pointer. A short stationary tap generates a primary click. Two fingers move the wheel. The driver also accepts the relative mouse report in compatibility mode.

## Hardware check

A successful boot reports `[i2c-hid] Synaptics precision touchpad ready`. The first valid input emits `[i2c-hid] received pointer report`. The logs omit positions and gesture contents.

1. Move the cursor with one finger. Lift the finger and start on the other side of the pad. Check that the cursor stays in place until movement resumes.
2. Tap a launcher button. Open a scrollable page in a Linux guest. Scroll down and back with two fingers.
3. Lift one finger first. Check for a cursor jump or an accidental click. Close the guest and verify pointer control on the desktop.

The unit tests feed synthetic reports into the decoder. A probe acknowledgment confirms communication with the hardware. Physical gestures require a separate check.
