#!/usr/bin/env python3
"""Write crates/cranos-runtime/src/keyboard_layouts.txt from the keyboard data of a Linux computer.

libxkbcommon compiles each layout. The script asks it for the character of every typing key.
Run it on a computer with libxkbcommon and xkeyboard-config:

    python3 scripts/make_keyboard_layouts.py > crates/cranos-runtime/src/keyboard_layouts.txt
"""
import ctypes
import re
import sys
import unicodedata
from pathlib import Path

# Name in xkb, variant, short name for the menu bar, name for a person.
LAYOUTS = [
    ("us", "", "US", "English (US)"),
    ("gb", "", "UK", "English (UK)"),
    ("de", "", "DE", "German"),
    ("fr", "", "FR", "French"),
    ("es", "", "ES", "Spanish"),
    ("pl", "", "PL", "Polish"),
    ("ru", "", "RU", "Russian"),
    ("ua", "", "UA", "Ukrainian"),
]

# USB usage of each typing key and its evdev code.
KEYS = dict(zip(range(0x04, 0x1E), [
    30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44]))
KEYS.update(zip(range(0x1E, 0x28), range(2, 12)))
KEYS.update({0x2C: 57, 0x2D: 12, 0x2E: 13, 0x2F: 26, 0x30: 27, 0x31: 43, 0x33: 39, 0x34: 40, 0x35: 41,
             0x36: 51, 0x37: 52, 0x38: 53, 0x64: 86})

# Dead keys of xkb as combining marks, with the character that the mark gives alone.
DEAD = {
    0xFE50: ("\u0300", "`"), 0xFE51: ("\u0301", "\u00b4"), 0xFE52: ("\u0302", "^"), 0xFE53: ("\u0303", "~"),
    0xFE54: ("\u0304", "\u00af"), 0xFE55: ("\u0306", "\u02d8"), 0xFE56: ("\u0307", "\u02d9"),
    0xFE57: ("\u0308", "\u00a8"), 0xFE58: ("\u030a", "\u02da"), 0xFE59: ("\u030b", "\u02dd"),
    0xFE5A: ("\u030c", "\u02c7"), 0xFE5B: ("\u0327", "\u00b8"), 0xFE5C: ("\u0328", "\u02db"),
    0xFE60: ("\u0323", "."), 0xFE61: ("\u0309", "?"), 0xFE62: ("\u031b", "'"), 0xFE63: ("\u0335", "/"),
}
# Unicode has no composition for a letter with a stroke.
STROKE = {"d": "đ", "D": "Đ", "h": "ħ", "H": "Ħ", "l": "ł", "L": "Ł", "o": "ø", "O": "Ø", "t": "ŧ", "T": "Ŧ"}

ALT_GR = 0xFE03
RIGHT_ALT = 100
SHIFT, LEVEL3 = b"Shift", b"LevelThree"


class Names(ctypes.Structure):
    _fields_ = [(name, ctypes.c_char_p) for name in ("rules", "model", "layout", "variant", "options")]


def library():
    xkb = ctypes.CDLL("libxkbcommon.so.0")
    for name, result, args in (
        ("xkb_context_new", ctypes.c_void_p, [ctypes.c_int]),
        ("xkb_keymap_new_from_names", ctypes.c_void_p, [ctypes.c_void_p, ctypes.POINTER(Names), ctypes.c_int]),
        ("xkb_state_new", ctypes.c_void_p, [ctypes.c_void_p]),
        ("xkb_keymap_mod_get_index", ctypes.c_uint32, [ctypes.c_void_p, ctypes.c_char_p]),
        ("xkb_state_update_mask", ctypes.c_int, [ctypes.c_void_p] + [ctypes.c_uint32] * 6),
        ("xkb_state_key_get_one_sym", ctypes.c_uint32, [ctypes.c_void_p, ctypes.c_uint32]),
        ("xkb_state_key_get_utf32", ctypes.c_uint32, [ctypes.c_void_p, ctypes.c_uint32]),
    ):
        call = getattr(xkb, name)
        call.restype, call.argtypes = result, args
    return xkb


def token(sym, char):
    if sym in DEAD:
        return f"+{ord(DEAD[sym][0]):04x}"
    if char < 0x20 or 0x7F <= char < 0xA0:
        return "no"
    text = chr(char)
    if text.isspace() or not text.isprintable():
        return f"u{char:04x}"
    return text


def level3_mask(xkb, keymap):
    """Bit of the real modifier behind LevelThree. Every layout of xkeyboard-config uses Mod5."""
    return 1 << xkb.xkb_keymap_mod_get_index(keymap, b"Mod5")


def main():
    xkb = library()
    context = xkb.xkb_context_new(0)
    assert context, "no xkb context"
    out, letters, marks = [], set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"), set()
    for layout, variant, short, title in LAYOUTS:
        names = Names(b"evdev", b"pc105", layout.encode(), variant.encode(), b"")
        keymap = xkb.xkb_keymap_new_from_names(context, ctypes.byref(names), 0)
        assert keymap, f"xkb has no layout {layout}"
        state = xkb.xkb_state_new(keymap)
        shift = 1 << xkb.xkb_keymap_mod_get_index(keymap, SHIFT)
        caps = 1 << xkb.xkb_keymap_mod_get_index(keymap, b"Lock")
        level3 = level3_mask(xkb, keymap)
        alt_gr = xkb.xkb_state_key_get_one_sym(state, RIGHT_ALT + 8) == ALT_GR
        out.append(f"layout {layout} {short} {'altgr' if alt_gr else 'alt'} {title}")
        for usage, code in sorted(KEYS.items()):
            row = []
            held = (0, 0), (shift, 0), (level3, 0), (level3 | shift, 0), (level3, caps), (level3 | shift, caps)
            for mods, locked in held:
                xkb.xkb_state_update_mask(state, mods, 0, locked, 0, 0, 0)
                sym = xkb.xkb_state_key_get_one_sym(state, code + 8)
                row.append(token(sym, xkb.xkb_state_key_get_utf32(state, code + 8)))
                letters.update(row[-1] if len(row[-1]) == 1 and row[-1].isalpha() else "")
                marks.update([sym] if sym in DEAD else [])
            if row[4:] == row[2:4]:
                row = row[:4]
            if row[2:4] == row[:2]:
                row = row[:2]
            out.append(f"{usage:02x} {' '.join(row)}")
        xkb.xkb_state_update_mask(state, 0, 0, 0, 0, 0, 0)
    dead = []
    for sym in sorted(marks):
        mark, alone = DEAD[sym]
        pairs = []
        for letter in sorted(letters):
            joined = STROKE.get(letter, "") if sym == 0xFE63 else unicodedata.normalize("NFC", letter + mark)
            if len(joined) == 1:
                pairs.append(letter + joined)
        dead.append(f"dead {ord(mark):04x} {alone} {' '.join(pairs)}")
    version = "unknown"
    for name in ("/usr/share/pkgconfig/xkeyboard-config.pc", "/usr/share/pkgconfig/xkeyboard-config-2.pc"):
        found = re.search(r"^Version: *(\S+)", Path(name).read_text(), re.M) if Path(name).exists() else None
        version = found[1] if found else version
    print(f"# xkeyboard-config {version}. scripts/make_keyboard_layouts.py writes this file.")
    print("# A row has the USB usage of a key and its characters: plain, Shift, AltGr, AltGr with Shift.")
    print("# Two more follow when Caps Lock changes the characters of AltGr.")
    print("\n".join(dead + out))


if __name__ == "__main__":
    sys.exit(main())
