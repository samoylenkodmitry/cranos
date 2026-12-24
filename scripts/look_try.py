"""Scratch: the host test with a real portal, then the guest test."""
import subprocess
import sys
subprocess.run("sudo apt-get update -qq; sudo apt-get install -y -qq libglib2.0-dev libglib2.0-bin dbus-daemon xdg-desktop-portal xdg-desktop-portal-gtk >/dev/null; dpkg -l xdg-desktop-portal | tail -1; dpkg -L xdg-desktop-portal | grep portal$", shell=True)
subprocess.run([sys.executable, "-B", "scripts/linux_app/test_cranos_look.py"])
subprocess.run("sudo sysctl -q kernel.apparmor_restrict_unprivileged_userns=0; cc -O2 -Wall -Wextra -Werror scripts/linux_app/test_guest_tools.c -o /tmp/tgt && /tmp/tgt", shell=True)
sys.exit(subprocess.run([sys.executable, "-B", "scripts/test_program_look_boot.py", *sys.argv[1:]]).returncode)
