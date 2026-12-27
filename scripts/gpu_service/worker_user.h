/* Each worker of the service answers one program, so it gets a user of its own without rights. A program
 * that takes its worker over cannot read, stop or trace another worker or the service. */
#ifndef CRANOS_WORKER_USER_H
#define CRANOS_WORKER_USER_H

#include <grp.h>
#include <stdbool.h>
#include <stdint.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <unistd.h>

/* The compute worker, the child that asks the driver for its properties, the workers and the video encoders. */
#define COMPUTE_USER 998u
#define PROBE_USER 999u
#define WORKER_USER(number) (1000u + (number) % 30000u)
#define ENCODER_USER(number) (31000u + (number) % 20000u)
/* A worker with a folder for compiled shaders takes the user of this folder, see shader_store.h. */
#define STORE_USER(index) (51000u + (index))

/* Call it before PR_SET_PDEATHSIG, because the kernel forgets that signal here. A service without root (a
 * test on a desktop) keeps its user. */
static inline bool take_user(uint32_t id) {
    umask(077);
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return false;
    if (geteuid() != 0) return true;
    return setgroups(0, NULL) == 0 && setresgid(id, id, id) == 0 && setresuid(id, id, id) == 0;
}

#endif
