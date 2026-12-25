/*
 * Host unit tests for scripts/linux_app/vfs_ro.c (compiled on macOS & Linux).
 * Verifies FUSE 7.x handshake, directory pagination, multi-chunk reads (>3840 B),
 * read-only enforcement (-EROFS), secret rejection (-EACCES), and inode eviction.
 */
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CRANOS_VFS_RO_TEST_LIB 1

static uint64_t mock_vfs_call(unsigned char *page, size_t len);
#define CRANOS_VFS_RO_CALL mock_vfs_call

#include "vfs_ro.c"

static unsigned char g_big_file[VFS_MAX_READ_REPLY];
static size_t g_big_len = 200000;
/* The desktop cannot read the file at this place. */
static uint64_t g_fault_at = UINT64_MAX;
static int g_call_count = 0;

static void write_mock_reply_v2(unsigned char *page, uint32_t magic, uint16_t op,
                                int16_t status, uint64_t arg0, uint32_t arg1,
                                uint32_t aux0, uint32_t aux1,
                                const unsigned char *payload, size_t plen) {
    put_le32(page + 0, magic);
    put_le16(page + 4, op);
    put_le16(page + 6, (uint16_t)status);
    put_le64(page + 8, arg0);
    put_le32(page + 16, arg1);
    put_le32(page + 20, (uint32_t)plen);
    put_le32(page + 24, aux0);
    put_le32(page + 28, aux1);
    if (plen > 0) {
        memcpy(page + VFS_HEADER_BYTES, payload, plen);
    }
}

static void write_mock_reply(unsigned char *page, uint16_t op, int16_t status,
                             uint64_t arg0, uint32_t arg1,
                             const unsigned char *payload, size_t plen) {
    write_mock_reply_v2(page, VFS_MAGIC, op, status, arg0, arg1, 0, 0, payload, plen);
}

static unsigned char g_rw_file[4096];
static size_t g_rw_file_len = 0;
static int g_rw_created = 0;
static int g_rw_renamed = 0;
static int g_rw_mkdir_ok = 0;
static int g_rw_unlinked = 0;
static int g_flushes = 0;
static int16_t g_flush_status = 0;

static size_t append_wire_dirent(unsigned char *dst, int is_dir, uint64_t size,
                                 const char *name) {
    size_t nlen = strlen(name);
    dst[0] = (unsigned char)(is_dir ? 1 : 0);
    dst[1] = 0;
    put_le16(dst + 2, (uint16_t)nlen);
    put_le64(dst + 4, size);
    memcpy(dst + 12, name, nlen);
    return 12 + nlen;
}

static uint64_t mock_vfs_call(unsigned char *page, size_t len) {
    assert(len >= VFS_BUF_BYTES && len <= VFS_BULK_BUF_BYTES && (len & 4095u) == 0);
    assert(((uintptr_t)page & 4095u) == 0);
    uint32_t magic = get_le32(page + 0);
    assert(magic == VFS_MAGIC || magic == VFS2_MAGIC);
    g_call_count++;

    uint16_t op = get_le16(page + 4);
    uint64_t arg0 = get_le64(page + 8);
    uint32_t arg1 = get_le32(page + 16);
    uint32_t plen = get_le32(page + 20);
    uint32_t aux0 = get_le32(page + 24);
    assert(plen > 0 && plen <= len - VFS_HEADER_BYTES);

    if (magic == VFS2_MAGIC) {
        if (op == VFS_OP_STAT) {
            char path[VFS_MAX_PATH + 1];
            assert(plen <= VFS_MAX_PATH);
            memcpy(path, page + VFS_HEADER_BYTES, plen);
            path[plen] = '\0';
            if (strcmp(path, "/home") == 0 || strcmp(path, "/grants") == 0 ||
                strcmp(path, "/grants/1") == 0) {
                write_mock_reply_v2(page, magic, op, 0, 0,
                                    VFS_FLAG_IS_DIR | VFS_FLAG_WRITABLE,
                                    (uint32_t)(S_IFDIR | 0755), 1700000000u, NULL, 0);
                return 0;
            }
            if (strcmp(path, "/home/note.txt") == 0 && g_rw_created && !g_rw_renamed) {
                write_mock_reply_v2(page, magic, op, 0, g_rw_file_len, VFS_FLAG_WRITABLE,
                                    (uint32_t)(S_IFREG | 0644), 1700000001u, NULL, 0);
                return 0;
            }
            if (strcmp(path, "/home/note2.txt") == 0 && g_rw_renamed && !g_rw_unlinked) {
                write_mock_reply_v2(page, magic, op, 0, g_rw_file_len, VFS_FLAG_WRITABLE,
                                    (uint32_t)(S_IFREG | 0644), 1700000002u, NULL, 0);
                return 0;
            }
            write_mock_reply_v2(page, magic, op, -ENOENT, 0, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_FSYNC) {
            g_flushes++;
            write_mock_reply_v2(page, magic, op, g_flush_status, 0, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_CREATE) {
            g_rw_created = 1;
            g_rw_file_len = 0;
            write_mock_reply_v2(page, magic, op, 0, 0, VFS_FLAG_WRITABLE,
                                (uint32_t)(S_IFREG | 0644), 1700000001u, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_WRITE) {
            assert(aux0 > 0 && aux0 <= plen);
            size_t dlen = plen - aux0;
            assert(arg0 + dlen <= sizeof(g_rw_file));
            memcpy(g_rw_file + arg0, page + VFS_HEADER_BYTES + aux0, dlen);
            if (arg0 + dlen > g_rw_file_len) {
                g_rw_file_len = (size_t)(arg0 + dlen);
            }
            write_mock_reply_v2(page, magic, op, 0, dlen, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_TRUNCATE) {
            if (arg0 < g_rw_file_len) g_rw_file_len = (size_t)arg0;
            write_mock_reply_v2(page, magic, op, 0, 0, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_MKDIR) {
            g_rw_mkdir_ok = 1;
            write_mock_reply_v2(page, magic, op, 0, 0, VFS_FLAG_IS_DIR | VFS_FLAG_WRITABLE,
                                (uint32_t)(S_IFDIR | 0755), 1700000001u, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_RENAME) {
            g_rw_renamed = 1;
            write_mock_reply_v2(page, magic, op, 0, 0, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_UNLINK) {
            g_rw_unlinked = 1;
            write_mock_reply_v2(page, magic, op, 0, 0, 0, 0, 0, NULL, 0);
            return 0;
        }
        if (op == VFS_OP_STATFS) {
            unsigned char sb[48];
            put_le64(sb + 0, 1000000u);
            put_le64(sb + 8, 500000u);
            put_le64(sb + 16, 450000u);
            put_le64(sb + 24, 200000u);
            put_le64(sb + 32, 190000u);
            put_le64(sb + 40, 4096u);
            write_mock_reply_v2(page, magic, op, 0, 0, 0, 0, 0, sb, 48u);
            return 0;
        }
        write_mock_reply_v2(page, magic, op, -ENOSYS, 0, 0, 0, 0, NULL, 0);
        return 0;
    }

    assert(plen <= VFS_MAX_PATH);

    char path[VFS_MAX_PATH + 1];
    memcpy(path, page + VFS_HEADER_BYTES, plen);
    path[plen] = '\0';

    if (strcmp(path, "/esp0/WIFI.DAT") == 0) {
        write_mock_reply(page, op, -EACCES, 0, 0, NULL, 0);
        return 0;
    }

    if (op == VFS_OP_STAT) {
        if (strcmp(path, "/") == 0 || strcmp(path, "/vol0") == 0 ||
            strcmp(path, "/esp0") == 0) {
            write_mock_reply(page, op, 0, 0, VFS_FLAG_IS_DIR, NULL, 0);
        } else if (strcmp(path, "/vol0/big.bin") == 0) {
            write_mock_reply(page, op, 0, g_big_len, 0, NULL, 0);
        } else {
            write_mock_reply(page, op, -ENOENT, 0, 0, NULL, 0);
        }
        return 0;
    }

    if (op == VFS_OP_READDIR) {
        unsigned char buf[256];
        if (strcmp(path, "/") == 0) {
            if (arg0 == 0) {
                size_t n = append_wire_dirent(buf, 1, 0, "vol0");
                write_mock_reply(page, op, 0, 0, 1, buf, n);
            } else if (arg0 == 1) {
                size_t n = append_wire_dirent(buf, 1, 0, "esp0");
                write_mock_reply(page, op, 0, 0, 0, buf, n);
            } else {
                write_mock_reply(page, op, 0, 0, 0, NULL, 0);
            }
            return 0;
        }
        write_mock_reply(page, op, -ENOENT, 0, 0, NULL, 0);
        return 0;
    }

    if (op == VFS_OP_READ) {
        if (strcmp(path, "/vol0/big.bin") == 0) {
            if (g_fault_at >= arg0 && g_fault_at < arg0 + arg1) {
                write_mock_reply(page, op, -EIO, 0, 0, NULL, 0);
                return 0;
            }
            if (arg0 >= g_big_len) {
                write_mock_reply(page, op, 0, 0, 0, NULL, 0);
                return 0;
            }
            size_t avail = g_big_len - (size_t)arg0;
            size_t take = avail < arg1 ? avail : arg1;
            size_t max_pay = len - VFS_HEADER_BYTES;
            if (take > max_pay) {
                take = max_pay;
            }
            write_mock_reply(page, op, 0, take, 0, g_big_file + arg0, take);
            return 0;
        }
        write_mock_reply(page, op, -ENOENT, 0, 0, NULL, 0);
        return 0;
    }

    write_mock_reply(page, op, -EROFS, 0, 0, NULL, 0);
    return 0;
}

static size_t send_msg(VfsState *st, uint32_t opcode, uint64_t unique,
                       uint64_t nodeid, const void *body, size_t body_len,
                       uint8_t *resp, size_t resp_cap) {
    uint8_t req[1024];
    struct fuse_in_header hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.len = (uint32_t)(sizeof(hdr) + body_len);
    hdr.opcode = opcode;
    hdr.unique = unique;
    hdr.nodeid = nodeid;
    memcpy(req, &hdr, sizeof(hdr));
    if (body_len > 0) {
        memcpy(req + sizeof(hdr), body, body_len);
    }
    size_t resp_len = 0;
    vfs_handle_fuse_msg(st, req, hdr.len, resp, resp_cap, &resp_len);
    return resp_len;
}

static int error_of(const uint8_t *resp) {
    struct fuse_out_header out;
    memcpy(&out, resp, sizeof(out));
    return out.error;
}

static uint64_t create_in(VfsState *st, const char *const *folders, const char *name) {
    static uint8_t resp[4096];
    struct fuse_entry_out ent;
    uint64_t at = FUSE_ROOT_ID;
    for (; *folders; ++folders) {
        send_msg(st, FUSE_LOOKUP, 1, at, *folders, strlen(*folders) + 1, resp, sizeof(resp));
        assert(error_of(resp) == 0);
        memcpy(&ent, resp + sizeof(struct fuse_out_header), sizeof(ent));
        at = ent.nodeid;
    }
    uint8_t body[sizeof(struct fuse_create_in) + 64];
    struct fuse_create_in cr = {O_WRONLY, 0600, 0, 0};
    memcpy(body, &cr, sizeof(cr));
    memcpy(body + sizeof(cr), name, strlen(name) + 1);
    send_msg(st, FUSE_CREATE, 1, at, body, sizeof(cr) + strlen(name) + 1, resp, sizeof(resp));
    assert(error_of(resp) == 0);
    memcpy(&ent, resp + sizeof(struct fuse_out_header), sizeof(ent));
    return ent.nodeid;
}

/* The flags of an open file. The kernel asks the bridge at a close only without FOPEN_NOFLUSH. */
static uint32_t flags_of_open(VfsState *st, uint64_t node) {
    static uint8_t resp[4096];
    uint8_t release[24] = {0};
    struct fuse_open_in open = {.flags = O_RDWR};
    struct fuse_open_out out;
    send_msg(st, FUSE_OPEN, 1, node, &open, sizeof(open), resp, sizeof(resp));
    assert(error_of(resp) == 0);
    memcpy(&out, resp + sizeof(struct fuse_out_header), sizeof(out));
    send_msg(st, FUSE_RELEASE, 1, node, release, sizeof(release), resp, sizeof(resp));
    return out.open_flags;
}

/* A program that saves a document learns at the close if the disk took it. */
static void test_close_flushes_a_document(void) {
    static uint8_t resp[4096];
    uint8_t release[24] = {0};
    VfsState st;
    assert(vfs_state_init(&st, 0) == 0);
    st.rw_enabled = 1;

    const char *grant[] = {"grants", "1", NULL}, *home[] = {"home", NULL};
    uint64_t document = create_in(&st, grant, "letter.txt");
    /* A shell closes a copy of the descriptor before the command writes. The old text must stay. */
    send_msg(&st, FUSE_FLUSH, 2, document, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 0);
    uint8_t text[sizeof(struct fuse_write_in) + 4] = {0};
    struct fuse_write_in wr = {.size = 4};
    memcpy(text, &wr, sizeof(wr));
    memcpy(text + sizeof(wr), "text", 4);
    send_msg(&st, FUSE_WRITE, 2, document, text, sizeof(text), resp, sizeof(resp));
    assert(error_of(resp) == 0);
    g_flush_status = -ENOSPC;
    send_msg(&st, FUSE_FLUSH, 2, document, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == -ENOSPC && g_flushes == 1);
    g_flush_status = 0;
    send_msg(&st, FUSE_RELEASE, 3, document, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 2);
    /* A close without a change has nothing to flush. */
    send_msg(&st, FUSE_FLUSH, 4, document, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 2);
    struct fuse_setattr_in cut = {.valid = FATTR_SIZE};
    send_msg(&st, FUSE_SETATTR, 5, document, &cut, sizeof(cut), resp, sizeof(resp));
    send_msg(&st, FUSE_FLUSH, 6, document, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 3);
    /* An empty new document reaches the disk with its last close. */
    uint64_t empty = create_in(&st, grant, "empty.txt");
    send_msg(&st, FUSE_RELEASE, 7, empty, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 4);
    /* A home stays fast. Its programs ask for a flush when they need one. */
    uint64_t other = create_in(&st, home, "cache.bin");
    send_msg(&st, FUSE_FLUSH, 7, other, release, sizeof(release), resp, sizeof(resp));
    assert(error_of(resp) == 0 && g_flushes == 4);
    assert(flags_of_open(&st, other) == FOPEN_NOFLUSH && flags_of_open(&st, document) == 0);

    vfs_state_free(&st);
    g_rw_created = 0;
    g_rw_file_len = 0;
}

/* A home can have many files, and each request looks for its node. */
static void check_node_table(void) {
    enum { FILES = 20000 };
    VfsState st;
    char path[64], other[64];
    assert(vfs_state_init(&st, 0) == 0);
    uint64_t folder = inode_intern(&st, FUSE_ROOT_ID, "/home/a", 1, 0)->ino, first = 0;
    for (int i = 0; i < FILES; i++) {
        snprintf(path, sizeof(path), "/home/a/%d", i);
        const VfsInode *node = inode_intern(&st, folder, path, 0, (uint64_t)i);
        assert(node && strcmp(node->path, path) == 0);
        if (i == 0) first = node->ino;
        assert(node->ino == first + (uint64_t)i);
    }
    size_t longest = 0;
    for (size_t bucket = 0; bucket < st.cap; bucket++) {
        size_t length = 0;
        for (uint32_t at = st.by_path[bucket]; at != NO_NODE; at = st.nodes[at].path_next) length++;
        if (length > longest) longest = length;
    }
    assert(longest < 20);
    /* A move of the folder, then every second file goes. */
    inode_move_path(&st, "/home/a", "/home/moved");
    assert(!inode_find_by_path(&st, "/home/a/7") && inode_find_by_id(&st, folder));
    for (int i = 0; i < FILES; i += 2) {
        snprintf(path, sizeof(path), "/home/moved/%d", i);
        if (i % 4) inode_remove_path(&st, path);
        else inode_forget(&st, first + (uint64_t)i, 1);
    }
    for (int i = 0; i < FILES; i++) {
        snprintf(path, sizeof(path), "/home/moved/%d", i);
        const VfsInode *by_path = inode_find_by_path(&st, path), *by_ino = inode_find_by_id(&st, first + (uint64_t)i);
        assert(by_path == by_ino && (by_path != NULL) == (i % 2 == 1));
    }
    /* The free places come back before the table grows. */
    size_t cap = st.cap;
    for (int i = 0; i < FILES; i += 2) {
        snprintf(other, sizeof(other), "/home/b/%d", i);
        assert(inode_intern(&st, folder, other, 0, 0));
    }
    assert(st.cap == cap);
    vfs_state_free(&st);
}

int main(void) {
    test_close_flushes_a_document();
    for (size_t i = 0; i < sizeof(g_big_file); ++i) {
        g_big_file[i] = (unsigned char)((i * 37u + 13u) & 0xffu);
    }

    VfsState st;
    assert(vfs_state_init(&st, 0) == 0);
    static uint8_t resp[VFS_MAX_READ_REPLY + 4096];

    /* 1. FUSE_INIT negotiates 7.23. The guest gives the flags of its kernel. */
    struct fuse_init_in init_in;
    memset(&init_in, 0, sizeof(init_in));
    init_in.major = 7;
    init_in.minor = 38;
    init_in.max_readahead = 131072;
    init_in.flags = UINT32_MAX;
    size_t n = send_msg(&st, FUSE_INIT, 1, 0, &init_in, sizeof(init_in), resp,
                        sizeof(resp));
    assert(n == sizeof(struct fuse_out_header) + sizeof(struct fuse_init_out));
    struct fuse_out_header out_hdr;
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && out_hdr.unique == 1);
    struct fuse_init_out init_out;
    memcpy(&init_out, resp + sizeof(out_hdr), sizeof(init_out));
    assert(init_out.flags == (FUSE_MAX_PAGES | FUSE_BIG_WRITES));

    /* 2. Paginated FUSE_READDIR on "/" returns ".", "..", "vol0", "esp0". */
    struct fuse_read_in rd = {0};
    rd.fh = FUSE_ROOT_ID;
    rd.offset = 0;
    rd.size = 4096;
    n = send_msg(&st, FUSE_READDIR, 2, FUSE_ROOT_ID, &rd, sizeof(rd), resp,
                 sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    const uint8_t *p = resp + sizeof(out_hdr);
    size_t rem = n - sizeof(out_hdr);
    const char *expected[] = {".", "..", "vol0", "esp0"};
    size_t idx = 0;
    while (rem >= sizeof(struct fuse_dirent)) {
        struct fuse_dirent d;
        memcpy(&d, p, sizeof(d));
        size_t sz = (sizeof(d) + d.namelen + 7u) & ~7u;
        assert(idx < 4);
        assert(d.namelen == strlen(expected[idx]));
        assert(memcmp(p + sizeof(d), expected[idx], d.namelen) == 0);
        idx++;
        p += sz;
        rem -= sz;
    }
    assert(idx == 4 && rem == 0);

    /* 3. FUSE_LOOKUP "/vol0" -> "/vol0/big.bin" and multi-chunk FUSE_READ (9000 B > 3840 B). */
    n = send_msg(&st, FUSE_LOOKUP, 3, FUSE_ROOT_ID, "vol0", 5, resp,
                 sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    struct fuse_entry_out ent;
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    uint64_t vol0_ino = ent.nodeid;
    assert(vol0_ino > FUSE_ROOT_ID);

    n = send_msg(&st, FUSE_LOOKUP, 4, vol0_ino, "big.bin", 8, resp,
                 sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    uint64_t file_ino = ent.nodeid;
    assert(ent.attr.size == g_big_len);

    /* Reject write open with -EROFS; allow read-only open. */
    struct fuse_open_in open_w;
    memset(&open_w, 0, sizeof(open_w));
    open_w.flags = O_RDWR;
    send_msg(&st, FUSE_OPEN, 5, file_ino, &open_w, sizeof(open_w), resp,
             sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == -EROFS);

    struct fuse_open_in open_r;
    memset(&open_r, 0, sizeof(open_r));
    open_r.flags = O_RDONLY;
    send_msg(&st, FUSE_OPEN, 6, file_ino, &open_r, sizeof(open_r), resp,
             sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);

    int calls_before_read = g_call_count;
    rd.fh = file_ino;
    rd.offset = 0;
    rd.size = 262144;
    n = send_msg(&st, FUSE_READ, 7, file_ino, &rd, sizeof(rd), resp,
                 sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    assert(n - sizeof(out_hdr) == g_big_len);
    assert(g_call_count == calls_before_read + 1);
    assert(memcmp(resp + sizeof(out_hdr), g_big_file, g_big_len) == 0);

    /* The longest read needs two requests. An error of the second one must not look like the end of
     * the file. */
    g_big_len = rd.size = sizeof(g_big_file);
    n = send_msg(&st, FUSE_READ, 8, file_ino, &rd, sizeof(rd), resp, sizeof(resp));
    assert(n == sizeof(out_hdr) + sizeof(g_big_file));
    g_fault_at = sizeof(g_big_file) - 1;
    n = send_msg(&st, FUSE_READ, 8, file_ino, &rd, sizeof(rd), resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(n == sizeof(out_hdr) && out_hdr.error == -EIO);
    g_fault_at = UINT64_MAX;
    g_big_len = 200000;

    /* 4. Secret file WIFI.DAT is rejected with -EACCES. */
    n = send_msg(&st, FUSE_LOOKUP, 8, FUSE_ROOT_ID, "esp0", 5, resp,
                 sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    uint64_t esp0_ino = ent.nodeid;

    send_msg(&st, FUSE_LOOKUP, 9, esp0_ino, "WIFI.DAT", 9, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == -EACCES);

    /* 5. Write opcodes and W_OK access fail closed with -EROFS. */
    struct fuse_access_in acc_w;
    memset(&acc_w, 0, sizeof(acc_w));
    acc_w.mask = W_OK;
    send_msg(&st, FUSE_ACCESS, 10, vol0_ino, &acc_w, sizeof(acc_w), resp,
             sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == -EROFS);

    send_msg(&st, FUSE_UNLINK, 11, vol0_ino, "big.bin", 8, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == -EROFS);

    send_msg(&st, FUSE_MKDIR, 12, vol0_ino, "hack", 5, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == -EROFS);

    /* Programs copy a file in another way after ENOSYS. EROFS would stop them. */
    static const struct { uint32_t op; int error; } unsupported[] = {
        {FUSE_COPY_FILE_RANGE, -ENOSYS}, {FUSE_SETXATTR, -ENOSYS},
        {FUSE_REMOVEXATTR, -ENOSYS},     {FUSE_LINK, -EPERM},
        {FUSE_MKNOD, -EPERM},
    };
    for (size_t i = 0; i < sizeof(unsupported) / sizeof(unsupported[0]); i++) {
        char zero[64] = {0};
        send_msg(&st, unsupported[i].op, 100 + i, vol0_ino, zero, sizeof(zero),
                 resp, sizeof(resp));
        memcpy(&out_hdr, resp, sizeof(out_hdr));
        assert(out_hdr.error == unsupported[i].error);
    }

    /* 6. FUSE_FORGET produces zero reply and evicts inode cleanly after the last use. */
    struct fuse_forget_in fgt;
    memset(&fgt, 0, sizeof(fgt));
    fgt.nlookup = 1;
    n = send_msg(&st, FUSE_FORGET, 13, file_ino, &fgt, sizeof(fgt), resp,
                 sizeof(resp));
    assert(n == 0);
    assert(inode_find_by_id(&st, file_ino) != NULL);
    char release[24] = {0};
    send_msg(&st, FUSE_RELEASE, 13, file_ino, release, sizeof(release), resp, sizeof(resp));
    assert(inode_find_by_id(&st, file_ino) == NULL);

    /* 7. FUSE_DESTROY sets destroyed flag cleanly. */
    send_msg(&st, FUSE_DESTROY, 14, 0, NULL, 0, resp, sizeof(resp));
    assert(st.destroyed == 1);
    vfs_state_free(&st);

    check_node_table();

    /* 8. VFS2 RW mode: create, write, truncate, mkdir, rename, statfs, unlink. */
    VfsState rw;
    assert(vfs_state_init(&rw, 0) == 0);
    rw.rw_enabled = 1;
    clean_all_kept(&rw);

    n = send_msg(&rw, FUSE_LOOKUP, 20, FUSE_ROOT_ID, "home", 5, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    uint64_t home_ino = ent.nodeid;
    assert((ent.attr.mode & 0777u) == 0755u);

    /* The guest keeps the answer for a missing name in a home. It asks again for a missing grant. */
    n = send_msg(&rw, FUSE_LOOKUP, 201, home_ino, "none", 5, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    assert(out_hdr.error == 0 && n == sizeof(out_hdr) + sizeof(ent));
    assert(ent.nodeid == 0 && ent.entry_valid == 1);
    send_msg(&rw, FUSE_LOOKUP, 202, FUSE_ROOT_ID, "grants", 7, resp, sizeof(resp));
    assert(error_of(resp) == 0);
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    send_msg(&rw, FUSE_LOOKUP, 203, ent.nodeid, "none", 5, resp, sizeof(resp));
    assert(error_of(resp) == -ENOENT);

    uint8_t cbody[sizeof(struct fuse_create_in) + 16];
    struct fuse_create_in cr;
    memset(&cr, 0, sizeof(cr));
    cr.mode = 0644;
    memcpy(cbody, &cr, sizeof(cr));
    memcpy(cbody + sizeof(cr), "note.txt", 9);
    n = send_msg(&rw, FUSE_CREATE, 21, home_ino, cbody, sizeof(cr) + 9, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_created == 1);
    memcpy(&ent, resp + sizeof(out_hdr), sizeof(ent));
    uint64_t note_ino = ent.nodeid;

    uint8_t wbody[sizeof(struct fuse_write_in) + 16];
    struct fuse_write_in wr;
    memset(&wr, 0, sizeof(wr));
    wr.fh = note_ino;
    wr.offset = 0;
    wr.size = 11;
    memcpy(wbody, &wr, sizeof(wr));
    memcpy(wbody + sizeof(wr), "cranos-vfs2", 11);
    n = send_msg(&rw, FUSE_WRITE, 22, note_ino, wbody, sizeof(wr) + 11, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_file_len == 11 && memcmp(g_rw_file, "cranos-vfs2", 11) == 0);

    struct fuse_setattr_in sa;
    memset(&sa, 0, sizeof(sa));
    sa.valid = FATTR_SIZE;
    sa.size = 6;
    send_msg(&rw, FUSE_SETATTR, 23, note_ino, &sa, sizeof(sa), resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_file_len == 6);

    uint8_t mbody[sizeof(struct fuse_mkdir_in) + 16];
    struct fuse_mkdir_in mk = {0755, 022};
    memcpy(mbody, &mk, sizeof(mk));
    memcpy(mbody + sizeof(mk), "sub", 4);
    send_msg(&rw, FUSE_MKDIR, 24, home_ino, mbody, sizeof(mk) + 4, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_mkdir_ok == 1);

    uint8_t rbody[sizeof(struct fuse_rename_in) + 32];
    struct fuse_rename_in rn = {home_ino};
    memcpy(rbody, &rn, sizeof(rn));
    memcpy(rbody + sizeof(rn), "note.txt", 9);
    memcpy(rbody + sizeof(rn) + 9, "note2.txt", 10);
    send_msg(&rw, FUSE_RENAME, 25, home_ino, rbody, sizeof(rn) + 19, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_renamed == 1);

    send_msg(&rw, FUSE_STATFS, 26, home_ino, NULL, 0, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0);
    struct fuse_statfs_out sfo;
    memcpy(&sfo, resp + sizeof(out_hdr), sizeof(sfo));
    assert(sfo.st.blocks == 1000000u && sfo.st.bavail == 450000u);

    send_msg(&rw, FUSE_RELEASE, 26, note_ino, release, sizeof(release), resp, sizeof(resp));
    send_msg(&rw, FUSE_UNLINK, 27, home_ino, "note2.txt", 10, resp, sizeof(resp));
    memcpy(&out_hdr, resp, sizeof(out_hdr));
    assert(out_hdr.error == 0 && g_rw_unlinked == 1);

    vfs_state_free(&rw);
    printf("test_vfs_ro: all RO + VFS2 RW assertions passed (%d RPC calls)\n", g_call_count);
    return 0;
}
