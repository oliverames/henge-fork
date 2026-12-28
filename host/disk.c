#include <fcntl.h>
#include <errno.h>
#include "../core/machine.h"
#include "disk.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <unistd.h>

#define DISK_IO_CHUNK (128u << 20)

int hv_disk_open(HvDisk *d, const char *path, uint64_t offset, int readonly) {
    d->wfd = -1;
    d->fd = open(path, readonly ? O_RDONLY : O_RDWR);
    if (d->fd < 0) return -1;
    struct stat st;
    if (fstat(d->fd, &st) != 0 || (uint64_t)st.st_size < offset) {
        close(d->fd);
        d->fd = -1;
        return -1;
    }
    d->offset = offset;
    d->size = (uint64_t)st.st_size - offset;
    d->readonly = readonly;
    /* HV_WRITE_CACHE=0: writes skip the host's cache (F_NOCACHE), so a long run of them cannot pile up
       gigabytes of dirty pages; reads stay cached, and the kernel keeps the two coherent. Off by default:
       on the Mac bench big writes took 2-3x as long that way (2 GB + sync 4-6 s -> 9-17 s) and everyday
       work was no faster. The phone's installer turns it on for the restore, which writes ~15 GB at once. */
    const char *wc = getenv("HV_WRITE_CACHE");
    if (!readonly && wc && !atoi(wc)) {
        d->wfd = open(path, O_RDWR);
        if (d->wfd >= 0 && fcntl(d->wfd, F_NOCACHE, 1) == -1) {
            close(d->wfd);
            d->wfd = -1;
        }
    }
    return 0;
}

void hv_disk_close(HvDisk *d) {
    if (d->fd >= 0) close(d->fd);
    if (d->wfd >= 0) close(d->wfd);
    d->fd = d->wfd = -1;
}

int hv_disk_read(HvDisk *d, uint64_t off, void *buf, uint64_t len) {
    if (off > d->size || len > d->size - off) return -1;
    uint8_t *p = buf;
    while (len) {
        size_t count = len > DISK_IO_CHUNK ? DISK_IO_CHUNK : (size_t)len;
        ssize_t n = pread(d->fd, p, count, (off_t)(d->offset + off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        off += (uint64_t)n;
        len -= (uint64_t)n;
    }
    return 0;
}

int hv_disk_write(HvDisk *d, uint64_t off, const void *buf, uint64_t len) {
    if (d->readonly || off > d->size || len > d->size - off) return -1;
    const uint8_t *p = buf;
    while (len) {
        size_t count = len > DISK_IO_CHUNK ? DISK_IO_CHUNK : (size_t)len;
        ssize_t n = pwrite(d->wfd >= 0 ? d->wfd : d->fd, p, count, (off_t)(d->offset + off));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        p += n;
        off += (uint64_t)n;
        len -= (uint64_t)n;
    }
    return 0;
}

static int disk_iov(int fd, uint64_t base_off, const struct iovec *iov, int iovcnt, uint64_t len, int write) {
    struct iovec cur[64];
    if (iovcnt <= 0 || iovcnt > 64) return -1;
    for (int i = 0; i < iovcnt; i++) cur[i] = iov[i];
    int idx = 0;
    while (len && idx < iovcnt) {
        ssize_t n = write ? pwritev(fd, &cur[idx], iovcnt - idx, (off_t)base_off)
                          : preadv(fd, &cur[idx], iovcnt - idx, (off_t)base_off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        uint64_t got = (uint64_t)n;
        if (got > len) return -1;
        base_off += got;
        len -= got;
        while (idx < iovcnt && got >= cur[idx].iov_len) {
            got -= cur[idx].iov_len;
            idx++;
        }
        if (idx < iovcnt && got) {
            cur[idx].iov_base = (uint8_t *)cur[idx].iov_base + got;
            cur[idx].iov_len -= (size_t)got;
        }
    }
    return len ? -1 : 0;
}

int hv_disk_readv(HvDisk *d, uint64_t off, const struct iovec *iov, int iovcnt, uint64_t len) {
    if (off > d->size || len > d->size - off) return -1;
    if (len > DISK_IO_CHUNK) {
        for (int i = 0; i < iovcnt; i++) {
            if (hv_disk_read(d, off, iov[i].iov_base, iov[i].iov_len) != 0) return -1;
            off += iov[i].iov_len;
        }
        return 0;
    }
    return disk_iov(d->fd, d->offset + off, iov, iovcnt, len, 0);
}

int hv_disk_writev(HvDisk *d, uint64_t off, const struct iovec *iov, int iovcnt, uint64_t len) {
    if (d->readonly || off > d->size || len > d->size - off) return -1;
    if (len > DISK_IO_CHUNK) {
        for (int i = 0; i < iovcnt; i++) {
            if (hv_disk_write(d, off, iov[i].iov_base, iov[i].iov_len) != 0) return -1;
            off += iov[i].iov_len;
        }
        return 0;
    }
    return disk_iov(d->wfd >= 0 ? d->wfd : d->fd, d->offset + off, iov, iovcnt, len, 1);
}

int hv_disk_zero(HvDisk *d, uint64_t off, uint64_t len) {
    static const uint8_t zeros[64 << 10];
    if (d->readonly || off > d->size || len > d->size - off) return -1;
#ifdef F_PUNCHHOLE
    if (len >= 4096) {
        uint64_t file_off = d->offset + off;
        uint64_t file_end = file_off + len;
        uint64_t aligned_start = (file_off + 4095ull) & ~4095ull;
        uint64_t aligned_end = file_end & ~4095ull;
        if (aligned_end > aligned_start) {
            int wfd = d->wfd >= 0 ? d->wfd : d->fd;
            struct fpunchhole fp = {
                .fp_flags = 0,
                .reserved = 0,
                .fp_offset = (off_t)aligned_start,
                .fp_length = (off_t)(aligned_end - aligned_start),
            };
            if (fcntl(wfd, F_PUNCHHOLE, &fp) == 0) {
                uint64_t head = aligned_start - file_off;
                uint64_t tail = file_end - aligned_end;
                if (head && hv_disk_write(d, off, zeros, head) != 0) return -1;
                if (tail && hv_disk_write(d, off + (aligned_end - file_off), zeros, tail) != 0) return -1;
                return 0;
            }
        }
    }
#endif
    while (len) {
        uint64_t n = len > sizeof zeros ? sizeof zeros : len;
        if (hv_disk_write(d, off, zeros, n) != 0) return -1;
        off += n;
        len -= n;
    }
    return 0;
}

/* HV_FLUSH: 0 fsync; 1 nothing here, what was written is safe in the host's cache as long as the
   host runs; 2 fcntl(F_BARRIERFSYNC). */
int hv_disk_flush(HvDisk *d) {
    if (d->readonly) return 0;
    switch (hv_knob[HV_K_FLUSH]) {
    case 1: return 0;
    case 2: return fcntl(d->fd, F_BARRIERFSYNC) == -1 ? -1 : 0;
    default: return fsync(d->fd);
    }
}
