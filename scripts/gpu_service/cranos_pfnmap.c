// SPDX-License-Identifier: GPL-2.0
/*
 * Privileged GPU-service micro-VM helper for resolving static, non-movable
 * VM_PFNMAP DMA-BUF mappings (such as nvidia-drm GEM sysmem and BAR1 VRAM
 * blobs) into coalesced guest PFN runs and verified x86 PAT cache modes.
 *
 * Linux's /proc/self/pagemap intentionally skips VM_PFNMAP VMAs; this module
 * uses the upstream follow_pfnmap_start()/follow_pfnmap_end() API under
 * mmap_read_lock(), rejects dynamic/movable DMA-BUF exporters, verifies
 * writability and cache-mode homogeneity on every mapped page, and never
 * touches or mutates guest-visible buffer contents. The separate PIN ioctl
 * holds sealed shmem pages for host encoder slots until control fd close.
 */
#include <linux/capability.h>
#include <linux/dma-buf.h>
#include <linux/errno.h>
#include <linux/file.h>
#include <linux/fs.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/scatterlist.h>
#include <linux/slab.h>
#include <linux/shmem_fs.h>
#include <linux/uaccess.h>
#include <linux/version.h>

#ifdef CONFIG_X86
#include <asm/msr.h>
#include <asm/msr-index.h>
#include <asm/pgtable_types.h>
#endif

#include "cranos_pfnmap_uapi.h"

#define CRANOS_PFNMAP_MAX_BLOB_BYTES (1ULL << 30) /* 1 GiB upper bound per blob */

static u32 decode_pgprot_cache_mode(pgprot_t prot, unsigned long addr_mask, u64 pat_msr)
{
#ifdef CONFIG_X86
	pgprotval_t v = pgprot_val(prot);
	unsigned int pat_bit = (addr_mask == PAGE_MASK)
		? !!(v & _PAGE_PAT)
		: !!(v & _PAGE_PAT_LARGE);
	unsigned int pcd_bit = !!(v & _PAGE_PCD);
	unsigned int pwt_bit = !!(v & _PAGE_PWT);
	unsigned int pat_idx = (pat_bit << 2) | (pcd_bit << 1) | pwt_bit;
	u8 mem_type = (u8)((pat_msr >> (pat_idx * 8u)) & 0xFFu);

	switch (mem_type) {
	case 6: /* WB */
		return CRANOS_PFNMAP_CACHE_WB;
	case 0: /* UC */
	case 7: /* UC- */
		return CRANOS_PFNMAP_CACHE_UC;
	case 1: /* WC */
		return CRANOS_PFNMAP_CACHE_WC;
	default:
		return CRANOS_PFNMAP_CACHE_UNKNOWN;
	}
#else
	(void)prot;
	(void)addr_mask;
	(void)pat_msr;
	return CRANOS_PFNMAP_CACHE_UNKNOWN;
#endif
}

static int cranos_pfnmap_open(struct inode *inode, struct file *filp)
{
	(void)inode;
	if (!capable(CAP_SYS_ADMIN))
		return -EPERM;
	filp->private_data = NULL;
	return 0;
}

/* A pagemap snapshot or mlock alone cannot prevent page migration while
 * CranOS writes pixels. Hold the file and its pinned folios independently
 * of the lifetime of any encoder mapping. */
struct slot_pin {
	struct file *file;
	struct folio **folios;
	unsigned long count;
};

static void drop_slot_pin(struct slot_pin *pin)
{
	if (!pin)
		return;
	if (pin->count)
		unpin_folios(pin->folios, pin->count);
	kvfree(pin->folios);
	if (pin->file)
		fput(pin->file);
	kfree(pin);
}

static int cranos_pfnmap_release(struct inode *inode, struct file *filp)
{
	drop_slot_pin(filp->private_data);
	return 0;
}

static long pin_slot(struct file *filp, void __user *arg)
{
	struct cranos_pfnmap_pin_req req;
	struct cranos_pfnmap_run *runs = NULL;
	struct slot_pin *pin;
	struct inode *inode;
	unsigned int seals, required = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
	unsigned long pages, done = 0;
	pgoff_t offset = 0;
	long n, ret = -EINVAL;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if ((req.flags & ~CRANOS_PFNMAP_PIN_WRITABLE) || req.out_runs || !req.runs_ptr || !req.max_runs ||
	    req.max_runs > CRANOS_PFNMAP_MAX_RUNS || req.memfd < 0 ||
	    !req.size || (req.size & ~PAGE_MASK) || req.size > CRANOS_PFNMAP_MAX_SLOT_BYTES)
		return -EINVAL;
	if (!(req.flags & CRANOS_PFNMAP_PIN_WRITABLE))
		required |= F_SEAL_FUTURE_WRITE;
	pages = req.size >> PAGE_SHIFT;
	pin = kzalloc(sizeof(*pin), GFP_KERNEL);
	if (!pin)
		return -ENOMEM;
	/* Only the winning caller can own or replace the pending pin. */
	if (cmpxchg(&filp->private_data, NULL, pin)) {
		kfree(pin);
		return -EBUSY;
	}
	pin->file = fget(req.memfd);
	if (!pin->file || !(pin->file->f_mode & FMODE_WRITE) ||
	    !shmem_mapping(pin->file->f_mapping))
		goto fail;
	inode = file_inode(pin->file);
	seals = READ_ONCE(SHMEM_I(inode)->seals);
	if (!S_ISREG(inode->i_mode) || (seals & required) != required ||
	    (seals & F_SEAL_WRITE) || i_size_read(inode) != req.size)
		goto fail;

	pin->folios = kvcalloc(pages, sizeof(*pin->folios), GFP_KERNEL);
	runs = kvcalloc(req.max_runs, sizeof(*runs), GFP_KERNEL);
	if (!pin->folios || !runs) {
		ret = -ENOMEM;
		goto fail;
	}
	n = memfd_pin_folios(pin->file, 0, req.size - 1, pin->folios, pages, &offset);
	if (n <= 0) {
		ret = n ? n : -EFAULT;
		goto fail;
	}
	pin->count = n;
	if (offset)
		goto fail;
	for (long i = 0; i < n; ++i) {
		struct folio *folio = pin->folios[i];
		u64 pfn = folio_pfn(folio);
		unsigned long step = min(folio_nr_pages(folio), pages - done);
		struct cranos_pfnmap_run *last = req.out_runs ? &runs[req.out_runs - 1] : NULL;

		if (!step || !pfn || folio_pos(folio) != (done << PAGE_SHIFT))
			goto fail;
		if (last && last->guest_pfn + last->page_count == pfn)
			last->page_count += step;
		else if (req.out_runs < req.max_runs)
			runs[req.out_runs++] = (struct cranos_pfnmap_run){ pfn, step };
		else {
			ret = -ENOSPC;
			goto fail;
		}
		done += step;
	}
	if (done != pages)
		goto fail;
	if (copy_to_user(u64_to_user_ptr(req.runs_ptr), runs, req.out_runs * sizeof(*runs)) ||
	    copy_to_user(arg, &req, sizeof(req))) {
		ret = -EFAULT;
		goto fail;
	}
	kvfree(runs);
	return 0;
fail:
	kvfree(runs);
	drop_slot_pin(pin);
	WRITE_ONCE(filp->private_data, NULL);
	return ret;
}

struct window_dmabuf {
	u64 gpa;
	u64 size;
};

static struct sg_table *window_map_dma_buf(struct dma_buf_attachment *attach,
					   enum dma_data_direction dir)
{
	struct window_dmabuf *win = attach->dmabuf->priv;
	struct sg_table *sgt;
	int ret;

	/* Strictly read-only for the PCIe device: reject writable or bidirectional imports. */
	if (dir != DMA_TO_DEVICE)
		return ERR_PTR(-EPERM);

	sgt = kzalloc(sizeof(*sgt), GFP_KERNEL);
	if (!sgt)
		return ERR_PTR(-ENOMEM);
	ret = sg_alloc_table(sgt, 1, GFP_KERNEL);
	if (ret) {
		kfree(sgt);
		return ERR_PTR(ret);
	}
	/* DMA-addr-only SGT (sg_page == NULL): no guest struct page or CPU access exists. */
	sg_dma_address(sgt->sgl) = (dma_addr_t)win->gpa;
	sg_dma_len(sgt->sgl) = (unsigned int)win->size;
	sgt->sgl->length = (unsigned int)win->size;
	sgt->sgl->offset = 0;
	sgt->nents = 1;
	sgt->orig_nents = 1;
	return sgt;
}

static void window_unmap_dma_buf(struct dma_buf_attachment *attach,
				 struct sg_table *sgt,
				 enum dma_data_direction dir)
{
	(void)attach;
	(void)dir;
	if (!sgt)
		return;
	sg_free_table(sgt);
	kfree(sgt);
}

static int window_mmap(struct dma_buf *dmabuf, struct vm_area_struct *vma)
{
	(void)dmabuf;
	(void)vma;
	return -EPERM;
}

static void window_release(struct dma_buf *dmabuf)
{
	kfree(dmabuf->priv);
}

static const struct dma_buf_ops window_dmabuf_ops = {
	.map_dma_buf = window_map_dma_buf,
	.unmap_dma_buf = window_unmap_dma_buf,
	.mmap = window_mmap,
	.release = window_release,
};

static long export_window_dmabuf(void __user *arg)
{
	struct cranos_pfnmap_window_req req;
	struct window_dmabuf *win;
	DEFINE_DMA_BUF_EXPORT_INFO(exp_info);
	struct dma_buf *dmabuf;
	u64 end;
	int fd;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.reserved != 0
	    || req.size < CRANOS_PFNMAP_WINDOW_ALIGN
	    || req.size > CRANOS_PFNMAP_WINDOW_MAX_CHUNK
	    || ((req.gpa | req.size) & (CRANOS_PFNMAP_WINDOW_ALIGN - 1ULL)) != 0
	    || req.gpa < CRANOS_PFNMAP_WINDOW_GPA_BASE
	    || check_add_overflow(req.gpa, req.size, &end)
	    || end > CRANOS_PFNMAP_WINDOW_GPA_LIMIT)
		return -EINVAL;

	win = kzalloc(sizeof(*win), GFP_KERNEL);
	if (!win)
		return -ENOMEM;
	win->gpa = req.gpa;
	win->size = req.size;

	exp_info.exp_name = "cranos-read-window";
	exp_info.owner = THIS_MODULE;
	exp_info.ops = &window_dmabuf_ops;
	exp_info.size = (size_t)req.size;
	exp_info.flags = O_RDONLY | O_CLOEXEC;
	exp_info.priv = win;

	dmabuf = dma_buf_export(&exp_info);
	if (IS_ERR(dmabuf)) {
		kfree(win);
		return PTR_ERR(dmabuf);
	}

	fd = get_unused_fd_flags(O_RDONLY | O_CLOEXEC);
	if (fd < 0) {
		dma_buf_put(dmabuf);
		return fd;
	}
	req.dmabuf_fd = fd;
	if (copy_to_user(arg, &req, sizeof(req))) {
		put_unused_fd(fd);
		dma_buf_put(dmabuf);
		return -EFAULT;
	}
	fd_install(fd, dmabuf->file);
	return 0;
}

static long cranos_pfnmap_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct cranos_pfnmap_resolve_req req;
	struct cranos_pfnmap_run *runs = NULL;
	struct dma_buf *dmabuf = NULL;
	struct vm_area_struct *vma;
	unsigned long start, end, addr;
	u64 pat_msr = 0;
	u32 out_runs = 0;
	u32 cache_mode = CRANOS_PFNMAP_CACHE_UNKNOWN;
	bool all_special = true;
	int ret = 0;

	if (!capable(CAP_SYS_ADMIN))
		return -EPERM;
	if (cmd == CRANOS_PFNMAP_IOC_PIN)
		return pin_slot(filp, (void __user *)arg);
	if (cmd == CRANOS_PFNMAP_IOC_WINDOW)
		return export_window_dmabuf((void __user *)arg);
	if (cmd != CRANOS_PFNMAP_IOC_RESOLVE)
		return -ENOTTY;
	if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
		return -EFAULT;

	if (req.reserved != 0
	    || req.dmabuf_fd < 0
	    || req.size == 0
	    || req.size > CRANOS_PFNMAP_MAX_BLOB_BYTES
	    || (req.vaddr & ~PAGE_MASK) != 0
	    || (req.size & ~PAGE_MASK) != 0
	    || req.max_runs == 0
	    || req.max_runs > CRANOS_PFNMAP_MAX_RUNS
	    || req.runs_ptr == 0)
		return -EINVAL;

	start = (unsigned long)req.vaddr;
	if ((u64)start != req.vaddr || check_add_overflow(start, (unsigned long)req.size, &end))
		return -EINVAL;
	if ((u64)(end - start) != req.size)
		return -EINVAL;

	dmabuf = dma_buf_get(req.dmabuf_fd);
	if (IS_ERR(dmabuf))
		return PTR_ERR(dmabuf);

	/* Reject dynamic/movable exporters: NPT mappings require pinned backing
	 * that cannot be evicted or relocated before host NPT revocation. */
	if (dma_buf_is_dynamic(dmabuf)) {
		ret = -EOPNOTSUPP;
		goto out_put_dmabuf;
	}
	if (req.size > dmabuf->size) {
		ret = -EINVAL;
		goto out_put_dmabuf;
	}

	runs = kvcalloc(req.max_runs, sizeof(*runs), GFP_KERNEL);
	if (!runs) {
		ret = -ENOMEM;
		goto out_put_dmabuf;
	}

#ifdef CONFIG_X86
#if LINUX_VERSION_CODE >= KERNEL_VERSION(6, 16, 0)
	rdmsrq(MSR_IA32_CR_PAT, pat_msr);
#else
	rdmsrl(MSR_IA32_CR_PAT, pat_msr);
#endif
#endif

	mmap_read_lock(current->mm);
	vma = find_vma(current->mm, start);
	if (!vma || start < vma->vm_start || end > vma->vm_end) {
		ret = -EINVAL;
		goto out_unlock;
	}
	if (!vma->vm_file || vma->vm_file != dmabuf->file) {
		ret = -EINVAL;
		goto out_unlock;
	}
	if ((vma->vm_flags & (VM_PFNMAP | VM_READ | VM_WRITE | VM_SHARED))
	    != (VM_PFNMAP | VM_READ | VM_WRITE | VM_SHARED)) {
		ret = -EOPNOTSUPP;
		goto out_unlock;
	}

	for (addr = start; addr < end;) {
		struct follow_pfnmap_args args = {
			.vma = vma,
			.address = addr,
		};
		unsigned long pfn, addr_mask, step_end, step_pages;
		pgprot_t prot;
		bool writable, special;
		u32 page_cache;

		ret = follow_pfnmap_start(&args);
		if (ret != 0)
			goto out_unlock;
		pfn = args.pfn;
		addr_mask = args.addr_mask;
		prot = args.pgprot;
		writable = args.writable;
		special = args.special;
		follow_pfnmap_end(&args);

		if (pfn == 0 || !writable) {
			ret = -EACCES;
			goto out_unlock;
		}
		if (!special)
			all_special = false;

		page_cache = decode_pgprot_cache_mode(prot, addr_mask, pat_msr);
		if (page_cache == CRANOS_PFNMAP_CACHE_UNKNOWN) {
			ret = -EOPNOTSUPP;
			goto out_unlock;
		}
		if (cache_mode == CRANOS_PFNMAP_CACHE_UNKNOWN) {
			cache_mode = page_cache;
		} else if (page_cache != cache_mode) {
			ret = -EINVAL;
			goto out_unlock;
		}

		/* Advance by the contiguous stride covered by this leaf entry
		 * (4 KiB PTE or 2 MiB / 1 GiB huge pfnmap), clamped to `end`. */
		if (addr_mask == 0 || (addr_mask & ~PAGE_MASK) != 0) {
			step_end = addr + PAGE_SIZE;
		} else {
			unsigned long span_end = (addr | ~addr_mask) + 1ul;
			if (span_end <= addr || span_end > end)
				span_end = end;
			step_end = span_end;
		}
		step_pages = (step_end - addr) >> PAGE_SHIFT;
		if (step_pages == 0) {
			ret = -EINVAL;
			goto out_unlock;
		}

		if (out_runs > 0
		    && runs[out_runs - 1].guest_pfn + runs[out_runs - 1].page_count == (u64)pfn) {
			runs[out_runs - 1].page_count += (u64)step_pages;
		} else if (out_runs < req.max_runs) {
			runs[out_runs].guest_pfn = (u64)pfn;
			runs[out_runs].page_count = (u64)step_pages;
			out_runs++;
		} else {
			ret = -ENOSPC;
			goto out_unlock;
		}

		addr = step_end;
	}

out_unlock:
	mmap_read_unlock(current->mm);

	if (ret == 0) {
		if (out_runs == 0 || cache_mode == CRANOS_PFNMAP_CACHE_UNKNOWN) {
			ret = -EFAULT;
		} else if (copy_to_user((void __user *)(uintptr_t)req.runs_ptr, runs,
					(size_t)out_runs * sizeof(*runs))) {
			ret = -EFAULT;
		} else {
			req.out_runs = out_runs;
			req.cache_mode = cache_mode;
			req.flags = all_special ? CRANOS_PFNMAP_FLAG_ALL_SPECIAL : 0u;
			if (copy_to_user((void __user *)arg, &req, sizeof(req)))
				ret = -EFAULT;
		}
	}

	kvfree(runs);
out_put_dmabuf:
	dma_buf_put(dmabuf);
	return ret;
}

static const struct file_operations cranos_pfnmap_fops = {
	.owner          = THIS_MODULE,
	.open           = cranos_pfnmap_open,
	.release        = cranos_pfnmap_release,
	.unlocked_ioctl = cranos_pfnmap_ioctl,
	.llseek         = noop_llseek,
};

static struct miscdevice cranos_pfnmap_dev = {
	.minor = MISC_DYNAMIC_MINOR,
	.name  = "cranos_pfnmap",
	.fops  = &cranos_pfnmap_fops,
	.mode  = 0600,
};

static int __init cranos_pfnmap_init(void)
{
	return misc_register(&cranos_pfnmap_dev);
}

static void __exit cranos_pfnmap_exit(void)
{
	misc_deregister(&cranos_pfnmap_dev);
}

module_init(cranos_pfnmap_init);
module_exit(cranos_pfnmap_exit);

MODULE_LICENSE("GPL");
MODULE_IMPORT_NS("DMA_BUF");
MODULE_DESCRIPTION("CranOS GPU-service DMA-BUF resolver and sealed shmem slot pins");
