/**
* Copyright (c) NVIDIA CORPORATION & AFFILIATES, 2025. ALL RIGHTS RESERVED.
*
* See file LICENSE for terms.
*/

#ifndef UCT_GDAKI_CUH_H
#define UCT_GDAKI_CUH_H

#include "gdaki_dev.h"

#include <infiniband/mlx5dv.h> /* TODO add to gpunetio */
#include <cuda.h>              /* TODO add to gpunetio */
#include "gpunetio/device/doca_gpunetio_dev_verbs_qp.cuh"
#include "common.cuh"
#include <cooperative_groups.h>
#include <cuda/atomic>
#include "gdaki_counters.cuh"

#define UCT_RC_GDA_RESV_WQE_NO_RESOURCE -1ULL
#define UCT_RC_GDA_WQE_ERR              UCS_BIT(63)
#define UCT_RC_GDA_WQE_MASK             UCS_MASK(63)

/* CTA mode requires every producer of a QP to belong to the same block. */
#ifndef UCT_RC_GDAKI_RESOURCE_SHARING_MODE
#define UCT_RC_GDAKI_RESOURCE_SHARING_MODE \
    DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU
#endif

static_assert((UCT_RC_GDAKI_RESOURCE_SHARING_MODE ==
               DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA) ||
              (UCT_RC_GDAKI_RESOURCE_SHARING_MODE ==
               DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_GPU),
              "GDAKI QPs require CTA or GPU resource sharing");

static constexpr cuda::thread_scope uct_rc_gdaki_thread_scope =
        (UCT_RC_GDAKI_RESOURCE_SHARING_MODE ==
         DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA) ?
                cuda::thread_scope_block : cuda::thread_scope_device;

static constexpr doca_gpu_dev_verbs_sync_scope uct_rc_gdaki_sync_scope =
        (UCT_RC_GDAKI_RESOURCE_SHARING_MODE ==
         DOCA_GPUNETIO_VERBS_RESOURCE_SHARING_MODE_CTA) ?
                DOCA_GPUNETIO_VERBS_SYNC_SCOPE_CTA :
                DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU;

#ifndef UCT_RC_GDA_USE_LDG
#define UCT_RC_GDA_USE_LDG 0
#endif

template <typename T>
UCS_F_DEVICE T uct_rc_mlx5_load_const(const T *ptr) {
#if UCT_RC_GDA_USE_LDG
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

UCS_F_DEVICE uint32_t uct_rc_mlx5_gda_wqe_idx_inc_mask(uint32_t wqe_idx,
                                                       uint32_t increment)
{
    return (wqe_idx + increment) & DOCA_GPUNETIO_VERBS_WQE_PI_MASK;
}

UCS_F_DEVICE uct_rc_gdaki_dev_qp_t *
uct_rc_mlx5_gda_get_qp(uct_rc_gdaki_dev_ep_t *ep, unsigned cid)
{
    return ep->qps + cid;
}

UCS_F_DEVICE void *uct_rc_mlx5_gda_get_wqe_ptr(uct_rc_gdaki_dev_ep_t *ep,
                                               unsigned cid, uint16_t wqe_idx)
{
    const uint16_t wqe_num    = uct_rc_mlx5_load_const(&ep->sq_wqe_num);
    const uintptr_t wqe_addr  = uct_rc_mlx5_load_const((uintptr_t*)&ep->sq_wqe_daddr);
    const uint32_t idx        = wqe_idx & (wqe_num - 1);
    const uint32_t full_idx   = idx + cid * wqe_num;
    return (void*)(wqe_addr + (full_idx << DOCA_GPUNETIO_IB_MLX5_WQE_SQ_SHIFT));
}

UCS_F_DEVICE uint16_t uct_rc_mlx5_gda_bswap16(uint16_t x)
{
    uint32_t ret;
    asm volatile("{\n\t"
                 ".reg .b32 mask;\n\t"
                 ".reg .b32 ign;\n\t"
                 "mov.b32 mask, 0x1;\n\t"
                 "prmt.b32 %0, %1, ign, mask;\n\t"
                 "}"
                 : "=r"(ret)
                 : "r"((uint32_t)x));
    return ret;
}

UCS_F_DEVICE uint64_t uct_rc_mlx5_gda_parse_cqe(uct_rc_gdaki_dev_ep_t *ep,
                                                unsigned cid, uint16_t *wqe_cnt,
                                                uint8_t *opcode)
{
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    auto *cqe64               = reinterpret_cast<mlx5_cqe64*>(qp->cq_buff);
    uint32_t *data_ptr        = (uint32_t*)&cqe64->wqe_counter;
    uint32_t data             = READ_ONCE(*data_ptr);
    uint64_t rsvd_idx         = READ_ONCE(qp->sq_rsvd_index);

    *wqe_cnt = uct_rc_mlx5_gda_bswap16(data);
    if (opcode != nullptr) {
        *opcode = data >> 28;
    }

    return rsvd_idx - ((rsvd_idx - *wqe_cnt) & 0xffff);
}

UCS_F_DEVICE uint64_t uct_rc_mlx5_gda_refresh_rsvd_limit(
        uct_rc_gdaki_dev_ep_t *ep, unsigned cid, uct_gda_put_trace *trace)
{
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    uint16_t wqe_cnt;
    uint64_t pi;
    uint64_t limit;
    uint64_t old_limit;

    const auto credit_start = uct_gda_put_detail_stamp(trace);
    const auto start = uct_gda_put_stamp(trace);
    pi = uct_rc_mlx5_gda_parse_cqe(ep, cid, &wqe_cnt, nullptr);
    uct_gda_put_time(trace, UCT_GDA_PUT_CREDIT, start);
#if UCT_RC_GDAKI_DEBUG_COUNTERS
    if (uct_gda_put_trace_enabled(trace)) {
        ++trace->credit_polls;
    }
#endif
    limit = pi + ep->sq_wqe_num + 1;
    old_limit = doca_gpu_dev_verbs_atomic_max<
            uint64_t, UCT_RC_GDAKI_RESOURCE_SHARING_MODE>(
            &qp->sq_rsvd_limit, limit);
    uct_gda_put_detail_time(trace, UCT_GDA_PUT_RESERVE_CREDIT_CHECK, credit_start);
    return (old_limit > limit) ? old_limit : limit;
}

UCS_F_DEVICE uint64_t uct_rc_mlx5_gda_reserv_wqe_thread(
        uct_rc_gdaki_dev_ep_t *ep, unsigned cid, unsigned count,
        uct_gda_put_trace *trace)
{
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    cuda::atomic_ref<uint64_t, uct_rc_gdaki_thread_scope> rsvd_ref(
            qp->sq_rsvd_index);
    cuda::atomic_ref<uint64_t, uct_rc_gdaki_thread_scope> limit_ref(
            qp->sq_rsvd_limit);
    auto start = uct_gda_put_detail_stamp(trace);
    const uint64_t next = rsvd_ref.load(cuda::memory_order_relaxed) + count;
    const uint64_t initial_limit = uct_rc_mlx5_load_const(&ep->sq_wqe_num);
    const bool uses_initial_limit = next <= initial_limit;
    /* The cached limit starts at the SQ depth and is raised with atomic max. */
    uint64_t limit = initial_limit;
    bool needs_credit = false;
    if (!uses_initial_limit) {
        limit = limit_ref.load(cuda::memory_order_relaxed);
        needs_credit = next > limit;
    }
    uct_gda_put_detail_time(trace, UCT_GDA_PUT_RESERVE_PRECHECK, start);
    if (needs_credit) {
        limit = uct_rc_mlx5_gda_refresh_rsvd_limit(ep, cid, trace);
        if (rsvd_ref.load(cuda::memory_order_relaxed) + count > limit) {
            return UCT_RC_GDA_RESV_WQE_NO_RESOURCE;
        }
    }

    start = uct_gda_put_detail_stamp(trace);
    uint64_t wqe_base = rsvd_ref.fetch_add(count, cuda::memory_order_relaxed);
    start = uct_gda_put_detail_time(trace, UCT_GDA_PUT_RESERVE_TICKET, start);
    const uint64_t wqe_end = wqe_base + count;
    bool exceeds_limit = wqe_end > limit;
    /* A concurrent producer may have advanced past the initial credits. */
    if (exceeds_limit && uses_initial_limit) {
        limit = limit_ref.load(cuda::memory_order_relaxed);
        exceeds_limit = wqe_end > limit;
    }
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    asm volatile("" :: "r"(static_cast<unsigned>(exceeds_limit)) : "memory");
#endif
    uct_gda_put_detail_time(trace, UCT_GDA_PUT_RESERVE_POSTCHECK, start);

    /*
     *  Attempt to reserve 'count' WQEs by atomically incrementing the reserved
     *  index. If the reservation exceeds the available space in the work queue,
     *  enter a rollback loop.
     *
     *  Rollback Logic:
     *  - Calculate the next potential index (wqe_next) after attempting the
     *    reservation.
     *  - Use atomic CAS to check if the current reserved index matches wqe_next.
     *    If it does, revert the reservation by resetting the reserved index to
     *    wqe_base.
     *  - A successful CAS indicates no other thread has modified the reserved
     *    index, allowing the rollback to complete, and the function returns
     *    UCT_RC_GDA_RESV_WQE_NO_RESOURCE to signal insufficient resources.
     *  - If CAS fails, it means another thread has modified the reserved index.
     *    The loop continues to reevaluate resource availability to determine if
     *    the reservation can now be satisfied, possibly due to other operations
     *    freeing up resources.
     */
    while (exceeds_limit) {
        limit = uct_rc_mlx5_gda_refresh_rsvd_limit(ep, cid, trace);
        exceeds_limit = wqe_end > limit;
        if (!exceeds_limit) {
            break;
        }

        uint64_t wqe_next = wqe_end;
        start = uct_gda_put_detail_stamp(trace);
        const bool rolled_back = rsvd_ref.compare_exchange_strong(
                wqe_next, wqe_base, cuda::memory_order_relaxed);
        uct_gda_put_detail_time(trace, UCT_GDA_PUT_RESERVE_ROLLBACK, start);
        if (rolled_back) {
            return UCT_RC_GDA_RESV_WQE_NO_RESOURCE;
        }
    }

    return wqe_base;
}

template<ucs_device_level_t level>
UCS_F_DEVICE void
uct_rc_mlx5_gda_reserv_wqe(uct_rc_gdaki_dev_ep_t *ep, unsigned cid,
                           unsigned count, unsigned lane_id, uint64_t &wqe_base,
                          uct_gda_put_trace *trace)
{
    if (lane_id == 0) {
        wqe_base = uct_rc_mlx5_gda_reserv_wqe_thread(ep, cid, count, trace);
    }

    if (level == UCS_DEVICE_LEVEL_WARP) {
        wqe_base = __shfl_sync(0xffffffff, wqe_base, 0);
    } else if (level == UCS_DEVICE_LEVEL_BLOCK) {
        __syncthreads();
    }
}

UCS_F_DEVICE unsigned long long uct_rc_mlx5_gda_wqe_prepare_put_or_atomic(
        uct_rc_gdaki_dev_ep_t *ep, void *wqe_ptr, uint16_t wqe_idx,
        uint32_t opcode, unsigned ctrl_flags, uint64_t raddr, uint32_t rkey,
        uint64_t laddr, uint32_t lkey, uint32_t bytes, bool is_atomic,
        uint64_t add, unsigned cid, uct_gda_put_trace *trace,
        unsigned long long start)
{
    uct_rc_gdaki_dev_qp_t *qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    uint64_t *dseg_ptr  = (uint64_t*)wqe_ptr + 4 + 2 * is_atomic;
    uint64_t *cseg_ptr  = (uint64_t*)wqe_ptr;
    uint64_t *rseg_ptr  = (uint64_t*)wqe_ptr + 2;
    uint64_t *atseg_ptr = (uint64_t*)wqe_ptr + 4;
    struct doca_gpu_dev_verbs_wqe_ctrl_seg cseg;
    struct mlx5_wqe_raddr_seg rseg;
    struct mlx5_wqe_data_seg dseg;
    struct mlx5_wqe_atomic_seg atseg;

    cseg.opmod_idx_opcode = doca_gpu_dev_verbs_bswap32(
            ((uint32_t)wqe_idx << DOCA_GPUNETIO_VERBS_WQE_IDX_SHIFT) | opcode);
    /* The pre-encoded QPN leaves the highest byte free for the segment count. */
    cseg.qpn_ds           = uct_rc_mlx5_load_const(&qp->qpn_ds) |
                            ((3u + is_atomic) << 24);
    cseg.fm_ce_se         = ctrl_flags;

    rseg.raddr = doca_gpu_dev_verbs_bswap64(raddr);
    rseg.rkey  = rkey;

    dseg.byte_count = doca_gpu_dev_verbs_bswap32(bytes);
    dseg.lkey       = lkey;
    dseg.addr       = doca_gpu_dev_verbs_bswap64(laddr);

    if (is_atomic) {
        atseg.swap_add = doca_gpu_dev_verbs_bswap64(add);
    }

#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    asm volatile("" :: "r"(cseg.opmod_idx_opcode), "r"(cseg.qpn_ds),
                 "l"(rseg.raddr), "l"(dseg.addr), "r"(dseg.byte_count) : "memory");
#endif
    start = uct_gda_put_detail_time(trace, UCT_GDA_PUT_WQE_ENCODE, start);

    if (is_atomic) {
        doca_gpu_dev_verbs_store_wqe_seg(atseg_ptr, (uint64_t*)&(atseg));
    }

    doca_gpu_dev_verbs_store_wqe_seg(cseg_ptr, (uint64_t*)&(cseg));
    doca_gpu_dev_verbs_store_wqe_seg(rseg_ptr, (uint64_t*)&(rseg));
    doca_gpu_dev_verbs_store_wqe_seg(dseg_ptr, (uint64_t*)&(dseg));
    return uct_gda_put_detail_time(trace, UCT_GDA_PUT_WQE_STORE, start);
}

UCS_F_DEVICE bool
uct_rc_mlx5_gda_sq_boundary(const uct_rc_gdaki_dev_ep_t *ep,
                           uint64_t wqe_base, uint64_t wqe_next)
{
    return (wqe_base ^ wqe_next) & uct_rc_mlx5_load_const(&ep->sq_wqe_num);
}

UCS_F_DEVICE void uct_rc_mlx5_gda_db(uct_rc_gdaki_dev_ep_t *ep, unsigned cid,
                                     uint64_t wqe_base, unsigned count,
                                     uint64_t flags,
                                     uct_gda_put_trace *trace = nullptr)
{
    auto qp = uct_rc_mlx5_gda_get_qp(ep, cid);
    cuda::atomic_ref<uint64_t, uct_rc_gdaki_thread_scope> ref(
            qp->sq_ready_index);
    constexpr bool cta_sharing =
            uct_rc_gdaki_thread_scope == cuda::thread_scope_block;
    const uint64_t wqe_next = wqe_base + count;
    const bool skip_db      = !(flags & UCT_DEVICE_FLAG_NODELAY) &&
                              !uct_rc_mlx5_gda_sq_boundary(ep, wqe_base,
                                                           wqe_next);

    auto start = uct_gda_put_stamp(trace);
    if (!cta_sharing && skip_db) {
        doca_gpu_dev_verbs_fence_release<uct_rc_gdaki_sync_scope>();
        start = uct_gda_put_time(trace, UCT_GDA_PUT_READY_FENCE, start);
        const uint64_t wqe_base_orig = wqe_base;
        while (!ref.compare_exchange_strong(wqe_base, wqe_next,
                                            cuda::memory_order_relaxed)) {
            wqe_base = wqe_base_orig;
        }
        uct_gda_put_time(trace, UCT_GDA_PUT_READY, start);
    } else {
        /* Only the producer holding this ticket can advance the ready index. */
        while (ref.load(cta_sharing ? cuda::memory_order_acquire :
                                      cuda::memory_order_relaxed) != wqe_base) {
        }

        uct_gda_put_time(trace, UCT_GDA_PUT_READY, start);
        if (!skip_db) {
            start = uct_gda_put_stamp(trace);
            uint32_t qpn_ds = uct_rc_mlx5_load_const(&qp->qpn_ds);
            auto *db_ptr = (uint64_t*)uct_rc_mlx5_load_const(
                    (uintptr_t*)&qp->sq_db);
            auto dbrec_ptr = &qp->qp_dbrec[MLX5_SND_DBR];

#if UCT_RC_GDAKI_DEBUG_COUNTERS
            if (uct_gda_put_trace_enabled(trace)) {
                trace->rang = true;
                const uint64_t db_val =
                        doca_gpu_dev_common_prepare_db(qpn_ds, wqe_next);
                uct_gda_put_time(trace, UCT_GDA_PUT_DB_PREP, start);

                uct_gda_put_ring(trace, db_ptr, db_val, UCT_GDA_PUT_FENCE1);
                start = uct_gda_put_stamp(trace);
                doca_gpu_dev_common_update_dbr(dbrec_ptr, wqe_next);
                uct_gda_put_time(trace, UCT_GDA_PUT_DBR, start);
                uct_gda_put_ring(trace, db_ptr, db_val, UCT_GDA_PUT_FENCE2);
            } else
#endif
            {
                doca_gpu_dev_common_ring_db(db_ptr, qpn_ds, wqe_next);
                doca_gpu_dev_common_update_dbr(dbrec_ptr, wqe_next);
                doca_gpu_dev_common_ring_db(db_ptr, qpn_ds, wqe_next);
            }
        }

        start = uct_gda_put_stamp(trace);
        ref.store(wqe_next, cta_sharing ? cuda::memory_order_release :
                                         cuda::memory_order_relaxed);
        uct_gda_put_time(trace, UCT_GDA_PUT_PUBLISH, start);
    }

    if (!cta_sharing || !skip_db) {
        start = uct_gda_put_stamp(trace);
        doca_gpu_dev_verbs_fence_acquire<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_CTA>();
        uct_gda_put_time(trace, UCT_GDA_PUT_READY_FENCE, start);
    }
}

UCS_F_DEVICE bool
uct_rc_mlx5_gda_fc(const uct_rc_gdaki_dev_ep_t *ep, uint16_t wqe_idx)
{
    return !(wqe_idx & ep->sq_fc_mask);
}

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_single(
        uct_rc_gdaki_dev_ep_t *ep, const uct_device_mem_elem_t *tl_mem_elem,
        const void *address, uint32_t lkey, uint64_t remote_address,
        uint32_t rkey, size_t length, unsigned cid, uint64_t flags,
        uct_device_completion_t *tl_comp, uint32_t opcode, bool is_atomic,
        uint64_t add, uct_gda_put_trace *trace = nullptr)
{
    uct_rc_gda_completion_t *comp = &tl_comp->rc_gda;
    unsigned cflag                = 0;
    uint64_t wqe_base;
    unsigned lane_id;
    unsigned num_lanes;

    uct_dev_exec_init<level>(lane_id, num_lanes);
    auto start = uct_gda_put_stamp(trace);
    uct_rc_mlx5_gda_reserv_wqe<level>(ep, cid, 1, lane_id, wqe_base, trace);
    uct_gda_put_time(trace, UCT_GDA_PUT_RESERVE, start);
    if (wqe_base == UCT_RC_GDA_RESV_WQE_NO_RESOURCE) {
        return UCS_ERR_NO_RESOURCE;
    }

    if (lane_id == 0) {
        start = uct_gda_put_stamp(trace);
        uint16_t wqe_idx = (uint16_t)wqe_base;
        /* Return the final credit before the next deferred batch fills the SQ. */
        if ((comp != nullptr) || uct_rc_mlx5_gda_fc(ep, wqe_idx) ||
            uct_rc_mlx5_gda_sq_boundary(ep, wqe_base, wqe_base + 1)) {
            cflag = DOCA_GPUNETIO_IB_MLX5_WQE_CTRL_CQ_UPDATE;
            if (comp != nullptr) {
                comp->wqe_idx = wqe_base;
                comp->channel_id = cid;
            }
        }

#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
        asm volatile("" :: "r"(cflag) : "memory");
#endif
        auto phase = uct_gda_put_detail_time(trace, UCT_GDA_PUT_WQE_CONTROL, start);
        auto *wqe = uct_rc_mlx5_gda_get_wqe_ptr(ep, cid, wqe_idx);
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
        asm volatile("" :: "l"(reinterpret_cast<uintptr_t>(wqe)) : "memory");
#endif
        phase = uct_gda_put_detail_time(trace, UCT_GDA_PUT_WQE_SLOT, phase);
        const auto end = uct_rc_mlx5_gda_wqe_prepare_put_or_atomic(
                ep, wqe, wqe_idx, opcode, cflag, remote_address, rkey,
                reinterpret_cast<uint64_t>(address), lkey, length, is_atomic,
                add, cid, trace, phase);
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
        uct_gda_put_detail_span(trace, UCT_GDA_PUT_WQE, start, end);
#else
        uct_gda_put_time(trace, UCT_GDA_PUT_WQE, start);
#endif
    }

    uct_dev_sync<level>();

    if (lane_id == 0) {
        uct_rc_mlx5_gda_db(ep, cid, wqe_base, 1, flags, trace);
    }

    uct_dev_sync<level>();
    return UCS_INPROGRESS;
}

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_put(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *src_uct_elem,
        const uct_device_mem_elem_t *tl_mem_elem, const void *address,
        uint64_t remote_address, size_t length, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
    auto trace        = uct_gda_put_trace_start(level == UCS_DEVICE_LEVEL_THREAD);
    const auto start  = uct_gda_put_stamp(&trace);
    auto ep           = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto local_mem_elem =
            reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
                    src_uct_elem);
    auto cid = channel_id & ep->channel_mask;

    const uint32_t lkey = local_mem_elem->lkey;
    const uint32_t rkey = mem_elem->rkey;
    uct_gda_put_time(&trace, UCT_GDA_PUT_LOOKUP, start);

    const auto status = uct_rc_mlx5_gda_ep_single<level>(
            ep, tl_mem_elem, address, lkey, remote_address, rkey, length, cid,
            flags, comp, MLX5_OPCODE_RDMA_WRITE, false, 0, &trace);
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    trace.transport_begin = start;
    trace.transport_end = uct_gda_put_time(&trace, UCT_GDA_PUT_TOTAL, start);
#else
    uct_gda_put_time(&trace, UCT_GDA_PUT_TOTAL, start);
#endif
    if (uct_gda_put_trace_enabled(&trace)) {
        uct_gda_put_record(&trace, flags & UCT_DEVICE_FLAG_NODELAY,
                           status == UCS_ERR_NO_RESOURCE,
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
                           0);
        deep_ep_putbench_collect_done(uct_gda_put_stamp(&trace));
#else
                           uct_rc_mlx5_gda_get_qp(ep, cid)->sq_num);
#endif
    }
    return status;
}

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_atomic_add(
        uct_device_ep_h tl_ep, const uct_device_mem_elem_t *tl_mem_elem,
        uint64_t value, uint64_t remote_address, unsigned channel_id,
        uint64_t flags, uct_device_completion_t *comp)
{
    auto ep       = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    auto mem_elem = reinterpret_cast<const uct_ib_md_device_mem_element_t*>(
            tl_mem_elem);
    auto cid      = channel_id & ep->channel_mask;

    return uct_rc_mlx5_gda_ep_single<level>(ep, tl_mem_elem, ep->atomic_va,
                                            ep->atomic_lkey, remote_address,
                                            mem_elem->rkey, sizeof(uint64_t),
                                            cid, flags, comp,
                                            MLX5_OPCODE_ATOMIC_FA, true, value);
}

UCS_F_DEVICE void
uct_rc_mlx5_gda_qedump(const char *pfx, void *buff, ssize_t len)
{
    uint32_t *p = (uint32_t*)buff;
    size_t c;

    while (len > 0) {
        printf("%4s %#lx+%04lx:", pfx, (intptr_t)buff, p - (uint32_t*)buff);
        for (c = 0; c < 4; c++) {
            printf(" %08x", doca_gpu_dev_verbs_bswap32(p[c]));
        }
        printf("\n");
        p   += 4;
        len -= 16;
    }
}

template<ucs_device_level_t level>
UCS_F_DEVICE void uct_rc_mlx5_gda_ep_progress(uct_device_ep_h tl_ep)
{
}

template<ucs_device_level_t level>
UCS_F_DEVICE ucs_status_t uct_rc_mlx5_gda_ep_check_completion(
        uct_device_ep_h tl_ep, uct_device_completion_t *tl_comp)
{
    uct_rc_gdaki_dev_ep_t *ep = reinterpret_cast<uct_rc_gdaki_dev_ep_t*>(tl_ep);
    uct_rc_gda_completion_t *comp = &tl_comp->rc_gda;
    unsigned cid                  = comp->channel_id;
    uint16_t wqe_cnt;
    uint8_t opcode;
    uint64_t pi;

    pi = uct_rc_mlx5_gda_parse_cqe(ep, cid, &wqe_cnt, &opcode);

    /* since first message wqe_idx is 0 and initial pi is -1
       we need to cast to signed */
    if ((int64_t)pi < (int64_t)comp->wqe_idx) {
        return UCS_INPROGRESS;
    }

    if (opcode == MLX5_CQE_REQ_ERR) {
        uint16_t wqe_idx = wqe_cnt & (ep->sq_wqe_num - 1);
        auto wqe_ptr     = uct_rc_mlx5_gda_get_wqe_ptr(ep, cid, wqe_idx);
        uct_rc_mlx5_gda_qedump("WQE", wqe_ptr, 64);
        uct_rc_mlx5_gda_qedump("CQE", ep->qps[cid].cq_buff, 64);
        return UCS_ERR_IO_ERROR;
    }

    return UCS_OK;
}

#endif /* UCT_GDAKI_CUH_H */
