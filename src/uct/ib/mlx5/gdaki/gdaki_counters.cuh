#ifndef UCT_GDAKI_COUNTERS_CUH_
#define UCT_GDAKI_COUNTERS_CUH_

#ifndef UCT_RC_GDAKI_DEBUG_COUNTERS
#define UCT_RC_GDAKI_DEBUG_COUNTERS 0
#endif

#if UCT_RC_GDAKI_DEBUG_COUNTERS
#include <cstdio>

#ifndef UCT_RC_GDAKI_DEBUG_BLOCK
#define UCT_RC_GDAKI_DEBUG_BLOCK 0
#endif
#ifndef UCT_RC_GDAKI_DEBUG_WARP
#define UCT_RC_GDAKI_DEBUG_WARP 0
#endif
#ifndef UCT_RC_GDAKI_DEBUG_INTERVAL
#define UCT_RC_GDAKI_DEBUG_INTERVAL 10
#endif

static_assert(UCT_RC_GDAKI_DEBUG_INTERVAL > 0, "Counter interval must be positive");
#endif

enum uct_gda_put_stage {
    UCT_GDA_PUT_LOOKUP,
    UCT_GDA_PUT_RESERVE,
    UCT_GDA_PUT_CREDIT,
    UCT_GDA_PUT_WQE,
    UCT_GDA_PUT_READY,
    UCT_GDA_PUT_PUBLISH,
    UCT_GDA_PUT_DB_PREP,
    UCT_GDA_PUT_FENCE1,
    UCT_GDA_PUT_FENCE2,
    UCT_GDA_PUT_MMIO,
    UCT_GDA_PUT_DBR,
    UCT_GDA_PUT_READY_FENCE,
    UCT_GDA_PUT_TOTAL,
    UCT_GDA_PUT_RESERVE_PRECHECK,
    UCT_GDA_PUT_RESERVE_TICKET,
    UCT_GDA_PUT_RESERVE_CREDIT_CHECK,
    UCT_GDA_PUT_RESERVE_ROLLBACK,
    UCT_GDA_PUT_WQE_CONTROL,
    UCT_GDA_PUT_WQE_SLOT,
    UCT_GDA_PUT_WQE_ENCODE,
    UCT_GDA_PUT_WQE_STORE,
    UCT_GDA_PUT_RESERVE_POSTCHECK,
    UCT_GDA_PUT_STAGE_LAST
};

struct uct_gda_put_trace {
#if UCT_RC_GDAKI_DEBUG_COUNTERS
    bool enabled;
    bool rang = false;
    unsigned credit_polls = 0;
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    unsigned hits = 0;
    unsigned long long transport_begin, transport_end;
#endif
    unsigned long long ns[UCT_GDA_PUT_STAGE_LAST] = {};
#endif
};

UCS_F_DEVICE uct_gda_put_trace
uct_gda_put_trace_start(bool is_thread_put)
{
#if UCT_RC_GDAKI_DEBUG_COUNTERS
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    return {is_thread_put};
#else
    return {is_thread_put && (blockIdx.x == UCT_RC_GDAKI_DEBUG_BLOCK) &&
            (threadIdx.x == 32 * UCT_RC_GDAKI_DEBUG_WARP)};
#endif
#else
    return {};
#endif
}

UCS_F_DEVICE bool uct_gda_put_trace_enabled(const uct_gda_put_trace *trace)
{
#if UCT_RC_GDAKI_DEBUG_COUNTERS
    return (trace != nullptr) && trace->enabled;
#else
    return false;
#endif
}

UCS_F_DEVICE unsigned long long
uct_gda_put_stamp(const uct_gda_put_trace *trace)
{
    if (uct_gda_put_trace_enabled(trace)) {
        unsigned long long now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
        return now;
    }
    return 0;
}

UCS_F_DEVICE unsigned long long uct_gda_put_time(uct_gda_put_trace *trace,
                                  uct_gda_put_stage stage,
                                  unsigned long long start)
{
#if UCT_RC_GDAKI_DEBUG_COUNTERS
    if (uct_gda_put_trace_enabled(trace)) {
        const auto end = uct_gda_put_stamp(trace);
        trace->ns[stage] += end - start;
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
        trace->hits |= 1u << stage;
#endif
        return end;
    }
#endif
    return 0;
}

UCS_F_DEVICE unsigned long long uct_gda_put_detail_stamp(uct_gda_put_trace *trace) {
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    return uct_gda_put_stamp(trace);
#else
    return 0;
#endif
}

UCS_F_DEVICE unsigned long long uct_gda_put_detail_time(
    uct_gda_put_trace *trace, uct_gda_put_stage stage, unsigned long long start) {
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK) && UCT_RC_GDAKI_DEBUG_COUNTERS
    return uct_gda_put_time(trace, stage, start);
#else
    return 0;
#endif
}

UCS_F_DEVICE void uct_gda_put_detail_span(
    uct_gda_put_trace *trace, uct_gda_put_stage stage, unsigned long long start, unsigned long long end) {
#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK) && UCT_RC_GDAKI_DEBUG_COUNTERS
    if (uct_gda_put_trace_enabled(trace)) {
        trace->ns[stage] += end - start;
        trace->hits |= 1u << stage;
    }
#endif
}

#if UCT_RC_GDAKI_DEBUG_COUNTERS
UCS_F_DEVICE void uct_gda_put_ring(uct_gda_put_trace *trace, uint64_t *db,
                                  uint64_t val, uct_gda_put_stage fence)
{
    auto start = uct_gda_put_stamp(trace);
    doca_gpu_dev_verbs_fence_release<DOCA_GPUNETIO_VERBS_SYNC_SCOPE_GPU>();
    start = uct_gda_put_time(trace, fence, start);
#ifdef DOCA_GPUNETIO_VERBS_HAS_STORE_RELAXED_MMIO
    doca_gpu_dev_verbs_store_relaxed_mmio(db, val);
#else
    cuda::atomic_ref<uint64_t, cuda::thread_scope_system>(*db).store(
            val, cuda::memory_order_relaxed);
#endif
    uct_gda_put_time(trace, UCT_GDA_PUT_MMIO, start);
}
#endif

#if UCT_RC_GDAKI_DEBUG_COUNTERS && !defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
struct uct_gda_put_totals {
    unsigned lock;
    unsigned long long attempts;
    unsigned long long no_resource;
    unsigned long long credit_polls;
    unsigned long long max_reserve_ns;
    unsigned long long ns[UCT_GDA_PUT_STAGE_LAST];
};

__device__ static uct_gda_put_totals uct_gda_put_counters[4];
#endif

UCS_F_DEVICE void uct_gda_put_record(uct_gda_put_trace *trace, bool requested_db,
                                    bool no_resource, unsigned qpn)
{
#if UCT_RC_GDAKI_DEBUG_COUNTERS
    if (!uct_gda_put_trace_enabled(trace)) {
        return;
    }

#if defined(DEEP_EP_PUTBENCH_COUNTER_SINK)
    deep_ep_putbench_record(*trace, requested_db, no_resource);
#else
    enum { DEFERRED, EXPLICIT, BOUNDARY, RETRY };
    const unsigned kind = no_resource ? RETRY :
                          requested_db ? EXPLICIT :
                          trace->rang ? BOUNDARY : DEFERRED;
    const char *name[] = {"deferred", "explicit", "boundary", "no_resource"};
    auto &totals = uct_gda_put_counters[kind];
    cuda::atomic_ref<unsigned, cuda::thread_scope_device> lock(totals.lock);
    while (lock.exchange(1, cuda::memory_order_acquire) != 0) {
    }

    ++totals.attempts;
    totals.no_resource += no_resource;
    totals.credit_polls += trace->credit_polls;
    totals.max_reserve_ns = max(totals.max_reserve_ns,
                                trace->ns[UCT_GDA_PUT_RESERVE]);
    for (unsigned stage = 0; stage < UCT_GDA_PUT_STAGE_LAST; ++stage) {
        totals.ns[stage] += trace->ns[stage];
    }

    const bool print = (totals.attempts == 1) ||
                       (no_resource ?
                        ((totals.attempts & (totals.attempts - 1)) == 0) :
                        ((totals.attempts % UCT_RC_GDAKI_DEBUG_INTERVAL) == 0));
    const auto snapshot = print ? totals : uct_gda_put_totals{};
    lock.store(0, cuda::memory_order_release);

    if (print) {
        const auto *ns = snapshot.ns;
        const char *format =
                "UCX_PUT_DBG kind=%s block=%u warp=%u sample_qpn=%u "
                "counter=%p attempts=%llu no_resource=%llu polls=%llu "
                "uct_ns=%llu lookup_ns=%llu reserve_ns=%llu reserve_max_ns=%llu "
                "cq_ns=%llu wqe_ns=%llu "
                "ready_ns=%llu publish_ns=%llu prepns=%llu fen1ns=%llu "
                "fen2ns=%llu stons=%llu dbrns=%llu ready_fence_ns=%llu\n";
        printf(format, name[kind], blockIdx.x, threadIdx.x / 32, qpn,
               (void*)&totals, snapshot.attempts, snapshot.no_resource,
               snapshot.credit_polls, ns[UCT_GDA_PUT_TOTAL],
               ns[UCT_GDA_PUT_LOOKUP], ns[UCT_GDA_PUT_RESERVE],
               snapshot.max_reserve_ns, ns[UCT_GDA_PUT_CREDIT],
               ns[UCT_GDA_PUT_WQE], ns[UCT_GDA_PUT_READY],
               ns[UCT_GDA_PUT_PUBLISH], ns[UCT_GDA_PUT_DB_PREP],
               ns[UCT_GDA_PUT_FENCE1], ns[UCT_GDA_PUT_FENCE2],
               ns[UCT_GDA_PUT_MMIO], ns[UCT_GDA_PUT_DBR],
               ns[UCT_GDA_PUT_READY_FENCE]);
    }
#endif
#endif
}

#endif
