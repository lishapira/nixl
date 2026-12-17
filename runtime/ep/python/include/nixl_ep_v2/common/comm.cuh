// SPDX-FileCopyrightText: Copyright (c) 2025 DeepSeek
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: MIT AND Apache-2.0

#pragma once

#include <cooperative_groups.h>
#include <type_traits>

#include <nixl_ep_v2/common/ptx.cuh>
#include <nixl_ep_v2/common/layout.cuh>
#include <nixl_ep_v2/common/nixl_transport.cuh>
#include <nixl_ep_v2/common/topology.cuh>

namespace nixl::runtime::ep::elastic::comm {

static constexpr int64_t kNumOneSecCycles = 2000000000;  // An approximation of the GPU clock at 2000 MHz

// Some reserved tags
static constexpr int kKernelBarrierTag = 1;
static constexpr int kHybridDispatchTag0 = 6;
static constexpr int kHybridDispatchTag1 = 7;
static constexpr int kHybridCombineTag0 = 8;
static constexpr int kDirectDispatchTag = 9;
static constexpr int kDirectCombineTag = 10;

template <int64_t kNumTimeoutCycles, typename func_t>
__device__ __forceinline__ void timeout_while(const func_t& func, int64_t start_clock = 0) {
    // User may share a start clock for multiple waits
    if (start_clock == 0)
        start_clock = clock64();

    while (true) {
        const bool timeout = clock64() - start_clock >= kNumTimeoutCycles;
        if (func(timeout))
            break;

        if (timeout) {
            // Wait another 1 second to let all threads print information and trap
            start_clock = clock64();
            while (clock64() - start_clock < kNumOneSecCycles) {}
            ptx::trap();
        }
    }
}

// Strided wait: `func(i, is_last_check)` for every `i` of this thread's stride, one timeout budget for the loop
template <int64_t kNumTimeoutCycles, typename func_t>
__device__ __forceinline__ void timeout_while_strided(int begin, int end, int stride, const func_t& func) {
    const auto start_clock = clock64();
    for (int i = begin; i < end; i += stride)
        timeout_while<kNumTimeoutCycles>([&](bool is_last_check) { return func(i, is_last_check); }, start_clock);
}

// The fault mask entry of a peer, loaded at each check: a peer wait of this kernel can mask it
__device__ __forceinline__ bool is_masked(const layout::WorkspaceLayout& workspace, int world_rank) {
    return ptx::ld_volatile<int>(workspace.get_mask_ptr(world_rank)) != 0;
}

// A peer wait with the timers of `timeout_while`: true once `func()` passes. On timeout, a wait given the peer's fault
// mask entry masks the peer and returns false, and only the thread that made the mark prints; without one (hybrid
// mode) it prints and traps
template <int64_t kNumTimeoutCycles, typename func_t, typename print_t>
__device__ __forceinline__ bool peer_wait(int* mask_ptr, const func_t& func, const print_t& print_timeout,
                                          int64_t start_clock = 0) {
    if (start_clock == 0)
        start_clock = clock64();

    while (true) {
        const bool timeout = clock64() - start_clock >= kNumTimeoutCycles;
        if (func())
            return true;

        if (timeout) {
            if (mask_ptr != nullptr) {
                if (atomicExch(mask_ptr, 1) == 0)
                    print_timeout();
                return false;
            }

            // Wait another 1 second to let all threads print information and trap
            print_timeout();
            start_clock = clock64();
            while (clock64() - start_clock < kNumOneSecCycles) {}
            ptx::trap();
        }
    }
}

// A status-bearing atomic retires this peer/channel's earlier RDMA operations as well as the atomic itself.
template <int64_t kNumTimeoutCycles>
__device__ __forceinline__ void red_add_rel_and_wait(const nixl::NIXLTransport& transport, int64_t* word,
                                                     const int64_t value, const int world_rank, const int64_t start_clock = 0) {
    nixlGpuXferStatusH completion;
    const bool rdma = transport.get_p2p_ptr(word, world_rank) == nullptr;
    transport.red_add_rel(word, value, world_rank, rdma ? &completion : nullptr);
    if (rdma)
        timeout_while<kNumTimeoutCycles>([&](bool is_last_check) {
            const auto status = nixlGpuGetXferStatus<nixl_gpu_level_t::THREAD>(completion);
            if (status == NIXL_SUCCESS)
                return true;
            if (status != NIXL_IN_PROG or is_last_check) {
                printf("NIXL EP completion %s, world rank %d, peer %d, channel %u, status %d; "
                       "all old-world peers must remain connected until the drain completes\n",
                       status == NIXL_IN_PROG ? "timeout" : "error", transport.ctx.world_rank, world_rank,
                       transport.channel, static_cast<int>(status));
                if (status != NIXL_IN_PROG)
                    ptx::trap();
            }
            return false;
        }, start_clock);
}

// Channel 0 for notify warps and mapped-only or one-channel contexts; otherwise stripe over the fixed launch grid.
template <int kNumLaunchSMs, int kNumChannelsPerSM, bool kWithNotifyWarps = false>
__device__ __forceinline__ int get_channel_idx(int sm_idx, int channel_in_sm_idx,
                                               int num_channels, bool is_notify_warp = false) {
    if (num_channels <= 1)
        return 0;

    // The notify warp always use 1 SM and 1 channel
    if (is_notify_warp)
        return 0;

    // Data channels
    constexpr int kChannelStartIdx = static_cast<int>(kWithNotifyWarps);
    const int num_available_channels = num_channels - kChannelStartIdx;
    if (kNumLaunchSMs <= num_available_channels) {
        // A single SM uses an entire channel
        // e.g., 3 SMs and 10 channels
        // SM 0: 0 3 6 9
        // SM 1: 1 4 7
        // SM 2: 2 5 8
        const int num_channels_in_sm = (num_available_channels / kNumLaunchSMs) + (sm_idx < (num_available_channels % kNumLaunchSMs));
        return kChannelStartIdx + sm_idx + (channel_in_sm_idx % num_channels_in_sm) * kNumLaunchSMs;
    } else {
        // All SMs share all channels
        const auto global_channel_idx = sm_idx * kNumChannelsPerSM + channel_in_sm_idx;
        return kChannelStartIdx + (global_channel_idx % num_available_channels);
    }
}

enum class Leg { kScaleup, kScaleout };

// One leg of the per-peer barrier, run by the calling block: thread `t` arrives on peer position `t` of the leg (a scale-up
// position of our domain, or a domain at our position) by incrementing the peer's arrival word for us, then
// waits until our word for the peer reaches the same count. Masked peers are skipped; nothing is reset on a mask change (a connect or `clean_mask_buffer` restarts a pair's words, host side).
// In direct mode, peers in the fault mask are skipped too, and a timeout masks the peer instead of trapping.
template <int kNumThreads, int64_t kNumTimeoutCycles, int kTag, int kNumMaxScaleupRanks,
          bool kWaitForLocalCompletion = false>
__device__ __forceinline__ void peer_barrier_leg_rt(const nixl::NIXLTransport& transport,
                                                    const layout::WorkspaceLayout& workspace,
                                                    const topology::EPTopology& topo,
                                                    Leg leg, int thread_idx) {
    const bool scaleout_leg = leg == Leg::kScaleout;
    const int my_world_rank = transport.ctx.world_rank;
    const int num_ranks = scaleout_leg ? topo.num_scaleout_ranks : topo.num_scaleup_ranks;
    EP_STATIC_ASSERT(kNumMaxScaleupRanks <= kNumThreads and topology::kNumMaxScaleoutRanksCap <= kNumThreads, "Insufficient threads for one arrival per peer");
    if (thread_idx < num_ranks) {
        const bool active = scaleout_leg ? topo.is_scaleout_active(thread_idx) : topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, thread_idx);
        const int world_rank = scaleout_leg ?
            topology::scaleout_peer<kNumMaxScaleupRanks>(topo, thread_idx) :
            topology::scaleup_peer<kNumMaxScaleupRanks>(topo, thread_idx);
        const bool direct = topo.mode == topology::kModeDirect;
        if (active and world_rank != my_world_rank and not (direct and is_masked(workspace, world_rank))) {
            // Expect one more arrival from the peer
            const auto expected_ptr = workspace.get_peer_barrier_expected_ptr(world_rank);
            const int64_t expected = *expected_ptr + 1;
            *expected_ptr = expected;

            if constexpr (kWaitForLocalCompletion)
                red_add_rel_and_wait<kNumTimeoutCycles>(transport, workspace.get_peer_barrier_signal_ptr(my_world_rank), 1, world_rank);
            else
                transport.red_add_rel(workspace.get_peer_barrier_signal_ptr(my_world_rank), int64_t(1), world_rank);

            // Wait for the peer's arrival
            const auto signal_ptr = workspace.get_peer_barrier_signal_ptr(world_rank);
            peer_wait<kNumTimeoutCycles>(direct ? workspace.get_mask_ptr(world_rank) : nullptr, [=]() {
                return ptx::ld_acquire_sys<int64_t>(signal_ptr) >= expected;
            }, [=]() {
                printf("NIXL EP adaptive peer barrier timeout, tag: %d, leg: %s, scale-out: %d/%d, scale-up: %d/%d, "
                       "peer position: %d (world rank %d), signal: %lld, expected: %lld%s\n", kTag, scaleout_leg ? "scale-out" : "scale-up",
                       topo.scaleout_rank_idx, topo.num_scaleout_ranks, topo.scaleup_rank_idx, topo.num_scaleup_ranks, thread_idx, world_rank,
                       static_cast<long long>(ptx::ld_acquire_sys<int64_t>(signal_ptr)), static_cast<long long>(expected), direct ? "; peer masked" : "");
            });
        }
    }
    __syncthreads();
}

// Direct peers exchange READY (+1) at entry and ARRIVED (+1) after outgoing stores. A combine into separate rows
// skips READY for a peer whose previous direct dispatch ARRIVED proves that its preceding reduction finished.
// Hybrid barriers advance by one. Only reconnect and `clean_mask_buffer` reset the pair's signal, expectation and
// dispatch marker.
// A direct peer wait that times out masks the peer and returns false.
template <int64_t kNumTimeoutCycles, int kTag>
__device__ __forceinline__ bool peer_signal_wait_rt(const layout::WorkspaceLayout& workspace, const topology::EPTopology& topo,
                                                     int pos, int world_rank, int64_t threshold,
                                                     bool arrived) {
    const auto signal_ptr = workspace.get_peer_barrier_signal_ptr(world_rank);
    return peer_wait<kNumTimeoutCycles>(workspace.get_mask_ptr(world_rank), [=]() {
        return ptx::ld_acquire_sys<int64_t>(signal_ptr) >= threshold;
    }, [=]() {
        printf("NIXL EP direct peer %s timeout, tag: %d, scale-out: %d/%d, scale-up: %d/%d, "
               "block: %d, warp: %d, peer position: %d (world rank %d), signal: %lld, expected: %lld; peer masked\n",
               arrived ? "arrived" : "ready", kTag, topo.scaleout_rank_idx, topo.num_scaleout_ranks,
               topo.scaleup_rank_idx, topo.num_scaleup_ranks, static_cast<int>(blockIdx.x),
               static_cast<int>(threadIdx.x / 32), pos, world_rank,
               static_cast<long long>(ptx::ld_acquire_sys<int64_t>(signal_ptr)), static_cast<long long>(threshold));
    });
}

constexpr int kZeroCopyEligible = 1;
constexpr int kSmallCombineEligible = 2;

__device__ __forceinline__ bool skip_combine_ready(const layout::WorkspaceLayout& workspace, int peer, bool separate_buffer) {
    return separate_buffer and *workspace.get_dispatch_arrived_epoch_ptr(peer) == *workspace.get_peer_barrier_expected_ptr(peer) + 1;
}

template <int kNumThreads, int kNumMaxScaleupRanks, typename PublishReady>
__device__ __forceinline__ void peer_ready_publish_rt(const nixl::NIXLTransport& transport, const layout::WorkspaceLayout& workspace,
                                                      const topology::EPTopology& topo, int sm_idx, int thread_idx,
                                                      PublishReady publish_ready) {
    if (sm_idx != 0)
        return;
    for (int pos = thread_idx; pos < topo.num_scaleup_ranks; pos += kNumThreads) {
        if (pos == topo.scaleup_rank_idx or not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, pos))
            continue;
        // A peer in the fault mask gets no flags and no READY
        const int peer = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, pos);
        if (not is_masked(workspace, peer) and publish_ready(peer))
            transport.red_add_rel(workspace.get_peer_barrier_signal_ptr(transport.ctx.world_rank), int64_t{1}, peer);
    }
}

// Per-thread mask: every thread that issues a remote store acquires the destination itself, once per launch.
// A destination in the fault mask at that acquire is skipped: it gets none of the thread's stores in this launch.
template <int kNumMaxScaleupRanks>
struct AcquiredReadyMask {
    static constexpr int kNumWords = (kNumMaxScaleupRanks + 63) / 64;
    uint64_t words[kNumWords] = {};
    uint64_t skipped_words[kNumWords] = {};

    __device__ __forceinline__ bool set(int pos) {
        const uint64_t bit = 1ull << (pos & 63);
        bool was_clear = false;
        #pragma unroll
        for (int i = 0; i < kNumWords; ++ i) {
            if ((pos >> 6) == i) {
                was_clear = (words[i] & bit) == 0;
                words[i] |= bit;
            }
        }
        return was_clear;
    }

    __device__ __forceinline__ void set_skipped(int pos) {
        #pragma unroll
        for (int i = 0; i < kNumWords; ++ i) {
            if ((pos >> 6) == i)
                skipped_words[i] |= 1ull << (pos & 63);
        }
    }

    __device__ __forceinline__ bool is_skipped(int pos) const {
        bool skipped = false;
        #pragma unroll
        for (int i = 0; i < kNumWords; ++ i) {
            if ((pos >> 6) == i)
                skipped = (skipped_words[i] >> (pos & 63)) & 1;
        }
        return skipped;
    }
};

// Whether this thread may store to the destination: a peer in the fault mask is not waited for, and a READY wait that
// times out masks it
template <int64_t kNumTimeoutCycles, int kTag, int kNumMaxScaleupRanks>
__device__ __forceinline__ bool peer_ready_acquire_rt(AcquiredReadyMask<kNumMaxScaleupRanks>& acquired,
                                                      const layout::WorkspaceLayout& workspace,
                                                      const topology::EPTopology& topo, int pos, bool separate_buffer = false) {
    if (pos == topo.scaleup_rank_idx)
        return true;
    if (not acquired.set(pos))
        return not acquired.is_skipped(pos);
    const int world_rank = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, pos);
    const bool usable = not is_masked(workspace, world_rank) and
        (skip_combine_ready(workspace, world_rank, separate_buffer) or
         peer_signal_wait_rt<kNumTimeoutCycles, kTag>(workspace, topo, pos, world_rank,
                                                     *workspace.get_peer_barrier_expected_ptr(world_rank) + 1, false));
    if (not usable)
        acquired.set_skipped(pos);
    return usable;
}

// Complete every thread's TMA stores before arriving on the local grid counter. The last block observes all
// completed stores; a reducing CTA barrier propagates that acquire to its signaling and counter-reset lanes.
// No block polls the counter, so the last block resets it to zero for the next direct launch.
template <int kNumThreads, int kBarrierIndex>
__device__ __forceinline__ bool direct_grid_arrive(unsigned* grid_counter, int num_blocks) {
    ptx::tma_store_commit();
    ptx::tma_store_wait();
    ptx::cta_barrier<kNumThreads>(kBarrierIndex);
    bool arrived_last = false;
    if (threadIdx.x == 0) {
        arrived_last = ptx::atom_add_acq_rel_gpu(grid_counter, 1u) + 1 == static_cast<unsigned>(num_blocks);
        if (arrived_last)
            ptx::st_relaxed_gpu(grid_counter, 0u);
    }
    return ptx::cta_barrier_or<kNumThreads>(kBarrierIndex, arrived_last);
}

// The last block exchanges ARRIVED with every active peer, including those with no payload. When READY is
// required, it acquires READY before signaling ARRIVED. All writers finish reading expectations before grid arrival.
// A peer in the fault mask gets no READY wait and no ARRIVED, and its expectation and dispatch marker stay.
// `on_peer_ready(pos, world_rank)` runs for every peer whose READY count is reached, in the fault mask or not; a peer
// that was in it before the call may have a stale count.
template <int64_t kNumTimeoutCycles, int kTag, int kNumMaxScaleupRanks, typename OnPeerReady = decltype(nullptr)>
__device__ __forceinline__ void peer_arrived_exchange_rt(const nixl::NIXLTransport& transport,
                                                         const layout::WorkspaceLayout& workspace,
                                                         const topology::EPTopology& topo, int lane_idx, bool separate_buffer = false,
                                                         OnPeerReady on_peer_ready = nullptr) {
    constexpr bool kHasPeerReady = not std::is_same_v<OnPeerReady, decltype(nullptr)>;
    for (int pos = lane_idx; pos < topo.num_scaleup_ranks; pos += 32) {
        if (pos == topo.scaleup_rank_idx or not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, pos))
            continue;
        const int world_rank = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, pos);
        const int64_t ready = *workspace.get_peer_barrier_expected_ptr(world_rank) + 1;
        if (is_masked(workspace, world_rank)) {
            if constexpr (kHasPeerReady) {
                if (ptx::ld_acquire_sys<int64_t>(workspace.get_peer_barrier_signal_ptr(world_rank)) >= ready)
                    on_peer_ready(pos, world_rank);
            }
            continue;
        }
        if (not skip_combine_ready(workspace, world_rank, separate_buffer) and
            not peer_signal_wait_rt<kNumTimeoutCycles, kTag>(workspace, topo, pos, world_rank, ready, false))
            continue;
        if constexpr (kHasPeerReady)
            on_peer_ready(pos, world_rank);
        transport.red_add_rel(workspace.get_peer_barrier_signal_ptr(transport.ctx.world_rank), int64_t{1}, world_rank);
    }
    for (int pos = lane_idx; pos < topo.num_scaleup_ranks; pos += 32) {
        if (pos == topo.scaleup_rank_idx or not topology::is_scaleup_active<kNumMaxScaleupRanks>(topo, pos))
            continue;
        const int world_rank = topology::scaleup_peer<kNumMaxScaleupRanks>(topo, pos);
        if (is_masked(workspace, world_rank))
            continue;
        const auto expected_ptr = workspace.get_peer_barrier_expected_ptr(world_rank);
        const int64_t expected = *expected_ptr + (skip_combine_ready(workspace, world_rank, separate_buffer) ? 1 : 2);
        if (not peer_signal_wait_rt<kNumTimeoutCycles, kTag>(workspace, topo, pos, world_rank, expected, true))
            continue;
        if constexpr (kTag == kDirectDispatchTag)
            *workspace.get_dispatch_arrived_epoch_ptr(world_rank) = expected + 1;
        *expected_ptr = expected;
    }
    __syncwarp();
}

// All launched blocks synchronize; SM 0 barriers over NVLink and SM 1 over rail peers when both legs are needed.
// Each receiver consumes dispatch records/counts and combine rows (including its stream-ordered epilogue)
// before the next entry barrier, which permits sender-buffer reuse without local RDMA completion waits.
// Retiring peers additionally requires the standalone barrier to drain every RDMA channel.
template <int kNumThreads, int64_t kNumTimeoutCycles, int kTag, int kNumMaxScaleupRanks,
          bool kFlushStores = true, bool kSyncAtStart = true, bool kSyncAtEnd = true>
__device__ __forceinline__ void gpu_barrier_rt(const nixl::NIXLDeviceContext& ctx,
                                               const layout::WorkspaceLayout& workspace,
                                               const topology::EPTopology& topo,
                                               int sm_idx, int thread_idx,
                                               bool do_scaleout = true) {
    // A general TMA store wait to prevent proxy memory issues
    if constexpr (kFlushStores) {
        ptx::tma_store_commit();
        ptx::tma_store_wait();
        __syncwarp();
    }

    // All the SMs should wait
    if constexpr (kSyncAtStart) {
        cooperative_groups::this_grid().sync();
    } else {
        EP_STATIC_ASSERT(not kFlushStores, "No data to be flushed");
    }

    do_scaleout &= topo.num_active_scaleout_ranks() > 1;
    const bool do_scaleup = topo.num_active_scaleup_ranks() > 1;

    // Barrier arrivals go on channel 0
    const nixl::NIXLTransport barrier_transport(ctx, 0);
    const auto leg = [&](Leg which) {
        peer_barrier_leg_rt<kNumThreads, kNumTimeoutCycles, kTag, kNumMaxScaleupRanks>(
            barrier_transport, workspace, topo, which, thread_idx);
    };
    if (do_scaleup and do_scaleout) {
        if (sm_idx == 0)
            leg(Leg::kScaleup);
        else if (sm_idx == 1)
            leg(Leg::kScaleout);
    } else if (sm_idx == 0 and do_scaleup) {
        leg(Leg::kScaleup);
    } else if (sm_idx == 0 and do_scaleout) {
        leg(Leg::kScaleout);
    }

    // All the SMs should wait
    if constexpr (kSyncAtEnd)
        cooperative_groups::this_grid().sync();
}

}  // namespace nixl::runtime::ep::elastic::comm
