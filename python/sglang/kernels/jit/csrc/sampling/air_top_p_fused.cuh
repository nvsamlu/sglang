/*
 * mtpk-2 (campaign, M4 F1): FlashInfer's deterministic AIR top-p threshold search (air_top_p.cuh: Init + 3 radix
 * passes, 4 launches) in one search launch, bit for bit, followed by the multi-CTA apply step of
 * top_p_renorm_multi_cta.cuh.
 *
 * Why it is bitwise: with is_deterministic, every bin of a pass histogram is an exact integer (the sum of the 23-bit
 * mantissas of the bin's elements, which share one exponent, plus their count), so neither the CTA layout nor the
 * atomic order changes any bin. The only floating-point math of the search is the last CTA's per-pass scan (the
 * 2048-bin cooperative-groups warp reduce, the blockSum update and thread 0's serial walk), copied here verbatim with
 * the same 512-thread block, in a module built with --use_fast_math as the stock one. The threshold
 * (Counter::kthValueBits) is therefore identical, and the apply step is the stock multi-CTA one.
 *
 * Layout: grid (kCtas, rows), 512 threads. CTA c of a row keeps its contiguous slice of the row in shared memory for
 * all three passes (the stock passes 1-2 re-read the row or a filtered copy from global). Between passes the row's
 * last-arriving CTA (atomicInc on Counter::finishedBlockCnt, as stock) runs the scan, then releases a per-row flag the
 * row's other CTAs wait on. Every CTA must be co-resident: the host falls back to the stock 4-launch search when
 * rows * kCtas exceeds the device's occupancy for this kernel.
 */
#pragma once

#include "top_p_renorm_multi_cta.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/atomic>

#include <atomic>

namespace sglang {

namespace air_fused {

namespace air = flashinfer::sampling::air_top_p;
using air::AccT;
using air::IdxT;

constexpr int kBlock = air::BLOCK_SIZE;  // 512, as the stock radix kernel (the scan's warp layout depends on it)
constexpr int kBuckets = air::NUM_BUCKETS;
constexpr int kPasses = air::NUM_PASSES<float>;
static_assert(kBlock == 512 && kBuckets == 2048 && kPasses == 3);

// AirTopPRenormInitKernel, plus the per-row pass flags of the fused search.
__global__ void init_kernel(
    air::Counter<float>* counters,
    int len,
    const float* in,
    const float* top_p_arr,
    uint64_t* histograms,
    IdxT* count_histograms,
    uint32_t* flags) {
  const auto row = blockIdx.x;
  air::Counter<float>* counter = counters + row;
  if (threadIdx.x == 0) {
    counter->in = in + static_cast<size_t>(row) * len;
    counter->len = len;
    counter->oriLen = len;
    counter->previousLen = len;
    counter->p = top_p_arr[row];
    counter->sum = 0;
    counter->kthValueBits = 0;
    counter->finishedBlockCnt = 0;
    counter->filterCnt = 0;
    flags[row] = 0;
  }
  uint64_t* hist = histograms + static_cast<size_t>(row) * kBuckets;
  IdxT* cnt = count_histograms + static_cast<size_t>(row) * kBuckets;
  for (int i = threadIdx.x; i < kBuckets; i += blockDim.x) {
    hist[i] = 0;
    cnt[i] = 0;
  }
}

SGL_DEVICE uint32_t ld_acquire(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

SGL_DEVICE void st_release(uint32_t* p, uint32_t v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Debug stamps (dbg != nullptr): thread 0 records clock64 and %globaltimer at fixed slots, [row][cta][kSlots][2].
constexpr int kSlots = 32;
SGL_DEVICE void stamp(long long* dbg, int slot) {
  if (dbg != nullptr && threadIdx.x == 0) {
    long long g;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
    const size_t at = ((static_cast<size_t>(blockIdx.y) * gridDim.x + blockIdx.x) * kSlots + slot) * 2;
    dbg[at] = clock64();
    dbg[at + 1] = g;
  }
}

// Dynamic shared memory: per-CTA split-mantissa bins (2 x 2048 u32, the stock split layout), counts (2048 i32), then
// the CTA's slice of the row.
template <uint32_t kCtas>
__global__ void __launch_bounds__(kBlock) fused_search_kernel(
    air::Counter<float>* __restrict__ counters,
    uint64_t* __restrict__ histograms,
    IdxT* __restrict__ count_histograms,
    uint32_t* __restrict__ flags,
    const float* __restrict__ probs,
    uint32_t d,
    uint32_t chunk,
    long long* dbg) {
  stamp(dbg, 0);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  uint32_t* parts = reinterpret_cast<uint32_t*>(smem_raw);         // [2 * kBuckets]: hi, lo
  IdxT* cnt_smem = reinterpret_cast<IdxT*>(parts + 2 * kBuckets);  // [kBuckets]
  float* slice = reinterpret_cast<float*>(cnt_smem + kBuckets);    // [chunk]
  // The scan's histogram values (stock: histValueSmem aliases the bins); this CTA's bins are merged by then.
  AccT* hist_value = reinterpret_cast<AccT*>(parts);

  constexpr int WARP_SIZE = 32;
  constexpr int WARP_COUNT = kBuckets / WARP_SIZE;
  __shared__ AccT warpSum[WARP_COUNT];
  __shared__ cuda::atomic<AccT, cuda::thread_scope_block> blockSum;
  __shared__ int is_last_smem;
  __shared__ IdxT len_smem;

  const uint32_t row = blockIdx.y;
  const uint32_t cta = blockIdx.x;
  air::Counter<float>* counter = counters + row;
  uint64_t* histogram = histograms + static_cast<size_t>(row) * kBuckets;
  IdxT* count_histogram = count_histograms + static_cast<size_t>(row) * kBuckets;
  uint32_t* flag = flags + row;

  // this CTA's slice of the row, staged once
  const uint32_t begin = cta * chunk;
  const uint32_t end = min(d, begin + chunk);
  const uint32_t n = end > begin ? end - begin : 0;
  const float* src = probs + static_cast<size_t>(row) * d + begin;
  if ((n % 4 == 0) && (reinterpret_cast<uintptr_t>(src) % 16 == 0)) {
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(slice);
    for (uint32_t i = threadIdx.x; i < n / 4; i += kBlock) d4[i] = s4[i];
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += kBlock) slice[i] = src[i];
  }

  stamp(dbg, 1);
  for (int pass = 0; pass < kPasses; ++pass) {
    const int sb0 = 2 + pass * 9;
    // the row's length at the start of the pass, as every stock radix CTA reads it at entry
    if (threadIdx.x == 0) len_smem = __ldcg(&counter->len);
    for (int i = threadIdx.x; i < kBuckets; i += kBlock) {
      parts[i] = 0;
      parts[kBuckets + i] = 0;
      cnt_smem[i] = 0;
    }
    __syncthreads();
    const IdxT currentLen = len_smem;
    stamp(dbg, sb0 + 0);
    if (currentLen == 0) return;  // stock: every CTA of the pass returns, nothing changes

    const int startBit = air::calcStartBit<float>(pass);
    const uint32_t mask = air::calcMask<float>(pass);
    const uint32_t kthValueBits = pass == 0 ? 0u : __ldcg(&counter->kthValueBits);
    const int previousStartBit = pass == 0 ? 0 : air::calcStartBit<float>(pass - 1);
    for (uint32_t i = threadIdx.x; i < n; i += kBlock) {
      const float value = slice[i];
      if (pass != 0) {
        const uint32_t previousBits = (air::twiddleIn(value, false) >> previousStartBit) << previousStartBit;
        if (previousBits != kthValueBits) continue;
      }
      const int bucket = air::calcBucket<float>(value, startBit, mask);
      const uint32_t m = air::calcMantissa(value);
      atomicAdd(parts + bucket, m >> air::MANTISSA_LO_BITS);
      atomicAdd(parts + kBuckets + bucket, m & ((1u << air::MANTISSA_LO_BITS) - 1));
      atomicAdd(cnt_smem + bucket, static_cast<IdxT>(1));
    }
    __syncthreads();
    stamp(dbg, sb0 + 1);
    // merge into the row's integer bins (exact; order-free)
    for (int i = threadIdx.x; i < kBuckets; i += kBlock) {
      const unsigned long long sum =
          (static_cast<unsigned long long>(parts[i]) << air::MANTISSA_LO_BITS) + parts[kBuckets + i];
      if (sum != 0) atomicAdd(reinterpret_cast<unsigned long long*>(histogram + i), sum);
      if (cnt_smem[i] != 0) atomicAdd(count_histogram + i, cnt_smem[i]);
    }
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
      const uint32_t finished = atomicInc(&counter->finishedBlockCnt, kCtas - 1);
      is_last_smem = (finished == kCtas - 1) ? 1 : 0;
    }
    __syncthreads();
    stamp(dbg, sb0 + 2);
    if (is_last_smem) {
      stamp(dbg, 29 + 0 * 0 + (pass == 0 ? 0 : pass == 1 ? 1 : 2));
      __threadfence();
      AccT currentSum = pass == 0 ? AccT(0) : __ldcg(&counter->sum);
      // ---- stock AirTopPRenormRadixKernel last-block scan (deterministic), verbatim but for the loads ----
      const uint32_t bvPrefix = __ldcg(&counter->kthValueBits);
      for (int i = threadIdx.x; i < kBuckets; i += kBlock) {
        const uint64_t value = __ldcg(reinterpret_cast<const unsigned long long*>(histogram + i));
        const IdxT count = __ldcg(count_histogram + i);
        cnt_smem[i] = count;  // the serial walk below reads the row's counts from here
        if (count != 0) {
          const uint32_t sb = air::calcStartBit<float>(pass);
          uint32_t bv = bvPrefix;
          if (pass == 0) bv = static_cast<uint32_t>(i) << sb;
          hist_value[i] = air::calcFloatValue(
              static_cast<uint32_t>(count), air::calcExponent(air::twiddleOut<float>(bv, false)), value);
        } else {
          hist_value[i] = 0.0f;
        }
      }
      __syncthreads();
      stamp(dbg, sb0 + 3);
      namespace cg = cooperative_groups;
      cg::thread_block block = cg::this_thread_block();
      cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
      AccT* histPtr = hist_value;
      for (int i = threadIdx.x; i < kBuckets; i += kBlock)
        cg::reduce_store_async(warp, warpSum + i / WARP_SIZE, histPtr[i], cg::plus<float>{});
      __syncthreads();
      if (threadIdx.x < WARP_SIZE) {
        cg::reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
        cg::reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
      }
      __syncthreads();
      stamp(dbg, sb0 + 4);
      if (pass == 0) currentSum = blockSum * __ldcg(&counter->p);
      if (threadIdx.x == 0) {
        AccT prev = 0;
        int targetStep = 0;
        for (int i = 0; i < WARP_COUNT; i++) {
          if (warpSum[i]) {
            targetStep = i;
            if ((prev + warpSum[i]) >= currentSum) break;
            prev += warpSum[i];
          }
        }
        int targetIdx = 0;
        for (int i = targetStep * WARP_SIZE; i < kBuckets; i++) {
          if (cnt_smem[i]) {
            targetIdx = i;
            if ((prev + histPtr[i]) >= currentSum) break;
            prev += histPtr[i];
          }
        }
        counter->sum = currentSum - prev;
        counter->len = cnt_smem[targetIdx];
        const uint32_t bucket = static_cast<uint32_t>(targetIdx);
        counter->kthValueBits = bvPrefix | (bucket << air::calcStartBit<float>(pass));
      }
      __syncthreads();
      stamp(dbg, sb0 + 5);
      if (pass != kPasses - 1) {
        for (int i = threadIdx.x; i < kBuckets; i += kBlock) {
          histogram[i] = 0;
          count_histogram[i] = 0;
        }
      }
      if (threadIdx.x == 0) {
        counter->previousLen = currentLen;
        counter->filterCnt = 0;
      }
      // ---- end of the stock scan ----
      __syncthreads();
      __threadfence();
      stamp(dbg, sb0 + 6);
      if (threadIdx.x == 0) st_release(flag, static_cast<uint32_t>(pass + 1));
    } else {
      if (threadIdx.x == 0) {
        while (ld_acquire(flag) < static_cast<uint32_t>(pass + 1)) {
        }
      }
      __syncthreads();
      stamp(dbg, sb0 + 7);
    }
  }
}

inline auto smem_bytes(uint32_t chunk) -> size_t {
  return (2 * kBuckets) * sizeof(uint32_t) + kBuckets * sizeof(IdxT) + static_cast<size_t>(chunk) * sizeof(float);
}

// ---------------------------------------------------------------------------------------------------------------
// F1b: the search on one thread-block cluster per row (kCl = 8 or 16 CTAs), no global histograms, flags or init.
//
// Per pass: (1) each CTA bins its smem slice with the stock split-mantissa u32 atomics (hi = m >> 12, lo = m & 4095,
// count; exact while a CTA holds < 2^20 elements, the stock MAX_SPLIT_MANTISSA_LEN); (2) cluster barrier; (3) CTA r
// owns buckets [r * kPer, (r + 1) * kPer): all its threads read the kCl CTAs' bins of those buckets over DSMEM (4 or 2
// source groups per bucket, combined in smem; integer adds: exact and order-free, so equal to the stock global u64 /
// count bins). (A packed u64 (count << 48 | mantissa) smem atomic was tried first: 12.3 us for pass 0 under bucket
// contention vs ~1.8 us split.) It then computes
// the stock hist value (calcFloatValue) and the stock per-32-bucket warp sum (the same cg::reduce_store_async on the
// same lane = bucket % 32 layout), and writes {value, count} and its warp sums into every CTA of the cluster;
// (4) cluster barrier; (5) every CTA runs the stock blockSum reduce and thread 0's serial walk on identical data, so
// every CTA holds the same threshold state (no broadcast). The walk keeps the stock sequential order and branches;
// its operands are loaded into registers first. Rank 0 writes Counter::kthValueBits, the only field the apply step
// reads. Clusters are co-scheduled by the hardware: no cross-cluster wait, so no co-residency condition.
struct __align__(8) MergedBin {
  AccT value;
  IdxT count;
};
static_assert(sizeof(MergedBin) == 8);

constexpr uint32_t kMaxClusterChunk = (1u << (32 - air::MANTISSA_LO_BITS)) - 1;  // split bins stay exact

// Dynamic shared memory, in this order (keeps 8-byte and 16-byte alignment): merge partials u64 [kBlock], merged bins
// [kBuckets], local bins hi / lo / count u32 [3 * kBuckets], partial counts u32 [kBlock], warp sums [64], the slice.
inline auto cluster_smem_bytes(uint32_t chunk) -> size_t {
  return kBlock * sizeof(unsigned long long) + kBuckets * sizeof(MergedBin) + 3 * kBuckets * sizeof(uint32_t) +
         kBlock * sizeof(uint32_t) + (kBuckets / 32) * sizeof(AccT) + static_cast<size_t>(chunk) * sizeof(float);
}

template <uint32_t kCl>
__global__ void __launch_bounds__(kBlock) cluster_search_kernel(
    air::Counter<float>* __restrict__ counters,
    const float* __restrict__ probs,
    const float* __restrict__ top_p_arr,
    uint32_t d,
    uint32_t chunk,
    long long* dbg) {
  constexpr int WARP_SIZE = 32;
  constexpr int WARP_COUNT = kBuckets / WARP_SIZE;  // 64
  constexpr uint32_t kPer = kBuckets / kCl;         // buckets this CTA merges
  static_assert(kBuckets % kCl == 0 && kPer % WARP_SIZE == 0 && kPer <= kBlock);
  namespace cg = cooperative_groups;
  cg::cluster_group cluster = cg::this_cluster();
  cg::thread_block block = cg::this_thread_block();
  cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);

  stamp(dbg, 0);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* pmant = reinterpret_cast<unsigned long long*>(smem_raw);  // [kBlock] merge partials (mantissa sums)
  auto* merged = reinterpret_cast<MergedBin*>(pmant + kBlock);     // [kBuckets] written by the owners
  auto* hi = reinterpret_cast<uint32_t*>(merged + kBuckets);       // [kBuckets] local split bins
  uint32_t* lo = hi + kBuckets;                                    // [kBuckets]
  uint32_t* lcnt = lo + kBuckets;                                  // [kBuckets]
  uint32_t* pcnt = lcnt + kBuckets;                                // [kBlock] merge partials (counts)
  auto* warpSum = reinterpret_cast<AccT*>(pcnt + kBlock);          // [WARP_COUNT] written by the owners
  float* slice = warpSum + WARP_COUNT;                             // [chunk]
  constexpr uint32_t kGroups = kBlock / kPer;                      // source groups per bucket in the merge
  constexpr uint32_t kSrcPer = kCl / kGroups;
  static_assert(kBlock % kPer == 0 && kCl % kGroups == 0);

  __shared__ AccT ownSum[kPer / WARP_SIZE];
  __shared__ cuda::atomic<AccT, cuda::thread_scope_block> blockSum;
  __shared__ AccT sum_s;
  __shared__ IdxT len_s;
  __shared__ uint32_t kth_s;

  const uint32_t rank = cluster.block_rank();
  const uint32_t row = blockIdx.y;

  const uint32_t begin = rank * chunk;
  const uint32_t end = min(d, begin + chunk);
  const uint32_t n = end > begin ? end - begin : 0;
  const float* src = probs + static_cast<size_t>(row) * d + begin;
  if ((n % 4 == 0) && (reinterpret_cast<uintptr_t>(src) % 16 == 0)) {
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(slice);
    for (uint32_t i = threadIdx.x; i < n / 4; i += kBlock) d4[i] = s4[i];
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += kBlock) slice[i] = src[i];
  }
  for (int i = threadIdx.x; i < kBuckets; i += kBlock) {
    hi[i] = 0;
    lo[i] = 0;
    lcnt[i] = 0;
  }
  if (threadIdx.x == 0) {
    sum_s = 0;
    len_s = static_cast<IdxT>(d);  // stock Init: len = oriLen
    kth_s = 0;                     // stock Init: kthValueBits = 0
  }
  const float p = top_p_arr[row];  // stock Init: counter->p
  __syncthreads();
  stamp(dbg, 1);

  // Not unrolled: as in the stock kernel (pass is its runtime argument), pass 0's blockSum * p reaches the walk's
  // currentSum - prev through a select, so the compiler cannot contract the two into one FMA.
#pragma unroll 1
  for (int pass = 0; pass < kPasses; ++pass) {
    const int sb0 = 2 + pass * 5;
    const IdxT currentLen = len_s;
    if (currentLen == 0) break;  // stock: every radix CTA of the pass returns; identical in every CTA here
    const int startBit = air::calcStartBit<float>(pass);
    const uint32_t mask = air::calcMask<float>(pass);
    const uint32_t bvPrefix = kth_s;
    const int previousStartBit = pass == 0 ? 0 : air::calcStartBit<float>(pass - 1);
    for (uint32_t i = threadIdx.x; i < n; i += kBlock) {
      const float value = slice[i];
      if (pass != 0) {
        const uint32_t previousBits = (air::twiddleIn(value, false) >> previousStartBit) << previousStartBit;
        if (previousBits != bvPrefix) continue;
      }
      const int bucket = air::calcBucket<float>(value, startBit, mask);
      const uint32_t m = air::calcMantissa(value);
      atomicAdd(hi + bucket, m >> air::MANTISSA_LO_BITS);
      atomicAdd(lo + bucket, m & ((1u << air::MANTISSA_LO_BITS) - 1));
      atomicAdd(lcnt + bucket, 1u);
    }
    stamp(dbg, sb0 + 0);
    cluster.sync();  // every CTA's local bins are complete and visible cluster-wide
    stamp(dbg, sb0 + 1);
    {
      const uint32_t bin = rank * kPer + threadIdx.x % kPer;
      const uint32_t s0 = (threadIdx.x / kPer) * kSrcPer;
      unsigned long long mant = 0;
      uint32_t c = 0;
#pragma unroll
      for (uint32_t j = 0; j < kSrcPer; ++j) {
        const uint32_t h = *cluster.map_shared_rank(hi + bin, s0 + j);
        const uint32_t l = *cluster.map_shared_rank(lo + bin, s0 + j);
        c += *cluster.map_shared_rank(lcnt + bin, s0 + j);
        mant += (static_cast<unsigned long long>(h) << air::MANTISSA_LO_BITS) + l;
      }
      pmant[threadIdx.x] = mant;
      pcnt[threadIdx.x] = c;
    }
    __syncthreads();
    AccT hv = 0.0f;
    uint32_t cnt = 0;
    if (threadIdx.x < kPer) {
      const uint32_t bin = rank * kPer + threadIdx.x;
      unsigned long long mant = 0;
#pragma unroll
      for (uint32_t g = 0; g < kGroups; ++g) {
        mant += pmant[g * kPer + threadIdx.x];
        cnt += pcnt[g * kPer + threadIdx.x];
      }
      if (cnt != 0) {
        uint32_t bv = bvPrefix;
        if (pass == 0) bv = bin << startBit;
        hv = air::calcFloatValue(cnt, air::calcExponent(air::twiddleOut<float>(bv, false)), mant);
      }
      const MergedBin mb{hv, static_cast<IdxT>(cnt)};
#pragma unroll
      for (uint32_t s = 0; s < kCl; ++s) *cluster.map_shared_rank(merged + bin, s) = mb;
      cg::reduce_store_async(warp, ownSum + threadIdx.x / WARP_SIZE, hv, cg::plus<float>{});
    }
    __syncthreads();
    if (threadIdx.x < kPer / WARP_SIZE) {
      const AccT w = ownSum[threadIdx.x];
#pragma unroll
      for (uint32_t s = 0; s < kCl; ++s) *cluster.map_shared_rank(warpSum + rank * (kPer / WARP_SIZE) + threadIdx.x, s) = w;
    }
    stamp(dbg, sb0 + 2);
    cluster.sync();  // merged + warpSum complete in every CTA; every CTA's local bins have been read
    stamp(dbg, sb0 + 3);
    for (int i = threadIdx.x; i < kBuckets; i += kBlock) {  // for the next pass
      hi[i] = 0;
      lo[i] = 0;
      lcnt[i] = 0;
    }
    // ---- stock last-block scan from here (blockSum, currentSum, thread 0's walk), on the merged bins ----
    if (threadIdx.x < WARP_SIZE) {
      cg::reduce_store_async(warp, blockSum, warpSum[threadIdx.x], cg::plus<float>{});
      cg::reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE], cg::plus<float>{});
    }
    __syncthreads();
    AccT currentSum = pass == 0 ? AccT(0) : sum_s;
    if (pass == 0) currentSum = blockSum * p;
    if (threadIdx.x == 0) {
      AccT ws[WARP_COUNT];
#pragma unroll
      for (int i = 0; i < WARP_COUNT; i++) ws[i] = warpSum[i];
      AccT prev = 0;
      int targetStep = 0;
#pragma unroll
      for (int i = 0; i < WARP_COUNT; i++) {
        if (ws[i]) {
          targetStep = i;
          if ((prev + ws[i]) >= currentSum) break;
          prev += ws[i];
        }
      }
      int targetIdx = 0;
      const int first = targetStep * WARP_SIZE;
      MergedBin g[WARP_SIZE];
#pragma unroll
      for (int k = 0; k < WARP_SIZE; k++) g[k] = merged[first + k];
      bool found = false;
#pragma unroll
      for (int k = 0; k < WARP_SIZE; k++) {
        if (g[k].count) {
          targetIdx = first + k;
          if ((prev + g[k].value) >= currentSum) {
            found = true;
            break;
          }
          prev += g[k].value;
        }
      }
      if (!found) {
        for (int i = first + WARP_SIZE; i < kBuckets; i++) {
          if (merged[i].count) {
            targetIdx = i;
            if ((prev + merged[i].value) >= currentSum) break;
            prev += merged[i].value;
          }
        }
      }
      sum_s = currentSum - prev;
      len_s = merged[targetIdx].count;
      kth_s = bvPrefix | (static_cast<uint32_t>(targetIdx) << startBit);
    }
    __syncthreads();
    stamp(dbg, sb0 + 4);
  }
  if (rank == 0 && threadIdx.x == 0) {
    air::Counter<float>* counter = counters + row;
    counter->kthValueBits = kth_s;
    counter->sum = sum_s;
    counter->len = len_s;
    counter->p = p;
  }
  stamp(dbg, kSlots - 1);
}

template <uint32_t kCl>
bool launch_cluster_search(
    const top_p_multi_cta::Workspace<true>& ws,
    const float* probs,
    const float* top_p,
    uint32_t rows,
    uint32_t d,
    DLDevice device,
    long long* dbg = nullptr) {
  if constexpr (kCl != 8 && kCl != 16) {
    return false;
  } else {
    using namespace host;
    constexpr auto kernel = cluster_search_kernel<kCl>;
    const uint32_t chunk = div_ceil(div_ceil(d, kCl), 4u) * 4u;
    if (chunk > kMaxClusterChunk) return false;
    const size_t smem = cluster_smem_bytes(chunk);
    // per device: (smem << 2) | 3 when one cluster of this size fits, | 1 when not; 0 = not probed yet
    constexpr int kDevs = 64;
    static std::atomic<long long> s_probe[kDevs];
    const int dev = device.device_id;
    long long probe = (dev >= 0 && dev < kDevs) ? s_probe[dev].load(std::memory_order_relaxed) : 0;
    if (probe == 0 || static_cast<size_t>(probe >> 2) != smem) {
      cudaFuncAttributes attributes{};
      RuntimeDeviceCheck(cudaFuncGetAttributes(&attributes, kernel));
      const size_t max_smem = runtime::get_max_smem_per_block(dev);
      int clusters = 0;
      if (smem + attributes.sharedSizeBytes <= max_smem) {
        if constexpr (kCl > 8) {
          RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        runtime::set_max_dynamic_smem(kernel, smem);
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(kCl, 1);
        config.blockDim = dim3(kBlock);
        config.dynamicSmemBytes = smem;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {kCl, 1, 1};
        config.attrs = &attr;
        config.numAttrs = 1;
        RuntimeDeviceCheck(cudaOccupancyMaxActiveClusters(&clusters, kernel, &config));
      }
      probe = (static_cast<long long>(smem) << 2) | (clusters > 0 ? 3 : 1);
      if (dev >= 0 && dev < kDevs) s_probe[dev].store(probe, std::memory_order_relaxed);
    }
    if ((probe & 3) != 3) return false;
    LaunchKernel(dim3(kCl, rows), kBlock, device, smem)
        .enable_cluster(dim3(kCl, 1, 1))(kernel, ws.counters, probs, top_p, d, chunk, dbg);
    return true;
  }
}

// The fused search when every CTA fits on the device at once; false (nothing launched) otherwise.
template <uint32_t kCtas>
bool launch_fused_search(
    const top_p_multi_cta::Workspace<true>& ws,
    uint32_t* flags,
    const float* probs,
    const float* top_p,
    uint32_t rows,
    uint32_t d,
    DLDevice device,
    long long* dbg = nullptr) {
  using namespace host;
  constexpr auto kernel = fused_search_kernel<kCtas>;
  const uint32_t chunk = div_ceil(div_ceil(d, kCtas), 4u) * 4u;
  const size_t smem = smem_bytes(chunk);
  const size_t max_smem = runtime::get_max_smem_per_block(device.device_id);
  // the kernel's static shared memory (warp sums, blockSum, two ints) is < 1 KiB of the opt-in limit
  constexpr size_t kStaticReserve = 1024;
  if (smem + kStaticReserve > max_smem) return false;
  runtime::set_max_dynamic_smem_per_device<kernel>(device.device_id, max_smem - kStaticReserve);
  int per_sm = 0;
  RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kBlock, smem));
  const auto sms = static_cast<uint32_t>(runtime::get_sm_count(device.device_id));
  if (per_sm <= 0 || static_cast<uint64_t>(rows) * kCtas > static_cast<uint64_t>(per_sm) * sms) return false;
  LaunchKernel(rows, 256, device)(
      init_kernel,
      ws.counters,
      static_cast<int>(d),
      probs,
      top_p,
      reinterpret_cast<uint64_t*>(ws.histograms),
      ws.count_histograms,
      flags);
  LaunchKernel(dim3(kCtas, rows), kBlock, device, smem)(
      kernel, ws.counters, reinterpret_cast<uint64_t*>(ws.histograms), ws.count_histograms, flags, probs, d, chunk,
      dbg);
  return true;
}

}  // namespace air_fused

/**
 * \brief air_top_p_renorm_multi_cta<kVec, true, kSumCtas, kWriteCtas> (deterministic) with the threshold search in
 *        one launch on kRadixCtas CTAs per row (bit for bit); the stock 4-launch search when the grid would not be
 *        co-resident.
 */
template <uint32_t kVec, uint32_t kSumCtas, uint32_t kWriteCtas, uint32_t kRadixCtas, bool kCluster>
void air_top_p_renorm_fused_impl(
    tvm::ffi::TensorView probs, tvm::ffi::TensorView renorm_probs, tvm::ffi::TensorView top_p, long long* dbg) {
  using namespace host;
  using namespace top_p_multi_cta;
  static_assert(kVec == 1 || kVec == 2 || kVec == 4);

  auto rows_sym = SymbolicSize{"rows"};
  auto vocab_sym = SymbolicSize{"vocab_size"};
  auto device_sym = SymbolicDevice{};
  TensorMatcher({rows_sym, vocab_sym})  //
      .with_dtype<float>()
      .with_device<kDLCUDA>(device_sym)
      .ensure_alignment(kVec * sizeof(float))
      .verify(probs)
      .verify(renorm_probs);
  TensorMatcher({rows_sym})  //
      .with_dtype<float>()
      .with_device(device_sym)
      .verify(top_p);
  const auto rows = static_cast<uint32_t>(rows_sym.unwrap());
  const auto d = static_cast<uint32_t>(vocab_sym.unwrap());
  const DLDevice device = device_sym.unwrap();
  CHECK_HOST(d >= static_cast<uint32_t>(air::NUM_BUCKETS))
      << "AIR top-p runs on a vocabulary of at least " << air::NUM_BUCKETS << ", got " << d;
  CHECK_HOST(d % kVec == 0) << "vocabulary " << d << " is not a multiple of the load width " << kVec;
  if (rows == 0) return;

  const size_t base = Workspace<true>::offsets(rows, d).back();
  const size_t flags_at = (base + 255) / 256 * 256;
  auto workspace = host::ffi::alloc_workspace_tensor(flags_at + sizeof(uint32_t) * rows, device);
  const auto ws = Workspace<true>::carve(workspace.data_ptr(), rows, d);
  auto* flags = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(workspace.data_ptr()) + flags_at);
  const auto* probs_ptr = static_cast<const float*>(probs.data_ptr());
  auto* top_p_ptr = static_cast<float*>(top_p.data_ptr());
  // kCluster: F1b (one cluster of kRadixCtas CTAs per row, 8 or 16); else the F1 flag-barrier search. Each falls
  // back to the stock 4-launch search when it cannot run.
  bool done;
  if constexpr (kCluster) {
    done = air_fused::launch_cluster_search<kRadixCtas>(ws, probs_ptr, top_p_ptr, rows, d, device, dbg);
  } else {
    done = air_fused::launch_fused_search<kRadixCtas>(ws, flags, probs_ptr, top_p_ptr, rows, d, device, dbg);
  }
  if (!done) launch_threshold_search(ws, probs_ptr, top_p_ptr, rows, d, device);
  launch_split_apply<kVec, kSumCtas, kWriteCtas>(
      ws, probs_ptr, static_cast<float*>(renorm_probs.data_ptr()), rows, d, device);
}

// F1b (cluster search, kRadixCtas = 8 or 16 CTAs per row).
template <uint32_t kVec, uint32_t kSumCtas, uint32_t kWriteCtas, uint32_t kRadixCtas>
void air_top_p_renorm_fused(
    tvm::ffi::TensorView probs, tvm::ffi::TensorView renorm_probs, tvm::ffi::TensorView top_p) {
  air_top_p_renorm_fused_impl<kVec, kSumCtas, kWriteCtas, kRadixCtas, true>(probs, renorm_probs, top_p, nullptr);
}

// Debug entry (microbenchmarks only): `dbg` int64 [rows * kRadixCtas * air_fused::kSlots * 2] receives the stamps.
template <uint32_t kVec, uint32_t kSumCtas, uint32_t kWriteCtas, uint32_t kRadixCtas>
void air_top_p_renorm_fused_dbg(
    tvm::ffi::TensorView probs,
    tvm::ffi::TensorView renorm_probs,
    tvm::ffi::TensorView top_p,
    tvm::ffi::TensorView dbg) {
  air_top_p_renorm_fused_impl<kVec, kSumCtas, kWriteCtas, kRadixCtas, true>(
      probs, renorm_probs, top_p, static_cast<long long*>(dbg.data_ptr()));
}

// F1 (flag-barrier search on kRadixCtas co-resident CTAs per row): microbenchmark comparison only.
template <uint32_t kVec, uint32_t kSumCtas, uint32_t kWriteCtas, uint32_t kRadixCtas>
void air_top_p_renorm_fused_flag(
    tvm::ffi::TensorView probs, tvm::ffi::TensorView renorm_probs, tvm::ffi::TensorView top_p) {
  air_top_p_renorm_fused_impl<kVec, kSumCtas, kWriteCtas, kRadixCtas, false>(probs, renorm_probs, top_p, nullptr);
}

}  // namespace sglang
