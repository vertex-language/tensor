// Kernels that share each row between the threads of a group, for GPUs. One
// thread per row is several times slower there: long rows leave most of the
// GPU idle. The CPU runs a group's threads in turn, so it keeps the
// one-thread kernels in `kernels.vs`.
//
// The shapes follow llama.cpp's Metal kernels (MIT): a few rows per group for
// a vector, and 64 by 32 tiles of 8 by 8 matrices for more. On CUDA (`sm_80`+),
// dedicated coalesced GEMV, Ampere Tensor Core GEMM, Split-K FlashDecoding,
// and shared-KV FlashAttention kernels saturate memory bandwidth and compute.
//
// These read through pointers, without bounds checks. The launch sites have
// compared every shape with its buffer.

package tensor

import "gpu"
import "gpu/subgroup"

@cfg(gpu = "metal")
import metal from "gpu/metal"

@cfg(gpu = "cuda")
import cuda from "gpu/cuda"

/// The threads in a group that share a row, or a pair of them.
const shareThreads: uint = 64
/// The values a thread multiplies before the next thread's.
const shareRun: uint32 = 16

/// This thread's part of the sum of `a[i] * b[i]` over `n` elements: runs of
/// 16, and then single ones.
@inline
func dotShare<T: Float, W: Float>(a: *const T.Storage, b: *const W.Storage, n: uint32, thread: uint32) -> float32 {
    let step = shareThreads as uint32 * shareRun
    let whole = n / shareRun * shareRun
    var (s0, s1, s2, s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var i = thread * shareRun
    while i < whole {
        var j = i
        while j < i + shareRun {
            unsafe {
                let (p, q) = (a.add(j as uint), b.add(j as uint))
                s0 += T.load32(*p) * W.load32(*q)
                s1 += T.load32(*p.add(1)) * W.load32(*q.add(1))
                s2 += T.load32(*p.add(2)) * W.load32(*q.add(2))
                s3 += T.load32(*p.add(3)) * W.load32(*q.add(3))
            }
            j += 4
        }
        i += step
    }
    i = whole + thread
    if i < n {
        s0 += unsafe { T.load32(*a.add(i as uint)) * W.load32(*b.add(i as uint)) }
    }
    s0 + s1 + s2 + s3
}

/// `linearK`, with a group for each pair of outputs.
@groupSize(64)
kernel func linearPairsK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], inputs: uint, outputs: uint) {
    // Each subgroup's two sums.
    group var parts: [float32; 128]
    let pairs = (outputs + 1) / 2
    let group = gpu.groupId().x
    let thread = gpu.localIndex()
    let first = (group % pairs) * 2
    let row = group / pairs
    let two = first + 1 < outputs
    var (a, b) = (0.0f32, 0.0f32)
    unsafe {
        let px = x.asPtr().add(row * inputs)
        let pw = w.asPtr().add(first * inputs)
        a = dotShare<T, W>(px, pw, inputs as uint32, thread as uint32)
        if two {
            b = dotShare<T, W>(px, pw.add(inputs), inputs as uint32, thread as uint32)
        }
    }
    let (sa, sb) = (subgroup.sum(a), subgroup.sum(b))
    if gpu.laneId() == 0 {
        parts[gpu.subgroupId() * 2] = sa
        parts[gpu.subgroupId() * 2 + 1] = sb
    }
    gpu.barrier()
    if thread == 0 || (thread == 1 && two) {
        var all: float32 = 0.0
        var p: uint = 0
        while p < gpu.subgroups() {
            all += parts[p * 2 + thread]
            p += 1
        }
        out[row * outputs + first + thread] = T.store32(all)
    }
}

/// `acc` plus the dot product of 4 float32 inputs (`xa`, `xb`) with 4 BF16
/// weights (`lo`, `hi`), added one at a time in the order `linearGemvCudaK`
/// adds them, so both give the same bits.
func bf16Dot4(acc: float32, xa: uint64, xb: uint64, lo: uint32, hi: uint32) -> float32 {
    var a = acc
    a += float32.fromBits(xa as uint32) * float32.fromBits(lo << 16)
    a += float32.fromBits((xa >> 32) as uint32) * float32.fromBits(lo & 0xFFFF0000)
    a += float32.fromBits(xb as uint32) * float32.fromBits(hi << 16)
    a += float32.fromBits((xb >> 32) as uint32) * float32.fromBits(hi & 0xFFFF0000)
    a
}

func clampRow(row: uint, last: uint) -> uint {
    if row < last { row } else { last }
}

/// `linearGemvCudaK` for 2 to 8 rows at a time: each warp multiplies its two
/// weight rows into up to 8 input rows, so the weights are read once per 8
/// rows instead of once per row (a prompt of 7 tokens read them 7 times).
/// Float32 inputs, BF16 weights, `inputs % 4 == 0`; grid
/// `(outputs.divCeil(4), rows.divCeil(8))`. Same bits as `linearGemvCudaK`.
@groupSize(64)
kernel func linearGemvRowsCudaK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], rows: uint, inputs: uint, outputs: uint) {
    let warp = gpu.subgroupId()
    let lane = gpu.laneId()
    let outBase = gpu.groupId().x * 4 + warp * 2
    if outBase >= outputs {
        return
    }
    let row0 = gpu.groupId().y * 8
    let nr = rows - row0
    let last = rows - 1
    let hasSecond = outBase + 1 < outputs
    let n4 = inputs >> 2
    let pw0 = unsafe { w.asPtr().add(outBase * inputs) as *const uint64 }
    let pw1 = if hasSecond { unsafe { pw0.add(n4) } } else { pw0 }
    let base = x.asPtr() as *const uint64
    let stride = inputs >> 1
    let x0 = unsafe { base.add(clampRow(row0 + 0, last) * stride) }
    let x1 = unsafe { base.add(clampRow(row0 + 1, last) * stride) }
    let x2 = unsafe { base.add(clampRow(row0 + 2, last) * stride) }
    let x3 = unsafe { base.add(clampRow(row0 + 3, last) * stride) }
    let x4 = unsafe { base.add(clampRow(row0 + 4, last) * stride) }
    let x5 = unsafe { base.add(clampRow(row0 + 5, last) * stride) }
    let x6 = unsafe { base.add(clampRow(row0 + 6, last) * stride) }
    let x7 = unsafe { base.add(clampRow(row0 + 7, last) * stride) }
    var a0: float32 = 0.0
    var b0: float32 = 0.0
    var a1: float32 = 0.0
    var b1: float32 = 0.0
    var a2: float32 = 0.0
    var b2: float32 = 0.0
    var a3: float32 = 0.0
    var b3: float32 = 0.0
    var a4: float32 = 0.0
    var b4: float32 = 0.0
    var a5: float32 = 0.0
    var b5: float32 = 0.0
    var a6: float32 = 0.0
    var b6: float32 = 0.0
    var a7: float32 = 0.0
    var b7: float32 = 0.0
    var i = lane
    while i < n4 {
        unsafe {
            let u0 = *pw0.add(i)
            let u1 = if hasSecond { *pw1.add(i) } else { 0u64 }
            let u0lo = u0 as uint32
            let u0hi = (u0 >> 32) as uint32
            let u1lo = u1 as uint32
            let u1hi = (u1 >> 32) as uint32
            if nr > 0 {
                let xa = *x0.add(i * 2)
                let xb = *x0.add(i * 2 + 1)
                a0 = bf16Dot4(a0, xa, xb, u0lo, u0hi)
                b0 = bf16Dot4(b0, xa, xb, u1lo, u1hi)
            }
            if nr > 1 {
                let xa = *x1.add(i * 2)
                let xb = *x1.add(i * 2 + 1)
                a1 = bf16Dot4(a1, xa, xb, u0lo, u0hi)
                b1 = bf16Dot4(b1, xa, xb, u1lo, u1hi)
            }
            if nr > 2 {
                let xa = *x2.add(i * 2)
                let xb = *x2.add(i * 2 + 1)
                a2 = bf16Dot4(a2, xa, xb, u0lo, u0hi)
                b2 = bf16Dot4(b2, xa, xb, u1lo, u1hi)
            }
            if nr > 3 {
                let xa = *x3.add(i * 2)
                let xb = *x3.add(i * 2 + 1)
                a3 = bf16Dot4(a3, xa, xb, u0lo, u0hi)
                b3 = bf16Dot4(b3, xa, xb, u1lo, u1hi)
            }
            if nr > 4 {
                let xa = *x4.add(i * 2)
                let xb = *x4.add(i * 2 + 1)
                a4 = bf16Dot4(a4, xa, xb, u0lo, u0hi)
                b4 = bf16Dot4(b4, xa, xb, u1lo, u1hi)
            }
            if nr > 5 {
                let xa = *x5.add(i * 2)
                let xb = *x5.add(i * 2 + 1)
                a5 = bf16Dot4(a5, xa, xb, u0lo, u0hi)
                b5 = bf16Dot4(b5, xa, xb, u1lo, u1hi)
            }
            if nr > 6 {
                let xa = *x6.add(i * 2)
                let xb = *x6.add(i * 2 + 1)
                a6 = bf16Dot4(a6, xa, xb, u0lo, u0hi)
                b6 = bf16Dot4(b6, xa, xb, u1lo, u1hi)
            }
            if nr > 7 {
                let xa = *x7.add(i * 2)
                let xb = *x7.add(i * 2 + 1)
                a7 = bf16Dot4(a7, xa, xb, u0lo, u0hi)
                b7 = bf16Dot4(b7, xa, xb, u1lo, u1hi)
            }
        }
        i += 32
    }
    if nr > 0 {
        let s0 = subgroup.sum(a0)
        let s1 = subgroup.sum(b0)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 0) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 1 {
        let s0 = subgroup.sum(a1)
        let s1 = subgroup.sum(b1)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 1) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 2 {
        let s0 = subgroup.sum(a2)
        let s1 = subgroup.sum(b2)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 2) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 3 {
        let s0 = subgroup.sum(a3)
        let s1 = subgroup.sum(b3)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 3) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 4 {
        let s0 = subgroup.sum(a4)
        let s1 = subgroup.sum(b4)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 4) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 5 {
        let s0 = subgroup.sum(a5)
        let s1 = subgroup.sum(b5)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 5) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 6 {
        let s0 = subgroup.sum(a6)
        let s1 = subgroup.sum(b6)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 6) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
    if nr > 7 {
        let s0 = subgroup.sum(a7)
        let s1 = subgroup.sum(b7)
        if lane == 0 {
            unsafe {
                let po = out.asMutPtr().add((row0 + 7) * outputs + outBase)
                *po = T.store32(s0)
                if hasSecond {
                    *po.add(1) = T.store32(s1)
                }
            }
        }
    }
}

/// Coalesced warp-level multi-row GEMV for CUDA: 2 warps per block, 2 output
/// rows per warp (4 output rows per block), zero barriers, zero shared memory,
/// 2D grid `(outputs.divCeil(4), rows)` to avoid 64-bit div/rem, and 64-bit
/// coalesced loads for BF16/F16/F32 weights.
@groupSize(64)
kernel func linearGemvCudaK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], inputs: uint, outputs: uint) {
    let warp = gpu.subgroupId()
    let lane = gpu.laneId()
    let outBase = gpu.groupId().x * 4 + warp * 2
    if outBase >= outputs {
        return
    }
    let row = gpu.groupId().y
    let hasSecond = outBase + 1 < outputs
    let px = unsafe { x.asPtr().add(row * inputs) }
    let pw0 = unsafe { w.asPtr().add(outBase * inputs) }
    let pw1 = if hasSecond { unsafe { pw0.add(inputs) } } else { pw0 }

    var acc0: float32 = 0.0
    var acc1: float32 = 0.0

    if T.FLOAT_TAG == 2 && W.FLOAT_TAG == 1 && (inputs & 3) == 0 {
        // 4 BF16 weights per 64-bit coalesced load (256 B/warp), unrolled 2x for MLP.
        let n4 = inputs >> 2
        let px64 = px as *const uint64
        let pw0_64 = pw0 as *const uint64
        let pw1_64 = pw1 as *const uint64
        var i = lane
        while i + 32 < n4 {
            let j = i + 32
            unsafe {
                let u0a = *pw0_64.add(i)
                let u0b = *pw0_64.add(j)
                let u1a = if hasSecond { *pw1_64.add(i) } else { 0u64 }
                let u1b = if hasSecond { *pw1_64.add(j) } else { 0u64 }

                let xa0 = *px64.add(i * 2)
                let xb0 = *px64.add(i * 2 + 1)
                let x0 = float32.fromBits(xa0 as uint32)
                let x1 = float32.fromBits((xa0 >> 32) as uint32)
                let x2 = float32.fromBits(xb0 as uint32)
                let x3 = float32.fromBits((xb0 >> 32) as uint32)

                let u0alo = u0a as uint32
                let u0ahi = (u0a >> 32) as uint32
                acc0 += x0 * float32.fromBits(u0alo << 16)
                acc0 += x1 * float32.fromBits(u0alo & 0xFFFF0000)
                acc0 += x2 * float32.fromBits(u0ahi << 16)
                acc0 += x3 * float32.fromBits(u0ahi & 0xFFFF0000)

                if hasSecond {
                    let u1alo = u1a as uint32
                    let u1ahi = (u1a >> 32) as uint32
                    acc1 += x0 * float32.fromBits(u1alo << 16)
                    acc1 += x1 * float32.fromBits(u1alo & 0xFFFF0000)
                    acc1 += x2 * float32.fromBits(u1ahi << 16)
                    acc1 += x3 * float32.fromBits(u1ahi & 0xFFFF0000)
                }

                let xa1 = *px64.add(j * 2)
                let xb1 = *px64.add(j * 2 + 1)
                let y0 = float32.fromBits(xa1 as uint32)
                let y1 = float32.fromBits((xa1 >> 32) as uint32)
                let y2 = float32.fromBits(xb1 as uint32)
                let y3 = float32.fromBits((xb1 >> 32) as uint32)

                let u0blo = u0b as uint32
                let u0bhi = (u0b >> 32) as uint32
                acc0 += y0 * float32.fromBits(u0blo << 16)
                acc0 += y1 * float32.fromBits(u0blo & 0xFFFF0000)
                acc0 += y2 * float32.fromBits(u0bhi << 16)
                acc0 += y3 * float32.fromBits(u0bhi & 0xFFFF0000)

                if hasSecond {
                    let u1blo = u1b as uint32
                    let u1bhi = (u1b >> 32) as uint32
                    acc1 += y0 * float32.fromBits(u1blo << 16)
                    acc1 += y1 * float32.fromBits(u1blo & 0xFFFF0000)
                    acc1 += y2 * float32.fromBits(u1bhi << 16)
                    acc1 += y3 * float32.fromBits(u1bhi & 0xFFFF0000)
                }
            }
            i += 64
        }
        while i < n4 {
            unsafe {
                let u0 = *pw0_64.add(i)
                let u1 = if hasSecond { *pw1_64.add(i) } else { 0u64 }
                let xa = *px64.add(i * 2)
                let xb = *px64.add(i * 2 + 1)
                let x0 = float32.fromBits(xa as uint32)
                let x1 = float32.fromBits((xa >> 32) as uint32)
                let x2 = float32.fromBits(xb as uint32)
                let x3 = float32.fromBits((xb >> 32) as uint32)

                let u0lo = u0 as uint32
                let u0hi = (u0 >> 32) as uint32
                acc0 += x0 * float32.fromBits(u0lo << 16)
                acc0 += x1 * float32.fromBits(u0lo & 0xFFFF0000)
                acc0 += x2 * float32.fromBits(u0hi << 16)
                acc0 += x3 * float32.fromBits(u0hi & 0xFFFF0000)

                if hasSecond {
                    let u1lo = u1 as uint32
                    let u1hi = (u1 >> 32) as uint32
                    acc1 += x0 * float32.fromBits(u1lo << 16)
                    acc1 += x1 * float32.fromBits(u1lo & 0xFFFF0000)
                    acc1 += x2 * float32.fromBits(u1hi << 16)
                    acc1 += x3 * float32.fromBits(u1hi & 0xFFFF0000)
                }
            }
            i += 32
        }
    } else if T.FLOAT_TAG == 2 && W.FLOAT_TAG == 0 && (inputs & 3) == 0 {
        let n4 = inputs >> 2
        let px64 = px as *const uint64
        let pw0_64 = pw0 as *const uint64
        let pw1_64 = pw1 as *const uint64
        var i = lane
        while i < n4 {
            unsafe {
                let xa = *px64.add(i * 2)
                let xb = *px64.add(i * 2 + 1)
                let x0 = float32.fromBits(xa as uint32)
                let x1 = float32.fromBits((xa >> 32) as uint32)
                let x2 = float32.fromBits(xb as uint32)
                let x3 = float32.fromBits((xb >> 32) as uint32)

                let u0 = *pw0_64.add(i)
                acc0 += x0 * (float16.fromBits(u0 as uint16) as float32)
                acc0 += x1 * (float16.fromBits((u0 >> 16) as uint16) as float32)
                acc0 += x2 * (float16.fromBits((u0 >> 32) as uint16) as float32)
                acc0 += x3 * (float16.fromBits((u0 >> 48) as uint16) as float32)

                if hasSecond {
                    let u1 = *pw1_64.add(i)
                    acc1 += x0 * (float16.fromBits(u1 as uint16) as float32)
                    acc1 += x1 * (float16.fromBits((u1 >> 16) as uint16) as float32)
                    acc1 += x2 * (float16.fromBits((u1 >> 32) as uint16) as float32)
                    acc1 += x3 * (float16.fromBits((u1 >> 48) as uint16) as float32)
                }
            }
            i += 32
        }
    } else if T.FLOAT_TAG == 2 && W.FLOAT_TAG == 2 && (inputs & 1) == 0 {
        let n2 = inputs >> 1
        let px64 = px as *const uint64
        let pw0_64 = pw0 as *const uint64
        let pw1_64 = pw1 as *const uint64
        var i = lane
        while i < n2 {
            unsafe {
                let xa = *px64.add(i)
                let x0 = float32.fromBits(xa as uint32)
                let x1 = float32.fromBits((xa >> 32) as uint32)

                let u0 = *pw0_64.add(i)
                acc0 += x0 * float32.fromBits(u0 as uint32)
                acc0 += x1 * float32.fromBits((u0 >> 32) as uint32)

                if hasSecond {
                    let u1 = *pw1_64.add(i)
                    acc1 += x0 * float32.fromBits(u1 as uint32)
                    acc1 += x1 * float32.fromBits((u1 >> 32) as uint32)
                }
            }
            i += 32
        }
    } else {
        var i = lane
        while i < inputs {
            unsafe {
                let xv = T.load32(*px.add(i))
                acc0 += xv * W.load32(*pw0.add(i))
                if hasSecond {
                    acc1 += xv * W.load32(*pw1.add(i))
                }
            }
            i += 32
        }
    }

    let s0 = subgroup.sum(acc0)
    let s1 = subgroup.sum(acc1)
    if lane == 0 {
        unsafe {
            let po = out.asMutPtr().add(row * outputs + outBase)
            *po = T.store32(s0)
            if hasSecond {
                *po.add(1) = T.store32(s1)
            }
        }
    }
}

/// Stores one `16x8` Tensor Core MMA accumulator tile directly to global `out`.
@cfg(gpu = "cuda")
@inline
func storeMmaTile<T: Float>(
    c: float32x4, out: &mut [T.Storage],
    mBase: uint, nBase: uint, rows: uint, outputs: uint,
    gid: uint, tid: uint,
) {
    let m0 = mBase + gid
    let m1 = m0 + 8
    let n0 = nBase + tid
    if m0 < rows {
        if n0 < outputs {
            unsafe { *out.asMutPtr().add(m0 * outputs + n0) = T.store32(cuda.f32x4Lane0(c)) }
        }
        if n0 + 1 < outputs {
            unsafe { *out.asMutPtr().add(m0 * outputs + n0 + 1) = T.store32(cuda.f32x4Lane1(c)) }
        }
    }
    if m1 < rows {
        if n0 < outputs {
            unsafe { *out.asMutPtr().add(m1 * outputs + n0) = T.store32(cuda.f32x4Lane2(c)) }
        }
        if n0 + 1 < outputs {
            unsafe { *out.asMutPtr().add(m1 * outputs + n0 + 1) = T.store32(cuda.f32x4Lane3(c)) }
        }
    }
}

/// IEEE-754 `float32` register-tiled GEMM for CUDA (`rows >= 8`):
/// `64x128x16` block tile, `16x16` threads (`4x8` register tile per thread = 32 FMAs
/// per 12 shared loads, 2.67:1 FMA-to-LDS ratio), padded strides `65`/`129` for zero
/// shared-memory bank conflicts, branchless interior fast path, 100% coalesced loads
/// & stores, and full 24-bit `fma.rn.f32` precision for any weight type.
@groupSize(256)
kernel func linearTilesF32CudaK<T: Float, W: Float>(
    x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage],
    rows: uint, inputs: uint, outputs: uint, kChunk: uint,
) {
    // 16 x 65 (4.16 KB) + 16 x 129 (8.26 KB) = 12.42 KB shared memory total.
    group var sx: [float32; 1040]
    group var sw: [float32; 2064]

    let out0 = gpu.groupId().x * 128
    // Split-K as in `linearTilesBf16CudaK`: part `y % splits` of the inputs,
    // into its own `rows x outputs` slice of `out`.
    let splits = if inputs > kChunk { ((inputs + kChunk - 1) / kChunk) as uint32 } else { 1 as uint32 }
    let yy = gpu.groupId().y as uint32
    let row0 = ((yy / splits) as uint) * 64
    let part = (yy % splits) as uint
    let kBegin = part * kChunk
    let kEnd = if kBegin + kChunk < inputs { kBegin + kChunk } else { inputs }
    let thread = gpu.localIndex()
    let tx = thread & 15
    let ty = thread >> 4

    var (c00, c01, c02, c03, c04, c05, c06, c07) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (c10, c11, c12, c13, c14, c15, c16, c17) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (c20, c21, c22, c23, c24, c25, c26, c27) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (c30, c31, c32, c33, c34, c35, c36, c37) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32)

    let sxPtr = sx.asMutPtr()
    let swPtr = sw.asMutPtr()
    let lr = ty
    let lk = tx
    let fullM = row0 + 64 <= rows
    let fullN = out0 + 128 <= outputs

    var k = kBegin
    while k < kEnd {
        let gk = k + lk
        let fullK = k + 16 <= inputs

        if fullK && fullM {
            let pxBase = unsafe { x.asPtr().add((row0 + lr) * inputs + gk) }
            let sxCol = unsafe { sxPtr.add(lk * 65 + lr) }
            let step16 = 16 * inputs
            unsafe {
                *sxCol = T.load32(*pxBase)
                *sxCol.add(16) = T.load32(*pxBase.add(step16))
                *sxCol.add(32) = T.load32(*pxBase.add(step16 * 2))
                *sxCol.add(48) = T.load32(*pxBase.add(step16 * 3))
            }
        } else {
            let inK = gk < inputs
            var pass: uint = 0
            while pass < 4 {
                let r = lr + pass * 16
                let gxRow = row0 + r
                let xv = if inK && gxRow < rows {
                    unsafe { T.load32(*x.asPtr().add(gxRow * inputs + gk)) }
                } else {
                    0.0f32
                }
                unsafe { *sxPtr.add(lk * 65 + r) = xv }
                pass += 1
            }
        }

        if fullK && fullN {
            let pwBase = unsafe { w.asPtr().add((out0 + lr) * inputs + gk) }
            let swCol = unsafe { swPtr.add(lk * 129 + lr) }
            let step16 = 16 * inputs
            unsafe {
                *swCol = W.load32(*pwBase)
                *swCol.add(16) = W.load32(*pwBase.add(step16))
                *swCol.add(32) = W.load32(*pwBase.add(step16 * 2))
                *swCol.add(48) = W.load32(*pwBase.add(step16 * 3))
                *swCol.add(64) = W.load32(*pwBase.add(step16 * 4))
                *swCol.add(80) = W.load32(*pwBase.add(step16 * 5))
                *swCol.add(96) = W.load32(*pwBase.add(step16 * 6))
                *swCol.add(112) = W.load32(*pwBase.add(step16 * 7))
            }
        } else {
            let inK = gk < inputs
            var pass: uint = 0
            while pass < 8 {
                let r = lr + pass * 16
                let gwRow = out0 + r
                let wv = if inK && gwRow < outputs {
                    unsafe { W.load32(*w.asPtr().add(gwRow * inputs + gk)) }
                } else {
                    0.0f32
                }
                unsafe { *swPtr.add(lk * 129 + r) = wv }
                pass += 1
            }
        }
        gpu.barrier()

        var kk: uint = 0
        while kk < 16 {
            let bx = kk * 65
            let bw = kk * 129
            unsafe {
                let a0 = *sxPtr.add(bx + ty)
                let a1 = *sxPtr.add(bx + ty + 16)
                let a2 = *sxPtr.add(bx + ty + 32)
                let a3 = *sxPtr.add(bx + ty + 48)
                let b0 = *swPtr.add(bw + tx)
                let b1 = *swPtr.add(bw + tx + 16)
                let b2 = *swPtr.add(bw + tx + 32)
                let b3 = *swPtr.add(bw + tx + 48)
                let b4 = *swPtr.add(bw + tx + 64)
                let b5 = *swPtr.add(bw + tx + 80)
                let b6 = *swPtr.add(bw + tx + 96)
                let b7 = *swPtr.add(bw + tx + 112)

                c00 += a0 * b0; c01 += a0 * b1; c02 += a0 * b2; c03 += a0 * b3
                c04 += a0 * b4; c05 += a0 * b5; c06 += a0 * b6; c07 += a0 * b7
                c10 += a1 * b0; c11 += a1 * b1; c12 += a1 * b2; c13 += a1 * b3
                c14 += a1 * b4; c15 += a1 * b5; c16 += a1 * b6; c17 += a1 * b7
                c20 += a2 * b0; c21 += a2 * b1; c22 += a2 * b2; c23 += a2 * b3
                c24 += a2 * b4; c25 += a2 * b5; c26 += a2 * b6; c27 += a2 * b7
                c30 += a3 * b0; c31 += a3 * b1; c32 += a3 * b2; c33 += a3 * b3
                c34 += a3 * b4; c35 += a3 * b5; c36 += a3 * b6; c37 += a3 * b7
            }
            kk += 1
        }
        gpu.barrier()
        k += 16
    }

    let m0 = row0 + ty
    let m1 = m0 + 16
    let m2 = m0 + 32
    let m3 = m0 + 48
    let n0 = out0 + tx
    let po = unsafe { out.asMutPtr().add(part * rows * outputs) }
    if m0 < rows {
        let base = m0 * outputs
        if n0 < outputs { unsafe { *po.add(base + n0) = T.store32(c00) } }
        if n0 + 16 < outputs { unsafe { *po.add(base + n0 + 16) = T.store32(c01) } }
        if n0 + 32 < outputs { unsafe { *po.add(base + n0 + 32) = T.store32(c02) } }
        if n0 + 48 < outputs { unsafe { *po.add(base + n0 + 48) = T.store32(c03) } }
        if n0 + 64 < outputs { unsafe { *po.add(base + n0 + 64) = T.store32(c04) } }
        if n0 + 80 < outputs { unsafe { *po.add(base + n0 + 80) = T.store32(c05) } }
        if n0 + 96 < outputs { unsafe { *po.add(base + n0 + 96) = T.store32(c06) } }
        if n0 + 112 < outputs { unsafe { *po.add(base + n0 + 112) = T.store32(c07) } }
    }
    if m1 < rows {
        let base = m1 * outputs
        if n0 < outputs { unsafe { *po.add(base + n0) = T.store32(c10) } }
        if n0 + 16 < outputs { unsafe { *po.add(base + n0 + 16) = T.store32(c11) } }
        if n0 + 32 < outputs { unsafe { *po.add(base + n0 + 32) = T.store32(c12) } }
        if n0 + 48 < outputs { unsafe { *po.add(base + n0 + 48) = T.store32(c13) } }
        if n0 + 64 < outputs { unsafe { *po.add(base + n0 + 64) = T.store32(c14) } }
        if n0 + 80 < outputs { unsafe { *po.add(base + n0 + 80) = T.store32(c15) } }
        if n0 + 96 < outputs { unsafe { *po.add(base + n0 + 96) = T.store32(c16) } }
        if n0 + 112 < outputs { unsafe { *po.add(base + n0 + 112) = T.store32(c17) } }
    }
    if m2 < rows {
        let base = m2 * outputs
        if n0 < outputs { unsafe { *po.add(base + n0) = T.store32(c20) } }
        if n0 + 16 < outputs { unsafe { *po.add(base + n0 + 16) = T.store32(c21) } }
        if n0 + 32 < outputs { unsafe { *po.add(base + n0 + 32) = T.store32(c22) } }
        if n0 + 48 < outputs { unsafe { *po.add(base + n0 + 48) = T.store32(c23) } }
        if n0 + 64 < outputs { unsafe { *po.add(base + n0 + 64) = T.store32(c24) } }
        if n0 + 80 < outputs { unsafe { *po.add(base + n0 + 80) = T.store32(c25) } }
        if n0 + 96 < outputs { unsafe { *po.add(base + n0 + 96) = T.store32(c26) } }
        if n0 + 112 < outputs { unsafe { *po.add(base + n0 + 112) = T.store32(c27) } }
    }
    if m3 < rows {
        let base = m3 * outputs
        if n0 < outputs { unsafe { *po.add(base + n0) = T.store32(c30) } }
        if n0 + 16 < outputs { unsafe { *po.add(base + n0 + 16) = T.store32(c31) } }
        if n0 + 32 < outputs { unsafe { *po.add(base + n0 + 32) = T.store32(c32) } }
        if n0 + 48 < outputs { unsafe { *po.add(base + n0 + 48) = T.store32(c33) } }
        if n0 + 64 < outputs { unsafe { *po.add(base + n0 + 64) = T.store32(c34) } }
        if n0 + 80 < outputs { unsafe { *po.add(base + n0 + 80) = T.store32(c35) } }
        if n0 + 96 < outputs { unsafe { *po.add(base + n0 + 96) = T.store32(c36) } }
        if n0 + 112 < outputs { unsafe { *po.add(base + n0 + 112) = T.store32(c37) } }
    }
}

/// `storeMmaTile` into rows `rowOff..` of `out`: a split-K part's slice.
@cfg(gpu = "cuda")
@inline
func storeMmaTileAt<T: Float>(
    c: float32x4, out: &mut [T.Storage],
    mBase: uint, nBase: uint, rows: uint, outputs: uint,
    gid: uint, tid: uint, rowOff: uint,
) {
    let m0 = mBase + gid
    let m1 = m0 + 8
    let n0 = nBase + tid
    let po = unsafe { out.asMutPtr().add(rowOff * outputs) }
    if m0 < rows {
        if n0 < outputs {
            unsafe { *po.add(m0 * outputs + n0) = T.store32(cuda.f32x4Lane0(c)) }
        }
        if n0 + 1 < outputs {
            unsafe { *po.add(m0 * outputs + n0 + 1) = T.store32(cuda.f32x4Lane1(c)) }
        }
    }
    if m1 < rows {
        if n0 < outputs {
            unsafe { *po.add(m1 * outputs + n0) = T.store32(cuda.f32x4Lane2(c)) }
        }
        if n0 + 1 < outputs {
            unsafe { *po.add(m1 * outputs + n0 + 1) = T.store32(cuda.f32x4Lane3(c)) }
        }
    }
}

/// Stores `v` as up to three `bfloat16` terms: `hi`, then what `hi` misses
/// in `mid`, then what both miss in `lo`.
@inline
func splitBf16(v: float32, hi: *mut bfloat16, mid: *mut bfloat16, lo: *mut bfloat16, at: uint, midX: bool, loX: bool) {
    let h0 = v as bfloat16
    unsafe { *hi.add(at) = h0 }
    if midX {
        let r1 = v - (h0 as float32)
        let h1 = r1 as bfloat16
        unsafe { *mid.add(at) = h1 }
        if loX {
            unsafe { *lo.add(at) = (r1 - (h1 as float32)) as bfloat16 }
        }
    }
}

/// out[i] = the sum of `splits` parts of `n`: split-K's last step.
@groupSize(256)
kernel func sumPartsK<T: Float>(parts: &[T.Storage], out: &mut [T.Storage], n: uint, splits: uint) {
    let i = gpu.index()
    if i < n {
        var s: float32 = 0.0
        var p: uint = 0
        while p < splits {
            s += unsafe { T.load32(*parts.asPtr().add(p * n + i)) }
            p += 1
        }
        unsafe { *out.asMutPtr().add(i) = T.store32(s) }
    }
}

/// Ampere (`sm_80`+) Tensor Core tiled prefill GEMM for `bfloat16` weights:
/// `64x64x32` block tile, 4 warps (`2x2` of `32x32`), using `ldmatrix` and
/// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. When `T == float32`,
/// splits `x` into `x_hi + x_lo` (`bf16` + residual `bf16`) to preserve ~16-bit
/// mantissa precision (`~1e-5` error) while reusing the `W` fragment.
@groupSize(128)
kernel func linearTilesBf16CudaK<T: Float, W: Float>(
    x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage],
    rows: uint, inputs: uint, outputs: uint, terms: uint, kChunk: uint,
) {
    // 64 rows x (32 + 8 padding) to avoid shared-memory bank conflicts while keeping 16-byte alignment.
    // Three bf16 slices (sxHi + sxMid + sxLo) represent float32 inputs to full 24-bit mantissa precision.
    group var sxHi: [bfloat16; 2560]
    group var sxMid: [bfloat16; 2560]
    group var sxLo: [bfloat16; 2560]
    group var sw: [bfloat16; 2560]

    @cfg(gpu = "cuda")
    {
        let out0 = gpu.groupId().x * 64
        // Split-K: group row `y` takes row tile `y / splits` and the `y % splits`th
        // `kChunk` of the inputs, and writes its own `rows x outputs` slice of `out`.
        let splits = if inputs > kChunk { ((inputs + kChunk - 1) / kChunk) as uint32 } else { 1 as uint32 }
        let yy = gpu.groupId().y as uint32
        let row0 = ((yy / splits) as uint) * 64
        let part = (yy % splits) as uint
        let kBegin = part * kChunk
        let kEnd = if kBegin + kChunk < inputs { kBegin + kChunk } else { inputs }
        let rowOff = part * rows
        let thread = gpu.localIndex()
        let warp = gpu.subgroupId()
        let lane = gpu.laneId()
        let wm = (warp >> 1) * 32
        let wn = (warp & 1) * 32

        let tr = thread >> 2
        let tk = (thread & 3) * 8
        // `float32` activations as one to three `bfloat16` terms: one is
        // llama.cpp's precision, three keep float32's to about 1e-7.
        let midX = T.FLOAT_TAG == 2 && terms > 1
        let loX = T.FLOAT_TAG == 2 && terms > 2
        let fastW = W.FLOAT_TAG == 1 && (inputs & 7) == 0

        let zero4 = cuda.zeroF32x4()
        var c00 = zero4
        var c01 = zero4
        var c02 = zero4
        var c03 = zero4
        var c10 = zero4
        var c11 = zero4
        var c12 = zero4
        var c13 = zero4

        let sxHiPtr = sxHi.asMutPtr()
        let sxMidPtr = sxMid.asMutPtr()
        let sxLoPtr = sxLo.asMutPtr()
        let swPtr = sw.asMutPtr()
        let bRow = lane & 7
        let bColOff = ((lane >> 3) & 1) * 8
        let aRow = lane & 15
        let aColOff = (lane >> 4) * 8

        var k = kBegin
        while k < kEnd {
            // Load 64x32 tiles of x (into sxHi/sxLo) and w (into sw).
            var pass: uint = 0
            while pass < 2 {
                let r = tr + pass * 32
                let gxRow = row0 + r
                let gwRow = out0 + r
                let dstOff = r * 40 + tk

                if gxRow < rows && k + tk + 8 <= inputs && T.FLOAT_TAG == 2 && (inputs & 1) == 0 {
                    // Eight float32s as four 64-bit loads.
                    let p64 = unsafe { x.asPtr().add(gxRow * inputs + k + tk) } as *const uint64
                    let (u0, u1, u2, u3) = unsafe { (*p64, *p64.add(1), *p64.add(2), *p64.add(3)) }
                    splitBf16(float32.fromBits(u0 as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff, midX, loX)
                    splitBf16(float32.fromBits((u0 >> 32) as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 1, midX, loX)
                    splitBf16(float32.fromBits(u1 as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 2, midX, loX)
                    splitBf16(float32.fromBits((u1 >> 32) as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 3, midX, loX)
                    splitBf16(float32.fromBits(u2 as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 4, midX, loX)
                    splitBf16(float32.fromBits((u2 >> 32) as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 5, midX, loX)
                    splitBf16(float32.fromBits(u3 as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 6, midX, loX)
                    splitBf16(float32.fromBits((u3 >> 32) as uint32), sxHiPtr, sxMidPtr, sxLoPtr, dstOff + 7, midX, loX)
                } else if gxRow < rows && k + tk + 8 <= inputs {
                    let px = unsafe { x.asPtr().add(gxRow * inputs + k + tk) }
                    var j: uint = 0
                    while j < 8 {
                        splitBf16(unsafe { T.load32(*px.add(j)) }, sxHiPtr, sxMidPtr, sxLoPtr, dstOff + j, midX, loX)
                        j += 1
                    }
                } else {
                    var j: uint = 0
                    while j < 8 {
                        let v = if gxRow < rows && k + tk + j < inputs {
                            unsafe { T.load32(*x.asPtr().add(gxRow * inputs + k + tk + j)) }
                        } else {
                            0.0f32
                        }
                        splitBf16(v, sxHiPtr, sxMidPtr, sxLoPtr, dstOff + j, midX, loX)
                        j += 1
                    }
                }

                if fastW && gwRow < outputs && k + tk + 8 <= inputs {
                    unsafe {
                        cuda.cpAsyncCg16(
                            swPtr.add(dstOff) as *mut uint8,
                            w.asPtr().add(gwRow * inputs + k + tk) as *const uint8,
                        )
                    }
                } else {
                    var j: uint = 0
                    while j < 8 {
                        let v = if gwRow < outputs && k + tk + j < inputs {
                            unsafe { W.load32(*w.asPtr().add(gwRow * inputs + k + tk + j)) as bfloat16 }
                        } else {
                            0.0 as bfloat16
                        }
                        unsafe { *swPtr.add(dstOff + j) = v }
                        j += 1
                    }
                }
                pass += 1
            }

            if fastW {
                unsafe {
                    cuda.cpAsyncCommit()
                    cuda.cpAsyncWait0()
                }
            }
            gpu.barrier()

            // Two K=16 MMA steps over the K=32 shared tile.
            var ks: uint = 0
            while ks < 32 {
                let bCol = ks + bColOff
                let aCol = ks + aColOff
                unsafe {
                    let b0 = cuda.ldmatrixX2(swPtr.add((wn + bRow) * 40 + bCol) as *const uint8)
                    let b1 = cuda.ldmatrixX2(swPtr.add((wn + 8 + bRow) * 40 + bCol) as *const uint8)
                    let b2 = cuda.ldmatrixX2(swPtr.add((wn + 16 + bRow) * 40 + bCol) as *const uint8)
                    let b3 = cuda.ldmatrixX2(swPtr.add((wn + 24 + bRow) * 40 + bCol) as *const uint8)

                    let ah0 = cuda.ldmatrixX4(sxHiPtr.add((wm + aRow) * 40 + aCol) as *const uint8)
                    let ah1 = cuda.ldmatrixX4(sxHiPtr.add((wm + 16 + aRow) * 40 + aCol) as *const uint8)

                    c00 = cuda.mmaM16n8k16F32Bf16(ah0, b0, c00)
                    c01 = cuda.mmaM16n8k16F32Bf16(ah0, b1, c01)
                    c02 = cuda.mmaM16n8k16F32Bf16(ah0, b2, c02)
                    c03 = cuda.mmaM16n8k16F32Bf16(ah0, b3, c03)
                    c10 = cuda.mmaM16n8k16F32Bf16(ah1, b0, c10)
                    c11 = cuda.mmaM16n8k16F32Bf16(ah1, b1, c11)
                    c12 = cuda.mmaM16n8k16F32Bf16(ah1, b2, c12)
                    c13 = cuda.mmaM16n8k16F32Bf16(ah1, b3, c13)

                    if midX {
                        let am0 = cuda.ldmatrixX4(sxMidPtr.add((wm + aRow) * 40 + aCol) as *const uint8)
                        let am1 = cuda.ldmatrixX4(sxMidPtr.add((wm + 16 + aRow) * 40 + aCol) as *const uint8)
                        c00 = cuda.mmaM16n8k16F32Bf16(am0, b0, c00)
                        c01 = cuda.mmaM16n8k16F32Bf16(am0, b1, c01)
                        c02 = cuda.mmaM16n8k16F32Bf16(am0, b2, c02)
                        c03 = cuda.mmaM16n8k16F32Bf16(am0, b3, c03)
                        c10 = cuda.mmaM16n8k16F32Bf16(am1, b0, c10)
                        c11 = cuda.mmaM16n8k16F32Bf16(am1, b1, c11)
                        c12 = cuda.mmaM16n8k16F32Bf16(am1, b2, c12)
                        c13 = cuda.mmaM16n8k16F32Bf16(am1, b3, c13)
                    }
                    if loX {
                        let al0 = cuda.ldmatrixX4(sxLoPtr.add((wm + aRow) * 40 + aCol) as *const uint8)
                        let al1 = cuda.ldmatrixX4(sxLoPtr.add((wm + 16 + aRow) * 40 + aCol) as *const uint8)
                        c00 = cuda.mmaM16n8k16F32Bf16(al0, b0, c00)
                        c01 = cuda.mmaM16n8k16F32Bf16(al0, b1, c01)
                        c02 = cuda.mmaM16n8k16F32Bf16(al0, b2, c02)
                        c03 = cuda.mmaM16n8k16F32Bf16(al0, b3, c03)
                        c10 = cuda.mmaM16n8k16F32Bf16(al1, b0, c10)
                        c11 = cuda.mmaM16n8k16F32Bf16(al1, b1, c11)
                        c12 = cuda.mmaM16n8k16F32Bf16(al1, b2, c12)
                        c13 = cuda.mmaM16n8k16F32Bf16(al1, b3, c13)
                    }
                }
                ks += 16
            }

            gpu.barrier()
            k += 32
        }

        let gid = lane >> 2
        let tid = (lane & 3) * 2
        let mBase = row0 + wm
        let nBase = out0 + wn
        storeMmaTileAt<T>(c00, out, mBase, nBase, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c01, out, mBase, nBase + 8, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c02, out, mBase, nBase + 16, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c03, out, mBase, nBase + 24, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c10, out, mBase + 16, nBase, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c11, out, mBase + 16, nBase + 8, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c12, out, mBase + 16, nBase + 16, rows, outputs, gid, tid, rowOff)
        storeMmaTileAt<T>(c13, out, mBase + 16, nBase + 24, rows, outputs, gid, tid, rowOff)
    }
}

/// Ampere (`sm_80`+) Tensor Core tiled prefill GEMM for `float16` weights.
@groupSize(128)
kernel func linearTilesF16CudaK<T: Float, W: Float>(
    x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage],
    rows: uint, inputs: uint, outputs: uint,
) {
    group var sxHi: [float16; 2560]
    group var sxLo: [float16; 2560]
    group var sw: [float16; 2560]

    @cfg(gpu = "cuda")
    {
        let out0 = gpu.groupId().x * 64
        let row0 = gpu.groupId().y * 64
        let thread = gpu.localIndex()
        let warp = gpu.subgroupId()
        let lane = gpu.laneId()
        let wm = (warp >> 1) * 32
        let wn = (warp & 1) * 32

        let tr = thread >> 2
        let tk = (thread & 3) * 8
        let splitX = T.FLOAT_TAG == 2
        let fastW = W.FLOAT_TAG == 0 && (inputs & 7) == 0

        let zero4 = cuda.zeroF32x4()
        var c00 = zero4
        var c01 = zero4
        var c02 = zero4
        var c03 = zero4
        var c10 = zero4
        var c11 = zero4
        var c12 = zero4
        var c13 = zero4

        let sxHiPtr = sxHi.asMutPtr()
        let sxLoPtr = sxLo.asMutPtr()
        let swPtr = sw.asMutPtr()
        let bRow = lane & 7
        let bColOff = ((lane >> 3) & 1) * 8
        let aRow = lane & 15
        let aColOff = (lane >> 4) * 8

        var k: uint = 0
        while k < inputs {
            var pass: uint = 0
            while pass < 2 {
                let r = tr + pass * 32
                let gxRow = row0 + r
                let gwRow = out0 + r
                let dstOff = r * 40 + tk

                if gxRow < rows && k + tk + 8 <= inputs {
                    let px = unsafe { x.asPtr().add(gxRow * inputs + k + tk) }
                    var j: uint = 0
                    while j < 8 {
                        unsafe {
                            let v = T.load32(*px.add(j))
                            let hi = v as float16
                            *sxHiPtr.add(dstOff + j) = hi
                            if splitX {
                                *sxLoPtr.add(dstOff + j) = (v - (hi as float32)) as float16
                            }
                        }
                        j += 1
                    }
                } else {
                    var j: uint = 0
                    while j < 8 {
                        let v = if gxRow < rows && k + tk + j < inputs {
                            unsafe { T.load32(*x.asPtr().add(gxRow * inputs + k + tk + j)) }
                        } else {
                            0.0f32
                        }
                        let hi = v as float16
                        unsafe {
                            *sxHiPtr.add(dstOff + j) = hi
                            if splitX {
                                *sxLoPtr.add(dstOff + j) = (v - (hi as float32)) as float16
                            }
                        }
                        j += 1
                    }
                }

                if fastW && gwRow < outputs && k + tk + 8 <= inputs {
                    unsafe {
                        cuda.cpAsyncCg16(
                            swPtr.add(dstOff) as *mut uint8,
                            w.asPtr().add(gwRow * inputs + k + tk) as *const uint8,
                        )
                    }
                } else {
                    var j: uint = 0
                    while j < 8 {
                        let v = if gwRow < outputs && k + tk + j < inputs {
                            unsafe { W.load32(*w.asPtr().add(gwRow * inputs + k + tk + j)) as float16 }
                        } else {
                            0.0 as float16
                        }
                        unsafe { *swPtr.add(dstOff + j) = v }
                        j += 1
                    }
                }
                pass += 1
            }

            if fastW {
                unsafe {
                    cuda.cpAsyncCommit()
                    cuda.cpAsyncWait0()
                }
            }
            gpu.barrier()

            var ks: uint = 0
            while ks < 32 {
                let bCol = ks + bColOff
                let aCol = ks + aColOff
                unsafe {
                    let b0 = cuda.ldmatrixX2(swPtr.add((wn + bRow) * 40 + bCol) as *const uint8)
                    let b1 = cuda.ldmatrixX2(swPtr.add((wn + 8 + bRow) * 40 + bCol) as *const uint8)
                    let b2 = cuda.ldmatrixX2(swPtr.add((wn + 16 + bRow) * 40 + bCol) as *const uint8)
                    let b3 = cuda.ldmatrixX2(swPtr.add((wn + 24 + bRow) * 40 + bCol) as *const uint8)

                    let ah0 = cuda.ldmatrixX4(sxHiPtr.add((wm + aRow) * 40 + aCol) as *const uint8)
                    let ah1 = cuda.ldmatrixX4(sxHiPtr.add((wm + 16 + aRow) * 40 + aCol) as *const uint8)

                    c00 = cuda.mmaM16n8k16F32F16(ah0, b0, c00)
                    c01 = cuda.mmaM16n8k16F32F16(ah0, b1, c01)
                    c02 = cuda.mmaM16n8k16F32F16(ah0, b2, c02)
                    c03 = cuda.mmaM16n8k16F32F16(ah0, b3, c03)
                    c10 = cuda.mmaM16n8k16F32F16(ah1, b0, c10)
                    c11 = cuda.mmaM16n8k16F32F16(ah1, b1, c11)
                    c12 = cuda.mmaM16n8k16F32F16(ah1, b2, c12)
                    c13 = cuda.mmaM16n8k16F32F16(ah1, b3, c13)

                    if splitX {
                        let al0 = cuda.ldmatrixX4(sxLoPtr.add((wm + aRow) * 40 + aCol) as *const uint8)
                        let al1 = cuda.ldmatrixX4(sxLoPtr.add((wm + 16 + aRow) * 40 + aCol) as *const uint8)
                        c00 = cuda.mmaM16n8k16F32F16(al0, b0, c00)
                        c01 = cuda.mmaM16n8k16F32F16(al0, b1, c01)
                        c02 = cuda.mmaM16n8k16F32F16(al0, b2, c02)
                        c03 = cuda.mmaM16n8k16F32F16(al0, b3, c03)
                        c10 = cuda.mmaM16n8k16F32F16(al1, b0, c10)
                        c11 = cuda.mmaM16n8k16F32F16(al1, b1, c11)
                        c12 = cuda.mmaM16n8k16F32F16(al1, b2, c12)
                        c13 = cuda.mmaM16n8k16F32F16(al1, b3, c13)
                    }
                }
                ks += 16
            }

            gpu.barrier()
            k += 32
        }

        let gid = lane >> 2
        let tid = (lane & 3) * 2
        let mBase = row0 + wm
        let nBase = out0 + wn
        storeMmaTile<T>(c00, out, mBase, nBase, rows, outputs, gid, tid)
        storeMmaTile<T>(c01, out, mBase, nBase + 8, rows, outputs, gid, tid)
        storeMmaTile<T>(c02, out, mBase, nBase + 16, rows, outputs, gid, tid)
        storeMmaTile<T>(c03, out, mBase, nBase + 24, rows, outputs, gid, tid)
        storeMmaTile<T>(c10, out, mBase + 16, nBase, rows, outputs, gid, tid)
        storeMmaTile<T>(c11, out, mBase + 16, nBase + 8, rows, outputs, gid, tid)
        storeMmaTile<T>(c12, out, mBase + 16, nBase + 16, rows, outputs, gid, tid)
        storeMmaTile<T>(c13, out, mBase + 16, nBase + 24, rows, outputs, gid, tid)
    }
}

/// `linearK` for many rows of `x`, on Metal: a group computes 32 rows by 64
/// outputs with the 8 by 8 matrix instructions. Its four subgroups take 16
/// rows by 32 outputs each, and the group copies 32 inputs at a time to its
/// own memory, with zeros past the last.
@groupSize(128)
kernel func linearTilesK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], rows: uint, inputs: uint, outputs: uint) {
    // x[row][k], w[k][output] and out[row][output].
    group var tx: [float32; 1024]
    group var tw: [float32; 2048]
    group var to: [float32; 2048]
    let wide = (outputs + 63) / 64
    let group = gpu.groupId().x
    let thread = gpu.localIndex()
    let (row0, out0) = ((group / wide) * 32, (group % wide) * 64)
    @cfg(gpu = "metal")
    {
        // What this thread copies: 8 inputs of a row, and 16 of an output.
        let (xr, xk) = (thread / 4, thread % 4 * 8)
        let (wo, wk) = (thread / 2, thread % 2 * 16)
        // What its subgroup computes.
        let (sr, so) = (gpu.subgroupId() / 2 * 16, gpu.subgroupId() % 2 * 32)
        // Past the last row or output, copies the last again: the result is
        // dropped, and checking each value would take as long as the rest.
        let xrow = if row0 + xr < rows { row0 + xr } else { rows - 1 }
        let wrow = if out0 + wo < outputs { out0 + wo } else { outputs - 1 }
        let px = unsafe { x.asPtr().add(xrow * inputs + xk) }
        let pw = unsafe { w.asPtr().add(wrow * inputs + wk) }
        var c00 = metal.zero8x8F32()
        var c01 = metal.zero8x8F32()
        var c02 = metal.zero8x8F32()
        var c03 = metal.zero8x8F32()
        var c10 = metal.zero8x8F32()
        var c11 = metal.zero8x8F32()
        var c12 = metal.zero8x8F32()
        var c13 = metal.zero8x8F32()
        var k: uint = 0
        while k < inputs {
            var i: uint = 0
            if k + 32 <= inputs {
                while i < 8 {
                    unsafe { *tx.asMutPtr().add(xr * 32 + xk + i) = T.load32(*px.add(k + i)) }
                    i += 1
                }
                i = 0
                while i < 16 {
                    unsafe { *tw.asMutPtr().add((wk + i) * 64 + wo) = W.load32(*pw.add(k + i)) }
                    i += 1
                }
            } else {
                while i < 8 {
                    tx[xr * 32 + xk + i] = if k + xk + i < inputs { unsafe { T.load32(*px.add(k + i)) } } else { 0.0 }
                    i += 1
                }
                i = 0
                while i < 16 {
                    tw[(wk + i) * 64 + wo] = if k + wk + i < inputs { unsafe { W.load32(*pw.add(k + i)) } } else { 0.0 }
                    i += 1
                }
            }
            gpu.barrier()
            var j: uint = 0
            while j < 32 {
                unsafe {
                    let (gx, gw) = (tx.asPtr().add(sr * 32 + j), tw.asPtr().add(j * 64 + so))
                    let x0 = metal.load8x8F32(gx, 32)
                    let x1 = metal.load8x8F32(gx.add(8 * 32), 32)
                    let w0 = metal.load8x8F32(gw, 64)
                    let w1 = metal.load8x8F32(gw.add(8), 64)
                    let w2 = metal.load8x8F32(gw.add(16), 64)
                    let w3 = metal.load8x8F32(gw.add(24), 64)
                    c00 = metal.mma8x8F32(x0, w0, c00)
                    c01 = metal.mma8x8F32(x0, w1, c01)
                    c02 = metal.mma8x8F32(x0, w2, c02)
                    c03 = metal.mma8x8F32(x0, w3, c03)
                    c10 = metal.mma8x8F32(x1, w0, c10)
                    c11 = metal.mma8x8F32(x1, w1, c11)
                    c12 = metal.mma8x8F32(x1, w2, c12)
                    c13 = metal.mma8x8F32(x1, w3, c13)
                }
                j += 8
            }
            gpu.barrier()
            k += 32
        }
        unsafe {
            let p = to.asMutPtr().add(sr * 64 + so)
            metal.store8x8F32(c00, p, 64)
            metal.store8x8F32(c01, p.add(8), 64)
            metal.store8x8F32(c02, p.add(16), 64)
            metal.store8x8F32(c03, p.add(24), 64)
            metal.store8x8F32(c10, p.add(8 * 64), 64)
            metal.store8x8F32(c11, p.add(8 * 64 + 8), 64)
            metal.store8x8F32(c12, p.add(8 * 64 + 16), 64)
            metal.store8x8F32(c13, p.add(8 * 64 + 24), 64)
        }
        gpu.barrier()
        var i = thread
        while i < 2048 {
            let (r, o) = (row0 + i / 64, out0 + i % 64)
            if r < rows && o < outputs {
                out[r * outputs + o] = T.store32(to[i])
            }
            i += 128
        }
    }
}

/// `rmsNormK`, with a group for each row (coalesced stride-64 reads).
@groupSize(64)
kernel func rmsNormSharedK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], eps: float32, dim: uint) {
    group var parts: [float32; 64]
    let row = gpu.groupId().x
    let thread = gpu.localIndex()
    let px = unsafe { x.asPtr().add(row * dim) }
    var ss: float32 = 0.0
    var i = thread
    while i < dim {
        let v = unsafe { T.load32(*px.add(i)) }
        ss += v * v
        i += shareThreads
    }
    let sum = subgroup.sum(ss)
    if gpu.laneId() == 0 {
        parts[gpu.subgroupId()] = sum
    }
    gpu.barrier()
    var all: float32 = 0.0
    var p: uint = 0
    while p < gpu.subgroups() {
        all += parts[p]
        p += 1
    }
    let scale = 1.0 / (all / (dim as float32) + eps).sqrt()
    let pw = w.asPtr()
    let po = unsafe { out.asMutPtr().add(row * dim) }
    i = thread
    while i < dim {
        unsafe { *po.add(i) = T.store32(T.load32(*px.add(i)) * scale * W.load32(*pw.add(i))) }
        i += shareThreads
    }
}

/// Threads per row in the wide CUDA norms: 8 warps, so a 1024-wide row is
/// two 64-bit loads per thread instead of sixteen dependent scalar ones.
const wideNormThreads: uint = 256

/// `rmsNormSharedK` for CUDA: 256 threads per row and 64-bit loads when `T`
/// is `float32` and `dim` is even. Needs contiguous rows at offset 0.
@groupSize(256)
kernel func rmsNormWideCudaK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], eps: float32, dim: uint) {
    group var parts: [float32; 8]
    let row = gpu.groupId().x
    let thread = gpu.localIndex()
    let px = unsafe { x.asPtr().add(row * dim) }
    let po = unsafe { out.asMutPtr().add(row * dim) }
    let pw = w.asPtr()
    let paired = T.FLOAT_TAG == 2 && (dim & 1) == 0
    var ss: float32 = 0.0
    if paired {
        let n2 = dim >> 1
        let px64 = px as *const uint64
        var i = thread
        while i < n2 {
            let a = unsafe { *px64.add(i) }
            let v0 = float32.fromBits(a as uint32)
            let v1 = float32.fromBits((a >> 32) as uint32)
            ss += v0 * v0 + v1 * v1
            i += wideNormThreads
        }
    } else {
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*px.add(i)) }
            ss += v * v
            i += wideNormThreads
        }
    }
    let sum = subgroup.sum(ss)
    if gpu.laneId() == 0 {
        parts[gpu.subgroupId()] = sum
    }
    gpu.barrier()
    var all: float32 = 0.0
    var p: uint = 0
    while p < gpu.subgroups() {
        all += parts[p]
        p += 1
    }
    let scale = 1.0 / (all / (dim as float32) + eps).sqrt()
    if paired {
        let n2 = dim >> 1
        let px64 = px as *const uint64
        let po64 = po as *mut uint64
        var i = thread
        while i < n2 {
            unsafe {
                let a = *px64.add(i)
                let o0 = float32.fromBits(a as uint32) * scale * W.load32(*pw.add(i * 2))
                let o1 = float32.fromBits((a >> 32) as uint32) * scale * W.load32(*pw.add(i * 2 + 1))
                *po64.add(i) = (o0.toBits() as uint64) | ((o1.toBits() as uint64) << 32)
            }
            i += wideNormThreads
        }
    } else {
        var i = thread
        while i < dim {
            unsafe { *po.add(i) = T.store32(T.load32(*px.add(i)) * scale * W.load32(*pw.add(i))) }
            i += wideNormThreads
        }
    }
}

/// `addRmsNormSharedK` for CUDA: 256 threads per row and 64-bit loads when
/// `T` is `float32` and `dim` is even. Each thread reads back only the sums
/// it wrote itself. Needs contiguous rows at offset 0.
@groupSize(256)
kernel func addRmsNormWideCudaK<T: Float, W: Float>(
    x: &[T.Storage], delta: &[T.Storage], w: &[W.Storage],
    sumOut: &mut [T.Storage], normOut: &mut [T.Storage],
    eps: float32, dim: uint,
) {
    group var parts: [float32; 8]
    let row = gpu.groupId().x
    let thread = gpu.localIndex()
    let off = row * dim
    let px = unsafe { x.asPtr().add(off) }
    let pd = unsafe { delta.asPtr().add(off) }
    let ps = unsafe { sumOut.asMutPtr().add(off) }
    let pn = unsafe { normOut.asMutPtr().add(off) }
    let pw = w.asPtr()
    let paired = T.FLOAT_TAG == 2 && (dim & 1) == 0
    var ss: float32 = 0.0
    if paired {
        let n2 = dim >> 1
        let px64 = px as *const uint64
        let pd64 = pd as *const uint64
        let ps64 = ps as *mut uint64
        var i = thread
        while i < n2 {
            unsafe {
                let a = *px64.add(i)
                let b = *pd64.add(i)
                let s0 = float32.fromBits(a as uint32) + float32.fromBits(b as uint32)
                let s1 = float32.fromBits((a >> 32) as uint32) + float32.fromBits((b >> 32) as uint32)
                *ps64.add(i) = (s0.toBits() as uint64) | ((s1.toBits() as uint64) << 32)
                ss += s0 * s0 + s1 * s1
            }
            i += wideNormThreads
        }
    } else {
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*px.add(i)) + T.load32(*pd.add(i)) }
            unsafe { *ps.add(i) = T.store32(v) }
            ss += v * v
            i += wideNormThreads
        }
    }
    let sum = subgroup.sum(ss)
    if gpu.laneId() == 0 {
        parts[gpu.subgroupId()] = sum
    }
    gpu.barrier()
    var all: float32 = 0.0
    var p: uint = 0
    while p < gpu.subgroups() {
        all += parts[p]
        p += 1
    }
    let scale = 1.0 / (all / (dim as float32) + eps).sqrt()
    if paired {
        let n2 = dim >> 1
        let ps64 = ps as *const uint64
        let pn64 = pn as *mut uint64
        var i = thread
        while i < n2 {
            unsafe {
                let s = *ps64.add(i)
                let o0 = float32.fromBits(s as uint32) * scale * W.load32(*pw.add(i * 2))
                let o1 = float32.fromBits((s >> 32) as uint32) * scale * W.load32(*pw.add(i * 2 + 1))
                *pn64.add(i) = (o0.toBits() as uint64) | ((o1.toBits() as uint64) << 32)
            }
            i += wideNormThreads
        }
    } else {
        var i = thread
        while i < dim {
            unsafe { *pn.add(i) = T.store32(T.load32(*ps.add(i)) * scale * W.load32(*pw.add(i))) }
            i += wideNormThreads
        }
    }
}

/// Threads that share one query and head in `sdpaSharedK`.
const sdpaThreads: uint = 256

/// Whether `sdpaSharedK` takes heads of `dim` values: a lane holds two to
/// eight, in pairs. 64, 128, 192 and 256 values do for 32 lanes.
func sdpaShares(dim: uint, lanes: uint) -> bool {
    lanes >= 32 && dim <= 512 && dim % (lanes * 2) == 0 && dim / (lanes * 2) <= 4
}

/// `sdpaK`, with a group for each query and head whose subgroups share the
/// keys and whose lanes share each key's values. Uses plain scalar `float32`
/// registers (no `float32x2` stack spills).
@groupSize(256)
kernel func sdpaSharedK<T: Float, K: Float>(q: &[T.Storage], k: &[K.Storage], v: &[K.Storage], out: &mut [T.Storage], d: SdpaDims) {
    group var tops: [float32; 8]
    group var totals: [float32; 8]
    group var sums: [float32; 4096]
    let row = gpu.groupId().x
    let (lane, lanes) = (gpu.laneId(), gpu.subgroupSize())
    let (part, partCount) = (gpu.subgroupId(), gpu.subgroups())
    let head = (row % d.heads) / (d.heads / d.kvHeads)
    let (lo, hi) = d.keys((row / d.heads) % d.seq)
    let batch = row / (d.heads * d.seq)
    let first = (batch * d.keyCap * d.kvHeads + head) * d.dim + lane
    let pairs = d.dim / (lanes * 2)
    let next = lanes * 2

    let sc = d.scale
    let pq = unsafe { q.asPtr().add(row * d.dim + lane) }
    let q0a = unsafe { T.load32(*pq) * sc }
    let q0b = unsafe { T.load32(*pq.add(lanes)) * sc }
    let q1a = if pairs > 1 { unsafe { T.load32(*pq.add(next)) * sc } } else { 0.0f32 }
    let q1b = if pairs > 1 { unsafe { T.load32(*pq.add(next + lanes)) * sc } } else { 0.0f32 }
    let q2a = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2)) * sc } } else { 0.0f32 }
    let q2b = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2 + lanes)) * sc } } else { 0.0f32 }
    let q3a = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3)) * sc } } else { 0.0f32 }
    let q3b = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3 + lanes)) * sc } } else { 0.0f32 }

    var (a0a, a0b, a1a, a1b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a2a, a2b, a3a, a3b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var total: float32 = 0.0
    var top: float32 = 0.0
    let kStride = d.kvHeads * d.dim
    var j = lo + part
    while j < hi {
        let at = first + j * kStride
        let (pk, pv) = unsafe { (k.asPtr().add(at), v.asPtr().add(at)) }
        var dot = q0a * unsafe { K.load32(*pk) } + q0b * unsafe { K.load32(*pk.add(lanes)) }
        if pairs > 1 {
            dot += q1a * unsafe { K.load32(*pk.add(next)) } + q1b * unsafe { K.load32(*pk.add(next + lanes)) }
        }
        if pairs > 2 {
            dot += q2a * unsafe { K.load32(*pk.add(next * 2)) } + q2b * unsafe { K.load32(*pk.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            dot += q3a * unsafe { K.load32(*pk.add(next * 3)) } + q3b * unsafe { K.load32(*pk.add(next * 3 + lanes)) }
        }
        var score = subgroup.sum(dot)
        if d.cap > 0.0 {
            score = d.cap * (score / d.cap).tanh()
        }
        var keep: float32 = 1.0
        var w: float32 = 1.0
        if j == lo + part {
            top = score
        } else if score > top {
            keep = (top - score).exp()
            top = score
        } else {
            w = (score - top).exp()
        }
        total = total * keep + w
        a0a = a0a * keep + w * unsafe { K.load32(*pv) }
        a0b = a0b * keep + w * unsafe { K.load32(*pv.add(lanes)) }
        if pairs > 1 {
            a1a = a1a * keep + w * unsafe { K.load32(*pv.add(next)) }
            a1b = a1b * keep + w * unsafe { K.load32(*pv.add(next + lanes)) }
        }
        if pairs > 2 {
            a2a = a2a * keep + w * unsafe { K.load32(*pv.add(next * 2)) }
            a2b = a2b * keep + w * unsafe { K.load32(*pv.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            a3a = a3a * keep + w * unsafe { K.load32(*pv.add(next * 3)) }
            a3b = a3b * keep + w * unsafe { K.load32(*pv.add(next * 3 + lanes)) }
        }
        j += partCount
    }
    if lane == 0 {
        tops[part] = top
        totals[part] = total
    }
    let at = part * d.dim + lane
    sums[at] = a0a
    sums[at + lanes] = a0b
    if pairs > 1 {
        sums[at + next] = a1a
        sums[at + next + lanes] = a1b
    }
    if pairs > 2 {
        sums[at + next * 2] = a2a
        sums[at + next * 2 + lanes] = a2b
    }
    if pairs > 3 {
        sums[at + next * 3] = a3a
        sums[at + next * 3 + lanes] = a3b
    }
    gpu.barrier()
    let used = if hi - lo < partCount { hi - lo } else { partCount }
    var best = tops[0]
    var p: uint = 1
    while p < used {
        best = if tops[p] > best { tops[p] } else { best }
        p += 1
    }
    var i = gpu.localIndex()
    while i < d.dim {
        var sum: float32 = 0.0
        var all: float32 = 0.0
        p = 0
        while p < used {
            let w = (tops[p] - best).exp()
            sum += w * sums[p * d.dim + i]
            all += w * totals[p]
            p += 1
        }
        out[row * d.dim + i] = T.store32(if used > 0 { sum / all } else { 0.0 })
        i += sdpaThreads
    }
}

/// Split-K FlashDecoding Stage 1 for CUDA decode (`seq == 1`, `keyLen >= 128`):
/// launches `(rows, splits)` blocks of 128 threads (4 warps) so all SMs stay busy
/// even with small head counts.
@groupSize(128)
kernel func sdpaSplitCudaK<T: Float, K: Float>(
    q: &[T.Storage], k: &[K.Storage], v: &[K.Storage],
    partOut: &mut [float32], partTop: &mut [float32], partTotal: &mut [float32],
    d: SdpaDims, splits: uint,
) {
    group var tops: [float32; 4]
    group var totals: [float32; 4]
    group var sums: [float32; 2048]
    let row = gpu.groupId().x
    let split = gpu.groupId().y
    let lane = gpu.laneId()
    let lanes = gpu.subgroupSize()
    let part = gpu.subgroupId()
    let partCount = gpu.subgroups()

    let head = (row % d.heads) / (d.heads / d.kvHeads)
    let (lo, hi) = d.keys((row / d.heads) % d.seq)
    let totalKeys = hi - lo
    let chunk = (totalKeys + splits - 1) / splits
    let sLo = lo + split * chunk
    let sHi = if sLo + chunk < hi { sLo + chunk } else { hi }
    let slot = row * splits + split

    if sLo >= sHi {
        if gpu.localIndex() == 0 {
            unsafe {
                *partTop.asMutPtr().add(slot) = -1.0e30f32
                *partTotal.asMutPtr().add(slot) = 0.0f32
            }
        }
        return
    }

    let batch = row / (d.heads * d.seq)
    let first = (batch * d.keyCap * d.kvHeads + head) * d.dim + lane
    let pairs = d.dim / (lanes * 2)
    let next = lanes * 2

    let sc = d.scale
    let pq = unsafe { q.asPtr().add(row * d.dim + lane) }
    let q0a = unsafe { T.load32(*pq) * sc }
    let q0b = unsafe { T.load32(*pq.add(lanes)) * sc }
    let q1a = if pairs > 1 { unsafe { T.load32(*pq.add(next)) * sc } } else { 0.0f32 }
    let q1b = if pairs > 1 { unsafe { T.load32(*pq.add(next + lanes)) * sc } } else { 0.0f32 }
    let q2a = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2)) * sc } } else { 0.0f32 }
    let q2b = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2 + lanes)) * sc } } else { 0.0f32 }
    let q3a = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3)) * sc } } else { 0.0f32 }
    let q3b = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3 + lanes)) * sc } } else { 0.0f32 }

    var (a0a, a0b, a1a, a1b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a2a, a2b, a3a, a3b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var total: float32 = 0.0
    var top: float32 = 0.0
    let kStride = d.kvHeads * d.dim
    var j = sLo + part
    while j < sHi {
        let at = first + j * kStride
        let (pk, pv) = unsafe { (k.asPtr().add(at), v.asPtr().add(at)) }
        var dot = q0a * unsafe { K.load32(*pk) } + q0b * unsafe { K.load32(*pk.add(lanes)) }
        if pairs > 1 {
            dot += q1a * unsafe { K.load32(*pk.add(next)) } + q1b * unsafe { K.load32(*pk.add(next + lanes)) }
        }
        if pairs > 2 {
            dot += q2a * unsafe { K.load32(*pk.add(next * 2)) } + q2b * unsafe { K.load32(*pk.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            dot += q3a * unsafe { K.load32(*pk.add(next * 3)) } + q3b * unsafe { K.load32(*pk.add(next * 3 + lanes)) }
        }
        var score = subgroup.sum(dot)
        if d.cap > 0.0 {
            score = d.cap * (score / d.cap).tanh()
        }
        var keep: float32 = 1.0
        var w: float32 = 1.0
        if j == sLo + part {
            top = score
        } else if score > top {
            keep = (top - score).exp()
            top = score
        } else {
            w = (score - top).exp()
        }
        total = total * keep + w
        a0a = a0a * keep + w * unsafe { K.load32(*pv) }
        a0b = a0b * keep + w * unsafe { K.load32(*pv.add(lanes)) }
        if pairs > 1 {
            a1a = a1a * keep + w * unsafe { K.load32(*pv.add(next)) }
            a1b = a1b * keep + w * unsafe { K.load32(*pv.add(next + lanes)) }
        }
        if pairs > 2 {
            a2a = a2a * keep + w * unsafe { K.load32(*pv.add(next * 2)) }
            a2b = a2b * keep + w * unsafe { K.load32(*pv.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            a3a = a3a * keep + w * unsafe { K.load32(*pv.add(next * 3)) }
            a3b = a3b * keep + w * unsafe { K.load32(*pv.add(next * 3 + lanes)) }
        }
        j += partCount
    }

    if lane == 0 {
        tops[part] = top
        totals[part] = total
    }
    let at = part * d.dim + lane
    sums[at] = a0a
    sums[at + lanes] = a0b
    if pairs > 1 {
        sums[at + next] = a1a
        sums[at + next + lanes] = a1b
    }
    if pairs > 2 {
        sums[at + next * 2] = a2a
        sums[at + next * 2 + lanes] = a2b
    }
    if pairs > 3 {
        sums[at + next * 3] = a3a
        sums[at + next * 3 + lanes] = a3b
    }
    gpu.barrier()

    let used = if sHi > sLo {
        if sHi - sLo < partCount { sHi - sLo } else { partCount }
    } else {
        0 as uint
    }
    var best: float32 = if used > 0 { tops[0] } else { -1.0e30f32 }
    var p: uint = 1
    while p < used {
        best = if tops[p] > best { tops[p] } else { best }
        p += 1
    }
    var i = gpu.localIndex()
    let dstBase = slot * d.dim
    while i < d.dim {
        var sum: float32 = 0.0
        var all: float32 = 0.0
        p = 0
        while p < used {
            let w = (tops[p] - best).exp()
            sum += w * sums[p * d.dim + i]
            all += w * totals[p]
            p += 1
        }
        unsafe { *partOut.asMutPtr().add(dstBase + i) = sum }
        if i == 0 {
            unsafe {
                *partTop.asMutPtr().add(slot) = best
                *partTotal.asMutPtr().add(slot) = all
            }
        }
        i += 128
    }
}

/// Split-K FlashDecoding Stage 2: merges `splits` partial softmax states per row.
@groupSize(128)
kernel func sdpaCombineCudaK<T: Float>(
    partOut: &[float32], partTop: &[float32], partTotal: &[float32],
    out: &mut [T.Storage], dim: uint, splits: uint,
) {
    let row = gpu.groupId().x
    let baseSlot = row * splits
    var best: float32 = -1.0e30
    var s: uint = 0
    while s < splits {
        let tot = unsafe { *partTotal.asPtr().add(baseSlot + s) }
        if tot > 0.0 {
            let t = unsafe { *partTop.asPtr().add(baseSlot + s) }
            if t > best {
                best = t
            }
        }
        s += 1
    }
    var i = gpu.localIndex()
    let po = unsafe { out.asMutPtr().add(row * dim) }
    while i < dim {
        var sum: float32 = 0.0
        var all: float32 = 0.0
        s = 0
        while s < splits {
            let tot = unsafe { *partTotal.asPtr().add(baseSlot + s) }
            if tot > 0.0 {
                let t = unsafe { *partTop.asPtr().add(baseSlot + s) }
                let w = (t - best).exp()
                sum += w * unsafe { *partOut.asPtr().add((baseSlot + s) * dim + i) }
                all += w * tot
            }
            s += 1
        }
        unsafe { *po.add(i) = T.store32(if all > 0.0 { sum / all } else { 0.0 }) }
        i += 128
    }
}

/// Prefill attention for CUDA with `dim == 128`. As in `sdpaPrefillCudaK`,
/// the warps of a block (16 here) each take one query and share 32-key tiles
/// of K and V in shared memory, but each lane scores its own key (a dot
/// product out of shared memory, no shuffles), and the softmax is updated
/// once per tile rather than once per key.
@groupSize(512)
kernel func sdpaPrefillTileK<T: Float, K: Float>(
    q: &[T.Storage], k: &[K.Storage], v: &[K.Storage], out: &mut [T.Storage], d: SdpaDims,
) {
    // Q: 16 x 128. K: 32 x 129, padded so lane `i` reading key `i` hits bank
    // `i + j`. V: 32 x 128, read along a row.
    group var sq: [float32; 2048]
    group var sk: [float32; 4128]
    group var sv: [float32; 4096]
    let qBlock = gpu.groupId().x * 16
    let bh = gpu.groupId().y
    let batch = bh / d.heads
    let qHead = bh % d.heads
    let kvHead = qHead / (d.heads / d.kvHeads)
    let warp = gpu.subgroupId()
    let lane = gpu.laneId()
    let thread = gpu.localIndex()

    let qPos = qBlock + warp
    let validQ = qPos < d.seq
    let row = (batch * d.seq + qPos) * d.heads + qHead
    let (lo, hi) = if validQ { d.keys(qPos) } else { (0 as uint, 0 as uint) }
    let lastQ = if qBlock + 15 < d.seq { qBlock + 15 } else { d.seq - 1 }
    let (blockLo, _) = d.keys(qBlock)
    let (_, blockHi) = d.keys(lastQ)

    let sqPtr = sq.asMutPtr()
    let skPtr = sk.asMutPtr()
    let svPtr = sv.asMutPtr()
    let mq = unsafe { sqPtr.add(warp * 128) }
    if validQ {
        let pq = unsafe { q.asPtr().add(row * 128 + lane) }
        unsafe {
            *mq.add(lane) = T.load32(*pq) * d.scale
            *mq.add(lane + 32) = T.load32(*pq.add(32)) * d.scale
            *mq.add(lane + 64) = T.load32(*pq.add(64)) * d.scale
            *mq.add(lane + 96) = T.load32(*pq.add(96)) * d.scale
        }
    }

    var (a0, a1, a2, a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var total: float32 = 0.0
    var top: float32 = 0.0
    var seen = false
    let kvBase = (batch * d.keyCap * d.kvHeads + kvHead) * 128
    let kStride = d.kvHeads * 128

    var tile = blockLo
    while tile < blockHi {
        let tileLen = if tile + 32 <= blockHi { 32 as uint } else { blockHi - tile }
        var idx = thread
        while idx < tileLen * 128 {
            let tk = idx >> 7
            let td = idx & 127
            let gAt = kvBase + (tile + tk) * kStride + td
            unsafe {
                *skPtr.add(tk * 129 + td) = K.load32(*k.asPtr().add(gAt))
                *svPtr.add(idx) = K.load32(*v.asPtr().add(gAt))
            }
            idx += 512
        }
        gpu.barrier()

        // The same for every lane of a warp: some key of the tile is this query's.
        if validQ && tile < hi && tile + tileLen > lo {
            let key = tile + lane
            let live = lane < tileLen && key >= lo && key < hi
            var score: float32 = 0.0
            if live {
                let pk = unsafe { skPtr.add(lane * 129) }
                var dot: float32 = 0.0
                var i: uint = 0
                while i < 128 {
                    unsafe {
                        dot += *mq.add(i) * *pk.add(i)
                        dot += *mq.add(i + 1) * *pk.add(i + 1)
                        dot += *mq.add(i + 2) * *pk.add(i + 2)
                        dot += *mq.add(i + 3) * *pk.add(i + 3)
                    }
                    i += 4
                }
                score = dot
                if d.cap > 0.0 {
                    score = d.cap * (score / d.cap).tanh()
                }
            }
            // Dead lanes take a live lane's score, so they don't move the max.
            let first = (subgroup.ballot(live) as uint32).trailingZeros() as uint
            let fill = subgroup.shuffle(score, first)
            let tileTop = subgroup.max(if live { score } else { fill })
            let newTop = if seen && top > tileTop { top } else { tileTop }
            let keep = if seen { (top - newTop).exp() } else { 0.0 }
            let p = if live { (score - newTop).exp() } else { 0.0 }
            total = total * keep + subgroup.sum(p)
            a0 *= keep
            a1 *= keep
            a2 *= keep
            a3 *= keep
            var t: uint = 0
            while t < tileLen {
                let pt = subgroup.shuffle(p, t)
                let pv = unsafe { svPtr.add(t * 128 + lane) }
                unsafe {
                    a0 += pt * *pv
                    a1 += pt * *pv.add(32)
                    a2 += pt * *pv.add(64)
                    a3 += pt * *pv.add(96)
                }
                t += 1
            }
            top = newTop
            seen = true
        }
        gpu.barrier()
        tile += 32
    }

    if validQ {
        let inv = if total > 0.0 { 1.0 / total } else { 0.0 }
        let po = unsafe { out.asMutPtr().add(row * 128 + lane) }
        unsafe {
            *po = T.store32(a0 * inv)
            *po.add(32) = T.store32(a1 * inv)
            *po.add(64) = T.store32(a2 * inv)
            *po.add(96) = T.store32(a3 * inv)
        }
    }
}

/// Shared-KV FlashAttention for CUDA prefill (`seq >= 16`, `dim == 64 || dim == 128`):
/// 8 warps per block = 8 queries sharing 32 keys & values in shared memory (32 KB),
/// 8x global KV reuse, zero bank conflicts, causal early exit.
@groupSize(256)
kernel func sdpaPrefillCudaK<T: Float, K: Float>(
    q: &[T.Storage], k: &[K.Storage], v: &[K.Storage], out: &mut [T.Storage], d: SdpaDims,
) {
    group var sk: [float32; 4096]
    group var sv: [float32; 4096]
    let qBlock = gpu.groupId().x * 8
    let bh = gpu.groupId().y
    let batch = bh / d.heads
    let qHead = bh % d.heads
    let kvHead = qHead / (d.heads / d.kvHeads)
    let warp = gpu.subgroupId()
    let lane = gpu.laneId()
    let thread = gpu.localIndex()

    let qPos = qBlock + warp
    let validQ = qPos < d.seq
    let row = (batch * d.seq + qPos) * d.heads + qHead
    let (lo, hi) = if validQ { d.keys(qPos) } else { (0 as uint, 0 as uint) }

    let lastQ = if qBlock + 7 < d.seq { qBlock + 7 } else { d.seq - 1 }
    let (blockLo, _) = d.keys(qBlock)
    let (_, blockHi) = d.keys(lastQ)

    let pairs = d.dim / 64
    let sc = d.scale
    var (q0a, q0b, q1a, q1b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    if validQ {
        let pq = unsafe { q.asPtr().add(row * d.dim + lane) }
        q0a = unsafe { T.load32(*pq) * sc }
        q0b = unsafe { T.load32(*pq.add(32)) * sc }
        if pairs > 1 {
            q1a = unsafe { T.load32(*pq.add(64)) * sc }
            q1b = unsafe { T.load32(*pq.add(96)) * sc }
        }
    }

    var (a0a, a0b, a1a, a1b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var total: float32 = 0.0
    var top: float32 = 0.0
    var firstKey = true

    let skPtr = sk.asMutPtr()
    let svPtr = sv.asMutPtr()
    let kvBase = (batch * d.keyCap * d.kvHeads + kvHead) * d.dim
    let kStride = d.kvHeads * d.dim

    var tile = blockLo
    while tile < blockHi {
        let tileLen = if tile + 32 <= blockHi { 32 as uint } else { blockHi - tile }
        let totalElems = tileLen * d.dim
        var idx = thread
        while idx < totalElems {
            let tk = idx / d.dim
            let td = idx % d.dim
            let gAt = kvBase + (tile + tk) * kStride + td
            unsafe {
                *skPtr.add(idx) = K.load32(*k.asPtr().add(gAt))
                *svPtr.add(idx) = K.load32(*v.asPtr().add(gAt))
            }
            idx += 256
        }
        gpu.barrier()

        if validQ {
            var tk: uint = 0
            while tk < tileLen {
                let keyIdx = tile + tk
                if keyIdx >= lo && keyIdx < hi {
                    let sOff = tk * d.dim + lane
                    var dot = q0a * unsafe { *skPtr.add(sOff) } + q0b * unsafe { *skPtr.add(sOff + 32) }
                    if pairs > 1 {
                        dot += q1a * unsafe { *skPtr.add(sOff + 64) } + q1b * unsafe { *skPtr.add(sOff + 96) }
                    }
                    var score = subgroup.sum(dot)
                    if d.cap > 0.0 {
                        score = d.cap * (score / d.cap).tanh()
                    }
                    var keep: float32 = 1.0
                    var w: float32 = 1.0
                    if firstKey {
                        top = score
                        firstKey = false
                    } else if score > top {
                        keep = (top - score).exp()
                        top = score
                    } else {
                        w = (score - top).exp()
                    }
                    total = total * keep + w
                    a0a = a0a * keep + w * unsafe { *svPtr.add(sOff) }
                    a0b = a0b * keep + w * unsafe { *svPtr.add(sOff + 32) }
                    if pairs > 1 {
                        a1a = a1a * keep + w * unsafe { *svPtr.add(sOff + 64) }
                        a1b = a1b * keep + w * unsafe { *svPtr.add(sOff + 96) }
                    }
                }
                tk += 1
            }
        }
        gpu.barrier()
        tile += 32
    }

    if validQ {
        let inv = if total > 0.0 { 1.0 / total } else { 0.0 }
        let po = unsafe { out.asMutPtr().add(row * d.dim + lane) }
        unsafe {
            *po = T.store32(a0a * inv)
            *po.add(32) = T.store32(a0b * inv)
            if pairs > 1 {
                *po.add(64) = T.store32(a1a * inv)
                *po.add(96) = T.store32(a1b * inv)
            }
        }
    }
}

/// Fused residual add + RMSNorm: `sum = x + delta`, `normed = rmsNorm(sum, w, eps)`.
@groupSize(64)
kernel func addRmsNormSharedK<T: Float, W: Float>(
    x: &[T.Storage], delta: &[T.Storage], w: &[W.Storage],
    sumOut: &mut [T.Storage], normOut: &mut [T.Storage],
    eps: float32, dim: uint,
) {
    group var parts: [float32; 64]
    let row = gpu.groupId().x
    let thread = gpu.localIndex()
    let off = row * dim
    let px = unsafe { x.asPtr().add(off) }
    let pd = unsafe { delta.asPtr().add(off) }
    let ps = unsafe { sumOut.asMutPtr().add(off) }
    var ss: float32 = 0.0
    var i = thread
    while i < dim {
        let v = unsafe { T.load32(*px.add(i)) + T.load32(*pd.add(i)) }
        unsafe { *ps.add(i) = T.store32(v) }
        ss += v * v
        i += shareThreads
    }
    let sum = subgroup.sum(ss)
    if gpu.laneId() == 0 {
        parts[gpu.subgroupId()] = sum
    }
    gpu.barrier()
    var all: float32 = 0.0
    var p: uint = 0
    while p < gpu.subgroups() {
        all += parts[p]
        p += 1
    }
    let scale = 1.0 / (all / (dim as float32) + eps).sqrt()
    let pw = w.asPtr()
    let pn = unsafe { normOut.asMutPtr().add(off) }
    i = thread
    while i < dim {
        unsafe { *pn.add(i) = T.store32(T.load32(*ps.add(i)) * scale * W.load32(*pw.add(i))) }
        i += shareThreads
    }
}

/// Sizes & flags for `qkvPostRopeCacheK` (fits 8-argument `LaunchArgs` limit).
@derive(Copy, Clone)
public struct QkvFuseDims {
    seq: uint32
    heads: uint32
    kvHeads: uint32
    headDim: uint32
    pairs: uint32
    keyCap: uint32
    cachePos: uint32
    ropeStart: uint32
    eps: float32
    hasQNorm: bool
    hasKNorm: bool
    interleaved: bool
}

/// Fused Q/K RMSNorm + RoPE + KV-cache write directly from a concatenated
/// `qkv [batch, seq, (heads + 2*kvHeads) * headDim]` projection.
/// Grid: `((heads + 2 * kvHeads), batch * seq)`, `@groupSize(64)` (1 block per head).
/// Supports `headDim <= 256`.
@groupSize(64)
kernel func qkvPostRopeCacheK<T: Float, K: Float>(
    qkv: &[T.Storage],
    qNormW: &[float32],
    kNormW: &[float32],
    ropeTable: &[float32],
    qOut: &mut [T.Storage],
    kCache: &mut [K.Storage],
    vCache: &mut [K.Storage],
    d: QkvFuseDims,
) {
    group var buf: [float32; 256]
    group var parts: [float32; 8]
    let headIdx = gpu.groupId().x
    let bs = gpu.groupId().y
    let thread = gpu.localIndex()
    let heads = d.heads as uint
    let kvHeads = d.kvHeads as uint
    let dim = d.headDim as uint
    let seq = d.seq as uint
    let qDim = heads * dim
    let kvDim = kvHeads * dim
    let totalDim = qDim + kvDim * 2
    let b = bs / seq
    let s = bs % seq
    let rowBase = bs * totalDim

    if headIdx < heads {
        // Q head: optional rmsNorm + RoPE -> qOut[bs, headIdx, :]
        let src = unsafe { qkv.asPtr().add(rowBase + headIdx * dim) }
        var ss: float32 = 0.0
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*src.add(i)) }
            buf[i] = v
            ss += v * v
            i += 64
        }
        if d.hasQNorm {
            let sum = subgroup.sum(ss)
            if gpu.laneId() == 0 {
                parts[gpu.subgroupId()] = sum
            }
            gpu.barrier()
            var all: float32 = 0.0
            var p: uint = 0
            while p < gpu.subgroups() {
                all += parts[p]
                p += 1
            }
            let scale = 1.0 / (all / (dim as float32) + d.eps).sqrt()
            let pw = qNormW.asPtr()
            i = thread
            while i < dim {
                buf[i] = buf[i] * scale * unsafe { *pw.add(i) }
                i += 64
            }
        }
        gpu.barrier()
        let pairs = d.pairs as uint
        let ropeRow = (d.ropeStart as uint + s) * pairs * 2
        let dst = unsafe { qOut.asMutPtr().add((bs * heads + headIdx) * dim) }
        i = thread
        while i < dim {
            let a = buf[i]
            if i >= 2 * pairs {
                unsafe { *dst.add(i) = T.store32(a) }
            } else {
                let pair = if d.interleaved { i / 2 } else { i % pairs }
                let second = if d.interleaved { (i & 1) == 1 } else { i >= pairs }
                let apart = if d.interleaved { 1 as uint } else { pairs }
                let at = ropeRow + pair * 2
                let cos = unsafe { *ropeTable.asPtr().add(at) }
                let sin = unsafe { *ropeTable.asPtr().add(at + 1) }
                let rot = if second {
                    a * cos + buf[i - apart] * sin
                } else {
                    a * cos - buf[i + apart] * sin
                }
                unsafe { *dst.add(i) = T.store32(rot) }
            }
            i += 64
        }
    } else if headIdx < heads + kvHeads {
        // K head: optional rmsNorm + RoPE -> kCache[b, cachePos + s, kh, :]
        let kh = headIdx - heads
        let src = unsafe { qkv.asPtr().add(rowBase + qDim + kh * dim) }
        var ss: float32 = 0.0
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*src.add(i)) }
            buf[i] = v
            ss += v * v
            i += 64
        }
        if d.hasKNorm {
            let sum = subgroup.sum(ss)
            if gpu.laneId() == 0 {
                parts[gpu.subgroupId()] = sum
            }
            gpu.barrier()
            var all: float32 = 0.0
            var p: uint = 0
            while p < gpu.subgroups() {
                all += parts[p]
                p += 1
            }
            let scale = 1.0 / (all / (dim as float32) + d.eps).sqrt()
            let pw = kNormW.asPtr()
            i = thread
            while i < dim {
                buf[i] = buf[i] * scale * unsafe { *pw.add(i) }
                i += 64
            }
        }
        gpu.barrier()
        let pairs = d.pairs as uint
        let ropeRow = (d.ropeStart as uint + s) * pairs * 2
        let kOff = ((b * (d.keyCap as uint) + (d.cachePos as uint) + s) * kvHeads + kh) * dim
        let dst = unsafe { kCache.asMutPtr().add(kOff) }
        i = thread
        while i < dim {
            let a = buf[i]
            if i >= 2 * pairs {
                unsafe { *dst.add(i) = K.store32(a) }
            } else {
                let pair = if d.interleaved { i / 2 } else { i % pairs }
                let second = if d.interleaved { (i & 1) == 1 } else { i >= pairs }
                let apart = if d.interleaved { 1 as uint } else { pairs }
                let at = ropeRow + pair * 2
                let cos = unsafe { *ropeTable.asPtr().add(at) }
                let sin = unsafe { *ropeTable.asPtr().add(at + 1) }
                let rot = if second {
                    a * cos + buf[i - apart] * sin
                } else {
                    a * cos - buf[i + apart] * sin
                }
                unsafe { *dst.add(i) = K.store32(rot) }
            }
            i += 64
        }
    } else {
        // V head: cast & copy directly -> vCache[b, cachePos + s, vh, :]
        let vh = headIdx - heads - kvHeads
        let src = unsafe { qkv.asPtr().add(rowBase + qDim + kvDim + vh * dim) }
        let vOff = ((b * (d.keyCap as uint) + (d.cachePos as uint) + s) * kvHeads + vh) * dim
        let dst = unsafe { vCache.asMutPtr().add(vOff) }
        var i = thread
        while i < dim {
            unsafe { *dst.add(i) = K.store32(T.load32(*src.add(i))) }
            i += 64
        }
    }
}

/// Stage 1 of GPU argmax: `blocks` blocks of 256 threads reduce `n` elements to
/// `blocks` partial `(val, idx)` pairs.
@groupSize(256)
kernel func argmaxPartK<T: Float>(
    x: &[T.Storage], partVal: &mut [float32], partIdx: &mut [uint32], n: uint, blocks: uint,
) {
    group var sVal: [float32; 256]
    group var sIdx: [uint32; 256]
    let tid = gpu.localIndex()
    let bid = gpu.groupId().x
    var bestVal = float32.NEG_INFINITY
    var bestIdx: uint32 = 0
    var i = bid * 256 + tid
    let stride = blocks * 256
    while i < n {
        let v = unsafe { T.load32(*x.asPtr().add(i)) }
        if v > bestVal {
            bestVal = v
            bestIdx = i as uint32
        }
        i += stride
    }
    sVal[tid] = bestVal
    sIdx[tid] = bestIdx
    gpu.barrier()
    var step: uint = 128
    while step > 0 {
        if tid < step {
            let rv = sVal[tid + step]
            let ri = sIdx[tid + step]
            if rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid]) {
                sVal[tid] = rv
                sIdx[tid] = ri
            }
        }
        gpu.barrier()
        step >>= 1
    }
    if tid == 0 {
        unsafe {
            *partVal.asMutPtr().add(bid) = sVal[0]
            *partIdx.asMutPtr().add(bid) = sIdx[0]
        }
    }
}

/// Stage 2 of GPU argmax: 1 block of 64 threads merges `blocks <= 64` partials -> 1 `uint32`.
@groupSize(64)
kernel func argmaxMergeK(partVal: &[float32], partIdx: &[uint32], out: &mut [uint32], blocks: uint) {
    group var sVal: [float32; 64]
    group var sIdx: [uint32; 64]
    let tid = gpu.localIndex()
    if tid < blocks {
        unsafe {
            sVal[tid] = *partVal.asPtr().add(tid)
            sIdx[tid] = *partIdx.asPtr().add(tid)
        }
    } else {
        sVal[tid] = float32.NEG_INFINITY
        sIdx[tid] = 0
    }
    gpu.barrier()
    var step: uint = 32
    while step > 0 {
        if tid < step {
            let rv = sVal[tid + step]
            let ri = sIdx[tid + step]
            if rv > sVal[tid] || (rv == sVal[tid] && ri < sIdx[tid]) {
                sVal[tid] = rv
                sIdx[tid] = ri
            }
        }
        gpu.barrier()
        step >>= 1
    }
    if tid == 0 {
        unsafe { *out.asMutPtr() = sIdx[0] }
    }
}

/// Graph-capturable fused Q/K RMSNorm + RoPE + KV-cache write for single-token
/// decode: reads `pos = state[1]` directly on GPU so one captured CUDA Graph
/// serves every position `0 ..< capacity`.
@groupSize(64)
kernel func qkvPostRopeCacheIndirectK<T: Float, K: Float>(
    qkv: &[T.Storage],
    qNormW: &[float32],
    kNormW: &[float32],
    ropeTable: &[float32],
    state: &[uint32],
    qOut: &mut [T.Storage],
    kCache: &mut [K.Storage],
    vCache: &mut [K.Storage],
    d: QkvFuseDims,
) {
    group var buf: [float32; 256]
    group var parts: [float32; 8]
    let headIdx = gpu.groupId().x
    let thread = gpu.localIndex()
    let heads = d.heads as uint
    let kvHeads = d.kvHeads as uint
    let dim = d.headDim as uint
    let qDim = heads * dim
    let kvDim = kvHeads * dim
    let pos = unsafe { *state.asPtr().add(1) } as uint

    if headIdx < heads {
        let src = unsafe { qkv.asPtr().add(headIdx * dim) }
        var ss: float32 = 0.0
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*src.add(i)) }
            buf[i] = v
            ss += v * v
            i += 64
        }
        if d.hasQNorm {
            let sum = subgroup.sum(ss)
            if gpu.laneId() == 0 {
                parts[gpu.subgroupId()] = sum
            }
            gpu.barrier()
            var all: float32 = 0.0
            var p: uint = 0
            while p < gpu.subgroups() {
                all += parts[p]
                p += 1
            }
            let scale = 1.0 / (all / (dim as float32) + d.eps).sqrt()
            let pw = qNormW.asPtr()
            i = thread
            while i < dim {
                buf[i] = buf[i] * scale * unsafe { *pw.add(i) }
                i += 64
            }
        }
        gpu.barrier()
        let pairs = d.pairs as uint
        let ropeRow = pos * pairs * 2
        let dst = unsafe { qOut.asMutPtr().add(headIdx * dim) }
        i = thread
        while i < dim {
            let a = buf[i]
            if i >= 2 * pairs {
                unsafe { *dst.add(i) = T.store32(a) }
            } else {
                let pair = if d.interleaved { i / 2 } else { i % pairs }
                let second = if d.interleaved { (i & 1) == 1 } else { i >= pairs }
                let apart = if d.interleaved { 1 as uint } else { pairs }
                let at = ropeRow + pair * 2
                let cos = unsafe { *ropeTable.asPtr().add(at) }
                let sin = unsafe { *ropeTable.asPtr().add(at + 1) }
                let rot = if second {
                    a * cos + buf[i - apart] * sin
                } else {
                    a * cos - buf[i + apart] * sin
                }
                unsafe { *dst.add(i) = T.store32(rot) }
            }
            i += 64
        }
    } else if headIdx < heads + kvHeads {
        let kh = headIdx - heads
        let src = unsafe { qkv.asPtr().add(qDim + kh * dim) }
        var ss: float32 = 0.0
        var i = thread
        while i < dim {
            let v = unsafe { T.load32(*src.add(i)) }
            buf[i] = v
            ss += v * v
            i += 64
        }
        if d.hasKNorm {
            let sum = subgroup.sum(ss)
            if gpu.laneId() == 0 {
                parts[gpu.subgroupId()] = sum
            }
            gpu.barrier()
            var all: float32 = 0.0
            var p: uint = 0
            while p < gpu.subgroups() {
                all += parts[p]
                p += 1
            }
            let scale = 1.0 / (all / (dim as float32) + d.eps).sqrt()
            let pw = kNormW.asPtr()
            i = thread
            while i < dim {
                buf[i] = buf[i] * scale * unsafe { *pw.add(i) }
                i += 64
            }
        }
        gpu.barrier()
        let pairs = d.pairs as uint
        let ropeRow = pos * pairs * 2
        let kOff = (pos * kvHeads + kh) * dim
        let dst = unsafe { kCache.asMutPtr().add(kOff) }
        i = thread
        while i < dim {
            let a = buf[i]
            if i >= 2 * pairs {
                unsafe { *dst.add(i) = K.store32(a) }
            } else {
                let pair = if d.interleaved { i / 2 } else { i % pairs }
                let second = if d.interleaved { (i & 1) == 1 } else { i >= pairs }
                let apart = if d.interleaved { 1 as uint } else { pairs }
                let at = ropeRow + pair * 2
                let cos = unsafe { *ropeTable.asPtr().add(at) }
                let sin = unsafe { *ropeTable.asPtr().add(at + 1) }
                let rot = if second {
                    a * cos + buf[i - apart] * sin
                } else {
                    a * cos - buf[i + apart] * sin
                }
                unsafe { *dst.add(i) = K.store32(rot) }
            }
            i += 64
        }
    } else {
        let vh = headIdx - heads - kvHeads
        let src = unsafe { qkv.asPtr().add(qDim + kvDim + vh * dim) }
        let vOff = (pos * kvHeads + vh) * dim
        let dst = unsafe { vCache.asMutPtr().add(vOff) }
        var i = thread
        while i < dim {
            unsafe { *dst.add(i) = K.store32(T.load32(*src.add(i))) }
            i += 64
        }
    }
}

/// Splits of the keys in `sdpaDecodeTileK`: 16 splits of 8 key heads fill
/// the 3090's 82 SMs one and a half times over.
const decodeSplits: uint = 16

/// Decode attention for CUDA (`seq == 1`, head dim 128, up to 4 query heads
/// per key head). A group takes one key head and one split of the keys, so
/// the query heads sharing a key head read it once. A warp takes 32 keys at
/// a time: each lane scores one key whole, from 64-bit loads with the
/// queries in shared memory, so a tile needs one softmax reduction instead
/// of one per key; then the warp reads the 32 values coalesced. Reads
/// `kvLen = state[2]` when `d.keyLen` is 0, so one captured graph serves
/// every depth. Writes a partial per query head and split for
/// `sdpaCombineCudaK`, like `sdpaSplitIndirectK`.
@groupSize(128)
kernel func sdpaDecodeTileK<T: Float, K: Float>(
    q: &[T.Storage], k: &[K.Storage], v: &[K.Storage], state: &[uint32],
    partOut: &mut [float32], partTop: &mut [float32], partTotal: &mut [float32],
    d: SdpaDims,
) {
    group var qs: [float32; 512]
    group var tops: [float32; 16]
    group var totals: [float32; 16]
    group var sums: [float32; 2048]
    let kvHead = gpu.groupId().x
    let split = gpu.groupId().y
    let lane = gpu.laneId()
    let warp = gpu.subgroupId()
    let tid = gpu.localIndex()
    let share = d.heads / d.kvHeads

    let hi = if d.keyLen > 0 { d.keyLen } else { subgroup.broadcastFirst(unsafe { *state.asPtr().add(2) }) as uint }
    let lo = if d.causal && d.window > 0 && hi > d.window { hi - d.window } else { 0 as uint }
    let chunk = (hi - lo + decodeSplits - 1) / decodeSplits
    let sLo = lo + split * chunk
    let sHi = if sLo + chunk < hi { sLo + chunk } else { hi }

    // The queries of this key head, scaled, in shared memory.
    var i = tid
    while i < share * 128 {
        qs[i] = unsafe { T.load32(*q.asPtr().add(kvHead * share * 128 + i)) } * d.scale
        i += 128
    }
    gpu.barrier()

    var (top0, top1, top2, top3) = (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32)
    var (all0, all1, all2, all3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a00, a01, a02, a03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a10, a11, a12, a13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a20, a21, a22, a23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a30, a31, a32, a33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    let rowStride = d.kvHeads * 128
    var base = sLo + warp * 32
    while base < sHi {
        // Scores: this lane's key against every query.
        let j = base + lane
        let valid = j < sHi
        var (s0, s1, s2, s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
        if valid {
            let kRow = unsafe { k.asPtr().add(j * rowStride + kvHead * 128) }
            if K.FLOAT_TAG == 0 {
                let k64 = kRow as *const uint64
                // Eight loads in flight before any is used.
                var c: uint = 0
                while c < 32 {
                    let u0 = unsafe { *k64.add(c + 0) }
                    let u1 = unsafe { *k64.add(c + 1) }
                    let u2 = unsafe { *k64.add(c + 2) }
                    let u3 = unsafe { *k64.add(c + 3) }
                    let u4 = unsafe { *k64.add(c + 4) }
                    let u5 = unsafe { *k64.add(c + 5) }
                    let u6 = unsafe { *k64.add(c + 6) }
                    let u7 = unsafe { *k64.add(c + 7) }
                    {
                        let x0 = float16.fromBits(u0 as uint16) as float32
                        let x1 = float16.fromBits((u0 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u0 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u0 >> 48) as uint16) as float32
                        let e = (c + 0) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u1 as uint16) as float32
                        let x1 = float16.fromBits((u1 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u1 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u1 >> 48) as uint16) as float32
                        let e = (c + 1) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u2 as uint16) as float32
                        let x1 = float16.fromBits((u2 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u2 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u2 >> 48) as uint16) as float32
                        let e = (c + 2) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u3 as uint16) as float32
                        let x1 = float16.fromBits((u3 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u3 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u3 >> 48) as uint16) as float32
                        let e = (c + 3) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u4 as uint16) as float32
                        let x1 = float16.fromBits((u4 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u4 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u4 >> 48) as uint16) as float32
                        let e = (c + 4) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u5 as uint16) as float32
                        let x1 = float16.fromBits((u5 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u5 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u5 >> 48) as uint16) as float32
                        let e = (c + 5) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u6 as uint16) as float32
                        let x1 = float16.fromBits((u6 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u6 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u6 >> 48) as uint16) as float32
                        let e = (c + 6) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    {
                        let x0 = float16.fromBits(u7 as uint16) as float32
                        let x1 = float16.fromBits((u7 >> 16) as uint16) as float32
                        let x2 = float16.fromBits((u7 >> 32) as uint16) as float32
                        let x3 = float16.fromBits((u7 >> 48) as uint16) as float32
                        let e = (c + 7) * 4
                        s0 += qs[e] * x0 + qs[e + 1] * x1 + qs[e + 2] * x2 + qs[e + 3] * x3
                        if share > 1 {
                            s1 += qs[128 + e] * x0 + qs[129 + e] * x1 + qs[130 + e] * x2 + qs[131 + e] * x3
                        }
                        if share > 2 {
                            s2 += qs[256 + e] * x0 + qs[257 + e] * x1 + qs[258 + e] * x2 + qs[259 + e] * x3
                            s3 += qs[384 + e] * x0 + qs[385 + e] * x1 + qs[386 + e] * x2 + qs[387 + e] * x3
                        }
                    }
                    c += 8
                }
            } else {
                var e: uint = 0
                while e < 128 {
                    let x = unsafe { K.load32(*kRow.add(e)) }
                    s0 += qs[e] * x
                    if share > 1 {
                        s1 += qs[128 + e] * x
                    }
                    if share > 2 {
                        s2 += qs[256 + e] * x
                        s3 += qs[384 + e] * x
                    }
                    e += 1
                }
            }
            if d.cap > 0.0 {
                s0 = d.cap * (s0 / d.cap).tanh()
                s1 = d.cap * (s1 / d.cap).tanh()
                s2 = d.cap * (s2 / d.cap).tanh()
                s3 = d.cap * (s3 / d.cap).tanh()
            }
        }

        // Online softmax over the tile, one reduction per query.
        let m0 = subgroup.max(if valid { s0 } else { -1.0e30f32 })
        let n0 = if m0 > top0 { m0 } else { top0 }
        let keep0 = (top0 - n0).exp()
        let p0 = if valid { (s0 - n0).exp() } else { 0.0f32 }
        all0 = all0 * keep0 + subgroup.sum(p0)
        a00 *= keep0; a01 *= keep0; a02 *= keep0; a03 *= keep0
        top0 = n0
        var (p1, p2, p3) = (0.0f32, 0.0f32, 0.0f32)
        if share > 1 {
            let m1 = subgroup.max(if valid { s1 } else { -1.0e30f32 })
            let n1 = if m1 > top1 { m1 } else { top1 }
            let keep1 = (top1 - n1).exp()
            p1 = if valid { (s1 - n1).exp() } else { 0.0f32 }
            all1 = all1 * keep1 + subgroup.sum(p1)
            a10 *= keep1; a11 *= keep1; a12 *= keep1; a13 *= keep1
            top1 = n1
        }
        if share > 2 {
            let m2 = subgroup.max(if valid { s2 } else { -1.0e30f32 })
            let n2 = if m2 > top2 { m2 } else { top2 }
            let keep2 = (top2 - n2).exp()
            p2 = if valid { (s2 - n2).exp() } else { 0.0f32 }
            all2 = all2 * keep2 + subgroup.sum(p2)
            a20 *= keep2; a21 *= keep2; a22 *= keep2; a23 *= keep2
            top2 = n2
            let m3 = subgroup.max(if valid { s3 } else { -1.0e30f32 })
            let n3 = if m3 > top3 { m3 } else { top3 }
            let keep3 = (top3 - n3).exp()
            p3 = if valid { (s3 - n3).exp() } else { 0.0f32 }
            all3 = all3 * keep3 + subgroup.sum(p3)
            a30 *= keep3; a31 *= keep3; a32 *= keep3; a33 *= keep3
            top3 = n3
        }

        // Values: the warp walks the tile's keys, each lane four dimensions.
        let n = if sHi - base < 32 { sHi - base } else { 32 as uint }
        // Four value rows in flight before any is used.
        var jj: uint = 0
        while jj < n {
            var (r00, r01, r02, r03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            if jj + 0 < n {
                let vRow = unsafe { v.asPtr().add((base + jj + 0) * rowStride + kvHead * 128 + lane * 4) }
                if K.FLOAT_TAG == 0 {
                    let u = unsafe { *(vRow as *const uint64) }
                    r00 = float16.fromBits(u as uint16) as float32
                    r01 = float16.fromBits((u >> 16) as uint16) as float32
                    r02 = float16.fromBits((u >> 32) as uint16) as float32
                    r03 = float16.fromBits((u >> 48) as uint16) as float32
                } else {
                    r00 = unsafe { K.load32(*vRow) }
                    r01 = unsafe { K.load32(*vRow.add(1)) }
                    r02 = unsafe { K.load32(*vRow.add(2)) }
                    r03 = unsafe { K.load32(*vRow.add(3)) }
                }
            }
            var (r10, r11, r12, r13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            if jj + 1 < n {
                let vRow = unsafe { v.asPtr().add((base + jj + 1) * rowStride + kvHead * 128 + lane * 4) }
                if K.FLOAT_TAG == 0 {
                    let u = unsafe { *(vRow as *const uint64) }
                    r10 = float16.fromBits(u as uint16) as float32
                    r11 = float16.fromBits((u >> 16) as uint16) as float32
                    r12 = float16.fromBits((u >> 32) as uint16) as float32
                    r13 = float16.fromBits((u >> 48) as uint16) as float32
                } else {
                    r10 = unsafe { K.load32(*vRow) }
                    r11 = unsafe { K.load32(*vRow.add(1)) }
                    r12 = unsafe { K.load32(*vRow.add(2)) }
                    r13 = unsafe { K.load32(*vRow.add(3)) }
                }
            }
            var (r20, r21, r22, r23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            if jj + 2 < n {
                let vRow = unsafe { v.asPtr().add((base + jj + 2) * rowStride + kvHead * 128 + lane * 4) }
                if K.FLOAT_TAG == 0 {
                    let u = unsafe { *(vRow as *const uint64) }
                    r20 = float16.fromBits(u as uint16) as float32
                    r21 = float16.fromBits((u >> 16) as uint16) as float32
                    r22 = float16.fromBits((u >> 32) as uint16) as float32
                    r23 = float16.fromBits((u >> 48) as uint16) as float32
                } else {
                    r20 = unsafe { K.load32(*vRow) }
                    r21 = unsafe { K.load32(*vRow.add(1)) }
                    r22 = unsafe { K.load32(*vRow.add(2)) }
                    r23 = unsafe { K.load32(*vRow.add(3)) }
                }
            }
            var (r30, r31, r32, r33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
            if jj + 3 < n {
                let vRow = unsafe { v.asPtr().add((base + jj + 3) * rowStride + kvHead * 128 + lane * 4) }
                if K.FLOAT_TAG == 0 {
                    let u = unsafe { *(vRow as *const uint64) }
                    r30 = float16.fromBits(u as uint16) as float32
                    r31 = float16.fromBits((u >> 16) as uint16) as float32
                    r32 = float16.fromBits((u >> 32) as uint16) as float32
                    r33 = float16.fromBits((u >> 48) as uint16) as float32
                } else {
                    r30 = unsafe { K.load32(*vRow) }
                    r31 = unsafe { K.load32(*vRow.add(1)) }
                    r32 = unsafe { K.load32(*vRow.add(2)) }
                    r33 = unsafe { K.load32(*vRow.add(3)) }
                }
            }
            if jj + 0 < n {
                let w0 = subgroup.shuffle(p0, jj + 0)
                a00 += w0 * r00; a01 += w0 * r01; a02 += w0 * r02; a03 += w0 * r03
                if share > 1 {
                    let w1 = subgroup.shuffle(p1, jj + 0)
                    a10 += w1 * r00; a11 += w1 * r01; a12 += w1 * r02; a13 += w1 * r03
                }
                if share > 2 {
                    let w2 = subgroup.shuffle(p2, jj + 0)
                    a20 += w2 * r00; a21 += w2 * r01; a22 += w2 * r02; a23 += w2 * r03
                    let w3 = subgroup.shuffle(p3, jj + 0)
                    a30 += w3 * r00; a31 += w3 * r01; a32 += w3 * r02; a33 += w3 * r03
                }
            }
            if jj + 1 < n {
                let w0 = subgroup.shuffle(p0, jj + 1)
                a00 += w0 * r10; a01 += w0 * r11; a02 += w0 * r12; a03 += w0 * r13
                if share > 1 {
                    let w1 = subgroup.shuffle(p1, jj + 1)
                    a10 += w1 * r10; a11 += w1 * r11; a12 += w1 * r12; a13 += w1 * r13
                }
                if share > 2 {
                    let w2 = subgroup.shuffle(p2, jj + 1)
                    a20 += w2 * r10; a21 += w2 * r11; a22 += w2 * r12; a23 += w2 * r13
                    let w3 = subgroup.shuffle(p3, jj + 1)
                    a30 += w3 * r10; a31 += w3 * r11; a32 += w3 * r12; a33 += w3 * r13
                }
            }
            if jj + 2 < n {
                let w0 = subgroup.shuffle(p0, jj + 2)
                a00 += w0 * r20; a01 += w0 * r21; a02 += w0 * r22; a03 += w0 * r23
                if share > 1 {
                    let w1 = subgroup.shuffle(p1, jj + 2)
                    a10 += w1 * r20; a11 += w1 * r21; a12 += w1 * r22; a13 += w1 * r23
                }
                if share > 2 {
                    let w2 = subgroup.shuffle(p2, jj + 2)
                    a20 += w2 * r20; a21 += w2 * r21; a22 += w2 * r22; a23 += w2 * r23
                    let w3 = subgroup.shuffle(p3, jj + 2)
                    a30 += w3 * r20; a31 += w3 * r21; a32 += w3 * r22; a33 += w3 * r23
                }
            }
            if jj + 3 < n {
                let w0 = subgroup.shuffle(p0, jj + 3)
                a00 += w0 * r30; a01 += w0 * r31; a02 += w0 * r32; a03 += w0 * r33
                if share > 1 {
                    let w1 = subgroup.shuffle(p1, jj + 3)
                    a10 += w1 * r30; a11 += w1 * r31; a12 += w1 * r32; a13 += w1 * r33
                }
                if share > 2 {
                    let w2 = subgroup.shuffle(p2, jj + 3)
                    a20 += w2 * r30; a21 += w2 * r31; a22 += w2 * r32; a23 += w2 * r33
                    let w3 = subgroup.shuffle(p3, jj + 3)
                    a30 += w3 * r30; a31 += w3 * r31; a32 += w3 * r32; a33 += w3 * r33
                }
            }
            jj += 4
        }
        base += 128
    }

    // Merge the four warps, then write one partial per query head.
    if lane == 0 {
        tops[warp * 4] = top0
        tops[warp * 4 + 1] = top1
        tops[warp * 4 + 2] = top2
        tops[warp * 4 + 3] = top3
        totals[warp * 4] = all0
        totals[warp * 4 + 1] = all1
        totals[warp * 4 + 2] = all2
        totals[warp * 4 + 3] = all3
    }
    let at = warp * 512 + lane * 4
    sums[at] = a00; sums[at + 1] = a01; sums[at + 2] = a02; sums[at + 3] = a03
    sums[at + 128] = a10; sums[at + 129] = a11; sums[at + 130] = a12; sums[at + 131] = a13
    sums[at + 256] = a20; sums[at + 257] = a21; sums[at + 258] = a22; sums[at + 259] = a23
    sums[at + 384] = a30; sums[at + 385] = a31; sums[at + 386] = a32; sums[at + 387] = a33
    gpu.barrier()

    var h: uint = 0
    while h < share {
        var best: float32 = -1.0e30
        var w: uint = 0
        while w < 4 {
            if totals[w * 4 + h] > 0.0 && tops[w * 4 + h] > best {
                best = tops[w * 4 + h]
            }
            w += 1
        }
        var sum: float32 = 0.0
        var all: float32 = 0.0
        w = 0
        while w < 4 {
            let t = totals[w * 4 + h]
            if t > 0.0 {
                let f = (tops[w * 4 + h] - best).exp()
                sum += f * sums[w * 512 + h * 128 + tid]
                all += f * t
            }
            w += 1
        }
        let slot = (kvHead * share + h) * decodeSplits + split
        unsafe { *partOut.asMutPtr().add(slot * 128 + tid) = sum }
        if tid == 0 {
            unsafe {
                *partTop.asMutPtr().add(slot) = best
                *partTotal.asMutPtr().add(slot) = all
            }
        }
        h += 1
    }
}

/// Graph-capturable Split-K FlashDecoding Stage 1 (`splits = 8` fixed):
/// reads `kvLen = state[2]` on GPU so one captured CUDA Graph works at any depth.
@groupSize(128)
kernel func sdpaSplitIndirectK<T: Float, K: Float>(
    q: &[T.Storage], k: &[K.Storage], v: &[K.Storage],
    state: &[uint32],
    partOut: &mut [float32], partTop: &mut [float32], partTotal: &mut [float32],
    d: SdpaDims,
) {
    group var tops: [float32; 4]
    group var totals: [float32; 4]
    group var sums: [float32; 2048]
    let splits: uint = 8
    let row = gpu.groupId().x
    let split = gpu.groupId().y
    let lane = gpu.laneId()
    let lanes = gpu.subgroupSize()
    let part = gpu.subgroupId()
    let partCount = gpu.subgroups()

    let head = (row % d.heads) / (d.heads / d.kvHeads)
    let hi = subgroup.broadcastFirst(unsafe { *state.asPtr().add(2) }) as uint
    let lo = if d.causal && d.window > 0 && hi > d.window { hi - d.window } else { 0 as uint }
    let totalKeys = if hi > lo { hi - lo } else { 0 as uint }
    let chunk = (totalKeys + splits - 1) / splits
    let sLo = lo + split * chunk
    let sHi = if sLo + chunk < hi { sLo + chunk } else { hi }
    let slot = row * splits + split

    let first = head * d.dim + lane
    let pairs = d.dim / (lanes * 2)
    let next = lanes * 2

    let sc = d.scale
    let pq = unsafe { q.asPtr().add(row * d.dim + lane) }
    let q0a = unsafe { T.load32(*pq) * sc }
    let q0b = unsafe { T.load32(*pq.add(lanes)) * sc }
    let q1a = if pairs > 1 { unsafe { T.load32(*pq.add(next)) * sc } } else { 0.0f32 }
    let q1b = if pairs > 1 { unsafe { T.load32(*pq.add(next + lanes)) * sc } } else { 0.0f32 }
    let q2a = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2)) * sc } } else { 0.0f32 }
    let q2b = if pairs > 2 { unsafe { T.load32(*pq.add(next * 2 + lanes)) * sc } } else { 0.0f32 }
    let q3a = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3)) * sc } } else { 0.0f32 }
    let q3b = if pairs > 3 { unsafe { T.load32(*pq.add(next * 3 + lanes)) * sc } } else { 0.0f32 }

    var (a0a, a0b, a1a, a1b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var (a2a, a2b, a3a, a3b) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var total: float32 = 0.0
    var top: float32 = 0.0
    let kStride = d.kvHeads * d.dim
    var j = sLo + part
    while j < sHi {
        let at = first + j * kStride
        let (pk, pv) = unsafe { (k.asPtr().add(at), v.asPtr().add(at)) }
        var dot = q0a * unsafe { K.load32(*pk) } + q0b * unsafe { K.load32(*pk.add(lanes)) }
        if pairs > 1 {
            dot += q1a * unsafe { K.load32(*pk.add(next)) } + q1b * unsafe { K.load32(*pk.add(next + lanes)) }
        }
        if pairs > 2 {
            dot += q2a * unsafe { K.load32(*pk.add(next * 2)) } + q2b * unsafe { K.load32(*pk.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            dot += q3a * unsafe { K.load32(*pk.add(next * 3)) } + q3b * unsafe { K.load32(*pk.add(next * 3 + lanes)) }
        }
        var score = subgroup.sum(dot)
        if d.cap > 0.0 {
            score = d.cap * (score / d.cap).tanh()
        }
        var keep: float32 = 1.0
        var w: float32 = 1.0
        if j == sLo + part {
            top = score
        } else if score > top {
            keep = (top - score).exp()
            top = score
        } else {
            w = (score - top).exp()
        }
        total = total * keep + w
        a0a = a0a * keep + w * unsafe { K.load32(*pv) }
        a0b = a0b * keep + w * unsafe { K.load32(*pv.add(lanes)) }
        if pairs > 1 {
            a1a = a1a * keep + w * unsafe { K.load32(*pv.add(next)) }
            a1b = a1b * keep + w * unsafe { K.load32(*pv.add(next + lanes)) }
        }
        if pairs > 2 {
            a2a = a2a * keep + w * unsafe { K.load32(*pv.add(next * 2)) }
            a2b = a2b * keep + w * unsafe { K.load32(*pv.add(next * 2 + lanes)) }
        }
        if pairs > 3 {
            a3a = a3a * keep + w * unsafe { K.load32(*pv.add(next * 3)) }
            a3b = a3b * keep + w * unsafe { K.load32(*pv.add(next * 3 + lanes)) }
        }
        j += partCount
    }

    if lane == 0 {
        tops[part] = top
        totals[part] = total
    }
    let at = part * d.dim + lane
    sums[at] = a0a
    sums[at + lanes] = a0b
    if pairs > 1 {
        sums[at + next] = a1a
        sums[at + next + lanes] = a1b
    }
    if pairs > 2 {
        sums[at + next * 2] = a2a
        sums[at + next * 2 + lanes] = a2b
    }
    if pairs > 3 {
        sums[at + next * 3] = a3a
        sums[at + next * 3 + lanes] = a3b
    }
    gpu.barrier()

    let used = if sHi > sLo {
        if sHi - sLo < partCount { sHi - sLo } else { partCount }
    } else {
        0 as uint
    }
    var best: float32 = if used > 0 { tops[0] } else { -1.0e30f32 }
    var p: uint = 1
    while p < used {
        best = if tops[p] > best { tops[p] } else { best }
        p += 1
    }
    var i = gpu.localIndex()
    let dstBase = slot * d.dim
    while i < d.dim {
        var sum: float32 = 0.0
        var all: float32 = 0.0
        p = 0
        while p < used {
            let w = (tops[p] - best).exp()
            sum += w * sums[p * d.dim + i]
            all += w * totals[p]
            p += 1
        }
        unsafe { *partOut.asMutPtr().add(dstBase + i) = sum }
        if i == 0 {
            unsafe {
                *partTop.asMutPtr().add(slot) = best
                *partTotal.asMutPtr().add(slot) = all
            }
        }
        i += 128
    }
}
