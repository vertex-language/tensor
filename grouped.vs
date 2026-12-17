// Kernels that share each row between the threads of a group, for GPUs. One
// thread per row is several times slower there: long rows leave most of the
// GPU idle. The CPU runs a group's threads in turn, so it keeps the
// one-thread kernels in `kernels.vs`.
//
// The shapes follow llama.cpp's Metal kernels (MIT): a few rows per group for
// a vector, and 64 by 32 tiles of 8 by 8 matrices for more.
//
// These read through pointers, without bounds checks. The launch sites have
// compared every shape with its buffer.

package tensor

import "gpu"
import "gpu/subgroup"

@cfg(gpu = "metal")
import metal from "gpu/metal"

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

/// `rmsNormK`, with a group for each row.
@groupSize(64)
kernel func rmsNormSharedK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], eps: float32, dim: uint) {
    group var parts: [float32; 64]
    let row = gpu.groupId().x
    let thread = gpu.localIndex()
    let px = unsafe { x.asPtr().add(row * dim) }
    let sum = subgroup.sum(dotShare<T, T>(px, px, dim as uint32, thread as uint32))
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
    var i = thread
    while i < dim {
        out[row * dim + i] = T.store32(unsafe { T.load32(*px.add(i)) * scale * W.load32(*w.asPtr().add(i)) })
        i += shareThreads
    }
}

/// Two values, `apart` from each other.
@inline
func two<T: Float>(p: *const T.Storage, apart: uint) -> float32x2 {
    unsafe { float32x2.fromArray([T.load32(*p), T.load32(*p.add(apart))]) }
}

/// Threads that share one query and head in `sdpaSharedK`.
const sdpaThreads: uint = 256

/// Whether `sdpaSharedK` takes heads of `dim` values: a lane holds two to
/// eight, in pairs. 64, 128, 192 and 256 values do for 32 lanes.
func sdpaShares(dim: uint, lanes: uint) -> bool {
    lanes >= 32 && dim <= 512 && dim % (lanes * 2) == 0 && dim / (lanes * 2) <= 4
}

/// `sdpaK`, with a group for each query and head whose subgroups share the
/// keys and whose lanes share each key's values. A thread then holds a few
/// sums, which fit in registers. They are separate variables because an array
/// indexed in a loop would not.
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

    let scale = float32x2.splat(d.scale)
    let none = float32x2.splat(0.0)
    let pq = unsafe { q.asPtr().add(row * d.dim + lane) }
    let q0 = two<T>(pq, lanes) * scale
    let q1 = if pairs > 1 { two<T>(unsafe { pq.add(next) }, lanes) * scale } else { none }
    let q2 = if pairs > 2 { two<T>(unsafe { pq.add(next * 2) }, lanes) * scale } else { none }
    let q3 = if pairs > 3 { two<T>(unsafe { pq.add(next * 3) }, lanes) * scale } else { none }
    var (a0, a1, a2, a3) = (none, none, none, none)
    var total: float32 = 0.0
    var top: float32 = 0.0
    var j = lo + part
    while j < hi {
        let at = first + j * d.kvHeads * d.dim
        let (pk, pv) = unsafe { (k.asPtr().add(at), v.asPtr().add(at)) }
        var products = q0 * two<K>(pk, lanes)
        if pairs > 1 { products += q1 * two<K>(unsafe { pk.add(next) }, lanes) }
        if pairs > 2 { products += q2 * two<K>(unsafe { pk.add(next * 2) }, lanes) }
        if pairs > 3 { products += q3 * two<K>(unsafe { pk.add(next * 3) }, lanes) }
        var score = subgroup.sum(products[0] + products[1])
        if d.cap > 0.0 {
            score = d.cap * (score / d.cap).tanh()
        }
        // As in `sdpaK`: sums are relative to the largest score so far.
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
        let (keep2, w2) = (float32x2.splat(keep), float32x2.splat(w))
        a0 = a0 * keep2 + w2 * two<K>(pv, lanes)
        if pairs > 1 { a1 = a1 * keep2 + w2 * two<K>(unsafe { pv.add(next) }, lanes) }
        if pairs > 2 { a2 = a2 * keep2 + w2 * two<K>(unsafe { pv.add(next * 2) }, lanes) }
        if pairs > 3 { a3 = a3 * keep2 + w2 * two<K>(unsafe { pv.add(next * 3) }, lanes) }
        j += partCount
    }
    if lane == 0 {
        tops[part] = top
        totals[part] = total
    }
    let at = part * d.dim + lane
    sums[at] = a0[0]
    sums[at + lanes] = a0[1]
    if pairs > 1 {
        sums[at + next] = a1[0]
        sums[at + next + lanes] = a1[1]
    }
    if pairs > 2 {
        sums[at + next * 2] = a2[0]
        sums[at + next * 2 + lanes] = a2[1]
    }
    if pairs > 3 {
        sums[at + next * 3] = a3[0]
        sums[at + next * 3 + lanes] = a3[1]
    }
    gpu.barrier()
    // Subgroups past the last key have nothing to add.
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
