package tensor

import "gpu"

// Rotary positions and attention. Both read `[batch, seq, heads, headDim]`,
// the shape a projection reshapes to for free, so attention needs no
// transposes.

/// Which keys each query sees.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum Mask {
    /// Every key: encoders and vision models.
    None
    /// Keys up to the query's own position.
    Causal
    /// The last `n` keys up to the query's own position, itself included.
    SlidingWindow(uint)
}

/// How `sdpa` scores and masks.
@derive(Copy, Clone, Debug)
public struct SdpaOptions {
    mask: Mask
    scale: Option<float32>
    logitCap: Option<float32>
    keyLen: Option<uint>
}

implement SdpaOptions {
    /// No mask, and scores scaled by `1 / sqrt(headDim)`.
    public func new() -> SdpaOptions {
        SdpaOptions { mask: Mask.None, scale: None, logitCap: None, keyLen: None }
    }

    public func withMask(var self, mask: Mask) -> SdpaOptions {
        self.mask = mask
        self
    }

    /// Multiplies scores by `scale` instead of `1 / sqrt(headDim)`.
    public func withScale(var self, scale: float32) -> SdpaOptions {
        self.scale = Some(scale)
        self
    }

    /// Limits each score `s` to `cap * tanh(s / cap)`, as Gemma 2 does.
    public func withLogitCap(var self, cap: float32) -> SdpaOptions {
        self.logitCap = Some(cap)
        self
    }

    /// Uses only the first `n` keys, for a cache with room left in it.
    public func withKeyLen(var self, n: uint) -> SdpaOptions {
        self.keyLen = Some(n)
        self
    }
}

/// `sdpaK`'s sizes and options.
@derive(Copy, Clone)
public struct SdpaDims {
    seq: uint
    heads: uint
    kvHeads: uint
    dim: uint
    /// Keys there's room for, and keys in use.
    keyCap: uint
    keyLen: uint
    causal: bool
    /// 0 for no window.
    window: uint
    scale: float32
    /// 0 for no cap.
    cap: float32
}

implement SdpaDims {
    /// The keys query `s` sees: from the first up to the second.
    @inline
    func keys(&self, s: uint) -> (uint, uint) {
        if !self.causal {
            return (0, self.keyLen)
        }
        // The queries are the last `seq` of the keys.
        let hi = self.keyLen - self.seq + s + 1
        (if self.window > 0 && hi > self.window { hi - self.window } else { 0 }, hi)
    }
}

/// Threads that share one query and head.
const sdpaLanes: uint = 32
/// Values of a head summed in one pass over the keys.
const sdpaBlock: uint = 128

/// One group of threads per query and head, each thread taking one key in 32.
///
/// A thread computes its softmax as the keys go by: `top` is its largest score
/// so far, and its sums are weighted relative to that, so no score is stored
/// and nothing overflows. Then the group adds up its threads' sums, relative
/// to the largest `top`.
@groupSize(32)
kernel func sdpaK<T: Float, K: Float>(q: &[T.Storage], k: &[K.Storage], v: &[K.Storage], out: &mut [T.Storage], d: SdpaDims) {
    group var tops: [float32; 32]
    group var totals: [float32; 32]
    group var sums: [float32; 4096]
    let lane = gpu.index() % sdpaLanes
    let row = gpu.index() / sdpaLanes
    let head = (row % d.heads) / (d.heads / d.kvHeads)
    let (lo, hi) = d.keys((row / d.heads) % d.seq)
    let batch = row / (d.heads * d.seq)
    var start: uint = 0
    while start < d.dim {
        let count = if d.dim - start < sdpaBlock { d.dim - start } else { sdpaBlock }
        var acc: [float32; 128] = [0.0; 128]
        var total: float32 = 0.0
        var top: float32 = 0.0
        var j = lo + lane
        while j < hi {
            let at = ((batch * d.keyCap + j) * d.kvHeads + head) * d.dim
            var score = dot<T, K>(q, row * d.dim, k, at, d.dim) * d.scale
            if d.cap > 0.0 {
                score = d.cap * (score / d.cap).tanh()
            }
            // `keep` rescales what's summed so far when the top score rises.
            var keep: float32 = 1.0
            var w: float32 = 1.0
            if j == lo + lane {
                top = score
            } else if score > top {
                keep = (top - score).exp()
                top = score
            } else {
                w = (score - top).exp()
            }
            total = total * keep + w
            var i: uint = 0
            while i < count {
                acc[i] = acc[i] * keep + w * K.load32(v[at + start + i])
                i += 1
            }
            j += sdpaLanes
        }
        tops[lane] = top
        totals[lane] = total
        var i: uint = 0
        while i < count {
            sums[lane * sdpaBlock + i] = acc[i]
            i += 1
        }
        gpu.barrier()
        // Lanes past the last key have nothing to add.
        let used = if hi - lo < sdpaLanes { hi - lo } else { sdpaLanes }
        var best = tops[0]
        var l: uint = 1
        while l < used {
            best = if tops[l] > best { tops[l] } else { best }
            l += 1
        }
        i = lane
        while i < count {
            var sum: float32 = 0.0
            var all: float32 = 0.0
            l = 0
            while l < used {
                let w = (tops[l] - best).exp()
                sum += w * sums[l * sdpaBlock + i]
                all += w * totals[l]
                l += 1
            }
            out[row * d.dim + start + i] = T.store32(if used > 0 { sum / all } else { 0.0 })
            i += sdpaLanes
        }
        gpu.barrier()
        start += count
    }
}

/// Scaled dot-product attention: `softmax(q @ kᵀ * scale) @ v` for each head.
///
/// `q` is `[batch, seq, heads, headDim]`; `k` and `v` are `[batch, keys,
/// kvHeads, headDim]`, in any float type. When `heads` is a multiple of
/// `kvHeads`, each key head serves that many query heads in turn
/// (multi-query and grouped-query attention). The result has `q`'s shape.
///
/// With a mask, the queries are the last `seq` of the keys, so one call
/// serves a whole prompt and a single new token against a cache. The mask is a
/// rule, not a tensor, and takes no memory.
public func sdpa<T: Float, K: Float>(q: &Tensor<T>, k: &Tensor<K>, v: &Tensor<K>, opts: &SdpaOptions) -> Tensor<T> {
    sameDevice(q, k)
    sameDevice(q, v)
    let (sq, sk) = (q.layout.shape, k.layout.shape)
    if sq.rank != 4 || sk.rank != 4 || sk != v.layout.shape || sq.dims[0] != sk.dims[0] || sq.dims[3] != sk.dims[3] {
        panic("tensor: sdpa needs q [batch, seq, heads, headDim] and k, v [batch, keys, kvHeads, headDim], and got {}, {} and {}", sq, sk, v.layout.shape)
    }
    let (seq, heads, dim) = (sq.dims[1], sq.dims[2], sq.dims[3])
    let (keyCap, kvHeads) = (sk.dims[1], sk.dims[2])
    if kvHeads == 0 || heads % kvHeads != 0 {
        panic("tensor: sdpa can't share {} key heads between {} query heads", kvHeads, heads)
    }
    let keyLen = opts.keyLen.unwrapOr(keyCap)
    if keyLen > keyCap {
        panic("tensor: sdpa over {} keys, and there are {}", keyLen, keyCap)
    }
    let (causal, window) = match opts.mask {
        Mask.None => (false, 0 as uint)
        Mask.Causal => (true, 0)
        Mask.SlidingWindow(0) => panic("tensor: a sliding window of 0 keys")
        Mask.SlidingWindow(n) => (true, n)
    }
    if causal && seq > keyLen {
        panic("tensor: masked sdpa of {} queries over {} keys; the queries must be the last of the keys", seq, keyLen)
    }
    let scale = opts.scale.unwrapOr(1.0 / (dim as float32).sqrt())
    let rows = sq.dims[0] * seq * heads
    let dims = SdpaDims { seq, heads, kvHeads, dim, keyCap, keyLen, causal, window, scale, cap: opts.logitCap.unwrapOr(0.0) }
    let buffer = alloc<T>(q.device(), sq.numel())
    if sq.numel() > 0 {
        let dev = q.device()
        var mem = Use.new()
        let (pq, pk, pv, po) = (mem.read(flat(q)), mem.read(flat(k)), mem.read(flat(v)), mem.write(&buffer))
        if dev.backend() == gpu.Backend.Cpu || !sdpaShares(dim, dev.limits().subgroupSize) {
            mem.send(sdpaK<T, K>.on(dev).launch(rows * sdpaLanes, (pq, pk, pv, po, dims)))
        } else {
            mem.send(sdpaSharedK<T, K>.on(dev).launch(rows * sdpaThreads, (pq, pk, pv, po, dims)))
        }
    }
    Tensor { buffer, layout: Layout.contiguous(sq) }
}

/// Which two values `rope` rotates together.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum RopePairing {
    /// `i` and `i + pairs`: Hugging Face checkpoints.
    Halves
    /// `2i` and `2i + 1`: Meta's original layout, which GGUF files of the
    /// `llama` architecture keep.
    Interleaved
}

/// `ropeK`'s sizes.
@derive(Copy, Clone)
public struct RopeDims {
    n: uint32
    seq: uint32
    heads: uint32
    dim: uint32
    pairs: uint32
    interleaved: bool
}

@groupSize(256)
kernel func ropeK<T: Float>(x: &[T.Storage], table: &[float32], out: &mut [T.Storage], d: RopeDims) {
    // Thread numbers have 32 bits, and dividing 64 is several times slower.
    let i = gpu.index() as uint32
    if i < d.n {
        let c = i % d.dim
        let a = T.load32(x[i as uint])
        if c >= 2 * d.pairs {
            out[i as uint] = T.store32(a)
        } else {
            let pair = if d.interleaved { c / 2 } else { c % d.pairs }
            let second = if d.interleaved { c % 2 == 1 } else { c >= d.pairs }
            let apart = if d.interleaved { 1 } else { d.pairs }
            let s = (i / (d.dim * d.heads)) % d.seq
            let at = (s as uint * d.pairs as uint + pair as uint) * 2
            let (cos, sin) = (table[at], table[at + 1])
            out[i as uint] = T.store32(if second {
                a * cos + T.load32(x[(i - apart) as uint]) * sin
            } else {
                a * cos - T.load32(x[(i + apart) as uint]) * sin
            })
        }
    }
}

/// Rotates pairs of values by an angle for each position and pair: rotary
/// position embedding.
///
/// `x` is `[batch, seq, heads, headDim]` and `table` is `[seq, pairs, 2]`, the
/// cosine and sine of each angle. Values past `2 * pairs` stay as they are,
/// for models that rotate only part of each head.
public func rope<T: Float>(x: &Tensor<T>, table: &Tensor<float32>, pairing: RopePairing) -> Tensor<T> {
    sameDevice(x, table)
    let (sx, st) = (x.layout.shape, table.layout.shape)
    if sx.rank != 4 || st.rank != 3 || st.dims[0] != sx.dims[1] || st.dims[2] != 2 || 2 * st.dims[1] > sx.dims[3] {
        panic("tensor: rope needs x [batch, seq, heads, headDim] and a table [seq, pairs, 2], and got {} and {}", sx, st)
    }
    let n = sx.numel()
    let dims = RopeDims {
        n: n as uint32, seq: sx.dims[1] as uint32, heads: sx.dims[2] as uint32, dim: sx.dims[3] as uint32, pairs: st.dims[1] as uint32,
        interleaved: pairing == RopePairing.Interleaved,
    }
    let buffer = alloc<T>(x.device(), n)
    if n > 0 {
        var mem = Use.new()
        let launch = ropeK<T>.on(x.device()).launch(n, (mem.read(flat(x)), mem.read(flat(table)), mem.write(&buffer), dims))
        mem.send(launch)
    }
    Tensor { buffer, layout: Layout.contiguous(sx) }
}
