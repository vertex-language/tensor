package tensor

import "gpu"

// The kernels behind every phase-T0 op (`proposed_tensor.md` §7). Each is
// generic and instantiated, from its launch site, for the element types a
// program uses. Inputs are read through a `Layout`, so broadcasting and
// (from phase T1) strided views cost no copies; outputs are contiguous.
//
// Ops are types with a static `apply` (`AddOp`, `ExpOp`, ...), so a kernel
// instance is one (op, type) pair with the op inlined.

// Layouts are passed by reference: a struct passed by value is copied into
// each thread, which takes longer than most of these kernels.

/// `l.offsetOf(i)`, for a layout in device memory. Metal needs a function to
/// have all its pointers in one kind of memory, and kernels in other packages
/// may call `offsetOf` on a copy.
@inline
func offsetIn(l: &Layout, i: uint) -> uint {
    if l.contiguous {
        return l.offset + i
    }
    var rem = i
    var off = l.offset as int
    var ax = l.shape.rank
    while ax > 0 {
        ax -= 1
        let d = l.shape.dims[ax]
        off += ((rem % d) as int) * l.strides[ax]
        rem = rem / d
    }
    off as uint
}

/// An element-wise operation on one operand.
public trait UnaryOp<T: Element> {
    func apply(a: T.Storage) -> T.Storage
}

/// An element-wise operation on two operands of the same type, with a
/// result of that type.
public trait BinaryOp<T: Element> {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage
}

/// A reduction: `init`, then `combine` over the accumulator.
public trait ReduceOp<T: Numeric> {
    type Acc: gpu.Plain
    func init() -> Self.Acc
    func combine(acc: Self.Acc, x: T.Storage) -> Self.Acc
    func merge(a: Self.Acc, b: Self.Acc) -> Self.Acc
    func finish(acc: Self.Acc, n: uint) -> T.Storage
}

/// out[i] = a[la.offsetOf(i)]: makes any layout contiguous.
@groupSize(256)
kernel func copyK<T: Element>(a: &[T.Storage], la: &Layout, out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = a[offsetIn(la, i)]
    }
}

/// out[offsetIn(lout, i)] = a[la.offsetOf(i)], converted to `U`: writes part
/// of a tensor.
@groupSize(256)
kernel func writeK<T: Numeric, U: Numeric>(a: &[T.Storage], la: &Layout, out: &mut [U.Storage], lout: &Layout, n: uint) {
    let i = gpu.index()
    if i < n {
        out[offsetIn(lout, i)] = T.castTo<U>(a[offsetIn(la, i)])
    }
}

/// out[i] = a[i], converted to `U`.
@groupSize(256)
kernel func castK<T: Numeric, U: Numeric>(a: &[T.Storage], la: &Layout, out: &mut [U.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = T.castTo<U>(a[offsetIn(la, i)])
    }
}

/// out[i][j] = a[ids[i]][j], for rows of `width` elements. An id past the
/// last row fails the launch, by the kernel's own bounds check.
@groupSize(256)
kernel func takeK<T: Element>(
    a: &[T.Storage], la: &Layout,
    ids: &[uint32], lids: &Layout,
    out: &mut [T.Storage], width: uint, n: uint,
) {
    let i = gpu.index()
    if i < n {
        let row = ids[offsetIn(lids, i / width)] as uint
        out[i] = a[offsetIn(la, row * width + i % width)]
    }
}

/// out[i] = v.
@groupSize(256)
kernel func fillK<T: Element>(v: T.Storage, out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = v
    }
}

/// out[i] = Op(a[i]).
@groupSize(256)
kernel func unaryK<T: Element, Op: UnaryOp<T>>(a: &[T.Storage], la: &Layout, out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = Op.apply(a[offsetIn(la, i)])
    }
}

/// Fast path for contiguous, zero-offset `unary`: no `&Layout` parameter or stride math.
@groupSize(256)
kernel func unaryContigK<T: Element, Op: UnaryOp<T>>(a: &[T.Storage], out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        unsafe { *out.asMutPtr().add(i) = Op.apply(*a.asPtr().add(i)) }
    }
}

/// out[i] = Op(a[i], b[i]), with broadcasting done in the layouts.
@groupSize(256)
kernel func binaryK<T: Element, Op: BinaryOp<T>>(
    a: &[T.Storage], la: &Layout,
    b: &[T.Storage], lb: &Layout,
    out: &mut [T.Storage], n: uint,
) {
    let i = gpu.index()
    if i < n {
        out[i] = Op.apply(a[offsetIn(la, i)], b[offsetIn(lb, i)])
    }
}

/// Fast path for contiguous, same-shape, zero-offset `binary` (residual add, swiglu, mul, etc.).
@groupSize(256)
kernel func binaryContigK<T: Element, Op: BinaryOp<T>>(
    a: &[T.Storage],
    b: &[T.Storage],
    out: &mut [T.Storage], n: uint,
) {
    let i = gpu.index()
    if i < n {
        unsafe { *out.asMutPtr().add(i) = Op.apply(*a.asPtr().add(i), *b.asPtr().add(i)) }
    }
}

/// out[i] = Op(a[i], s): a scalar operand, without uploading it.
@groupSize(256)
kernel func scalarK<T: Element, Op: BinaryOp<T>>(a: &[T.Storage], la: &Layout, s: T.Storage, out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = Op.apply(a[offsetIn(la, i)], s)
    }
}

/// out[i] = Op(s, a[i]): a scalar on the left (`2.0 - &x`).
@groupSize(256)
kernel func scalarLeftK<T: Element, Op: BinaryOp<T>>(s: T.Storage, a: &[T.Storage], la: &Layout, out: &mut [T.Storage], n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = Op.apply(s, a[offsetIn(la, i)])
    }
}

/// Reduces each row of `[rows, cols]`, read through `la` (the input's
/// layout with the reduced axis moved last): out[r] combines elements
/// `r * cols ..< (r + 1) * cols`, one thread per row.
@groupSize(64)
kernel func reduceRowsK<T: Numeric, Op: ReduceOp<T>>(a: &[T.Storage], la: &Layout, rows: uint, cols: uint, out: &mut [T.Storage]) {
    let r = gpu.index()
    if r < rows {
        // `while`, not `for`: range iterators aren't inlined into kernels.
        var acc = Op.init()
        let base = r * cols
        var c: uint = 0
        while c < cols {
            acc = Op.combine(acc, a[offsetIn(la, base + c)])
            c += 1
        }
        out[r] = Op.finish(acc, cols)
    }
}

/// The first pass of a reduction over many elements: out[p] reduces
/// a[p * chunk ..][..chunk] (the last chunk may be short) into an
/// accumulator, so the second pass merges `ceil(n / chunk)` partials.
@groupSize(64)
kernel func partialsK<T: Numeric, Op: ReduceOp<T>>(a: &[T.Storage], n: uint, chunk: uint, out: &mut [Op.Acc]) {
    let p = gpu.index()
    let start = p * chunk
    if start < n {
        let end = if start + chunk < n { start + chunk } else { n }
        var acc = Op.init()
        var i = start
        while i < end {
            acc = Op.combine(acc, a[i])
            i += 1
        }
        out[p] = acc
    }
}

/// The second pass: one thread merges the partials.
@groupSize(1)
kernel func mergeK<T: Numeric, Op: ReduceOp<T>>(parts: &[Op.Acc], n: uint, out: &mut [T.Storage]) {
    if gpu.index() == 0 {
        var acc = Op.init()
        var p: uint = 0
        while p < parts.len() {
            acc = Op.merge(acc, parts[p])
            p += 1
        }
        out[0] = Op.finish(acc, n)
    }
}

/// out[batch][i][j] = sum over k of a[batch][i][k] * b[batch][k][j], one
/// thread per output element, accumulating in `T.Acc`. `la` and `lb` are
/// the operands' layouts broadcast to `[batch, m, k]` and `[batch, k, n]`.
@groupSize(256)
kernel func matmulK<T: Numeric>(
    a: &[T.Storage], la: &Layout,
    b: &[T.Storage], lb: &Layout,
    out: &mut [T.Storage],
    dims: MatmulDims,
) {
    let idx = gpu.index()
    let total = dims.batch * dims.m * dims.n
    if idx < total {
        let j = idx % dims.n
        let i = (idx / dims.n) % dims.m
        let bt = idx / (dims.n * dims.m)
        var acc = T.accZero()
        var kk: uint = 0
        while kk < dims.k {
            let x = a[offsetIn(la, (bt * dims.m + i) * dims.k + kk)]
            let y = b[offsetIn(lb, (bt * dims.k + kk) * dims.n + j)]
            acc = T.accMulAdd(acc, x, y)
            kk += 1
        }
        out[idx] = T.fromAcc(acc)
    }
}

/// The sum of `a[i] * b[j]` over `n` elements from `at` and `bt`, four lanes
/// at a time, which GPUs run several times faster than one.
@inline
func dot<T: Float, U: Float>(a: &[T.Storage], at: uint, b: &[U.Storage], bt: uint, n: uint) -> float32 {
    var (s0, s1, s2, s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32)
    var i: uint = 0
    while i + 4 <= n {
        s0 += T.load32(a[at + i]) * U.load32(b[bt + i])
        s1 += T.load32(a[at + i + 1]) * U.load32(b[bt + i + 1])
        s2 += T.load32(a[at + i + 2]) * U.load32(b[bt + i + 2])
        s3 += T.load32(a[at + i + 3]) * U.load32(b[bt + i + 3])
        i += 4
    }
    while i < n {
        s0 += T.load32(a[at + i]) * U.load32(b[bt + i])
        i += 1
    }
    s0 + s1 + s2 + s3
}

/// out[r][o] = sum over k of x[r][k] * w[o][k], one thread per output
/// element, accumulating in `float32`. `x` and `w` can be different types.
@groupSize(256)
kernel func linearK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], inputs: uint, outputs: uint, n: uint) {
    let i = gpu.index()
    if i < n {
        out[i] = T.store32(dot<T, W>(x, (i / outputs) * inputs, w, (i % outputs) * inputs, inputs))
    }
}

/// out[r] = x[r] / sqrt(mean(x[r]²) + eps) * w, one thread per row, in
/// `float32`.
@groupSize(64)
kernel func rmsNormK<T: Float, W: Float>(x: &[T.Storage], w: &[W.Storage], out: &mut [T.Storage], eps: float32, rows: uint, dim: uint) {
    let r = gpu.index()
    if r < rows {
        let at = r * dim
        let scale = 1.0 / (dot<T, T>(x, at, x, at, dim) / (dim as float32) + eps).sqrt()
        var i: uint = 0
        while i < dim {
            out[at + i] = T.store32(T.load32(x[at + i]) * scale * W.load32(w[i]))
            i += 1
        }
    }
}

/// `matmulK`'s sizes, in one parameter (`LaunchArgs` takes at most eight).
@derive(Copy, Clone)
public struct MatmulDims {
    batch: uint
    m: uint
    k: uint
    n: uint
}

/// Fused single-token embedding lookup + cast: `out[i] = T(w[id * dim + i])`.
@groupSize(256)
kernel func embedOneK<T: Float, W: Float>(w: &[W.Storage], out: &mut [T.Storage], id: uint32, dim: uint) {
    let i = gpu.index()
    if i < dim {
        unsafe { *out.asMutPtr().add(i) = T.store32(W.load32(*w.asPtr().add((id as uint) * dim + i))) }
    }
}

/// Graph-capturable single-token embedding lookup reading `id = state[0]` on GPU.
@groupSize(256)
kernel func embedOneIndirectK<T: Float, W: Float>(w: &[W.Storage], state: &[uint32], out: &mut [T.Storage], dim: uint) {
    let i = gpu.index()
    if i < dim {
        let id = unsafe { *state.asPtr() } as uint
        unsafe { *out.asMutPtr().add(i) = T.store32(W.load32(*w.asPtr().add(id * dim + i))) }
    }
}

/// Fused SwiGLU over concatenated `[rows, 2 * hidden]` `gateUp` tensor:
/// `out[r, c] = silu(gateUp[r, c]) * gateUp[r, hidden + c]`.
@groupSize(256)
kernel func swigluSplitK<T: Float>(gateUp: &[T.Storage], out: &mut [T.Storage], hidden: uint, n: uint) {
    let i = gpu.index()
    if i < n {
        let r = i / hidden
        let c = i % hidden
        let base = r * (hidden * 2) + c
        unsafe {
            let g = T.load32(*gateUp.asPtr().add(base))
            let u = T.load32(*gateUp.asPtr().add(base + hidden))
            *out.asMutPtr().add(i) = T.store32((g / (1.0 + (-g).exp())) * u)
        }
    }
}

/// Fused GeGLU (tanh approx) over concatenated `[rows, 2 * hidden]` `gateUp` tensor.
@groupSize(256)
kernel func gegluSplitK<T: Float>(gateUp: &[T.Storage], out: &mut [T.Storage], hidden: uint, n: uint) {
    let i = gpu.index()
    if i < n {
        let r = i / hidden
        let c = i % hidden
        let base = r * (hidden * 2) + c
        unsafe {
            let g = T.load32(*gateUp.asPtr().add(base))
            let u = T.load32(*gateUp.asPtr().add(base + hidden))
            let gelu = 0.5 * g * (1.0 + (0.7978845608 * (g + 0.044715 * g * g * g)).tanh())
            *out.asMutPtr().add(i) = T.store32(gelu * u)
        }
    }
}
