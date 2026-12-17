// Phase T0's tests. They run on the default device, so
//
//     vertex test                    # the GPU
//     VERTEX_GPU=cpu vertex test     # the CPU fallback
//
// check both, against goldens/goldens.vs and hand-computed values.
package tensor_tests

import "gpu"
import "tensor"
import "thread"
import { Tensor, Shape, DType } from "tensor"

/// Every element of `got` within `tol` (absolute, plus relative) of `want`.
func assertClose(got: &[float64], want: &[float64], tol: float64) {
    assertEq(got.len(), want.len())
    for i in 0..got.len() {
        let err = (got[i] - want[i]).abs()
        // Not `>`, which is false for NaN.
        if !(err <= tol * (1.0 + want[i].abs())) {
            panic("element {}: got {}, want {} (off by {:e})", i, got[i], want[i], err)
        }
    }
}

func f64s<T: tensor.Numeric>(t: &Tensor<T>) -> Vec<float64> {
    var out: Vec<float64> = Vec.new()
    for v in t.toVecBlocking().unwrap() {
        out.push(v.toFloat64())
    }
    out
}

func dims<T: tensor.Element>(t: &Tensor<T>) -> Vec<uint> {
    var out: Vec<uint> = Vec.new()
    for &d in t.shape().dims() {
        out.push(d)
    }
    out
}

// ---- Creation ----------------------------------------------------------

@test
func creation() {
    let z = tensor.zeros<float32>(&[2, 3])
    assertEq(dims(&z), vec[2, 3])
    assertEq(z.toVecBlocking().unwrap(), vec[0.0f32; 6])
    assertEq(tensor.ones<int32>(&[4]).toVecBlocking().unwrap(), vec[1, 1, 1, 1])
    assertEq(tensor.full(&[2, 2], 7u32).toVecBlocking().unwrap(), vec[7u32, 7, 7, 7])
    assertEq(f64s(&tensor.arange<float32>(0.0, 2.0, 0.5)), vec[0.0, 0.5, 1.0, 1.5])
    assertEq(f64s(&tensor.arange<int32>(5.0, 0.0, -2.0)), vec[5.0, 3.0, 1.0])
    assertEq(f64s(&tensor.linspace<float32>(0.0, 1.0, 5)), vec[0.0, 0.25, 0.5, 0.75, 1.0])
    assertEq(f64s(&tensor.eye<float32>(3)), vec[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    let x = tensor.fromSlice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    assertEq(x.rank(), 2)
    assertEq(x.numel(), 6)
    assertEq(x.dtype(), DType.Float32)
    assertEq(x.dtype().name(), "float32")
    assertEq(f64s(&x.reshape(&[3, 2])), vec[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    let e = tensor.zeros<float32>(&[0, 3])
    assertEq(e.numel(), 0)
    assertEq(e.toVecBlocking().unwrap().len(), 0)
}

@test
func shapes() {
    let a = Shape.new(&[2, 1, 3])
    let b = Shape.new(&[4, 1])
    assertEq(a.broadcast(&b), Some(Shape.new(&[2, 4, 3])))
    assertEq(Shape.new(&[2, 3]).broadcast(&Shape.new(&[3, 2])), None)
    assertEq(a.dim(-1), 3)
    assertEq(a.numel(), 6)
    assertEq(format("{}", a), "[2, 1, 3]")
    assertEq(Shape.scalar().numel(), 1)
}

// ---- Element-wise ------------------------------------------------------

@test
func arithmeticAndBroadcasting() {
    let a = tensor.fromSlice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    let row = tensor.fromSlice(&[10.0f32, 20.0, 30.0], &[3])
    let col = tensor.fromSlice(&[100.0f32, 200.0], &[2, 1])
    assertEq(f64s(&(&a + &row)), vec[11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
    assertEq(f64s(&(&a + &col)), vec[101.0, 102.0, 103.0, 204.0, 205.0, 206.0])
    assertEq(f64s(&(&a - &row)), vec[-9.0, -18.0, -27.0, -6.0, -15.0, -24.0])
    assertEq(f64s(&(&a * &a)), vec[1.0, 4.0, 9.0, 16.0, 25.0, 36.0])
    assertEq(f64s(&(&row / &a)), vec[10.0, 10.0, 10.0, 2.5, 4.0, 5.0])
    // [2, 1] with [3] broadcasts to [2, 3].
    let outer = &col * &row
    assertEq(dims(&outer), vec[2, 3])
    assertEq(f64s(&outer), vec[1000.0, 2000.0, 3000.0, 2000.0, 4000.0, 6000.0])
    // Scalars on either side, and moved left operands.
    assertEq(f64s(&(&a * 2.0f32)), vec[2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
    assertEq(f64s(&(10.0f32 - &a)), vec[9.0, 8.0, 7.0, 6.0, 5.0, 4.0])
    assertEq(f64s(&(1.0f32 / &row)), vec[0.1f32 as float64, 0.05f32 as float64, (1.0f32 / 30.0) as float64])
    let moved = a.clone() + &row
    assertEq(f64s(&moved), vec[11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
    assertEq(f64s(&(-&a)), vec[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0])
    assertEq(f64s(&a.maximum(&tensor.full(&[1], 3.5f32))), vec[3.5, 3.5, 3.5, 4.0, 5.0, 6.0])
    assertEq(f64s(&a.clamp(2.0, 5.0)), vec[2.0, 2.0, 3.0, 4.0, 5.0, 5.0])
    // broadcastTo materializes in phase T0.
    assertEq(f64s(&row.broadcastTo(&[2, 3])), vec[10.0, 20.0, 30.0, 10.0, 20.0, 30.0])
}

@test
func integersWrap() {
    let a = tensor.fromSlice(&[int32.MAX, -7, 9], &[3])
    let one = tensor.ones<int32>(&[1])
    assertEq((&a + &one).toVecBlocking().unwrap(), vec[int32.MIN, -6, 10])
    assertEq(a.abs().toVecBlocking().unwrap(), vec[int32.MAX, 7, 9])
    assertEq((&a / 2).toVecBlocking().unwrap(), vec[int32.MAX / 2, -3, 4])
    let u = tensor.fromSlice(&[0u32, 5], &[2])
    assertEq((&u - 1u32).toVecBlocking().unwrap(), vec[uint32.MAX, 4])
}

@test
func floatMath() {
    let xs = [-2.0f32, -0.5, 0.0, 0.25, 1.0, 3.0]
    let x = tensor.fromSlice(&xs, &[6])
    var exp: Vec<float64> = Vec.new()
    var tanh: Vec<float64> = Vec.new()
    var sig: Vec<float64> = Vec.new()
    var sin: Vec<float64> = Vec.new()
    for &v in &xs {
        let d = v as float64
        exp.push(d.exp())
        tanh.push(d.tanh())
        sig.push(1.0 / (1.0 + (-d).exp()))
        sin.push(d.sin())
    }
    assertClose(&f64s(&x.exp()), &exp, 1e-6)
    assertClose(&f64s(&x.tanh()), &tanh, 1e-6)
    assertClose(&f64s(&x.sigmoid()), &sig, 1e-6)
    assertClose(&f64s(&x.sin()), &sin, 1e-6)
    let p = tensor.fromSlice(&[1.0f32, 4.0, 9.0], &[3])
    assertClose(&f64s(&p.sqrt()), &[1.0, 2.0, 3.0], 1e-7)
    assertClose(&f64s(&p.rsqrt()), &[1.0, 0.5, 1.0 / 3.0], 1e-6)
    assertClose(&f64s(&p.log()), &[0.0, 4.0f64.ln(), 9.0f64.ln()], 1e-6)
    assertClose(&f64s(&p.powScalar(1.5)), &[1.0, 8.0, 27.0], 1e-6)
    assertClose(&f64s(&p.pow(&tensor.fromSlice(&[2.0f32], &[1]))), &[1.0, 16.0, 81.0], 1e-6)
    // Large arguments neither overflow nor lose the sign.
    let big = tensor.fromSlice(&[-100.0f32, 100.0], &[2])
    let s = f64s(&big.sigmoid())
    // e^-100 is subnormal in float32, which Apple GPUs flush to zero.
    assert(s[0] >= 0.0 && s[0] < 1.0e-37, "sigmoid(-100) = {}", s[0])
    assertEq(s[1], 1.0)
    assertEq(f64s(&big.tanh()), vec[-1.0, 1.0])
}

@test
func halfFloats() {
    let h = tensor.fromSlice(&[1.5f16, -2.0, 0.25], &[3])
    assertEq(h.dtype(), DType.Float16)
    assertEq(f64s(&(&h * 2.0f16)), vec[3.0, -4.0, 0.5])
    assertClose(&f64s(&h.exp()), &[1.5f64.exp(), (-2.0f64).exp(), 0.25f64.exp()], 1e-3)
    let b = tensor.fromSlice(&[1.0 as bfloat16, 2.0 as bfloat16, 3.0 as bfloat16], &[3])
    assertEq(f64s(&(&b + &b)), vec[2.0, 4.0, 6.0])
    // float16 sums accumulate in float32: 4096 + 1 + 1 + ... stays exact
    // where float16 arithmetic would stick at 4096.
    var data: Vec<float16> = vec[1.0f16; 1001]
    data[0] = 4096.0
    let s = tensor.fromSlice(&data[..], &[1001]).sum(..).itemBlocking().unwrap()
    assertEq(s as float64, 5096.0)
}

// ---- Reductions --------------------------------------------------------

@test
func reductions() {
    let x = tensor.fromSlice(&[3.0f32, -1.0, 4.0, 1.0, -5.0, 9.0], &[2, 3])
    assertEq(x.sum(..).itemBlocking().unwrap(), 11.0)
    assertEq(x.max(..).itemBlocking().unwrap(), 9.0)
    assertEq(x.min(..).itemBlocking().unwrap(), -5.0)
    assertClose(&[x.mean(..).itemBlocking().unwrap() as float64], &[11.0 / 6.0], 1e-7)
    let rows = x.sum(-1)
    assertEq(dims(&rows), vec[2])
    assertEq(f64s(&rows), vec[6.0, 5.0])
    let cols = x.sum(0)
    assertEq(dims(&cols), vec[3])
    assertEq(f64s(&cols), vec[4.0, -6.0, 13.0])
    assertEq(f64s(&x.max(1)), vec[4.0, 9.0])
    assertEq(f64s(&x.min(0)), vec[1.0, -5.0, 4.0])
    let kept = x.sum(tensor.keep(-1))
    assertEq(dims(&kept), vec[2, 1])
    let all = x.sum(tensor.keep(..))
    assertEq(dims(&all), vec[1, 1])
    assertEq(all.itemBlocking().unwrap(), 11.0)
    // The middle axis of a rank-3 tensor.
    let t = tensor.arange<float32>(0.0, 24.0, 1.0).reshape(&[2, 3, 4])
    assertEq(f64s(&t.sum(1)), vec[12.0, 15.0, 18.0, 21.0, 48.0, 51.0, 54.0, 57.0])
    // Integers.
    let i = tensor.fromSlice(&[7i32, -2, 5], &[3])
    assertEq(i.sum(..).itemBlocking().unwrap(), 10)
    assertEq(i.max(..).itemBlocking().unwrap(), 7)
}

@test
func largeReductionsUseTwoPasses() {
    // 1 + 2 + ... + 100000, exact in int32 and in float32 partials of 1024.
    let n: uint = 100000
    let x = tensor.arange<int32>(1.0, (n + 1) as float64, 1.0)
    assertEq(x.sum(..).itemBlocking().unwrap(), 705082704)   // 5000050000 mod 2^32
    assertEq(x.max(..).itemBlocking().unwrap(), 100000)
    let ones = tensor.ones<float32>(&[n])
    assertEq(ones.sum(..).itemBlocking().unwrap(), 100000.0)
    assertEq(ones.mean(..).itemBlocking().unwrap(), 1.0)
}

// ---- matmul ------------------------------------------------------------

@test
func matmul() {
    let a = tensor.fromSlice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    let b = tensor.fromSlice(&[7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2])
    let c = a.matmul(&b)
    assertEq(dims(&c), vec[2, 2])
    assertEq(f64s(&c), vec[58.0, 64.0, 139.0, 154.0])
    // Batched, with the batch axis broadcast from b's absence.
    let batch = tensor.arange<float32>(0.0, 12.0, 1.0).reshape(&[2, 2, 3])
    let r = batch.matmul(&b)
    assertEq(dims(&r), vec[2, 2, 2])
    assertEq(f64s(&r), vec[31.0, 34.0, 112.0, 124.0, 193.0, 214.0, 274.0, 304.0])
    let eye = tensor.eye<int32>(3)
    let m = tensor.arange<int32>(0.0, 9.0, 1.0).reshape(&[3, 3])
    assertEq(m.matmul(&eye).toVecBlocking().unwrap(), m.toVecBlocking().unwrap())
}

@test
func linearMatchesMatmul() {
    // [2, 2, 3] by a [4, 3] weight, against matmul by its transpose.
    let x = tensor.arange<float32>(-3.0, 9.0, 1.0).reshape(&[2, 2, 3])
    var w: Vec<float32> = Vec.new()
    var wt: Vec<float32> = vec[0.0; 12]
    for o in 0..4 {
        for i in 0..3 {
            let v = 0.25 * ((o * 3 + i) as float32) - 1.0
            w.push(v)
            wt[i * 4 + o] = v
        }
    }
    let w = tensor.fromSlice(&w[..], &[4, 3])
    let want = f64s(&x.matmul(&tensor.fromSlice(&wt[..], &[3, 4])))
    let y = tensor.linear(&x, &w)
    assertEq(dims(&y), vec[2, 2, 4])
    assertEq(f64s(&y), want)
    // The values are exact in both half types, whichever side they're on.
    assertEq(f64s(&tensor.linear(&x, &w.cast<bfloat16>())), want)
    assertEq(f64s(&tensor.linear(&x.cast<float16>(), &w)), want)
    assertEq(dims(&tensor.linear(&tensor.ones<float32>(&[3]), &w)), vec[4])
    assertEq(f64s(&tensor.linear(&tensor.zeros<float32>(&[2, 0]), &tensor.zeros<float32>(&[2, 0]))), vec[0.0; 4])
}

/// `linear` and `rmsNorm` against the host, for sizes that leave part of a run
/// of 16, a pair of outputs, or a tile of 32 by 64 by 32 unused.
@test
func linearAtEverySize() {
    for rows in [1 as uint, 2, 3, 4, 5, 31, 32, 33, 70] {
        for (inputs, outputs) in [(1 as uint, 1 as uint), (3, 64), (15, 2), (16, 65), (17, 3), (32, 63), (33, 129), (100, 7), (1030, 5)] {
            checkLinear<float32, bfloat16>(rows, inputs, outputs)
        }
    }
    checkLinear<float32, float32>(40, 50, 70)
    checkLinear<float16, float16>(40, 50, 70)
    checkLinear<bfloat16, float32>(3, 50, 70)
    // No inputs: every sum is empty, also where memory is used again.
    let _ = tensor.ones<float32>(&[40, 70])
    assertEq(f64s(&tensor.linear(&tensor.zeros<float32>(&[40, 0]), &tensor.zeros<float32>(&[70, 0]))), vec[0.0; 2800])
}

/// Small whole numbers, whose sums are exact in every type.
func checkLinear<T: tensor.Float, W: tensor.Float>(rows: uint, inputs: uint, outputs: uint) {
    let value = func(i: uint, seed: uint) -> float64 { ((i * seed + i / 7) % 3) as float64 - 1.0 }
    var x: Vec<T> = Vec.new()
    for i in 0..rows * inputs {
        x.push(T.fromFloat64(value(i, 5)))
    }
    var w: Vec<W> = Vec.new()
    for i in 0..outputs * inputs {
        w.push(W.fromFloat64(value(i, 11)))
    }
    var want: Vec<float64> = Vec.new()
    for r in 0..rows {
        for o in 0..outputs {
            var sum = 0.0
            for i in 0..inputs {
                sum += value(r * inputs + i, 5) * value(o * inputs + i, 11)
            }
            want.push(sum)
        }
    }
    let y = tensor.linear(&tensor.fromSlice(&x[..], &[rows, inputs]), &tensor.fromSlice(&w[..], &[outputs, inputs]))
    let got = f64s(&y)
    for i in 0..want.len() {
        if got[i] != want[i] {
            panic("{rows} x {inputs} to {outputs}: [{}, {}] is {}, not {}", i / outputs, i % outputs, got[i], want[i])
        }
    }
}

@test
func rmsNormAtEverySize() {
    for dim in [1 as uint, 5, 16, 17, 64, 100, 1030] {
        let x = tensor.arange<float32>(0.0, (3 * dim) as float64, 1.0).reshape(&[3, dim]).sin()
        let w = tensor.linspace<float32>(0.5, 2.0, dim)
        let want = f64s(&(&(&x * &((&x * &x).mean(tensor.keep(-1)) + 0.01f32).rsqrt()) * &w))
        assertClose(&f64s(&tensor.rmsNorm(&x, &w, 0.01)), &want[..], 2e-6)
    }
}

@test
func rmsNormMatchesItsFormula() {
    let x = tensor.arange<float32>(-7.0, 14.0, 1.0).reshape(&[3, 7])
    let w = tensor.linspace<float32>(0.5, 2.0, 7)
    let want = f64s(&(&(&x * &((&x * &x).mean(tensor.keep(-1)) + 0.01f32).rsqrt()) * &w))
    let y = tensor.rmsNorm(&x, &w, 0.01)
    assertEq(dims(&y), vec[3, 7])
    assertClose(&f64s(&y), &want[..], 1e-6)
    assertClose(&f64s(&tensor.rmsNorm(&x.cast<float16>(), &w, 0.01)), &want[..], 1e-3)
    assertEq(tensor.rmsNorm(&tensor.zeros<float32>(&[0, 7]), &w, 0.01).numel(), 0)
}

// ---- Casting, take, writeAt ---------------------------------------------

/// Casts `xs` on the device, and checks every bit against the same
/// conversion on the host.
func checkCast<T: tensor.Numeric, U: tensor.Numeric>(xs: &[T]) {
    let got = tensor.fromSlice(xs, &[xs.len()]).cast<U>().toVecBlocking().unwrap()
    for i in 0..xs.len() {
        let want = U.fromStorage(T.castTo<U>(xs[i].toStorage()))
        let (g, w) = (format("{:?}", got[i]), format("{:?}", want))
        if g != w {
            panic("{:?} as {}, from {}: got {}, want {}", xs[i], U.DTYPE, T.DTYPE, g, w)
        }
    }
}

func checkCastToAll<T: tensor.Numeric>(xs: &[T]) {
    checkCast<T, float32>(xs)
    checkCast<T, float16>(xs)
    checkCast<T, bfloat16>(xs)
    checkCast<T, int32>(xs)
    checkCast<T, uint32>(xs)
}

@test
func castsMatchTheHost() {
    checkCastToAll<float32>(&[0.0, -0.0, 1.5, -2.5, 0.1, 2049.0, 65504.0, 100.75])
    checkCastToAll<float16>(&[0.0f16, 1.5, -2.5, 0.1, 2048.0, 65504.0])
    checkCastToAll<bfloat16>(&[0.0 as bfloat16, 1.5 as bfloat16, -2.5 as bfloat16, 0.1 as bfloat16, 256.0 as bfloat16])
    checkCastToAll<int32>(&[0, 1, -1, 2049, 16777217, int32.MAX, int32.MIN])
    checkCastToAll<uint32>(&[0u32, 1, 2049, 16777217, uint32.MAX])
}

@test
func castsAtTheEdges() {
    // Out of range saturates, and NaN becomes 0, as `as` does.
    checkCastToAll<float32>(&[1.0e10, -1.0e10, float32.INFINITY, float32.NEG_INFINITY, float32.NAN, float32.MAX])
    checkCastToAll<float16>(&[float16.INFINITY, float16.NEG_INFINITY, float16.NAN])
    let x = tensor.fromSlice(&[1.9f32, -1.9, 3.0e9, float32.NAN], &[2, 2])
    let i = x.cast<int32>()
    assertEq(dims(&i), vec[2, 2])
    assertEq(i.toVecBlocking().unwrap(), vec[1, -1, int32.MAX, 0])
    assertEq(tensor.zeros<float32>(&[0, 3]).cast<float16>().numel(), 0)
}

@test
func takeRows() {
    let x = tensor.arange<float32>(0.0, 12.0, 1.0).reshape(&[4, 3])
    let ids = tensor.fromSlice(&[2u32, 0, 3, 2], &[2, 2])
    let y = x.take(&ids)
    assertEq(dims(&y), vec[2, 2, 3])
    assertEq(f64s(&y), vec[6.0, 7.0, 8.0, 0.0, 1.0, 2.0, 9.0, 10.0, 11.0, 6.0, 7.0, 8.0])
    // Scalar ids drop the axis, and rank-1 input gives one element per id.
    let one = x.take(&tensor.fromSlice(&[1u32], &[]))
    assertEq(dims(&one), vec[3])
    assertEq(f64s(&one), vec[3.0, 4.0, 5.0])
    let flat = tensor.fromSlice(&[10i32, 20, 30], &[3]).take(&tensor.fromSlice(&[2u32, 2, 0], &[3]))
    assertEq(flat.toVecBlocking().unwrap(), vec[30, 30, 10])
    assertEq(dims(&x.take(&tensor.zeros<uint32>(&[0]))), vec[0, 3])
}

@test
func writeAtEachAxis() {
    // Every axis and start of a [2, 3, 4], against the same write on the host.
    let shape: [uint; 3] = [2, 3, 4]
    for ax in 0..3 {
        for len in 0..=shape[ax] {
            for start in 0..=shape[ax] - len {
                var srcShape = shape
                srcShape[ax] = len
                let n = srcShape[0] * srcShape[1] * srcShape[2]
                var x = tensor.arange<float32>(0.0, 24.0, 1.0).reshape(&shape)
                let src = tensor.arange<float32>(100.0, (100 + n) as float64, 1.0).reshape(&srcShape)
                x.writeAt(ax as int - 3, start, &src)
                var want: Vec<float64> = Vec.new()
                for i in 0..24 {
                    var at: [uint; 3] = [i / 12, (i / 4) % 3, i % 4]
                    if at[ax] >= start && at[ax] < start + len {
                        at[ax] -= start
                        want.push((100 + (at[0] * srcShape[1] + at[1]) * srcShape[2] + at[2]) as float64)
                    } else {
                        want.push(i as float64)
                    }
                }
                assertEq(f64s(&x), want)
            }
        }
    }
}

@test
func writeAtAppendsLikeACache() {
    // [batch 1, capacity 5, heads 2, dim 2], filled a step at a time: the
    // gapless case, since only a size-1 axis is in front.
    var cache = tensor.zeros<float16>(&[1, 5, 2, 2])
    let steps: [uint; 3] = [2, 1, 1]
    var len: uint = 0
    for step in steps {
        let src = tensor.full(&[1, step, 2, 2], (len + 1) as float16)
        cache.writeAt(1, len, &src)
        len += step
    }
    // A float32 source converts as it's written.
    cache.writeAt(1, len, &tensor.full(&[1, 1, 2, 2], 7.25f32))
    assertEq(f64s(&cache), vec[
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        3.0, 3.0, 3.0, 3.0, 4.0, 4.0, 4.0, 4.0,
        7.25, 7.25, 7.25, 7.25,
    ])
}

// ---- Buffers and fallible allocation ------------------------------------

@test
func buffersAndUploads() {
    let dev = tensor.defaultDevice()
    let buf = dev.upload(&[1.0f32, 2.0, 3.0, 4.0]).unwrap()
    let x = Tensor<float32>.fromBuffer(buf, &[2, 2]).unwrap()
    assertEq(f64s(&(&x + &x)), vec[2.0, 4.0, 6.0, 8.0])
    assertEq(x.buffer().len(), 4)
    assertEq(x.buffer().downloadBlocking().unwrap(), vec[1.0f32, 2.0, 3.0, 4.0])
    let wrong = dev.upload(&[1.0f32, 2.0, 3.0]).unwrap()
    assert(Tensor<float32>.fromBuffer(wrong, &[2, 2]).isErr())
    let none: &[float32] = &[]
    let empty = Tensor<float32>.fromBuffer(dev.upload(none).unwrap(), &[0, 2]).unwrap()
    assertEq(f64s(&empty.sum(..)), vec[0.0])

    let u = tensor.tryUpload<int32>(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap()
    assertEq(dims(&u), vec[2, 3])
    assertEq(u.toVecBlocking().unwrap(), vec[1, 2, 3, 4, 5, 6])
    assert(tensor.tryUpload<int32>(&[1, 2, 3], &[2, 3]).isErr())
    assertEq(tensor.tryUpload<float32>(none, &[0]).unwrap().numel(), 0)
    assertEq(tensor.tryZeros<float16>(&[2, 2]).unwrap().toVecBlocking().unwrap(), vec[0.0f16; 4])
}

/// `Device` or `Shape`, for an allocation expected to fail.
func errorKind(r: tensor.Result<Tensor<float32>>) -> &static string {
    match r {
        Ok(_) => "none"
        Err(tensor.Error.Device(_)) => "Device"
        Err(tensor.Error.Shape(_)) => "Shape"
    }
}

/// Kernels run in the order they're launched, however many are waiting, and
/// memory isn't used again while one still needs it.
@test
func launchesRunInOrder() {
    let n: uint = 100_000
    var x = tensor.zeros<float32>(&[n])
    var cache = tensor.zeros<float32>(&[300, 4])
    for i in 0..300 {
        x = &x + 1.0f32
        // Dropped at once, for the next round to use.
        let row = tensor.full<float32>(&[1, 4], i as float32)
        cache.writeAt(0, i, &row)
    }
    for v in x.toVecBlocking().unwrap() {
        assertEq(v, 300.0)
    }
    let rows = cache.toVecBlocking().unwrap()
    for i in 0..1200 {
        assertEq(rows[i], (i / 4) as float32)
    }
    tensor.finishBlocking().unwrap()
}

/// `zeros` are zeros in memory that held something else.
@test
func usedMemoryIsCleared() {
    for _ in 0..3 {
        let _ = tensor.full<float32>(&[777], 5.0)
        assertEq(tensor.zeros<float32>(&[777]).sum(..).itemBlocking().unwrap(), 0.0)
        assertEq(tensor.tryZeros<float32>(&[777]).unwrap().sum(..).itemBlocking().unwrap(), 0.0)
    }
}

/// A kernel that panics is reported once, by the next read, and the program
/// can go on.
@test
func failedKernelsAreReported() {
    let x = tensor.arange<float32>(0.0, 12.0, 1.0).reshape(&[4, 3])
    let ids = tensor.fromSlice(&[1u32, 4], &[2])
    tensor.finishBlocking().unwrap()
    if x.device().backend() == gpu.Backend.Cpu {
        // Runs at once there, and panics in `take`.
        return
    }
    assert(x.take(&ids).toVecBlocking().isErr())
    tensor.finishBlocking().unwrap()
    assertEq(f64s(&(&x + 1.0f32))[11], 12.0)
    let _ = x.take(&ids)
    assert(tensor.finishBlocking().isErr())
}

@test
func threadsShareTheDevice() {
    var threads = Vec.new()
    for t in 0..4 {
        threads.push(thread.spawn(func() -> bool {
            var x = tensor.full<float32>(&[5000], t as float32)
            for _ in 0..100 {
                x = &x + 1.0f32
            }
            x.toVecBlocking().unwrap() == vec[t as float32 + 100.0; 5000]
        }))
    }
    for t in threads {
        assert(t.join().unwrap())
    }
}

@test
func tooLargeIsAnError() {
    // More elements, then more bytes, than a uint counts.
    assertEq(errorKind(tensor.tryZeros<float32>(&[uint.MAX, 2])), "Shape")
    assertEq(errorKind(tensor.tryZeros<float32>(&[uint.MAX / 2])), "Shape")
    // Addressable, but more than any device has. The CPU fallback allocates
    // from the heap, which aborts instead of failing.
    if tensor.defaultDevice().backend() != gpu.Backend.Cpu {
        assertEq(errorKind(tensor.tryZeros<float32>(&[1 << 46])), "Device")
    }
}

// ---- Ops defined outside `tensor` ---------------------------------------

public struct SiluOp {}

implement<T: tensor.Float> tensor.UnaryOp<T> for SiluOp {
    func apply(a: T.Storage) -> T.Storage {
        let x = T.load32(a)
        T.store32(x / (1.0 + (-x).exp()))
    }
}

/// `silu(a) * b`, the gate in a SwiGLU layer, in one kernel.
public struct SwiGluOp {}

implement<T: tensor.Float> tensor.BinaryOp<T> for SwiGluOp {
    func apply(a: T.Storage, b: T.Storage) -> T.Storage {
        let x = T.load32(a)
        T.store32(x / (1.0 + (-x).exp()) * T.load32(b))
    }
}

@test
func opsFromAnotherPackage() {
    let xs = [-2.0f32, 0.0, 1.0, 3.0]
    var want: Vec<float64> = Vec.new()
    var gated: Vec<float64> = Vec.new()
    for &v in &xs {
        let d = v as float64
        want.push(d / (1.0 + (-d).exp()))
        gated.push(2.0 * d / (1.0 + (-d).exp()))
    }
    let x = tensor.fromSlice(&xs, &[4])
    assertClose(&f64s(&tensor.unary<float32, SiluOp>(&x)), &want, 1e-6)
    let two = tensor.full(&[1], 2.0f32)
    assertClose(&f64s(&tensor.binary<float32, SwiGluOp>(&x, &two)), &gated, 1e-6)
}

// ---- Reading and printing ----------------------------------------------

@test
func readingAndPrinting() {
    let x = tensor.fromSlice(&[1.0f32, 2.5, 3.0, 4.0], &[2, 2])
    let shown = format("{}", x)
    assert(shown.startsWith("tensor([[1.0, 2.5],\n        [3.0, 4.0]], dtype=float32, device="), "{shown}")
    let debug = format("{:?}", x)
    assert(debug.startsWith("Tensor<float32>[2, 2] on "), "{debug}")
    assert(x.itemBlocking().isErr())
    assertEq(tensor.full(&[1, 1], 2.0f32).itemBlocking().unwrap(), 2.0)
    let three = tensor.arange<float32>(0.0, 8.0, 1.0).reshape(&[2, 2, 2])
    assertEq(format("{}", three).lines().count(), 5)          // a blank line between blocks
    let long = tensor.arange<int32>(0.0, 2000.0, 1.0)
    assert(format("{}", long).contains("[0, 1, 2, ..., 1997, 1998, 1999]"), "summarized")
}

// ---- The phase-T0 goal: a two-layer MLP against goldens -----------------

func mlpInputs() -> (Vec<float32>, Vec<float32>, Vec<float32>, Vec<float32>, Vec<float32>) {
    // The same formulas as etc/gen_goldens.py.
    let (b, i, h, o): (uint, uint, uint, uint) = (4, 8, 16, 3)
    var x: Vec<float32> = Vec.new()
    for k in 0..b * i {
        x.push((0.37 * (k as float64) + 0.1).sin() as float32)
    }
    var w1: Vec<float32> = Vec.new()
    for k in 0..i * h {
        w1.push(((0.11 * (k as float64)).cos() * 0.4) as float32)
    }
    var b1: Vec<float32> = Vec.new()
    for k in 0..h {
        b1.push((0.05 * (k as float64) - 0.3) as float32)
    }
    var w2: Vec<float32> = Vec.new()
    for k in 0..h * o {
        w2.push(((0.23 * (k as float64) + 1.0).sin() * 0.3) as float32)
    }
    var b2: Vec<float32> = Vec.new()
    for k in 0..o {
        b2.push((0.1 * (k as float64)) as float32)
    }
    (x, w1, b1, w2, b2)
}

func mlp<T: tensor.Float>(x: &Tensor<T>, w1: &Tensor<T>, b1: &Tensor<T>, w2: &Tensor<T>, b2: &Tensor<T>) -> Tensor<T> {
    let hidden = (x.matmul(w1) + b1).tanh()
    hidden.matmul(w2) + b2
}

@test
func mlpMatchesGoldens() {
    let (x, w1, b1, w2, b2) = mlpInputs()
    let y = mlp(
        &tensor.fromSlice(&x[..], &[4, 8]),
        &tensor.fromSlice(&w1[..], &[8, 16]),
        &tensor.fromSlice(&b1[..], &[16]),
        &tensor.fromSlice(&w2[..], &[16, 3]),
        &tensor.fromSlice(&b2[..], &[3]),
    )
    assertEq(dims(&y), vec[4, 3])
    assertClose(&f64s(&y), &mlpGolden[..], 1e-5)
}

@test
func mlpInFloat16() {
    // The same network in float16, to float16's precision.
    let (x, w1, b1, w2, b2) = mlpInputs()
    func half(v: &Vec<float32>, shape: &[uint]) -> Tensor<float16> {
        var h: Vec<float16> = Vec.new()
        for &e in v {
            h.push(e as float16)
        }
        tensor.fromSlice(&h[..], shape)
    }
    let y = mlp(&half(&x, &[4, 8]), &half(&w1, &[8, 16]), &half(&b1, &[16]), &half(&w2, &[16, 3]), &half(&b2, &[3]))
    assertClose(&f64s(&y), &mlpGolden[..], 1e-2)
}
