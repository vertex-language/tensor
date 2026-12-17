// `sdpa` and `rope` against the plainest possible host versions in float64.
package tensor_tests

import "tensor"
import { Mask, RopePairing, SdpaOptions, Shape, Tensor } from "tensor"

/// Values with no pattern that lines up with any axis.
func noise(n: uint, seed: float64) -> Vec<float32> {
    var out: Vec<float32> = Vec.new()
    for i in 0..n {
        out.push(((i as float64 * 12.9898 + seed).sin() * 1.7) as float32)
    }
    out
}

struct Case {
    batch: uint
    seq: uint
    heads: uint
    kvHeads: uint
    dim: uint
    keyCap: uint
    keyLen: uint
    mask: Mask
    cap: float64
    /// Larger than 1 makes the softmax sharp, so the top score matters.
    sharpen: float64
}

func expected(c: &Case, q: &[float32], k: &[float32], v: &[float32]) -> Vec<float64> {
    var out: Vec<float64> = Vec.new()
    for b in 0..c.batch {
        for s in 0..c.seq {
            for h in 0..c.heads {
                let kh = h * c.kvHeads / c.heads
                var scores: Vec<(uint, float64)> = Vec.new()
                for j in 0..c.keyLen {
                    let last = c.keyLen as int - c.seq as int + s as int
                    let age = last - j as int
                    let seen = match c.mask {
                        Mask.None => true
                        Mask.Causal => age >= 0
                        Mask.SlidingWindow(w) => age >= 0 && age < w as int
                    }
                    if seen {
                        var dot: float64 = 0.0
                        for i in 0..c.dim {
                            dot += q[((b * c.seq + s) * c.heads + h) * c.dim + i] as float64
                                * k[((b * c.keyCap + j) * c.kvHeads + kh) * c.dim + i] as float64
                        }
                        dot *= c.sharpen / (c.dim as float64).sqrt()
                        scores.push((j, if c.cap > 0.0 { c.cap * (dot / c.cap).tanh() } else { dot }))
                    }
                }
                var top = float64.NEG_INFINITY
                for (_, x) in &scores { top = top.max(*x) }
                var total: float64 = 0.0
                for (_, x) in &scores { total += (*x - top).exp() }
                for i in 0..c.dim {
                    var sum: float64 = 0.0
                    for (j, x) in &scores {
                        sum += (*x - top).exp() / total * v[((b * c.keyCap + *j) * c.kvHeads + kh) * c.dim + i] as float64
                    }
                    out.push(sum)
                }
            }
        }
    }
    out
}

func checkCase(c: &Case) {
    let q = noise(c.batch * c.seq * c.heads * c.dim, 0.3)
    let k = noise(c.batch * c.keyCap * c.kvHeads * c.dim, 1.9)
    let v = noise(c.batch * c.keyCap * c.kvHeads * c.dim, 4.2)
    var opts = SdpaOptions.new().withMask(c.mask).withKeyLen(c.keyLen)
        .withScale((c.sharpen / (c.dim as float64).sqrt()) as float32)
    if c.cap > 0.0 {
        opts = opts.withLogitCap(c.cap as float32)
    }
    let keys = [c.batch, c.keyCap, c.kvHeads, c.dim]
    let y = tensor.sdpa(
        &tensor.fromSlice(&q[..], &[c.batch, c.seq, c.heads, c.dim]),
        &tensor.fromSlice(&k[..], &keys),
        &tensor.fromSlice(&v[..], &keys),
        &opts,
    )
    assertEq(y.shape(), &Shape.new(&[c.batch, c.seq, c.heads, c.dim]))
    // Longer sums round more, and `sharpen` multiplies it.
    let tol = if c.dim > 8 { 1e-5 } else { 3e-6 }
    assertClose(&f64s(&y), &expected(c, &q[..], &k[..], &v[..])[..], tol)
}

@test
func sdpaMatchesTheHost() {
    // GPUs have one kernel for heads of 64, 128, 192 and 256 values, and
    // another for the rest.
    for dim in [8 as uint, 64, 128] {
        sdpaCases(dim)
    }
    let wide = Case { batch: 1, seq: 3, heads: 4, kvHeads: 2, dim: 192, keyCap: 40, keyLen: 37, mask: Mask.Causal, cap: 0.0, sharpen: 3.0 }
    checkCase(&wide)
    checkCase(&Case { dim: 256, ..wide })
    checkCase(&Case { dim: 96, ..wide })
    checkCase(&Case { dim: 320, ..wide })
}

func sdpaCases(dim: uint) {
    let base = Case { batch: 2, seq: 5, heads: 4, kvHeads: 4, dim, keyCap: 5, keyLen: 5, mask: Mask.Causal, cap: 0.0, sharpen: 1.0 }
    checkCase(&base)
    checkCase(&Case { mask: Mask.None, keyCap: 7, keyLen: 7, ..base })               // cross-attention
    checkCase(&Case { kvHeads: 2, ..base })                                        // grouped
    checkCase(&Case { kvHeads: 1, sharpen: 40.0, ..base })                           // multi-query, sharp
    checkCase(&Case { seq: 1, keyCap: 12, keyLen: 9, ..base })                       // one token, cache with room
    checkCase(&Case { seq: 3, keyCap: 12, keyLen: 9, kvHeads: 2, ..base })
    checkCase(&Case { mask: Mask.SlidingWindow(3), ..base })
    checkCase(&Case { mask: Mask.SlidingWindow(4), seq: 2, keyCap: 12, keyLen: 9, ..base })
    checkCase(&Case { mask: Mask.SlidingWindow(1), ..base })
    checkCase(&Case { cap: 1.5, sharpen: 10.0, ..base })
    checkCase(&Case { batch: 1, heads: 2, kvHeads: 1, dim: 300, ..base })              // more than one block
    // More keys than the 32 threads that share a head, by every remainder.
    let long = Case { seq: 3, heads: 4, kvHeads: 2, keyCap: 90, keyLen: 75, ..base }
    checkCase(&long)
    checkCase(&Case { mask: Mask.None, ..long })
    checkCase(&Case { mask: Mask.SlidingWindow(40), sharpen: 30.0, ..long })
    checkCase(&Case { batch: 1, seq: 70, keyCap: 70, keyLen: 70, sharpen: 5.0, ..base })
    checkCase(&Case { batch: 1, seq: 2, dim: 300, ..long })
}

@test
func sdpaWithoutOverflow() {
    // Scores near ±1000, where `exp` alone overflows.
    let q = tensor.fromSlice(&[1000.0f32, 0.0], &[1, 1, 1, 2])
    let k = tensor.fromSlice(&[-1.0f32, 0.0, 1.0, 0.0, 0.999, 0.0], &[1, 3, 1, 2])
    let v = tensor.fromSlice(&[1.0f32, 10.0, 2.0, 20.0, 3.0, 30.0], &[1, 3, 1, 2])
    let y = tensor.sdpa(&q, &k, &v, &SdpaOptions.new().withScale(1.0))
    // Weights 1 and e^-1 on the last two keys.
    let e = (-1.0f64).exp()
    assertClose(&f64s(&y), &[(2.0 + 3.0 * e) / (1.0 + e), (20.0 + 30.0 * e) / (1.0 + e)], 1e-4)
}

@test
func sdpaWithOnlyLowScores() {
    // Every score near -1000, and fewer keys than a GPU has subgroups for.
    var (q, k, v) = (vec[0.0f32; 64], vec[0.0f32; 192], vec[0.0f32; 192])
    q[0] = 1000.0
    for j in 0..3 {
        k[j * 64] = -1.0 - 0.001 * j as float32
        v[j * 64 + 63] = j as float32
    }
    let y = tensor.sdpa(
        &tensor.fromSlice(&q[..], &[1, 1, 1, 64]), &tensor.fromSlice(&k[..], &[1, 3, 1, 64]),
        &tensor.fromSlice(&v[..], &[1, 3, 1, 64]), &SdpaOptions.new().withScale(1.0),
    )
    let e = (-1.0f64).exp()
    assertClose(&f64s(&y)[63..], &[(e + 2.0 * e * e) / (1.0 + e + e * e)], 1e-4)
}

@test
func sdpaWithHalfPrecisionKeys() {
    let q = tensor.fromSlice(&noise(2 * 4 * 8, 0.3)[..], &[1, 2, 4, 8])
    let k = tensor.fromSlice(&noise(6 * 2 * 8, 1.9)[..], &[1, 6, 2, 8]).cast<float16>()
    let v = tensor.fromSlice(&noise(6 * 2 * 8, 4.2)[..], &[1, 6, 2, 8]).cast<float16>()
    let opts = SdpaOptions.new().withMask(Mask.Causal)
    let mixed = tensor.sdpa(&q, &k, &v, &opts)
    let full = tensor.sdpa(&q, &k.cast<float32>(), &v.cast<float32>(), &opts)
    assertEq(f64s(&mixed), f64s(&full))
}

@test
func ropeMatchesTheHost() {
    let (batch, seq, heads, dim): (uint, uint, uint, uint) = (2, 3, 2, 10)
    let x = noise(batch * seq * heads * dim, 0.7)
    let counts: [uint; 3] = [0, 3, 5]
    for pairs in counts {
        var table: Vec<float32> = Vec.new()
        for s in 0..seq {
            for p in 0..pairs {
                let angle = (s * 7 + p) as float64 * 0.31
                table.push(angle.cos() as float32)
                table.push(angle.sin() as float32)
            }
        }
        for pairing in [RopePairing.Halves, RopePairing.Interleaved] {
            var want: Vec<float64> = Vec.new()
            for &e in &x { want.push(e as float64) }
            for row in 0..batch * seq * heads {
                let s = (row / heads) % seq
                for p in 0..pairs {
                    let (i, j) = match pairing {
                        RopePairing.Halves => (p, p + pairs)
                        RopePairing.Interleaved => (2 * p, 2 * p + 1)
                    }
                    let angle = (s * 7 + p) as float64 * 0.31
                    let (a, b) = (x[row * dim + i] as float64, x[row * dim + j] as float64)
                    want[row * dim + i] = a * angle.cos() - b * angle.sin()
                    want[row * dim + j] = a * angle.sin() + b * angle.cos()
                }
            }
            let y = tensor.rope(
                &tensor.fromSlice(&x[..], &[batch, seq, heads, dim]),
                &tensor.fromSlice(&table[..], &[seq, pairs, 2]),
                pairing,
            )
            assertClose(&f64s(&y), &want[..], 1e-6)
        }
    }
}
