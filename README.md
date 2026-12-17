# tensor

N-dimensional arrays for [Vertex](https://github.com/vertex-language/vertex), running on any `gpu.Device` — Metal, CUDA, or the CPU fallback.

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `tensor` to your module:

```bash
vertex add tensor
```

## Usage

```vertex
import "tensor"
import { Tensor } from "tensor"

func main() -> tensor.Result<()> {
    let x: Tensor<float32> = tensor.fromSlice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    let w = tensor.ones<float32>(&[3, 2])
    let b = tensor.fromSlice(&[0.5f32, -0.5], &[2])

    let y = &x.matmul(&w) + &b                    // [2, 2], broadcasting b
    println("{y}")
    println("{}", y.sum(..).itemBlocking()?)       // 42
    Ok(())
}
```

Or add `tensor` manually in `vs.mod`:

```pkl
deps {
    tensor = "*"
}
```

### Selecting a Device

Tensors allocate on `gpu.Device.default()` automatically — set `VERTEX_GPU=cpu` to run on the CPU fallback, or target a specific device with `tensor.on(&dev)` and `.to(&dev)`:

```vertex
import "gpu"
import "tensor"

func onDevice(dev: &gpu.Device) -> tensor.Result<()> {
    let a = tensor.on(dev).zeros<float16>(&[4, 4])
    let b = tensor.on(dev).eye<float16>(4)
    let c = &a + &b
    println("{c:?}")
    Ok(())
}
```

### Operations

| Area | Available APIs |
| --- | --- |
| Element types | `float32`, `float16`, `bfloat16`, `int32`, `uint32` (`Element`, `Numeric`, `Float`; runtime `DType`) |
| Creation | `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `fromSlice`, `tensor.on(&dev)` |
| Loading | `tryUpload`, `tryZeros` (an `Err` when memory runs out), `Tensor.fromBuffer`, `buffer()` |
| Reading | `toVecBlocking`, `itemBlocking`; `{}` prints values, `{:?}` prints dtype, shape, and device; `tensor.finishBlocking()` waits without reading |
| Arithmetic | `+`, `-`, `*`, `/` with broadcasting and scalars, unary `-`, `maximum`, `minimum`, `clamp`, `abs` |
| Math | `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `sin`, `cos`, `pow`, `powScalar` |
| Reductions | `sum`, `max`, `min`, `mean` over `..` or an axis (with `tensor.keep(...)` to keep size 1) |
| Linear algebra | `matmul` over the last two axes with batched broadcasting; `tensor.linear(&x, &w)`, which is `x @ wᵀ` |
| Transformers | `sdpa` (attention), `rope` (rotary positions), `rmsNorm`, each one kernel |
| Layout | `reshape`, `broadcastTo`, `contiguous`, `clone`, `to(&dev)` |
| Conversion | `cast<U>()` between any two element types |
| Indexing | `take(&ids)` for rows, `writeAt(axis, start, &src)` in place |
| Your own ops | `tensor.unary<T, Op>`, `tensor.binary<T, Op>` |

### Defining Your Own Ops

An op is a type with an `apply`. It compiles into one GPU kernel, however much it does:

```vertex
import "tensor"
import { Tensor, UnaryOp } from "tensor"

public struct SiluOp {}

implement<T: tensor.Float> UnaryOp<T> for SiluOp {
    func apply(a: T.Storage) -> T.Storage {
        let x = T.load32(a)
        T.store32(x / (1.0 + (-x).exp()))
    }
}

func silu(x: &Tensor<float32>) -> Tensor<float32> {
    tensor.unary<float32, SiluOp>(x)
}
```

### When Work Happens

Operations send their kernel to the GPU and return without waiting for it. The GPU runs them in order, and the program waits when it reads a tensor. To time something, call `tensor.finishBlocking()` before and after it.

A kernel that fails, such as `take` with an id past the last row, is reported later: as an `Err` from the next read or `finishBlocking()`, or as a panic in the next operation. On the CPU fallback, the operation itself waits, and panics.

### Running Out of Memory

Operators panic on a device error. `tryUpload` and `tryZeros` return an `Err` instead, for allocations that may not fit, such as model weights. Up to 256 MB of memory from dropped results is kept for later ones. On the CPU fallback, running out of memory still ends the program.

## Examples

```bash
vertex run ./examples/basic     # creation, broadcasting, math, reductions
vertex run ./examples/mlp       # a two-layer perceptron forward pass
```

## Testing

```bash
vertex test                     # run on the default GPU
VERTEX_GPU=cpu vertex test      # run on the CPU fallback
vertex test --gpu-check         # run with the GPU race checker
```
