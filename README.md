# tensor

N-dimensional arrays for [Vertex](https://github.com/vertex-language/vertex), on any `gpu.Device`: Metal, CUDA, or the CPU. The design is [`proposed_tensor.md`](https://github.com/vertex-language/todo/blob/main/proposed_tensor.md).

```vertex
import "tensor"
import { Tensor } from "tensor"

func main() -> tensor.Result<()> {
    let x: Tensor<float32> = tensor.fromSlice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    let w = tensor.ones<float32>(&[3, 2])
    let b = tensor.fromSlice(&[0.5f32, -0.5], &[2])

    let y = &x.matmul(&w) + &b                    // [2, 2], broadcasting b
    println("{y}")
    // tensor([[6.5, 5.5],
    //         [15.5, 14.5]], dtype=float32, device=Apple M1 (Metal))
    println("{}", y.sum(..).itemBlocking()?)       // 42
    Ok(())
}
```

`vertex run` runs this on the Mac's GPU, an NVIDIA GPU, or the CPU. Nothing names a backend: tensors go on `gpu.Device.default()`, so `VERTEX_GPU=cpu` moves a whole program to the CPU, and `tensor.on(&dev)` picks another device.

## What's here: phase T0

| | |
| --- | --- |
| Element types | `float32`, `float16`, `bfloat16`, `int32`, `uint32` (`Element`, `Numeric`, `Float`; `DType` at run time) |
| Creation | `zeros`, `ones`, `full`, `arange`, `linspace`, `eye`, `fromSlice`; `tensor.on(&dev)` for another device |
| Reading | `toVecBlocking`, `itemBlocking`; `{}` prints NumPy-style values, `{:?}` type, shape and device without waiting |
| Arithmetic | `+ - * /` between tensors with NumPy broadcasting, with a scalar on either side, and unary `-`; `maximum`, `minimum`, `clamp`, `abs` |
| Math | `exp`, `log`, `sqrt`, `rsqrt`, `tanh`, `sigmoid`, `sin`, `cos`, `pow`, `powScalar` |
| Reductions | `sum`, `max`, `min`, `mean` over `..` (every axis) or one axis, or `tensor.keep(...)` to keep it as size 1. 16-bit floats accumulate in `float32`; integers wrap |
| Linear algebra | `matmul` over the last two axes, broadcasting the batch axes |
| Layout | `reshape`, `broadcastTo`, `contiguous`, `clone`, `to(&dev)` |

Each op is one generic `kernel func` (`kernels.vs`), instantiated for the element types a program uses. Inputs are read through a `Layout`, so broadcasting copies nothing.

Phase T0's limits, all planned (see the proposal's §13):

- Each op waits for its kernel (`launchBlocking`), and a device error in an op panics. Phase T2 makes ops asynchronous, with errors deferred to the next read.
- Tensors are contiguous; strided views (`TensorView`, `slice`, `permute`, `transpose`) are phase T1, as are `bool`, comparisons, `int64` and `float64`.
- `matmul` and the reductions are simple, correct kernels; phase T2 tiles `matmul` and gives reductions a group per row.

## Tests

```bash
vertex test                     # on this machine's GPU
VERTEX_GPU=cpu vertex test      # on the CPU fallback
vertex test --gpu-check         # with the race checker
```

`tests/tensor_tests.vs` checks each op, and checks a two-layer MLP against `tests/goldens.vs`: `float32` to 1e-5, `float16` to 1e-2. `etc/gen_goldens.py` writes the goldens, with NumPy when it's installed and plain Python `float64` otherwise (the numbers are the same). `etc/gen_elements.py` writes `elements.vs`.

## Examples

```bash
vertex run ./examples/basic     # creation, broadcasting, math, reductions
vertex run ./examples/mlp       # a two-layer perceptron's forward pass
```
