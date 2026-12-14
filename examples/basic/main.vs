// Creation, broadcasting arithmetic, math, reductions and matmul.
//
//     vertex run ./examples/basic
package main

import "tensor"
import { Tensor } from "tensor"

func main() -> tensor.Result<()> {
    let x: Tensor<float32> = tensor.fromSlice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])
    let w = tensor.ones<float32>(&[3, 2])
    let b = tensor.fromSlice(&[0.5f32, -0.5], &[2])
    let y = &x.matmul(&w) + &b
    println("{y}")
    println("{:?}", y)
    println("{}", x.sum(..).itemBlocking()?)
    println("{}", x.sum(-1))
    println("{}", x.max(0))
    println("{}", (&x * 0.5f32).exp())
    println("{}", 1.0f32 / &x)
    println("{}", x.mean(-1))
    Ok(())
}
