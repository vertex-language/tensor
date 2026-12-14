// A two-layer perceptron's forward pass: y = tanh(x W1 + b1) W2 + b2.
// Runs on the Mac's GPU, an NVIDIA GPU, or the CPU (VERTEX_GPU=cpu).
//
//     vertex run ./examples/mlp
package main

import "tensor"
import { Tensor } from "tensor"

func mlp(x: &Tensor<float32>, w1: &Tensor<float32>, b1: &Tensor<float32>, w2: &Tensor<float32>, b2: &Tensor<float32>) -> Tensor<float32> {
    let hidden = (x.matmul(w1) + b1).tanh()
    hidden.matmul(w2) + b2
}

func main() -> tensor.Result<()> {
    let (batch, inputs, hidden, outputs): (uint, uint, uint, uint) = (4, 8, 16, 3)
    // Deterministic weights, small enough to keep tanh out of saturation.
    let x = (tensor.arange<float32>(0.0, (batch * inputs) as float64, 1.0) * 0.37f32 + 0.1f32).sin().reshape(&[batch, inputs])
    let w1 = (tensor.arange<float32>(0.0, (inputs * hidden) as float64, 1.0) * 0.11f32).cos().reshape(&[inputs, hidden]) * 0.4f32
    let b1 = tensor.arange<float32>(0.0, hidden as float64, 1.0) * 0.05f32 - 0.3f32
    let w2 = (tensor.arange<float32>(0.0, (hidden * outputs) as float64, 1.0) * 0.23f32 + 1.0f32).sin().reshape(&[hidden, outputs]) * 0.3f32
    let b2 = tensor.arange<float32>(0.0, outputs as float64, 1.0) * 0.1f32

    let y = mlp(&x, &w1, &b1, &w2, &b2)
    println("{y}")
    println("{:?}", y)
    println("row sums {}", y.sum(-1))
    println("largest {}", y.max(..).itemBlocking()?)
    Ok(())
}
