package tensor

import "gpu"
import { Debug, Display, Formatter, Result as FmtResult } from "fmt"

/// A type a tensor can hold.
///
/// `Storage` is how the value sits in device memory, so kernels read and
/// write `T.Storage`. Every element type today stores as itself.
public trait Element: Copy + Send + Sync + Debug + Display {
    /// How the value is stored in device memory.
    type Storage: gpu.Plain
    /// The runtime tag for this type.
    const DTYPE: DType

    func toStorage(self) -> Self.Storage
    func fromStorage(s: Self.Storage) -> Self
}

/// An element with arithmetic: `+`, `-`, `*`, `/`, `sum`, `max`, `matmul`.
///
/// Kernels compute in `Acc`, the accumulation type: `float32` for the
/// 16-bit floats (one rounding at the end, as PyTorch does on CUDA), the type
/// itself for the rest.
public trait Numeric: Element {
    type Acc: gpu.Plain

    func add(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func sub(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func mul(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func div(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func neg(a: Self.Storage) -> Self.Storage
    func maximum(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func minimum(a: Self.Storage, b: Self.Storage) -> Self.Storage
    func abs(a: Self.Storage) -> Self.Storage
    /// The smallest value: where `max` starts.
    func lowest() -> Self.Storage
    /// The largest value: where `min` starts.
    func highest() -> Self.Storage
    func zero() -> Self.Storage
    func one() -> Self.Storage

    func toAcc(a: Self.Storage) -> Self.Acc
    func fromAcc(a: Self.Acc) -> Self.Storage
    func accZero() -> Self.Acc
    func accAdd(a: Self.Acc, b: Self.Acc) -> Self.Acc
    func accMulAdd(acc: Self.Acc, a: Self.Storage, b: Self.Storage) -> Self.Acc

    /// `a` converted to `U`, as `as` converts it. One exact widening and one
    /// rounding, so every pair of types works without an impl per pair.
    func castTo<U: Numeric>(a: Self.Storage) -> U.Storage
    func ofFloat32(x: float32) -> Self.Storage
    func ofInt32(x: int32) -> Self.Storage
    func ofUint32(x: uint32) -> Self.Storage

    /// For creation on the host (`arange`, `linspace`, `full`): `x`,
    /// rounded (floats) or truncated toward zero (integers).
    func fromFloat64(x: float64) -> Self
    /// For printing and for comparing against goldens.
    func toFloat64(self) -> float64
}

/// A floating-point element: `exp`, `log`, `tanh`, `sigmoid`, `mean`, ...
///
/// Math runs in `float32` (`toFloat32` is exact for every element float)
/// and rounds once to the element type.
public trait Float: Numeric + gpu.Float {
    /// Primitive compile-time tag for constant-folded kernel specialization:
    /// 0 = float16, 1 = bfloat16, 2 = float32.
    const FLOAT_TAG: uint32
    func store32(x: float32) -> Self.Storage
    func load32(s: Self.Storage) -> float32
}

/// The runtime element type.
@derive(Copy, Clone, PartialEq, Eq, Debug)
public enum DType {
    Bool
    Int8; Int16; Int32; Int64
    Uint8; Uint16; Uint32; Uint64
    Float16; Bfloat16; Float32; Float64
}

implement DType {
    /// PyTorch's spelling, which safetensors and DLPack readers also use.
    public func name(self) -> &static string {
        match self {
            DType.Bool => "bool"
            DType.Int8 => "int8"
            DType.Int16 => "int16"
            DType.Int32 => "int32"
            DType.Int64 => "int64"
            DType.Uint8 => "uint8"
            DType.Uint16 => "uint16"
            DType.Uint32 => "uint32"
            DType.Uint64 => "uint64"
            DType.Float16 => "float16"
            DType.Bfloat16 => "bfloat16"
            DType.Float32 => "float32"
            DType.Float64 => "float64"
        }
    }

    /// Bytes per element.
    public func size(self) -> uint {
        match self {
            DType.Bool | DType.Int8 | DType.Uint8 => 1
            DType.Int16 | DType.Uint16 | DType.Float16 | DType.Bfloat16 => 2
            DType.Int32 | DType.Uint32 | DType.Float32 => 4
            DType.Int64 | DType.Uint64 | DType.Float64 => 8
        }
    }

    public func isFloat(self) -> bool {
        match self {
            DType.Float16 | DType.Bfloat16 | DType.Float32 | DType.Float64 => true
            _ => false
        }
    }
}

implement Display for DType {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr(self.name())
    }
}
