package tensor

import { Debug, Display, Formatter, Result as FmtResult } from "fmt"

/// The most axes a tensor has. Eight covers every
/// model in use, and a fixed array keeps `Layout` plain, so it goes to a
/// kernel by value.
public const maxRank: uint = 8

/// A tensor's size along each axis.
@derive(Copy, Clone, PartialEq, Eq)
public struct Shape {
    rank: uint
    dims: [uint; maxRank]
}

implement Shape {
    /// The shape of a scalar: rank 0, one element.
    public func scalar() -> Shape {
        Shape { rank: 0, dims: [1; maxRank] }
    }

    /// A shape from its axis sizes. Panics past `maxRank` axes.
    public func new(dims: &[uint]) -> Shape {
        if dims.len() > maxRank {
            panic("tensor: rank {} is more than the {} axes a tensor can have", dims.len(), maxRank)
        }
        var s = Shape.scalar()
        s.rank = dims.len()
        for i in 0..dims.len() {
            s.dims[i] = dims[i]
        }
        s
    }

    public func rank(&self) -> uint {
        self.rank
    }

    /// The axis sizes.
    public func dims(&self) -> &[uint] {
        &self.dims[..self.rank]
    }

    /// The size of `axis`; negative counts from the end.
    public func dim(&self, axis: int) -> uint {
        self.dims[self.axis(axis)]
    }

    /// The number of elements.
    public func numel(&self) -> uint {
        var n: uint = 1
        for i in 0..self.rank {
            n *= self.dims[i]
        }
        n
    }

    /// `numel`, or `None` if it doesn't fit in a `uint`: for sizes read from
    /// a file.
    func checkedNumel(&self) -> Option<uint> {
        var n: uint = 1
        for i in 0..self.rank {
            n = n.checkedMul(self.dims[i])?
        }
        Some(n)
    }

    /// `axis` as an index; negative counts from the end. Panics when out of
    /// range.
    public func axis(&self, axis: int) -> uint {
        let r = self.rank as int
        let a = if axis < 0 { axis + r } else { axis }
        if a < 0 || a >= r {
            panic("tensor: axis {} is out of range for a tensor of rank {}", axis, r)
        }
        a as uint
    }

    /// The shape two shapes broadcast to, by NumPy's rules: aligned at the
    /// end, each pair of sizes equal or one of them 1.
    public func broadcast(&self, other: &Shape) -> Option<Shape> {
        let rank = if self.rank > other.rank { self.rank } else { other.rank }
        var out = Shape.scalar()
        out.rank = rank
        for i in 0..rank {
            let a = if i < self.rank { self.dims[self.rank - 1 - i] } else { 1 }
            let b = if i < other.rank { other.dims[other.rank - 1 - i] } else { 1 }
            out.dims[rank - 1 - i] = if a == b || b == 1 {
                a
            } else if a == 1 {
                b
            } else {
                return None
            }
        }
        Some(out)
    }
}

implement Debug for Shape {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr("[")?
        for i in 0..self.rank {
            if i > 0 {
                f.writeStr(", ")?
            }
            f.writeStr(format("{}", self.dims[i]).asStr())?
        }
        f.writeStr("]")
    }
}

implement Display for Shape {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        Debug.fmt(self, f)
    }
}

/// Where each element of a tensor is in its buffer: a shape, a stride per axis in elements (0 on a broadcast axis),
/// and an offset. Plain, so a kernel takes it by value.
@derive(Copy, Clone)
public struct Layout {
    shape: Shape
    strides: [int; maxRank]
    offset: uint
    /// Row-major with no gaps from `offset`: element `i` is at `offset + i`.
    /// Kernels branch on it, uniformly, to skip the index arithmetic.
    contiguous: bool
}

implement Layout {
    /// Row-major, from offset 0.
    public func contiguous(shape: Shape) -> Layout {
        var strides = [0 as int; maxRank]
        var s: int = 1
        var i = shape.rank
        while i > 0 {
            i -= 1
            strides[i] = s
            s *= shape.dims[i] as int
        }
        Layout { shape, strides, offset: 0, contiguous: true }
    }

    public func shape(&self) -> &Shape {
        &self.shape
    }

    public func strides(&self) -> &[int] {
        &self.strides[..self.shape.rank]
    }

    public func offset(&self) -> uint {
        self.offset
    }

    public func isContiguous(&self) -> bool {
        self.contiguous
    }

    /// This layout read as `shape`, which this one broadcasts to: new axes
    /// in front, and size-1 axes stretched, get stride 0. Panics if it
    /// doesn't broadcast.
    public func broadcastTo(&self, shape: &Shape) -> Layout {
        if shape.rank < self.shape.rank {
            panic("tensor: can't broadcast shape {} to {}", self.shape, shape)
        }
        var strides = [0 as int; maxRank]
        let lead = shape.rank - self.shape.rank
        for i in 0..self.shape.rank {
            let d = self.shape.dims[i]
            if d == shape.dims[lead + i] {
                strides[lead + i] = if d == 1 { 0 } else { self.strides[i] }
            } else if d != 1 {
                panic("tensor: can't broadcast shape {} to {}", self.shape, shape)
            }
        }
        let same = shape == &self.shape
        Layout { shape: *shape, strides, offset: self.offset, contiguous: same && self.contiguous }
    }

    /// Entries `start ..< start + len` along `axis`. Panics when they don't
    /// fit.
    public func narrow(&self, axis: uint, start: uint, len: uint) -> Layout {
        let d = self.shape.dims[axis]
        if start > d || len > d - start {
            panic("tensor: {} entries from {} don't fit axis {} of shape {}", len, start, axis, self.shape)
        }
        var out = *self
        out.shape.dims[axis] = len
        out.offset = (self.offset as int + (start as int) * self.strides[axis]) as uint
        // Still gapless only when nothing in front of `axis` repeats.
        if len != d {
            for i in 0..axis {
                if self.shape.dims[i] != 1 {
                    out.contiguous = false
                }
            }
        }
        out
    }

    /// The same elements with `axis` moved to the end: how a reduction
    /// over `axis` reads its input as rows.
    public func moveAxisLast(&self, axis: uint) -> Layout {
        let r = self.shape.rank
        if axis + 1 == r {
            return *self
        }
        var out = *self
        var j: uint = 0
        for i in 0..r {
            if i != axis {
                out.shape.dims[j] = self.shape.dims[i]
                out.strides[j] = self.strides[i]
                j += 1
            }
        }
        out.shape.dims[r - 1] = self.shape.dims[axis]
        out.strides[r - 1] = self.strides[axis]
        out.contiguous = false
        out
    }

    /// The buffer index of the `i`th element in row-major order.
    @inline
    public func offsetOf(&self, i: uint) -> uint {
        if self.contiguous {
            return self.offset + i
        }
        var rem = i
        var off = self.offset as int
        var ax = self.shape.rank
        while ax > 0 {
            ax -= 1
            let d = self.shape.dims[ax]
            off += ((rem % d) as int) * self.strides[ax]
            rem = rem / d
        }
        off as uint
    }
}

implement Debug for Layout {
    func fmt(&self, f: &mut Formatter) -> FmtResult {
        f.writeStr(format("Layout {{ shape: {:?}, strides: {:?}, offset: {} }}", self.shape, self.strides(), self.offset).asStr())
    }
}
