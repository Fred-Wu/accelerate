//! Shape rules for loop-free R functions. Lengths belong to an invocation.
//! Only the way each input is read changes the generated instructions.
mod infer;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Scalar,
    Vector(i32),
    Matrix { rows: i32, cols: i32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Scalar,
    Linear,
    Recycle,
    // Reuse this earlier parameter's value for the current position.
    Shared(u8),
    Dimensions,
}

pub struct Layout {
    pub inputs: Vec<Access>,
    pub output: Shape,
}

impl Shape {
    pub fn len(self) -> i32 {
        match self {
            Self::Scalar => 1,
            Self::Vector(n) => n,
            Self::Matrix { rows, cols } => rows * cols,
        }
    }

    // Base arithmetic, comparisons and element-wise logic use R's flat
    // recycling order. Matrix dimensions must conform independently of size.
    fn combine(self, other: Self) -> Option<Self> {
        use Shape::*;
        match (self, other) {
            (Scalar, shape) | (shape, Scalar) => Some(shape),
            (a, b) if a == b => Some(a),
            (Matrix { .. }, Matrix { .. }) => None,
            (m @ Matrix { .. }, Vector(n)) | (Vector(n), m @ Matrix { .. }) => {
                (n > 0 && m.len() >= n && m.len() % n == 0).then_some(m)
            }
            (Vector(a), Vector(b)) => {
                let (short, long) = (a.min(b), a.max(b));
                (short > 0 && long % short == 0).then_some(Vector(long))
            }
        }
    }

    fn access(self, used: bool, output: Shape) -> Option<Access> {
        let n = self.len();
        Some(match self {
            Self::Scalar => Access::Scalar,
            _ if !used => Access::Dimensions,
            _ if n == output.len() => Access::Linear,
            _ if n > 0 && output.len() > n && output.len() % n == 0 => Access::Recycle,
            _ => return None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Access, Shape::*};

    #[test]
    fn arithmetic_checks_each_dimension_and_recycling_boundary() {
        let m = Matrix { rows: 2, cols: 3 };
        assert_eq!(m.combine(Scalar), Some(m));
        assert_eq!(Vector(2).combine(m), Some(m));
        assert_eq!(m.combine(Vector(6)), Some(m));
        assert_eq!(m.combine(Matrix { rows: 3, cols: 2 }), None);
        assert_eq!(m.combine(Vector(4)), None);
        assert_eq!(m.combine(Vector(12)), None);
        assert_eq!(Vector(3).combine(Vector(2)), None);
        assert_eq!(Vector(2).access(true, m), Some(Access::Recycle));
        assert_eq!(Vector(6).access(true, m), Some(Access::Linear));
        assert_eq!(m.access(false, Scalar), Some(Access::Dimensions));
    }

    #[test]
    fn dimensions_survive_empty_and_single_element_results() {
        for m in [Matrix { rows: 0, cols: 3 }, Matrix { rows: 1, cols: 1 }] {
            assert_eq!(m.combine(Scalar), Some(m));
            assert_eq!(m.access(true, m), Some(Access::Linear));
        }
        assert_eq!(Vector(0).access(true, Vector(2)), None);
        assert_eq!(Vector(0).combine(Vector(2)), None);
    }
}
