//! A primitive is resolved once, when its R binding is recorded.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Abs,
    Not,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Xor,
    AndThen,
    OrElse,
    Min,
    Max,
    Finite,
    Infinite,
    IsNa,
    IsNan,
}

impl Op {
    pub(crate) fn parse(symbol: &str) -> Option<Self> {
        Some(match symbol {
            "+" => Self::Add,
            "-" => Self::Sub,
            "*" => Self::Mul,
            "/" => Self::Div,
            "abs" => Self::Abs,
            "!" => Self::Not,
            "==" => Self::Eq,
            "!=" => Self::Ne,
            "<" => Self::Lt,
            "<=" => Self::Le,
            ">" => Self::Gt,
            ">=" => Self::Ge,
            "&" => Self::And,
            "|" => Self::Or,
            "xor" => Self::Xor,
            "&&" => Self::AndThen,
            "||" => Self::OrElse,
            "min" => Self::Min,
            "max" => Self::Max,
            "is.finite" => Self::Finite,
            "is.infinite" => Self::Infinite,
            "is.na" => Self::IsNa,
            "is.nan" => Self::IsNan,
            _ => return None,
        })
    }
    pub(crate) fn cost(self) -> usize {
        if self == Self::Div { 4 } else { 1 }
    }
    pub(crate) fn arithmetic(self) -> bool {
        matches!(self, Self::Add | Self::Sub | Self::Mul | Self::Div)
    }
    pub(crate) fn lazy(self) -> bool {
        matches!(self, Self::AndThen | Self::OrElse)
    }
    pub(crate) fn predicate(self) -> bool {
        matches!(
            self,
            Self::IsNa | Self::IsNan | Self::Finite | Self::Infinite
        )
    }
    // These operations can discard a NaN. Check inputs before using them.
    pub(crate) fn tests_values(self) -> bool {
        matches!(
            self,
            Op::Min
                | Op::Max
                | Op::Eq
                | Op::Ne
                | Op::Lt
                | Op::Le
                | Op::Gt
                | Op::Ge
                | Op::And
                | Op::Or
                | Op::Xor
        )
    }

    // Result type of a primitive once native numerical arguments have
    // been established. The emitter still checks every intermediate value.
    pub(crate) fn result(self, left: i32, right: i32) -> i32 {
        use crate::{DOUBLE, INTEGER, LOGICAL};
        match self {
            Op::Add | Op::Sub | Op::Mul | Op::Abs | Op::Min | Op::Max => {
                left.max(right).max(INTEGER)
            }
            Op::Div => DOUBLE,
            _ => LOGICAL,
        }
    }
}

// The two inputs can trade places when scheduling a matrix traversal.
// Keep their meaning independent of the physical load order.
#[derive(Clone, Copy)]
pub(crate) struct Binary {
    pub op: Op,
    pub reversed: bool,
}

impl Binary {
    pub fn new(op: Op) -> Self {
        Self {
            op,
            reversed: false,
        }
    }

    pub fn swapped(self) -> Self {
        Self {
            reversed: !self.reversed,
            ..self
        }
    }

    // Only these updates may be split into independent partial sums.
    pub fn additive(self) -> Option<bool> {
        match self.op {
            Op::Add => Some(false),
            Op::Sub if !self.reversed => Some(true),
            _ => None,
        }
    }
}
