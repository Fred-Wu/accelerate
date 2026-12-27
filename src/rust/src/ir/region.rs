//! Loop versioning across independent destination columns. Resolve stable
//! scalar branches against the current invocation and prove the complete
//! address ranges before scheduling any stores. The original Cranelift
//! loop runs the suffix, including the last definition of every live local.
pub(crate) mod contraction;
pub(crate) mod sweep;

use super::MatrixInput;
use crate::Slot;
use crate::ir::{Effects, Expr, Op, Sequence, Stmt, cell, cost::prepared, shifted, statements};
use crate::syntax::Program;
use crate::{DOUBLE, FILLS, INDEX, VECTOR, WRITE};

#[derive(Clone, Copy)]
struct Domain<'a> {
    slots: &'a [Slot],
    effects: Effects,
    j: usize,
    dst: usize,
    cols: usize,
    rows: usize,
    fuse: bool,
    roles: &'a [u8],
    selected: bool,
}

fn scalar(x: &Expr, id: usize) -> bool {
    matches!(x, Expr::Scalar(s) if *s == id)
}

fn unequal(test: &Expr, value: i64) -> Option<&Expr> {
    let Expr::Binary(Op::Ne, a, b) = test else {
        return None;
    };
    if super::literal(b) == Some(value) {
        Some(a)
    } else if super::literal(a) == Some(value) {
        Some(b)
    } else {
        None
    }
}

fn element(x: &Expr, id: usize, i: usize, j: usize) -> bool {
    matches!(x, Expr::Element(s, at) if *s == id && cell(at,i,j))
}

fn stable(slots: &[Slot], effects: Effects, x: &Expr) -> Option<f64> {
    let value = |x| stable(slots, effects, x);
    Some(match x {
        Expr::Literal(n, _) => *n,
        Expr::Scalar(s) if !effects.writes(*s) && slots[*s].kind != crate::UNBOUND => {
            slots[*s].scalar
        }
        Expr::Unary(Op::Not, x) => f64::from(value(x)? == 0.),
        Expr::Unary(Op::Sub, x) if x.double_literal().is_some() => -value(x)?,
        Expr::Binary(op, a, b) => {
            let a = value(a)?;
            f64::from(match op {
                Op::AndThen => a != 0. && value(b)? != 0.,
                Op::OrElse => a != 0. || value(b)? != 0.,
                Op::Eq => a == value(b)?,
                Op::Ne => a != value(b)?,
                Op::Lt => a < value(b)?,
                Op::Gt => a > value(b)?,
                Op::Le => a <= value(b)?,
                Op::Ge => a >= value(b)?,
                _ => return None,
            })
        }
        _ => return None,
    })
}

impl Domain<'_> {
    fn select(&mut self, stmt: &Stmt) -> Option<Vec<Stmt>> {
        let mut out = Vec::new();
        for stmt in statements(stmt) {
            match stmt {
                Stmt::Block(_) => out.extend(self.select(stmt)?),
                Stmt::If(test, yes, no) => {
                    if let Some(v) = stable(self.slots, self.effects, test) {
                        self.selected = true;
                        if v != 0. {
                            out.extend(self.select(yes)?);
                        } else if let Some(other) = no {
                            out.extend(self.select(other)?);
                        }
                    } else if no.is_none() {
                        out.push(Stmt::If(
                            test.clone(),
                            Box::new(Stmt::Block(self.select(yes)?)),
                            None,
                        ));
                    } else {
                        return None;
                    }
                }
                Stmt::For(i, seq, inner) => out.push(Stmt::For(
                    *i,
                    seq.clone(),
                    Box::new(Stmt::Block(self.select(inner)?)),
                )),
                Stmt::Set(s, ..) if self.roles[*s] & INDEX == 0 => out.push(stmt.clone()),
                _ => return None,
            }
        }
        Some(out)
    }

    fn number(&self, x: &Expr) -> Option<f64> {
        match x {
            Expr::Scalar(s) if !self.effects.writes(*s) && self.slots[*s].kind == DOUBLE => {
                Some(self.slots[*s].scalar)
            }
            _ => x.double_literal(),
        }
    }

    fn size(&self, x: &Expr) -> Option<usize> {
        if !self.effects.invariant(x) {
            return None;
        }
        prepared(x, self.slots)?.try_into().ok()
    }

    fn integer(&self, x: &Expr) -> bool {
        match x {
            Expr::Size(..) | Expr::Literal(_, crate::INTEGER) => true,
            Expr::Scalar(s) => self.slots[*s].kind == crate::INTEGER,
            _ => false,
        }
    }

    fn extent(&self, seq: &Sequence) -> Option<(usize, bool)> {
        let (a, b) = seq.bounds()?;
        let (a, b) = (self.size(a)?, self.size(b)?);
        (a.min(b) == 1 && seq.unit_step(a > b, a == b, |x| self.integer(x)))
            .then_some((a.max(b), a > b))
    }

    fn matrix(&self, id: usize, rows: usize, cols: usize, trans: bool) -> Option<MatrixInput> {
        let s = self.slots[id];
        let (m, n) = if trans { (cols, rows) } else { (rows, cols) };
        if s.matrix == 0
            || s.data.is_null()
            || m > s.rows as usize
            || n > s.cols as usize
            || (id != self.dst && self.effects.writes(id))
        {
            return None;
        }
        Some(MatrixInput {
            slot: id,
            transposed: trans,
        })
    }

    fn input(&self, x: &Expr, [i, j]: [usize; 2], [m, n]: [usize; 2]) -> Option<MatrixInput> {
        let input = MatrixInput::read(x, i, j)?;
        if input.slot == self.dst {
            return None;
        }
        self.matrix(input.slot, m, n, input.transposed)
    }

    fn narrow(&self, m: MatrixInput) -> bool {
        self.slots[m.slot].kind != DOUBLE
    }
}

pub(crate) struct Plan {
    pub outer: usize,
    pub columns: usize,
    pub reverse_columns: Option<usize>,
    pub schedule: Schedule,
    // For a row- or pass-outer nest, peel the final outer iteration
    // before handing the disjoint columns to the scheduler.
    pub completed: Option<usize>,
}

pub(crate) enum Schedule {
    Product(Box<contraction::Product>),
    Sweep(sweep::Sweep),
    Columns(sweep::Columns),
}

// Compute structural facts once per compiled kernel. No array addresses
// or branch outcomes survive the invocation that supplied them.
pub(crate) struct Candidate {
    dst: usize,
    effects: Effects,
}

impl Candidate {
    pub(crate) fn inspect(program: &Program) -> Option<Self> {
        let Stmt::For(_, _, body) = &program.body else {
            return None;
        };
        if !Effects::default().after(body).nested {
            return None;
        }
        let mut outputs = program
            .roles
            .iter()
            .enumerate()
            .filter(|(_, r)| **r & (VECTOR | WRITE) == VECTOR | WRITE);
        let (dst, role) = outputs.next()?;
        if outputs.next().is_some() || role & FILLS != 0 {
            return None;
        }
        Some(Self {
            dst,
            effects: Effects::default().after(&program.body),
        })
    }
    pub(crate) fn plan(&self, program: &Program, slots: &[Slot], fuse: bool) -> Option<Plan> {
        let Stmt::For(j, seq, body) = &program.body else {
            return None;
        };
        let dst = self.dst;
        let z = slots[dst];
        if z.kind != DOUBLE
            || z.matrix == 0
            || z.cols < 8
            || i64::from(z.rows) < super::cost::MIN_PRODUCT_AXIS
        {
            return None;
        }
        let effects = self.effects;
        let mut d = Domain {
            slots,
            roles: &program.roles,
            selected: false,
            effects,
            j: *j,
            dst,
            cols: z.cols as usize,
            rows: z.rows as usize,
            fuse,
        };
        let (cols, rev) = d.extent(seq)?;
        if cols < 8 {
            return None;
        }
        let body = d.select(body)?;
        // Counter reuse in disjoint loops is fine. A binding doubling as
        // an ordinary local can introduce a dependence across columns.
        if program
            .roles
            .iter()
            .enumerate()
            .any(|(i, r)| r & INDEX != 0 && slots[i].start != 0)
        {
            return None;
        }
        if let Some(plan) = contraction::rectangle(&d, seq, &body) {
            return Some(plan);
        }
        if cols > d.cols {
            return None;
        }
        d.cols = cols;
        if let Some(schedule) = sweep::columns(&d, &body, rev) {
            return Some(Plan {
                outer: *j,
                columns: d.rows,
                reverse_columns: None,
                schedule,
                completed: None,
            });
        }
        let schedule = contraction::plan(&d, &body).or_else(|| sweep::plan(&d, &body))?;
        Some(Plan {
            outer: *j,
            columns: cols,
            reverse_columns: rev.then_some(cols),
            schedule,
            completed: None,
        })
    }
}

impl Schedule {
    pub(crate) fn work(&self) -> usize {
        match self {
            Self::Product(p) => p.rows.saturating_mul(p.depth).saturating_mul(p.count),
            Self::Sweep(p) => p.rows * p.rows / 2,
            Self::Columns(p) => p.pivots * p.pivots / 2,
        }
    }
}
