//! Transpose a strip of independent right-hand sides into SIMD lanes.
//! The pivot loop stays in R order. Its inner traversal can scatter to
//! other rows, gather a reduction, or do both with the same coefficient.
use super::*;
use crate::ir::{literal, reduction::BinaryUpdate, same_index};

pub(crate) enum Value {
    Copy(usize),
    Number(f64),
    Column(MatrixInput),
    Diagonal(MatrixInput),
    Binary(Op, usize, usize),
    Fused {
        product: [usize; 2],
        addend: usize,
        negative_product: bool,
        negative_addend: bool,
    },
}

struct Builder<'a> {
    d: &'a Domain<'a>,
    pivot: usize,
    values: Vec<Value>,
    registers: [Option<usize>; 64],
}

impl Builder<'_> {
    fn expr(&mut self, x: &Expr) -> Option<usize> {
        let d = self.d;
        let k = self.pivot;
        let value = match x {
            Expr::Scalar(s) if self.registers[*s].is_some() => return self.registers[*s],
            Expr::Element(s, at) if cell(at, k, d.j) => {
                if *s == d.dst {
                    return self.registers[*s];
                }
                let m = d.matrix(*s, d.rows, d.cols, false)?;
                if d.narrow(m) {
                    return None;
                }
                Value::Column(m)
            }
            Expr::Element(s, at) if *s != d.dst && cell(at, k, k) => {
                let m = d.matrix(*s, d.rows, d.rows, false)?;
                if d.narrow(m) {
                    return None;
                }
                Value::Diagonal(m)
            }
            // Match the common emitter's right-product preference. A
            // register read already crossed an R assignment and rounded.
            Expr::Binary(op @ (Op::Add | Op::Sub), a, b)
                if d.fuse && (crate::ir::multiply(a) || crate::ir::multiply(b)) =>
            {
                let right = crate::ir::multiply(b);
                let (product, addend) = if right { (b, a) } else { (a, b) };
                let Expr::Binary(Op::Mul, x, y) = &**product else {
                    return None;
                };
                Value::Fused {
                    product: [self.expr(x)?, self.expr(y)?],
                    addend: self.expr(addend)?,
                    negative_product: right && *op == Op::Sub,
                    negative_addend: !right && *op == Op::Sub,
                }
            }
            Expr::Binary(op, a, b) if op.arithmetic() => {
                Value::Binary(*op, self.expr(a)?, self.expr(b)?)
            }
            _ => Value::Number(d.number(x)?),
        };
        self.values.push(value);
        Some(self.values.len())
    }

    fn assignments(&mut self, body: &[Stmt]) -> Option<()> {
        for stmt in body {
            let Stmt::Set(id, at, x) = stmt else {
                return None;
            };
            if !at.is_empty() && (*id != self.d.dst || !cell(at, self.pivot, self.d.j)) {
                return None;
            }
            let value = self.expr(x)?;
            let reg = if self.registers.contains(&Some(value)) {
                self.values.push(Value::Copy(value));
                self.values.len()
            } else {
                value
            };
            self.registers[*id] = Some(reg);
        }
        Some(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Scatter {
    pub(crate) factor: usize,
    pub(crate) subtract: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct Gather {
    pub(crate) sum: usize,
    pub(crate) rhs: Option<MatrixInput>,
    pub(crate) subtract: bool,
}

pub(crate) struct Sweep {
    pub(crate) dst: MatrixInput,
    pub(crate) rows: usize,
    pub(crate) reverse: bool,
    pub(crate) before: bool,
    pub(crate) scale: Option<f64>,
    pub(crate) guard: bool,
    pub(crate) coefficients: MatrixInput,
    pub(crate) setup: Vec<Value>,
    pub(crate) split: usize,
    pub(crate) output: usize,
    pub(crate) scatter: Option<Scatter>,
    pub(crate) gather: Option<Gather>,
    pub(crate) fuse: bool,
}

pub(super) fn edge<'a>(
    d: &Domain,
    k: usize,
    body: &'a [Stmt],
    stmt: &'a Stmt,
) -> Option<(usize, bool, &'a [Stmt])> {
    let (guard, stmt) = if let Stmt::If(test, yes, None) = stmt {
        let [s] = statements(yes) else { return None };
        (Some(test), s)
    } else {
        (None, stmt)
    };
    let Stmt::For(i, seq, inner) = stmt else {
        return None;
    };
    if *i == k || *i == d.j {
        return None;
    }
    let (lo, hi) = seq.bounds()?;
    let def = |x: &'a Expr| {
        body.iter()
            .rev()
            .find_map(|s| match s {
                Stmt::Set(t, at, v) if at.is_empty() && scalar(x, *t) => Some(v),
                _ => None,
            })
            .unwrap_or(x)
    };
    let (a, b) = (def(lo), def(hi));
    let before = if d.size(a) == Some(1) && shifted(b) == Some((k, -1)) {
        true
    } else if shifted(a) == Some((k, 1)) && d.size(b) == Some(d.rows) {
        false
    } else {
        return None;
    };
    if !d.unit_step(seq, false) {
        return None;
    }
    match guard {
        None if before && matches!(seq, Sequence::Count(_)) => (),
        // A pre-test skips the empty edge. A trailing repeat test
        // would execute its body at least once, even on that edge.
        None if d.counted_axes & !d.post_tested & (1 << i) != 0 => (),
        Some(Expr::Binary(Op::Le, x, y)) if same_index(x, lo) && same_index(y, hi) => (),
        Some(Expr::Binary(Op::Lt, x, y))
            if !before && scalar(x, k) && d.size(y) == Some(d.rows) => {}
        Some(Expr::Binary(Op::Gt, x, y)) if before && scalar(x, k) && literal(y) == Some(1) => (),
        _ => return None,
    }
    Some((*i, before, statements(inner)))
}

fn bound(d: &Domain, k: usize, s: &Stmt) -> bool {
    matches!(s,Stmt::Set(_,at,v) if at.is_empty() && (d.size(v)==Some(1) || d.size(v)==Some(d.rows)
        || matches!(shifted(v),Some((p,1 | -1)) if p==k)))
}

pub(super) fn plan(d: &Domain, body: &[Stmt]) -> Option<Schedule> {
    let [prefix @ .., Stmt::For(k, seq, block)] = body else {
        return None;
    };
    let k = *k;
    let (rows, reverse) = d.extent(seq)?;
    if rows != d.rows || k == d.j {
        return None;
    }
    let dst = d.matrix(d.dst, rows, d.cols, false)?;
    let scale = match prefix {
        [] => None,
        [Stmt::For(i, seq, body)] if *i != d.j && d.extent(seq)? == (rows, false) => {
            let [Stmt::Set(z, at, Expr::Binary(Op::Mul, a, b))] = statements(body) else {
                return None;
            };
            if *z != d.dst || !cell(at, *i, d.j) {
                return None;
            }
            let alpha = other_factor(a, b, |v| element(v, d.dst, *i, d.j))?;
            Some(d.number(alpha)?)
        }
        _ => return None,
    };
    let statements = statements(block);
    let (guard, defs, body) = match statements {
        [defs @ .., Stmt::If(test, inner, None)]
            if unequal(test, 0).is_some_and(|x| element(x, d.dst, k, d.j))
                && defs.iter().all(|s| bound(d, k, s)) =>
        {
            (true, defs, crate::ir::statements(inner))
        }
        _ => (false, &[][..], statements),
    };
    let pos = body.iter().position(|s| !matches!(s, Stmt::Set(..)))?;
    let mut setup = defs.to_vec();
    setup.extend_from_slice(&body[..pos]);
    let (i, before, steps) = edge(d, k, &setup, &body[pos])?;
    let mut builder = Builder {
        d,
        pivot: k,
        registers: [None; 64],
        values: Vec::new(),
    };
    builder.registers[d.dst] = Some(0);
    for s in &setup {
        let is_endpoint = matches!((&body[pos],s),
            (Stmt::If(Expr::Binary(Op::Le,lo,hi),_,_), Stmt::Set(id,..)) if scalar(lo,*id)||scalar(hi,*id));
        if is_endpoint && bound(d, k, s) {
            if let Stmt::Set(id, ..) = s {
                builder.registers[*id] = None;
            }
        } else {
            builder.assignments(std::slice::from_ref(s))?
        }
    }
    let split = builder.values.len();
    let mut scatter = None;
    let mut gather = None;
    let mut matrix = None;
    let mut coeff = None;
    for s in steps {
        let Stmt::Set(t, at, rhs) = s else {
            return None;
        };
        let BinaryUpdate {
            update,
            combine: Op::Mul,
            factors: [x, y],
        } = BinaryUpdate::read(rhs, *t, at)?
        else {
            return None;
        };
        if !matches!(update, Op::Add | Op::Sub) {
            return None;
        }
        let subtract = update == Op::Sub;
        let (a, other) = if matches!(x,Expr::Element(_,idx) if cell(idx,i,k)||cell(idx,k,i)) {
            (x, y)
        } else {
            (y, x)
        };
        let m = d.input(a, [i, k], [rows, rows])?;
        if matrix.replace(a).is_some_and(|prior| !same_index(prior, a)) {
            return None;
        }
        coeff = Some(m);
        if *t == d.dst && cell(at, i, d.j) && scatter.is_none() {
            let factor = match other {
                Expr::Scalar(s) => builder.registers[*s]?,
                x if element(x, d.dst, k, d.j) => builder.registers[d.dst]?,
                _ => return None,
            };
            scatter = Some(Scatter { factor, subtract });
        } else if at.is_empty() && gather.is_none() {
            let Expr::Element(src, at) = other else {
                return None;
            };
            if !cell(at, i, d.j) {
                return None;
            }
            let rhs = if *src == d.dst {
                None
            } else {
                Some(d.matrix(*src, rows, d.cols, false)?)
            };
            if d.narrow(m) && rhs.is_some_and(|x| d.narrow(x)) {
                return None;
            }
            let sum = builder.registers[*t]?;
            // A reduction needs its own register even when its initial
            // value was another temporary or the original pivot.
            if sum == 0
                || builder
                    .registers
                    .iter()
                    .filter(|r| **r == Some(sum))
                    .count()
                    != 1
            {
                return None;
            }
            gather = Some(Gather { sum, rhs, subtract });
        } else {
            return None;
        }
    }
    if let (Some(s), Some(g)) = (scatter, gather)
        && (g.rhs.is_none() || g.sum == s.factor)
    {
        return None;
    }
    // Only a bare band update can use the existing planner.
    if !guard
        && gather.is_none()
        && prefix.is_empty()
        && setup.is_empty()
        && pos + 1 == body.len()
        && !d.selected
    {
        return None;
    }
    builder.assignments(&body[pos + 1..])?;
    let sweep = Sweep {
        dst,
        rows,
        reverse,
        before,
        scale,
        guard,
        coefficients: coeff?,
        setup: builder.values,
        split,
        output: builder.registers[d.dst]?,
        scatter,
        gather,
        fuse: d.fuse,
    };
    Some(Schedule::Sweep(sweep))
}

// With the pivot outermost, the independent axis is the contiguous row.
// The pre- and post-scaling steps stay on their own side of the traversal.
#[derive(Clone, Copy)]
pub(crate) enum Scale {
    Constant(f64),
    Diagonal(f64, MatrixInput, Op),
}
pub(crate) struct ScaleStep {
    pub factor: Scale,
    pub conditional: bool,
}
pub(crate) struct Columns {
    pub dst: MatrixInput,
    pub coefficients: MatrixInput,
    pub scale: Option<f64>,
    pub start: Vec<ScaleStep>,
    pub finish: Vec<ScaleStep>,
    pub reverse: bool,
    pub before: bool,
    pub scatter: bool,
    pub subtract: bool,
    pub pivots: usize,
    pub fuse: bool,
}

fn scales(d: &Domain, mut body: &[Stmt], row: usize) -> Option<Vec<ScaleStep>> {
    let mut steps = Vec::new();
    while !body.is_empty() {
        let mut local = None;
        let mut factor = None;
        while let [Stmt::Set(t, at, x), rest @ ..] = body {
            if !at.is_empty() || local.is_some_and(|s| s != *t) {
                return None;
            }
            factor = Some(if let Some(n) = d.number(x) {
                Scale::Constant(n)
            } else {
                let Expr::Binary(op, a, b) = x else {
                    return None;
                };
                let (a, b) = if matches!(op, Op::Mul | Op::Add) && matches!(&**a, Expr::Element(..))
                {
                    (b, a)
                } else {
                    (a, b)
                };
                let n = match (local, factor) {
                    (Some(id), Some(Scale::Constant(value))) if scalar(a, id) => value,
                    _ => d.number(a)?,
                };
                let Expr::Element(m, idx) = &**b else {
                    return None;
                };
                if *m == d.dst || !cell(idx, d.j, d.j) || !op.arithmetic() {
                    return None;
                }
                Scale::Diagonal(n, d.matrix(*m, d.cols, d.cols, false)?, *op)
            });
            local = Some(*t);
            body = rest;
        }
        let (first, rest) = body.split_first()?;
        let conditional = matches!(first, Stmt::If(..));
        let first = if let Stmt::If(test, yes, None) = first {
            if !scalar(unequal(test, 1)?, local?) {
                return None;
            }
            crate::ir::single(yes)
        } else {
            first
        };
        let Stmt::For(i, seq, inner) = first else {
            return None;
        };
        let Stmt::Set(z, at, Expr::Binary(Op::Mul, a, b)) = crate::ir::single(inner) else {
            return None;
        };
        if *i != row || d.extent(seq)? != (d.rows, false) || *z != d.dst || !cell(at, row, d.j) {
            return None;
        }
        let a = other_factor(a, b, |v| element(v, *z, row, d.j))?;
        let factor = match local {
            Some(s) if scalar(a, s) => factor?,
            None => Scale::Constant(d.number(a)?),
            _ => return None,
        };
        steps.push(ScaleStep {
            factor,
            conditional,
        });
        body = rest;
    }
    Some(steps)
}

pub(super) fn columns(d: &Domain, body: &[Stmt], reverse: bool) -> Option<Schedule> {
    let j = d.j;
    let edge_domain = Domain { rows: d.cols, ..*d };
    // Identify the coefficient loop by its guarded update. seq_len
    // and pre-tested loops can skip the empty edge on their own.
    let (pos, (lo, hi)) = body.iter().enumerate().find_map(|(pos, s)| {
        let stmt = match s {
            Stmt::If(_, yes, None) => crate::ir::single(yes),
            _ => s,
        };
        match stmt {
            Stmt::For(_, seq, inner) if matches!(crate::ir::single(inner), Stmt::If(..)) => {
                Some((pos, seq.bounds()?))
            }
            _ => None,
        }
    })?;
    // A scale of exactly one can have the same value as a lower
    // endpoint. Classify definitions by use, never by value alone.
    let defs = body
        .iter()
        .take_while(|s| {
            matches!(s,Stmt::Set(id,..) if scalar(lo,*id) || scalar(hi,*id))
                && bound(&edge_domain, j, s)
        })
        .count();
    let (bounds, rest) = body.split_at(defs);
    let pos = pos - defs;
    if bounds
        .iter()
        .any(|s| matches!(s,Stmt::Set(t,..) if Effects::inspect(rest).writes(*t)))
    {
        return None;
    }
    let (k, before, inner) = edge(&edge_domain, j, bounds, &rest[pos])?;
    let [Stmt::If(test, yes, None)] = inner else {
        return None;
    };
    let coeff = unequal(test, 0)?;
    let coefficients = d.input(coeff, [k, j], [d.cols, d.cols])?;
    let [saved @ .., Stmt::For(i, seq, store)] = statements(yes) else {
        return None;
    };
    if *i == k || *i == j || d.extent(seq)? != (d.rows, false) {
        return None;
    }
    let Stmt::Set(z, at, rhs) = crate::ir::single(store) else {
        return None;
    };
    let scatter = cell(at, *i, k);
    if *z != d.dst || !(scatter || cell(at, *i, j)) {
        return None;
    }
    let BinaryUpdate {
        update,
        combine: Op::Mul,
        factors: [x, y],
    } = BinaryUpdate::read(rhs, *z, at)?
    else {
        return None;
    };
    if !matches!(update, Op::Add | Op::Sub) {
        return None;
    }
    let x = other_factor(x, y, |v| element(v, *z, *i, if scatter { j } else { k }))?;
    let factor = match saved {
        [] => x,
        [Stmt::Set(s, idx, value)] if idx.is_empty() && scalar(x, *s) => value,
        _ => return None,
    };
    let scale = match factor {
        v if same_index(v, coeff) => None,
        Expr::Binary(Op::Mul, a, b) => {
            let alpha = other_factor(a, b, |v| same_index(v, coeff))?;
            Some(d.number(alpha)?)
        }
        _ => return None,
    };
    // A plain gather already streams contiguous rows through the
    // generated loop. Copying the destination into strips costs more
    // on small matrices unless there are scaling passes to combine.
    if !scatter
        && scale.is_none()
        && rest.len() == 1
        && d.rows.saturating_mul(d.cols) < crate::ir::cost::MIN_PRODUCT_CELLS as usize
    {
        return None;
    }
    Some(Schedule::Columns(Columns {
        dst: d.matrix(*z, d.rows, d.cols, false)?,
        coefficients,
        scale,
        start: scales(d, &rest[..pos], *i)?,
        finish: scales(d, &rest[pos + 1..], *i)?,
        reverse,
        before,
        scatter,
        subtract: update == Op::Sub,
        pivots: d.cols,
        fuse: d.fuse,
    }))
}
