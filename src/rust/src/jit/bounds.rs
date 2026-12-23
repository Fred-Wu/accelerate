//! A proof covers one subscript and one dimension for the current loop.
//! A conditional access can be valid even if the entire range would not
//! fit. In that case select the ordinary checked loop before executing it.
use super::{Emitter, Expr, F, F64, I, I64, InstBuilder, Slot, Stmt, Value};
use crate::{
    DOUBLE, INTEGER,
    syntax::{Sequence, StatArg},
};
use std::mem::offset_of;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Access {
    counter: usize,
    shift: i64,
    vector: usize,
    dimension: usize,
}

#[derive(Clone, Copy)]
pub(super) enum Limits {
    Count(Value),
    Range(Value, Value),
    // A double sequence may skip its specified endpoint. Check the
    // positions it actually visits before using integer addresses.
    Steps {
        from: Value,
        to: Value,
        by: Value,
        len: Value,
    },
}

pub(super) fn literal(expr: &Expr) -> Option<i64> {
    match expr {
        Expr::Literal(n, INTEGER | DOUBLE) if n.abs() <= i32::MAX as f64 && n.fract() == 0.0 => {
            Some(*n as i64)
        }
        _ => None,
    }
}

// Match a single addition/subtraction only. Collapsing several operations
// could mask an intermediate integer overflow.
pub(super) fn split_shift(expr: &Expr) -> (&Expr, i64) {
    if let Expr::Binary(op, a, b) = expr {
        if let Some(n) = literal(b) {
            match op.as_str() {
                "+" => return (a, n),
                "-" => return (a, -n),
                _ => {}
            }
        } else if op == "+"
            && let Some(n) = literal(a)
        {
            return (b, n);
        }
    }
    (expr, 0)
}

pub(super) fn shifted(expr: &Expr) -> Option<(usize, i64)> {
    let (Expr::Scalar(i), shift) = split_shift(expr) else {
        return None;
    };
    Some((*i, shift))
}

impl Emitter<'_, '_> {
    // A read-only linear slice can extend beyond the physical pitch.
    // A matrix subscript still needs an independent check on each axis.
    pub(super) fn matrix_input_span(&mut self, id: usize, rows: Value, cols: Value, flat: bool) {
        if !flat {
            return self.matrix_span(id, rows, cols);
        }
        self.read(id);
        let pitch = self.dim(id, offset_of!(Slot, rows));
        self.guard(pitch);
        let last = self.b.ins().iadd_imm_s(cols, -1);
        let offset = self.b.ins().imul(last, pitch);
        let end = self.b.ins().iadd(offset, rows);
        let len = self.dim(id, offset_of!(Slot, len));
        let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, end, len);
        self.guard(fits);
    }

    pub(super) fn matrix_span(&mut self, id: usize, rows: Value, cols: Value) {
        self.read(id);
        for (count, dim) in [
            (rows, offset_of!(Slot, rows)),
            (cols, offset_of!(Slot, cols)),
        ] {
            let size = self.dim(id, dim);
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, size);
            self.guard(fits);
        }
    }

    pub(super) fn proven_offset(
        &mut self,
        expr: &Expr,
        vector: usize,
        dimension: usize,
    ) -> Option<Value> {
        let (counter, shift) = shifted(expr)?;
        let local = self.locals[counter];
        if !(shift == 0
            && local
                .index
                .is_some_and(|i| i.bound == Some((vector, dimension))))
            && !self.prechecked.contains(&Access {
                counter,
                shift,
                vector,
                dimension,
            })
        {
            return None;
        }
        let i = if let Some(index) = local.index {
            index.one_based
        } else {
            let v = self.b.use_var(local.scalar);
            if local.kind == DOUBLE {
                self.b.ins().fcvt_to_sint_sat(I64, v)
            } else {
                v
            }
        };
        Some(self.b.ins().iadd_imm_s(i, shift - 1))
    }

    pub(super) fn whole_number(&mut self, v: Value) -> (Value, Value) {
        let n = self.b.ins().fcvt_to_sint_sat(I64, v);
        let back = self.b.ins().fcvt_from_sint(F64, n);
        let exact = self.b.ins().fcmp(F::Equal, back, v);
        let magnitude = self.b.ins().iabs(n);
        let small = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedLessThanOrEqual, magnitude, i32::MAX as i64);
        (n, self.b.ins().band(exact, small))
    }

    pub(super) fn within_endpoint(&mut self, last: Value, to: Value, step: Value) -> Value {
        let up = self.b.ins().icmp_imm_s(I::SignedGreaterThan, step, 0);
        let below = self.b.ins().fcmp(F::LessThanOrEqual, last, to);
        let above = self.b.ins().fcmp(F::GreaterThanOrEqual, last, to);
        self.b.ins().select(up, below, above)
    }

    pub(super) fn bounded_loop(
        &mut self,
        counter: usize,
        body: &[Stmt],
        bound: Option<(usize, usize)>,
        limits: Limits,
        emit: impl Fn(&mut Self) -> Option<()>,
    ) -> Option<()> {
        if self.checked_path {
            return emit(self);
        }
        let mark = self.prechecked.len();
        let mut scan = Scan {
            counter,
            bound,
            accesses: &mut self.prechecked,
            optional: false,
        };
        for stmt in body {
            scan.statement(stmt);
        }
        let optional = scan.optional;
        if self.prechecked.len() == mark {
            return emit(self);
        }
        let (low, high, mut fits) = match limits {
            Limits::Count(n) => (self.b.ins().iconst(I64, 1), n, None),
            Limits::Range(a, b) => (self.b.ins().smin(a, b), self.b.ins().smax(a, b), None),
            Limits::Steps { from, to, by, len } => {
                let (a, ok1) = self.whole_number(from);
                let (step, ok3) = self.whole_number(by);
                // A stride may skip the specified endpoint. With whole
                // inputs in R's integer range the visited values are exact.
                let k = self.b.ins().iadd_imm_s(len, -1);
                let delta = self.b.ins().imul(k, step);
                let b = self.b.ins().iadd(a, delta);
                let last = self.b.ins().fcvt_from_sint(F64, b);
                let unclipped = self.within_endpoint(last, to, step);
                let abs = self.b.ins().iabs(b);
                let fits =
                    self.b
                        .ins()
                        .icmp_imm_s(I::UnsignedLessThanOrEqual, abs, i32::MAX as i64);
                let whole = self.b.ins().band(ok1, ok3);
                let ok = self.b.ins().band(fits, unclipped);
                let exact = self.b.ins().band(ok, whole);
                (
                    self.b.ins().smin(a, b),
                    self.b.ins().smax(a, b),
                    Some(exact),
                )
            }
        };
        for pos in mark..self.prechecked.len() {
            let Access {
                vector,
                dimension,
                shift,
                ..
            } = self.prechecked[pos];
            let start = self.b.ins().iadd_imm_s(low, shift);
            let stop = self.b.ins().iadd_imm_s(high, shift);
            let limit = self.dim(vector, dimension);
            let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, start, 0);
            let in_range = self.b.ins().icmp(I::UnsignedLessThanOrEqual, stop, limit);
            let valid = self.b.ins().band(positive, in_range);
            fits = Some(match fits {
                Some(prev) => self.b.ins().band(prev, valid),
                None => valid,
            });
        }
        let fits = fits?;
        if optional || matches!(limits, Limits::Steps { .. }) {
            let fast = self.b.create_block();
            let checked = self.b.create_block();
            let join = self.b.create_block();
            self.b.ins().brif(fits, fast, &[], checked, &[]);
            self.b.switch_to_block(fast);
            emit(self)?;
            self.prechecked.truncate(mark);
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(checked);
            // Avoid exponential duplication of nested loops. This path
            // uses the same sequence values and performs checks on demand.
            self.checked_path = true;
            emit(self)?;
            self.checked_path = false;
            self.b.ins().jump(join, &[]);
            self.b.switch_to_block(join);
        } else {
            self.guard(fits);
            emit(self)?;
            self.prechecked.truncate(mark);
        }
        Some(())
    }
}

struct Scan<'a> {
    counter: usize,
    bound: Option<(usize, usize)>,
    accesses: &'a mut Vec<Access>,
    optional: bool,
}

impl Scan<'_> {
    fn statement(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Block(stmts) => {
                for stmt in stmts {
                    self.statement(stmt);
                }
            }
            Stmt::Set(id, indices, rhs) => {
                self.expression(rhs);
                self.subscripts(*id, indices);
            }
            Stmt::If(condition, yes, no) => {
                self.optional = true;
                self.expression(condition);
                self.statement(yes);
                if let Some(no) = no {
                    self.statement(no);
                }
            }
            Stmt::For(_, sequence, body) => {
                // The outer induction variable can appear in an inner
                // sequence, e.g. for (k in start[j]:stop[j]).
                match sequence {
                    Sequence::Count(n) => self.expression(n),
                    Sequence::Range(from, to) | Sequence::Seq { from, to, .. } => {
                        self.expression(from);
                        self.expression(to);
                        if let Sequence::Seq { by: Some(by), .. } = sequence {
                            self.expression(by);
                        }
                    }
                    Sequence::Elements(_) => {}
                }
                self.statement(body);
            }
            Stmt::While(test, body) => {
                self.optional = true;
                if let Some(test) = test {
                    self.expression(test);
                }
                self.statement(body);
            }
            Stmt::Break | Stmt::Next => self.optional = true,
            Stmt::Output(_) => {}
        }
    }

    fn expression(&mut self, expr: &Expr) {
        match expr {
            Expr::Element(id, indices) => self.subscripts(*id, indices),
            Expr::Unary(_, arg) => self.expression(arg),
            Expr::Binary(op, a, b) => {
                if matches!(op.as_str(), "&&" | "||") {
                    self.optional = true;
                }
                self.expression(a);
                self.expression(b);
            }
            Expr::Call(_, args) | Expr::Helper(_, args) => {
                for arg in args {
                    self.expression(arg);
                }
            }
            Expr::Stat(call) => {
                for arg in &call.args {
                    if let StatArg::Scalar(expr) = arg {
                        self.expression(expr);
                    }
                }
            }
            Expr::Literal(..) | Expr::Scalar(..) | Expr::Size(..) => {}
        }
    }

    fn subscripts(&mut self, vector: usize, indices: &[Expr]) {
        for (pos, index) in indices.iter().enumerate() {
            if let Some((counter, shift)) = shifted(index)
                && counter == self.counter
            {
                let dimension = match (indices.len(), pos) {
                    (1, 0) => offset_of!(Slot, len),
                    (2, 0) => offset_of!(Slot, rows),
                    (2, 1) => offset_of!(Slot, cols),
                    _ => continue,
                };
                let access = Access {
                    counter,
                    shift,
                    vector,
                    dimension,
                };
                if (shift != 0 || self.bound != Some((vector, dimension)))
                    && !self.accesses.contains(&access)
                {
                    self.accesses.push(access);
                }
            } else {
                self.expression(index);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditional_matrix_shifts_keep_separate_bounds() {
        let at = |op: &str| {
            Expr::Binary(
                op.into(),
                Box::new(Expr::Scalar(1)),
                Box::new(Expr::Literal(1., INTEGER)),
            )
        };
        let stmt = Stmt::If(
            Expr::Scalar(2),
            Box::new(Stmt::Set(0, vec![at("-"), at("+")], Expr::Scalar(3))),
            None,
        );
        let mut checks = Vec::new();
        let mut scan = Scan {
            counter: 1,
            bound: Some((0, offset_of!(Slot, rows))),
            accesses: &mut checks,
            optional: false,
        };
        scan.statement(&stmt);
        assert!(scan.optional);
        assert_eq!(
            checks,
            [
                Access {
                    counter: 1,
                    shift: -1,
                    vector: 0,
                    dimension: offset_of!(Slot, rows)
                },
                Access {
                    counter: 1,
                    shift: 1,
                    vector: 0,
                    dimension: offset_of!(Slot, cols)
                },
            ]
        );
    }

    #[test]
    fn repeated_lookups_prove_only_the_index_vector() {
        // y[rows[k]] <- y[rows[k]] + values[k]
        let k = 0;
        let rows = 1;
        let values = 2;
        let y = 3;
        let row = || Expr::Element(rows, vec![Expr::Scalar(k)]);
        let rhs = Expr::Binary(
            "+".into(),
            Box::new(Expr::Element(y, vec![row()])),
            Box::new(Expr::Element(values, vec![Expr::Scalar(k)])),
        );
        let stmt = Stmt::Set(y, vec![row()], rhs);
        let mut checks = Vec::new();
        Scan {
            counter: k,
            bound: None,
            accesses: &mut checks,
            optional: false,
        }
        .statement(&stmt);
        assert_eq!(
            checks,
            [rows, values].map(|vector| Access {
                counter: k,
                shift: 0,
                vector,
                dimension: offset_of!(Slot, len),
            })
        );
    }
}
