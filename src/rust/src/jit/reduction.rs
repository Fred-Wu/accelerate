//! Ordered reductions over contiguous double inputs. Two adjacent rows can
//! share loads and products, but their contributions must enter the running
//! total in order. With independent columns each lane owns a whole result.
mod tiles;

use super::{
    DOUBLE, Emitter, Expr, F, F64, I, I64, InstBuilder, MEM, Number, Slot, Stmt, UNBOUND, Value,
    simd,
};
use crate::syntax::Sequence;
use cranelift_codegen::ir::types::F64X2;
use std::mem::offset_of;

#[derive(Clone, Copy)]
struct Input {
    id: usize,
    column: Option<usize>,
}

struct Group<'a> {
    column: usize,
    row: usize,
    rows: &'a Sequence,
    seed: f64,
    output: Input,
}

pub(super) struct Reduction<'a> {
    acc: usize,
    product: bool,
    x: Input,
    y: Option<Input>,
    group: Option<Group<'a>>,
}

impl Emitter<'_, '_> {
    // A column may vary with the group counter or be fixed by an enclosing
    // loop. Each output is written exactly once and cannot feed a later sum.
    fn reduction_input(
        &self,
        id: usize,
        at: &[Expr],
        row: usize,
        group: Option<usize>,
        outer: Option<usize>,
    ) -> Option<Input> {
        if self.locals[id].kind != DOUBLE || self.locals[id].buffer.is_none() {
            return None;
        }
        let column = match at {
            [Expr::Scalar(i)] if *i == row => None,
            [Expr::Scalar(i), Expr::Scalar(j)] if *i == row => {
                if Some(*j) != group && Some(*j) != outer && self.locals[*j].index.is_none() {
                    return None;
                }
                Some(*j)
            }
            _ => return None,
        };
        Some(Input { id, column })
    }

    // The tile planner can inspect a nested reduction before emitting its
    // enclosing loop. In that case the outer index has no live value yet.
    pub(super) fn reduction<'a>(
        &self,
        id: usize,
        body: &'a Stmt,
        outer: Option<usize>,
    ) -> Option<Reduction<'a>> {
        if self.counts.is_some() || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        let (row, update, group) = match body {
            Stmt::Block(stmts) if stmts.len() == 3 => {
                let [
                    Stmt::Set(s, at, Expr::Literal(seed, DOUBLE)),
                    Stmt::For(i, rows @ Sequence::Count(limit), inner),
                    Stmt::Set(dst, indices, Expr::Scalar(result)),
                ] = stmts.as_slice()
                else {
                    return None;
                };
                // Hoist the row count only if it is unchanged across columns.
                let fixed = match limit {
                    Expr::Literal(..) | Expr::Size(..) => true,
                    Expr::Scalar(n) => n != s && *n != id && n != i,
                    _ => false,
                };
                if !at.is_empty() || s != result || !fixed {
                    return None;
                }
                let output = self.reduction_input(*dst, indices, id, None, outer)?;
                let group = Group {
                    column: id,
                    row: *i,
                    rows,
                    seed: *seed,
                    output,
                };
                (*i, inner.as_ref(), Some((*s, group)))
            }
            _ => (id, body, None),
        };
        let update = match update {
            Stmt::Block(stmts) if stmts.len() == 1 => &stmts[0],
            _ => update,
        };
        let Stmt::Set(acc, at, Expr::Binary(op, left, term)) = update else {
            return None;
        };
        if !at.is_empty()
            || !matches!(left.as_ref(), Expr::Scalar(s) if s == acc)
            || !matches!(op.as_str(), "+" | "*")
        {
            return None;
        }
        let group = match group {
            Some((s, g)) if s == *acc && matches!(self.locals[s].kind, DOUBLE | UNBOUND) => Some(g),
            None if self.locals[*acc].kind == DOUBLE
                || (outer.is_some() && self.locals[*acc].kind == UNBOUND) =>
            {
                None
            }
            _ => return None,
        };
        let column = group.as_ref().map(|g| g.column);
        let input = |expr: &Expr| {
            let Expr::Element(src, at) = expr else {
                return None;
            };
            if group.as_ref().is_some_and(|g| g.output.id == *src) {
                return None;
            }
            self.reduction_input(*src, at, row, column, outer)
        };
        let (x, y) = match term.as_ref() {
            Expr::Binary(op, x, y) if op == "*" => (input(x)?, Some(input(y)?)),
            Expr::Call(target, args) => {
                let x = input(simd::square(target, args)?)?;
                (x, Some(x))
            }
            x => (input(x)?, None),
        };
        if column.is_some() && x.column != column && !y.is_some_and(|y| y.column == column) {
            return None;
        }
        Some(Reduction {
            acc: *acc,
            product: op == "*",
            x,
            y,
            group,
        })
    }

    // Check the complete span before any packed load or store. Dimensions
    // are invocation data and may change on every use of the same kernel.
    fn reduction_base(
        &mut self,
        input: Input,
        n: Value,
        group: Option<(usize, Value, Value)>,
    ) -> Option<(Value, Option<Value>)> {
        let Input { id, column } = input;
        self.read(id);
        let dim = if column.is_some() {
            offset_of!(Slot, rows)
        } else {
            offset_of!(Slot, len)
        };
        let rows = self.dim(id, dim);
        let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, rows);
        self.guard(fits);
        let Some(j) = column else {
            return Some((self.locals[id].buffer?.0, None));
        };
        let (col, stride) = if let Some((k, first, count)) = group
            && j == k
        {
            let cols = self.dim(id, offset_of!(Slot, cols));
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, cols);
            self.guard(fits);
            (first, Some(self.b.ins().imul_imm_s(rows, 8)))
        } else {
            (
                self.subscript(&Expr::Scalar(j), id, offset_of!(Slot, cols))?,
                None,
            )
        };
        let start = self.b.ins().imul(col, rows);
        Some((self.element_address(id, start), stride))
    }

    fn combine(&mut self, acc: Value, term: Value, product: bool) -> Value {
        if product {
            self.b.ins().fmul(acc, term)
        } else {
            self.b.ins().fadd(acc, term)
        }
    }

    pub(super) fn reduction_prefix(
        &mut self,
        plan: Reduction,
        start: Value,
        len: Value,
    ) -> Option<Value> {
        let count = self.b.ins().isub(len, start);
        let width = if plan.group.is_some() { 4 } else { 2 };
        let packed = self.b.ins().band_imm_s(count, -width);
        let limit = self.b.ins().iadd(start, packed);
        let elements = if let Some(group) = &plan.group {
            let rows = self.sequence_len(group.rows)?;
            self.reduce_columns(&plan, group, rows, start, limit)?;
            self.b.ins().imul(rows, packed)
        } else {
            self.reduce_pairs(&plan, start, limit)?;
            packed
        };
        self.count_simd(elements);
        Some(limit)
    }

    // A single reduction can vectorise the term, never the fold.
    fn reduce_pairs(&mut self, plan: &Reduction, start: Value, limit: Value) -> Option<()> {
        let acc = plan.acc;
        self.read(acc);
        let (a, _) = self.reduction_base(plan.x, limit, None)?;
        let b = match plan.y {
            Some(y) => Some(self.reduction_base(y, limit, None)?.0),
            None => None,
        };
        let pos = self.counter(start);
        let (top, end) = self.start_loop();
        let i = self.b.use_var(pos);
        let more = self.b.ins().icmp(I::UnsignedLessThan, i, limit);
        self.loop_test(more, end);
        let offset = self.b.ins().imul_imm_s(i, 8);
        let mut load = |base| {
            let addr = self.b.ins().iadd(base, offset);
            self.b.ins().load(F64X2, MEM, addr, 0)
        };
        let mut term = load(a);
        if let Some(b) = b {
            let rhs = load(b);
            term = self.b.ins().fmul(term, rhs);
        }
        let scalar = self.locals[acc].scalar;
        let mut value = self.b.use_var(scalar);
        for lane in 0..2 {
            let item = self.b.ins().extractlane(term, lane);
            value = self.combine(value, item, plan.product);
        }
        self.b.def_var(scalar, value);
        let next = self.b.ins().iadd_imm_s(i, 2);
        self.b.def_var(pos, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(end);
        // Addition and multiplication propagate every NaN to the result.
        let value = self.b.use_var(scalar);
        let result = self.checked(value, DOUBLE);
        self.assign(acc, &[], result)?;
        Some(())
    }

    fn reduce_columns(
        &mut self,
        plan: &Reduction,
        group: &Group,
        rows: Value,
        start: Value,
        limit: Value,
    ) -> Option<()> {
        let (out, _) = self.reduction_base(group.output, limit, None)?;
        let position = self.counter(start);
        let (top, end) = self.start_loop();
        let k = self.b.use_var(position);
        let more = self.b.ins().icmp(I::UnsignedLessThan, k, limit);
        self.loop_test(more, end);

        // Two independent vector accumulators. Compute column addresses
        // once per group, sharing the row load for a fixed input column.
        let mut bases = |input| {
            let (base, stride) =
                self.reduction_base(input, rows, Some((group.column, k, limit)))?;
            let mut cols = [base; 4];
            if let Some(step) = stride {
                for i in 1..4 {
                    cols[i] = self.b.ins().iadd(cols[i - 1], step);
                }
            }
            Some(cols)
        };
        let a = bases(plan.x)?;
        let b = match plan.y {
            Some(y) => Some(bases(y)?),
            None => None,
        };
        let initial = self.b.ins().f64const(group.seed);
        let initial = self.b.ins().splat(F64X2, initial);
        let sums = [(); 2].map(|_| {
            let var = self.b.declare_var(F64X2);
            self.b.def_var(var, initial);
            var
        });
        let zero = self.b.ins().iconst(I64, 0);
        let row = self.counter(zero);
        let inner = self.loop_header();
        let i = self.b.use_var(row);
        let offset = self.b.ins().imul_imm_s(i, 8);
        for (pair, sum) in sums.into_iter().enumerate() {
            let mut load = |cols: [Value; 4]| {
                let lo = self.b.ins().iadd(cols[2 * pair], offset);
                let lo = self.b.ins().load(F64, MEM, lo, 0);
                if cols[0] == cols[1] {
                    return self.b.ins().splat(F64X2, lo);
                }
                let both = self.b.ins().scalar_to_vector(F64X2, lo);
                let hi = self.b.ins().iadd(cols[2 * pair + 1], offset);
                let hi = self.b.ins().load(F64, MEM, hi, 0);
                self.b.ins().insertlane(both, hi, 1)
            };
            let mut term = load(a);
            if let Some(b) = b {
                let rhs = load(b);
                term = self.b.ins().fmul(term, rhs);
            }
            let value = self.b.use_var(sum);
            let updated = self.combine(value, term, plan.product);
            self.b.def_var(sum, updated);
        }
        let next = self.b.ins().iadd_imm_s(i, 1);
        self.b.def_var(row, next);
        let more = self.b.ins().icmp(I::UnsignedLessThan, next, rows);
        let done = self.b.create_block();
        self.b.ins().brif(more, inner, &[], done, &[]);
        self.b.switch_to_block(done);
        let bytes = self.b.ins().imul_imm_s(k, 8);
        let address = self.b.ins().iadd(out, bytes);
        for (pair, sum) in sums.into_iter().enumerate() {
            let value = self.b.use_var(sum);
            let valid = self.b.ins().fcmp(F::Equal, value, value);
            let ok = self.b.ins().vall_true(valid);
            self.guard(ok);
            self.b.ins().store(MEM, value, address, (pair * 16) as i32);
        }
        self.write(group.output.id);
        // These bindings are visible to R even when there is no scalar tail.
        let last = self.b.use_var(sums[1]);
        let last = self.b.ins().extractlane(last, 1);
        self.assign(plan.acc, &[], Number(last, DOUBLE))?;
        self.assign_integer(group.row, rows)?;
        let next = self.b.ins().iadd_imm_s(k, 4);
        self.b.def_var(position, next);
        self.b.ins().jump(top, &[]);
        self.b.switch_to_block(end);
        Some(())
    }
}
