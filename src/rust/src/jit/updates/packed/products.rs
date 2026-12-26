//! A product written as a sum per cell or as repeated updates. In a
//! triangle only one of the two output bounds depends on another counter.
use super::super::{Sequence, cell, statements};
use super::{
    Emitter, Expr, I, I64, InstBuilder, LOWER, MIRROR, Passes, Product, SUB, SYMMETRIC, Stmt,
    TRANSPOSE_X, TRANSPOSE_Y, UPPER, Value,
};
use crate::jit::{DOUBLE, INTEGER, UNBOUND, bounds::split_shift};

pub(in crate::jit) struct Nest<'a> {
    product: Product,
    // Logical output row, output column, reduction index.
    axes: [(usize, Option<&'a Expr>, &'a Expr); 3],
    order: [usize; 3],
    acc: Option<usize>,
    prefix: &'a [Stmt],
}

pub(super) fn factor(x: &Expr, a: usize, b: usize, transpose: usize) -> Option<(usize, usize)> {
    let Expr::Element(id, at) = x else {
        return None;
    };
    if cell(at, a, b) {
        Some((*id, 0))
    } else if cell(at, b, a) {
        Some((*id, transpose))
    } else {
        None
    }
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn product_nest<'a>(
        &self,
        outer: usize,
        seq: &'a Sequence,
        body: &'a Stmt,
    ) -> Option<Nest<'a>> {
        if self.checked_path
            || self.counts.is_some()
            || self.prefer_indexed()
            || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
        {
            return None;
        }
        let [Stmt::For(mid, middle, body)] = statements(body) else {
            return None;
        };
        let (inner, store, init, copies, prefix) = match statements(body) {
            [prefix @ .., step @ Stmt::For(_, _, inner)] if prefix.len() <= 1 => {
                let [store] = statements(inner) else {
                    return None;
                };
                (step, store, None, &[][..], prefix)
            }
            [
                Stmt::Set(acc, at, init),
                step @ Stmt::For(..),
                store,
                rest @ ..,
            ] if at.is_empty() && matches!(self.locals[*acc].kind, UNBOUND | DOUBLE) => {
                (step, store, Some((*acc, init)), rest, &[][..])
            }
            _ => return None,
        };
        let Stmt::For(last, end, update) = inner else {
            return None;
        };
        let Stmt::Set(dst, at, rhs) = store else {
            return None;
        };
        let [Expr::Scalar(i), Expr::Scalar(j)] = at.as_slice() else {
            return None;
        };
        let (i, j, dst) = (*i, *j, *dst);
        let loops = [(outer, seq), (*mid, middle), (*last, end)];
        let k = loops.iter().find(|(id, _)| *id != i && *id != j)?.0;
        if i == j
            || self.locals[dst].kind != DOUBLE
            || loops
                .iter()
                .any(|(id, _)| init.is_some_and(|(s, _)| s == *id))
        {
            return None;
        }
        // A saved factor can depend only on the two outer counters. Its
        // final assignment can be replayed after proving disjointness.
        let saved = match prefix {
            [] => None,
            [Stmt::Set(t, target, value @ Expr::Element(id, at))]
                if target.is_empty()
                    && ![i, j, k, dst, *id].contains(t)
                    && self.locals[*t].index.is_none()
                    && matches!(self.locals[*t].kind, UNBOUND | DOUBLE)
                    && (cell(at, outer, *mid) || cell(at, *mid, outer)) =>
            {
                Some((*t, value))
            }
            _ => return None,
        };
        // A dot product may start with the old destination cell. The
        // tile then loads that cell once just like a repeated update.
        let seed = match init {
            None => None,
            Some((_, Expr::Element(t, p))) if *t == dst && cell(p, i, j) => None,
            Some((_, Expr::Literal(seed, DOUBLE))) => Some(*seed),
            Some((_, Expr::Unary(op, x))) if op == "-" => {
                let Expr::Literal(seed, DOUBLE) = x.as_ref() else {
                    return None;
                };
                Some(-*seed)
            }
            _ => return None,
        };
        let acc = init.map(|x| x.0);
        let expr = if let Some(s) = acc {
            let [Stmt::Set(t, pos, expr)] = statements(update) else {
                return None;
            };
            if k != *last || s != *t || !pos.is_empty() || !matches!(rhs,Expr::Scalar(r) if *r==s) {
                return None;
            }
            expr
        } else {
            rhs
        };
        let Expr::Binary(op, a, b) = expr else {
            return None;
        };
        let prior = |x: &Expr| match x {
            Expr::Scalar(t) => Some(*t) == acc,
            Expr::Element(t, pos) => acc.is_none() && *t == dst && cell(pos, i, j),
            _ => false,
        };
        let mut used = false;
        let mut input = |x: &'a Expr| {
            if let Some((id, value)) = saved
                && matches!(x, Expr::Scalar(t) if *t == id)
            {
                used = true;
                value
            } else {
                x
            }
        };
        let mut product = |term: &'a Expr| {
            let Expr::Binary(op, l, r) = term else {
                return None;
            };
            if op != "*" {
                return None;
            }
            let (l, r) = (input(l), input(r));
            let factors =
                |l, r| Some((factor(l, i, k, TRANSPOSE_X)?, factor(r, k, j, TRANSPOSE_Y)?));
            factors(l, r).or_else(|| factors(r, l))
        };
        // A second product can share the same packed strips in reverse
        // roles. Preserve both additions in their original evaluation order.
        let mut flags = match op.as_str() {
            "+" => 0,
            "-" => SUB,
            _ => return None,
        };
        let ((x, tx), (y, ty)) = if prior(a) {
            product(b)?
        } else if op == "+" && prior(b) {
            product(a)?
        } else {
            let Expr::Binary(prev, seed, first) = a.as_ref() else {
                return None;
            };
            if prev != op || !prior(seed) {
                return None;
            }
            let terms @ ((x, tx), (y, ty)) = product(first)?;
            let ((u, tu), (v, tv)) = product(b)?;
            if u != y || v != x || (tu == 0) == (ty == 0) || (tv == 0) == (tx == 0) {
                return None;
            }
            flags |= SYMMETRIC;
            terms
        };
        if saved.is_some() && !used || [x, y].iter().any(|&id| self.locals[id].kind != DOUBLE) {
            return None;
        }
        let integral = |x: &Expr| {
            self.integer_expr(x)
                || matches!(x, Expr::Size(..))
                || matches!(x, Expr::Scalar(counter) if [i,j,k].contains(counter))
        };
        let axis = |id| {
            let (_, sequence) = loops.iter().find(|(name, _)| *name == id)?;
            match sequence {
                Sequence::Count(to) => Some((None, to)),
                Sequence::Range(from, to)
                | Sequence::Seq {
                    from, to, by: None, ..
                } => Some((Some(from), to)),
                // An explicit double step can leave the R counter double.
                Sequence::Seq {
                    from,
                    to,
                    by: Some(Expr::Literal(1., INTEGER)),
                    ..
                } if integral(from) && integral(to) => Some((Some(from), to)),
                _ => None,
            }
        };
        let (mut row, mut col) = (axis(i)?, axis(j)?);
        let pass = axis(k)?;
        let position = |id| loops.iter().position(|(name, _)| *name == id);
        for (id, bound, other, opposite, upper, lower) in [
            (i, &mut row, j, col, UPPER, LOWER),
            (j, &mut col, i, axis(i)?, LOWER, UPPER),
        ] {
            // Replace the moving endpoint by the outer extent. Check the
            // fixed endpoints agree at runtime before clipping the tile.
            if position(id)? > position(other)? {
                if matches!(bound.0, Some(Expr::Scalar(s)) if *s == other) {
                    bound.0 = opposite.0;
                    flags |= lower;
                } else if matches!(bound.1, Expr::Scalar(s) if *s == other) {
                    bound.1 = opposite.1;
                    flags |= upper;
                }
            }
        }
        if flags & (UPPER | LOWER) == 0 {
            // The general update planner leaves unit-stride inner products
            // to the dot traversal. Large rectangles can pack them here.
            let dot = k == *last && tx != 0 && ty == 0;
            let window = [row, col, pass]
                .iter()
                .any(|(from, _)| !matches!(from, None | Some(Expr::Literal(1., _))));
            if !copies.is_empty()
                || (acc.is_none() && flags & SYMMETRIC == 0 && (window || (x != y && !dot)))
            {
                return None;
            }
        }
        if !copies.is_empty() {
            let [Stmt::Set(t, pos, value)] = copies else {
                return None;
            };
            if *t != dst
                || !cell(pos, j, i)
                || !(matches!(value,Expr::Scalar(s) if Some(*s)==acc)
                    || matches!(value,Expr::Element(t,p) if *t==dst && cell(p,i,j)))
            {
                return None;
            }
            flags |= MIRROR;
        }
        let axes = [(i, row.0, row.1), (j, col.0, col.1), (k, pass.0, pass.1)];
        for bound in axes
            .iter()
            .flat_map(|&(_, from, to)| from.into_iter().chain([to]))
        {
            let fixed = match split_shift(bound).0 {
                Expr::Literal(..) => true,
                Expr::Size(_, s) => self.locals[*s].buffer.is_some(),
                Expr::Scalar(s) => {
                    ![i, j, k].contains(s)
                        && Some(*s) != acc
                        && saved.is_none_or(|(id, _)| id != *s)
                }
                _ => false,
            };
            if !fixed {
                return None;
            }
        }
        Some(Nest {
            product: Product {
                dst,
                x,
                y,
                flags: flags | tx | ty,
                seed,
            },
            axes,
            order: loops.map(|(id, _)| {
                if id == i {
                    0
                } else if id == j {
                    1
                } else {
                    2
                }
            }),
            acc,
            prefix,
        })
    }

    pub(in crate::jit) fn run_product(
        &mut self,
        nest: Nest,
        start: Value,
        fallback: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let Nest {
            product,
            axes,
            order,
            acc,
            prefix,
        } = nest;
        let ordinary = self.b.create_block();
        let fresh = self.b.ins().icmp_imm_s(I::Equal, start, 0);
        self.loop_test(fresh, ordinary);
        let zero = self.b.ins().iconst(I64, 0);
        let mut starts = [zero; 3];
        let mut ends = [zero; 3];
        // Visit bounds in R order. An empty or descending interval keeps
        // the original traversal, including any unevaluated inner bounds.
        for axis in order {
            let (_, from, to) = axes[axis];
            if let Some(from) = from {
                let value = self.expr(from)?;
                let first = self.exact_integer(value)?;
                let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, first, 0);
                self.loop_test(positive, ordinary);
                starts[axis] = self.b.ins().iadd_imm_s(first, -1);
            }
            let value = self.expr(to)?;
            ends[axis] = self.exact_integer(value)?;
            let forward = self
                .b
                .ins()
                .icmp(I::SignedGreaterThan, ends[axis], starts[axis]);
            self.loop_test(forward, ordinary);
        }
        let [top, left, begin] = starts;
        let [bottom, right, end] = ends;
        let tri = product.flags & (UPPER | LOWER) != 0;
        if tri || product.flags & SYMMETRIC != 0 {
            for (a, b) in [(top, left), (bottom, right)] {
                let square = self.b.ins().icmp(I::Equal, a, b);
                self.loop_test(square, ordinary);
            }
        }
        let passes = Passes {
            reverse: false,
            id: axes[2].0,
            start: begin,
            end,
        };
        let enough = self.packable(product, top..bottom, left..right, passes, false);
        self.loop_test(enough, ordinary);
        self.matrix_span(product.dst, bottom, right);
        for (id, mut rows, mut cols, flag) in [
            (product.x, top..bottom, begin..end, TRANSPOSE_X),
            (product.y, begin..end, left..right, TRANSPOSE_Y),
        ] {
            if product.flags & flag != 0 {
                std::mem::swap(&mut rows, &mut cols);
            }
            self.matrix_span(id, rows.end, cols.end);
            if id == product.dst {
                self.disjoint_input([top..bottom, left..right], [rows, cols], ordinary);
            }
        }
        self.packed_update(product, top..bottom, left..right, passes, false, None);
        self.write(product.dst);
        for ((id, _, _), size) in axes.into_iter().zip(ends) {
            self.assign_integer(id, size)?;
        }
        self.block(prefix, None)?;
        if let Some(s) = acc {
            let row = self.b.ins().iadd_imm_s(bottom, -1);
            let col = self.b.ins().iadd_imm_s(right, -1);
            let ptr = self.matrix_address(product.dst, row, col);
            let v = self.load_element(product.dst, ptr);
            self.assign(s, &[], v)?;
        }
        let n = self.b.ins().isub(bottom, top);
        let m = self.b.ins().isub(right, left);
        let k = self.b.ins().isub(end, begin);
        let cells = if tri {
            let next = self.b.ins().iadd_imm_s(n, 1);
            let twice = self.b.ins().imul(n, next);
            self.b.ins().ushr_imm_s(twice, 1)
        } else {
            self.b.ins().imul(n, m)
        };
        let mut work = self.b.ins().imul(cells, k);
        if product.flags & SYMMETRIC != 0 {
            work = self.b.ins().iadd(work, work);
        }
        self.add_count(self.simd_elements, work);
        self.update_fallback(ordinary, fallback)
    }
}
