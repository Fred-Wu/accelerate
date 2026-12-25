//! A product written as a sum per cell or as repeated updates. In a
//! triangle only one of the two output bounds depends on another counter.
use super::super::{Sequence, cell, statements};
use super::{
    Emitter, Expr, I, I64, InstBuilder, LOWER, MIRROR, Passes, Product, SUB, SYMMETRIC, Stmt,
    TRANSPOSE_X, TRANSPOSE_Y, UPPER, Value,
};
use crate::jit::{DOUBLE, INTEGER, UNBOUND};

pub(in crate::jit) struct Nest<'a> {
    product: Product,
    // Logical output row, output column, reduction index.
    axes: [(usize, &'a Expr); 3],
    order: [usize; 3],
    acc: Option<usize>,
}

fn factor(x: &Expr, a: usize, b: usize, transpose: usize) -> Option<(usize, usize)> {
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
        let (inner, store, init, copies) = match statements(body) {
            [step @ Stmt::For(_, _, inner)] => {
                let [store] = statements(inner) else {
                    return None;
                };
                (step, store, None, &[][..])
            }
            [
                Stmt::Set(acc, at, init),
                step @ Stmt::For(..),
                store,
                rest @ ..,
            ] if at.is_empty() && matches!(self.locals[*acc].kind, UNBOUND | DOUBLE) => {
                let seed = match init {
                    Expr::Literal(seed, DOUBLE) => *seed,
                    Expr::Unary(op, x) if op == "-" => {
                        let Expr::Literal(seed, DOUBLE) = x.as_ref() else {
                            return None;
                        };
                        -*seed
                    }
                    _ => return None,
                };
                (step, store, Some((*acc, seed)), rest)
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
        let product = |term: &Expr| {
            let Expr::Binary(op, l, r) = term else {
                return None;
            };
            if op != "*" {
                return None;
            }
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
        if [x, y].contains(&dst) || [x, y].iter().any(|&id| self.locals[id].kind != DOUBLE) {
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
        let one = |v: Option<&Expr>| v.is_none_or(|x| matches!(x, Expr::Literal(1., _)));
        if !one(pass.0) {
            return None;
        }
        let position = |id| loops.iter().position(|(name, _)| *name == id);
        for (id, bound, other, opposite, upper, lower) in [
            (i, &mut row, j, col.1, UPPER, LOWER),
            (j, &mut col, i, axis(i)?.1, LOWER, UPPER),
        ] {
            // The dependent bound must refer to a live enclosing counter.
            if position(id)? < position(other)?
                && (!one(bound.0) || matches!(bound.1,Expr::Scalar(index) if *index==other))
            {
                return None;
            }
            if !one(bound.0) {
                if !matches!(bound.0, Some(Expr::Scalar(index)) if *index==other) {
                    return None;
                }
                flags |= lower;
            } else if matches!(bound.1,Expr::Scalar(index) if *index==other) {
                bound.1 = opposite;
                flags |= upper;
            }
        }
        if flags & (UPPER | LOWER) == 0 {
            // The general update planner leaves unit-stride inner products
            // to the dot traversal. Large rectangles can pack them here.
            let dot = k == *last && tx != 0 && ty == 0;
            if !copies.is_empty() || (acc.is_none() && x != y && !dot && flags & SYMMETRIC == 0) {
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
        let axes = [(i, row.1), (j, col.1), (k, pass.1)];
        for (_, bound) in axes {
            match bound {
                Expr::Literal(..) => (),
                Expr::Size(_, s) if self.locals[*s].buffer.is_some() => (),
                Expr::Scalar(s) if ![i, j, k].contains(s) && Some(*s) != acc => (),
                _ => return None,
            }
        }
        Some(Nest {
            product: Product {
                dst,
                x,
                y,
                flags: flags | tx | ty,
                seed: init.map(|x| x.1),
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
        } = nest;
        let ordinary = self.b.create_block();
        let fresh = self.b.ins().icmp_imm_s(I::Equal, start, 0);
        self.loop_test(fresh, ordinary);
        let zero = self.b.ins().iconst(I64, 0);
        let mut sizes = [zero; 3];
        // An empty middle loop skips evaluation of the innermost bound,
        // even if the packed traversal would normally visit that axis first.
        for axis in order {
            let n = self.expr(axes[axis].1)?;
            sizes[axis] = self.exact_integer(n)?;
            let positive = self
                .b
                .ins()
                .icmp_imm_s(I::SignedGreaterThan, sizes[axis], 0);
            self.loop_test(positive, ordinary);
        }
        let [n, m, k] = sizes;
        let tri = product.flags & (UPPER | LOWER) != 0;
        if tri || product.flags & SYMMETRIC != 0 {
            let square = self.b.ins().icmp(I::Equal, n, m);
            self.loop_test(square, ordinary);
        }
        let passes = Passes {
            reverse: false,
            id: axes[2].0,
            start: zero,
            end: k,
        };
        let enough = self.packable(product, zero..n, zero..m, passes, false);
        self.loop_test(enough, ordinary);
        self.matrix_span(product.dst, n, m);
        for (id, r, c, flag) in [
            (product.x, n, k, TRANSPOSE_X),
            (product.y, k, m, TRANSPOSE_Y),
        ] {
            if product.flags & flag != 0 {
                self.matrix_span(id, c, r)
            } else {
                self.matrix_span(id, r, c)
            }
        }
        self.packed_update(product, zero..n, zero..m, passes, false, None);
        self.write(product.dst);
        for ((id, _), size) in axes.into_iter().zip(sizes) {
            self.assign_integer(id, size)?;
        }
        if let Some(s) = acc {
            let row = self.b.ins().iadd_imm_s(n, -1);
            let col = self.b.ins().iadd_imm_s(m, -1);
            let ptr = self.matrix_address(product.dst, row, col);
            let v = self.load_element(product.dst, ptr);
            self.assign(s, &[], v)?;
        }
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
