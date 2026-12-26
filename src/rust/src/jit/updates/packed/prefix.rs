//! Block triangular dot products whose earlier results feed later rows.
//! Completed rows supply a rectangular product. Only the new diagonal
//! block has a dependence between columns.
use super::super::{Items, Sequence, cell, statements, triangle::same_bound};
use super::{
    ALL_COLUMNS, BAND_COLUMNS, Band, Emitter, Expr, HOST, I, I64, InstBuilder, LOWER, Passes,
    Product, SUB, Stmt, TRANSPOSE_X, TRANSPOSE_Y, UPPER, Value,
};
use crate::jit::{
    DOUBLE, INTEGER, UNBOUND,
    arithmetic::accumulator_term,
    bounds::{literal, shifted},
    dependence::Effects,
    variable,
};

pub(in crate::jit) struct Prefix<'a> {
    product: Product,
    scale: Band,
    j: usize,
    k: usize,
    i: usize,
    reverse: bool,
    rows: Option<&'a Expr>,
    seed: &'a Stmt,
    terms: &'a Sequence,
    update: &'a Stmt,
    store: &'a Stmt,
    tail: &'a [Stmt],
}

fn bounds(seq: &Sequence) -> Option<(&Expr, &Expr)> {
    const ONE: Expr = Expr::Literal(1., crate::INTEGER);
    match seq {
        Sequence::Count(n) => Some((&ONE, n)),
        Sequence::Range(a, b) | Sequence::Seq { from: a, to: b, .. } => Some((a, b)),
        _ => None,
    }
}

// A double step can change the storage type of the final counter. An
// inner endpoint may depend on an outer counter still unbound at planning.
fn unit_step(seq: &Sequence, reverse: bool, integer: impl Fn(&Expr) -> bool) -> bool {
    let Sequence::Seq {
        from,
        to,
        by: Some(step),
        ..
    } = seq
    else {
        return true;
    };
    let step = match step {
        Expr::Unary(op, x) if op == "-" && reverse => x.as_ref(),
        x if !reverse => x,
        _ => return false,
    };
    matches!(step, Expr::Literal(1., INTEGER)) && integer(from) && integer(to)
}

// The diagonal expression stays in generated code. It can only depend on
// the current sum. An early exit must roll back all speculative columns.
fn local_value(x: &Expr, s: usize) -> bool {
    match x {
        Expr::Literal(..) => true,
        Expr::Scalar(id) => *id == s,
        Expr::Unary(_, x) => local_value(x, s),
        Expr::Binary(_, a, b) => local_value(a, s) && local_value(b, s),
        Expr::Call(f, args) => f.reorderable && args.iter().all(|x| local_value(x, s)),
        _ => false,
    }
}

fn exit(stmt: &Stmt, s: usize) -> bool {
    matches!(stmt, Stmt::If(test, yes, None)
        if local_value(test, s) && matches!(statements(yes), [Stmt::Break]))
}

fn reduction<'a>(
    stmt: &'a Stmt,
    k: usize,
    first: &Expr,
) -> Option<(usize, &'a Sequence, &'a Stmt, bool)> {
    let (step, guard) = if let Stmt::If(Expr::Binary(op, a, b), yes, None) = stmt {
        if !matches!(&**a, Expr::Scalar(id) if *id == k) {
            return None;
        }
        let [step] = statements(yes) else {
            return None;
        };
        (step, Some((op.as_str(), b.as_ref())))
    } else {
        (stmt, None)
    };
    let Stmt::For(i, seq, update) = step else {
        return None;
    };
    let (start, last) = bounds(seq)?;
    let reverse = shifted(last) == Some((k, 1));
    if reverse {
        if !same_bound(first, start) || !matches!(guard, Some(("<", n)) if same_bound(n, first)) {
            return None;
        }
    } else if literal(start) != Some(1)
        || shifted(last) != Some((k, -1))
        || !match guard {
            Some((">", n)) => literal(n) == Some(1),
            // At pivot one a count is empty, but 1:0 visits two indices.
            None => seq.can_be_empty(),
            _ => false,
        }
    {
        return None;
    }
    Some((*i, seq, update, reverse))
}

impl Emitter<'_, '_> {
    // Match a seeded sum over the previously solved entries in a
    // column (or row), followed by an optional diagonal scaling.
    pub(in crate::jit) fn dot_prefix<'a>(
        &self,
        j: usize,
        seq: &Sequence,
        body: &'a Stmt,
    ) -> Option<Prefix<'a>> {
        if self.checked_path
            || self.counts.is_some()
            || self.split_range
            || self.prefer_indexed()
            || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
        {
            return None;
        }
        let [Stmt::For(k, rows, inner), tail @ ..] = statements(body) else {
            return None;
        };
        let [
            seed @ Stmt::Set(s, out, Expr::Element(dst, at)),
            fold,
            store,
        ] = statements(inner)
        else {
            return None;
        };
        let (k, s, dst) = (*k, *s, *dst);
        let (first, last) = bounds(rows)?;
        let (i, terms, update, reverse) = reduction(fold, k, first)?;
        let expanding = matches!(last, Expr::Scalar(id) if *id == j);
        let integer = |x: &Expr| self.integer_expr(x) || matches!(x, Expr::Size(..));
        if !unit_step(rows, reverse, |x| {
            integer(x) || matches!(x, Expr::Scalar(id) if *id == j)
        }) || !unit_step(terms, reverse, |x| {
            integer(x)
                || matches!(x, Expr::Binary(_, a, b) if matches!(&**a, Expr::Scalar(id) if *id == k) && integer(b))
        }) {
            return None;
        }
        let [Stmt::Set(t, pos, rhs)] = statements(update) else {
            return None;
        };
        let transpose = cell(at, j, k);
        let output = |at: &[Expr], row| {
            if transpose {
                cell(at, j, row)
            } else {
                cell(at, row, j)
            }
        };
        if !out.is_empty()
            || !pos.is_empty()
            || *t != s
            || !output(at, k)
            || i == k
            || [i, k].contains(&j)
            || [i, j, k].contains(&s)
            || !matches!(self.locals[s].kind, UNBOUND | DOUBLE)
            || self.locals[dst].kind != DOUBLE
        {
            return None;
        }
        let (op, Expr::Binary(mul, a, b)) = accumulator_term(rhs, s)? else {
            return None;
        };
        if op == "*" || mul != "*" {
            return None;
        }
        let factors = |a: &Expr, b: &Expr| {
            let Expr::Element(id, at) = b else {
                return None;
            };
            if *id != dst || !output(at, i) {
                return None;
            }
            super::products::factor(a, k, i, TRANSPOSE_X)
        };
        let (x, mut flags) = factors(a, b).or_else(|| factors(b, a))?;
        if self.locals[x].kind != DOUBLE {
            return None;
        }
        if transpose {
            flags |= TRANSPOSE_Y;
        }
        if op == "-" {
            flags |= SUB;
        }
        let (left, _) = bounds(seq)?;
        let effects = Effects::inspect(statements(body)).with_counter(j);
        let fixed = |bound: &Expr| match bound {
            Expr::Size(_, id) => self.locals[*id].buffer.is_some(),
            Expr::Literal(..) | Expr::Scalar(_) => effects.invariant(bound),
            _ => false,
        };
        let (origin, limit) = if reverse {
            (last, first)
        } else {
            (first, last)
        };
        let before = if reverse { ">" } else { "<" };
        let mut normal = store;
        if expanding {
            if !same_bound(first, left) || !fixed(first) {
                return None;
            }
            if let Stmt::If(Expr::Binary(op, a, b), yes, Some(no)) = store {
                let (Expr::Scalar(a), Expr::Scalar(b)) = (&**a, &**b) else {
                    return None;
                };
                // The inner counter approaches the outer one from a
                // known side. The opposite inclusive test means equality.
                let (lo, hi) = if reverse { (j, k) } else { (k, j) };
                let (regular, diagonal) = match (op.as_str(), *a, *b) {
                    ("<" | "!=", x, y) | (">" | "!=", y, x) if (x, y) == (lo, hi) => (yes, no),
                    (">=" | "==", x, y) | ("<=" | "==", y, x) if (x, y) == (lo, hi) => (no, yes),
                    _ => return None,
                };
                let [save] = statements(regular) else {
                    return None;
                };
                normal = save;
                let (diag, guards) = statements(diagonal).split_last()?;
                let Stmt::Set(id, at, rhs) = diag else {
                    return None;
                };
                if *id != dst
                    || at.len() != 2
                    || !at
                        .iter()
                        .all(|v| matches!(v, Expr::Scalar(id) if *id == j || *id == k))
                    || !local_value(rhs, s)
                    || !guards.iter().all(|v| exit(v, s))
                {
                    return None;
                }
            }
            for stmt in tail {
                if exit(stmt, s) {
                    continue;
                }
                // Clearing the other triangle touches only this completed column.
                let Stmt::If(Expr::Binary(op, a, b), yes, None) = stmt else {
                    return None;
                };
                let [Stmt::For(r, range, clear)] = statements(yes) else {
                    return None;
                };
                let (start, stop) = bounds(range)?;
                if op != before
                    || !unit_step(range, reverse, |x| {
                        integer(x)
                            || matches!(x, Expr::Binary(_, a, b) if matches!(&**a, Expr::Scalar(id) if *id == j) && integer(b))
                    })
                    || !matches!(&**a, Expr::Scalar(c) if *c == j)
                    || shifted(start) != Some((j, if reverse { -1 } else { 1 }))
                    || !same_bound(stop, b)
                    || !fixed(stop)
                    || [s, k, j].contains(r)
                    || !matches!(statements(clear),
                        [Stmt::Set(id, at, Expr::Literal(..))] if *id == dst && output(at, *r))
                {
                    return None;
                }
            }
        } else if !tail.is_empty() || literal(origin) != Some(1) || !fixed(limit) {
            return None;
        }
        let Stmt::Set(id, at, value) = normal else {
            return None;
        };
        if *id != dst || !output(at, k) {
            return None;
        }
        let scale = Band::from_value(value, k, |v| matches!(v, Expr::Scalar(id) if *id == s))?;
        if let Band::Scale { id, vector, .. } = scale {
            // The prefix has already modified the seed. On the diagonal
            // the original cell cannot also supply a scale or divisor.
            // A linear scale aliases the first physical column, which
            // is still pending when a triangle runs backwards.
            let conflict = if vector {
                reverse
            } else {
                !matches!(store, Stmt::If(..))
            };
            if self.locals[id].kind != DOUBLE || (expanding && id == dst && conflict) {
                return None;
            }
        }
        Some(Prefix {
            product: Product {
                dst,
                x,
                y: dst,
                flags,
                seed: None,
            },
            scale,
            j,
            k,
            i,
            reverse,
            rows: (!expanding).then_some(limit),
            seed,
            terms,
            update,
            store,
            tail,
        })
    }

    pub(in crate::jit) fn run_dot_prefix(
        &mut self,
        plan: Prefix,
        start: Value,
        len: Value,
        items: Items,
    ) -> Option<Value> {
        let Items::Indices { first, stride, .. } = items else {
            return Some(start);
        };
        let Prefix {
            product,
            scale,
            rows,
            reverse,
            j,
            k,
            i,
            seed,
            terms,
            update,
            store,
            tail,
        } = plan;
        let resume = variable(self.b, start);
        let ordinary = self.b.create_block();
        let zero = self.b.ins().iconst(I64, 0);
        let fresh = self.b.ins().icmp_imm_s(I::Equal, start, 0);
        self.loop_test(fresh, ordinary);
        let positive = self.b.ins().icmp_imm_s(I::SignedGreaterThan, first, 0);
        self.loop_test(positive, ordinary);
        let descending = reverse && rows.is_none();
        let forward = self.b.ins().icmp_imm_s(I::Equal, stride, 1);
        let backward = self.b.ins().icmp_imm_s(I::Equal, stride, -1);
        let unit = if rows.is_some() {
            self.b.ins().bor(forward, backward)
        } else if reverse {
            backward
        } else {
            forward
        };
        self.loop_test(unit, ordinary);
        // A rectangular solve needs a final column in R order to publish
        // the last sum. Triangles already execute the final diagonal cell.
        let available = if rows.is_some() {
            self.b.ins().iadd_imm_s(len, -1)
        } else {
            len
        };
        let (count, _) = self.full_groups(zero, available, BAND_COLUMNS as i64);
        let left = if descending {
            zero
        } else {
            let left = self.b.ins().iadd_imm_s(first, -1);
            if rows.is_some() {
                let last = self.b.ins().isub(first, count);
                let left = self.b.ins().select(forward, left, last);
                let valid = self
                    .b
                    .ins()
                    .icmp_imm_s(I::SignedGreaterThanOrEqual, left, 0);
                self.loop_test(valid, ordinary);
                left
            } else {
                left
            }
        };
        let end = self.b.ins().iadd(left, count);
        let enough = self
            .b
            .ins()
            .icmp_imm_s(I::UnsignedGreaterThanOrEqual, count, 32);
        self.loop_test(enough, ordinary);
        let (lo, hi) = if let Some(bound) = rows {
            let n = self.expr(bound)?;
            let n = self.exact_integer(n)?;
            let enough = self.b.ins().icmp_imm_s(I::SignedGreaterThanOrEqual, n, 16);
            self.loop_test(enough, ordinary);
            let cells = self.b.ins().imul(n, count);
            let enough = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedGreaterThanOrEqual, cells, 3072);
            self.loop_test(enough, ordinary);
            // An augmented matrix may hold both the coefficient triangle
            // and its right-hand sides. Recheck the separation each call.
            if product.x == product.dst
                || matches!(scale, Band::Scale { id, .. } if id == product.dst)
            {
                let separate = self.b.ins().icmp(I::UnsignedLessThanOrEqual, n, left);
                self.loop_test(separate, ordinary);
            }
            (zero, n)
        } else {
            (left, end)
        };
        // A small growing triangle has too little independent work to
        // pay for packing, especially with interleaved dot products.
        if rows.is_none() {
            let minimum = if self.arithmetic == crate::jit::Arithmetic::Relaxed {
                160
            } else {
                64
            };
            let enough = self
                .b
                .ins()
                .icmp_imm_s(I::UnsignedGreaterThanOrEqual, hi, minimum);
            self.loop_test(enough, ordinary);
        }
        // Count completed rows in execution order. Reflect their physical
        // intervals for a descending solve without reversing any sum.
        let transpose = product.flags & TRANSPOSE_Y != 0;
        let (height, width) = if descending {
            let fits = self.b.ins().icmp(I::UnsignedLessThanOrEqual, count, first);
            self.loop_test(fits, ordinary);
            (first, first)
        } else {
            (hi, end)
        };
        if transpose {
            self.matrix_span(product.dst, width, height);
        } else {
            self.matrix_span(product.dst, height, width);
        }
        let prior = self.b.ins().iadd_imm_s(height, -1);
        if (product.flags & TRANSPOSE_X != 0) != reverse {
            self.matrix_span(product.x, prior, height);
        } else {
            self.matrix_span(product.x, height, prior);
        }
        let depth = if rows.is_none() {
            HOST.passes
        } else {
            HOST.band
        };
        let step = self.b.ins().iconst(I64, depth);
        self.block_range(lo, hi, step, |this, (top, bottom)| {
            let (columns, begin) = if rows.is_none() {
                (top, bottom)
            } else {
                (left, left)
            };
            let (r, passes) = if reverse {
                let start = this.b.ins().isub(height, bottom);
                let stop = this.b.ins().isub(height, top);
                (start..stop, stop..height)
            } else {
                (top..bottom, zero..top)
            };
            let (c, remaining) = if descending {
                let left = this.b.ins().isub(height, end);
                (left..r.end, left..r.start)
            } else {
                (columns..end, begin..end)
            };
            let next = this.b.create_block();
            this.loop_test(top, next);
            // Write contiguous physical rows, swapping the factors and
            // triangle together for a recurrence across matrix rows.
            let mut panel = product;
            let (out_rows, out_cols) = if transpose {
                panel.x = product.y;
                panel.y = product.x;
                panel.flags &= SUB;
                if product.flags & TRANSPOSE_X == 0 {
                    panel.flags |= TRANSPOSE_Y;
                }
                (c, r.clone())
            } else {
                (r.clone(), c)
            };
            if rows.is_none() {
                panel.flags |= if transpose != reverse { LOWER } else { UPPER };
            }
            this.packed_update(
                panel,
                out_rows,
                out_cols,
                Passes {
                    id: i,
                    start: passes.start,
                    end: passes.end,
                    reverse,
                },
                false,
                None,
            );
            let width = this.b.ins().isub(bottom, top);
            let cols = this.b.ins().isub(end, columns);
            let mut cells = this.b.ins().imul(width, cols);
            if rows.is_none() {
                let less = this.b.ins().iadd_imm_s(width, -1);
                let twice = this.b.ins().imul(width, less);
                let skip = this.b.ins().ushr_imm_s(twice, 1);
                cells = this.b.ins().isub(cells, skip);
            }
            let work = this.b.ins().imul(cells, top);
            this.add_count(this.simd_elements, work);
            this.b.ins().jump(next, &[]);
            this.b.switch_to_block(next);
            if rows.is_none() {
                this.nonempty_range(top, bottom, 1, |this, col| {
                    let after = this.b.ins().iadd_imm_s(col, 1);
                    let column = if reverse {
                        this.b.ins().isub(height, col)
                    } else {
                        after
                    };
                    this.assign_integer(j, column)?;
                    this.nonempty_range(top, after, 1, |this, row| {
                        let pivot = if reverse {
                            this.b.ins().isub(height, row)
                        } else {
                            this.b.ins().iadd_imm_s(row, 1)
                        };
                        this.assign_integer(k, pivot)?;
                        this.statement(seed, None)?;
                        let ready = this.b.create_block();
                        let active = this.b.ins().icmp(I::UnsignedLessThan, top, row);
                        this.loop_test(active, ready);
                        this.for_from(i, terms, update, top)?;
                        this.b.ins().jump(ready, &[]);
                        this.b.switch_to_block(ready);
                        if reverse {
                            let last = this.b.ins().iadd_imm_s(pivot, 1);
                            this.assign_integer(i, last)?;
                        } else {
                            this.finish_count(i, row)?;
                        }
                        this.statement(store, Some((this.bail, this.bail)))?;
                        Some(())
                    })?;
                    this.block(tail, Some((this.bail, this.bail)))?;
                    Some(())
                })?;
            }
            let done = this.b.create_block();
            let more = this.b.ins().icmp(I::UnsignedLessThan, begin, end);
            this.loop_test(more, done);
            let mut solve = product;
            solve.flags |= ALL_COLUMNS;
            let edge = if reverse { r.start } else { r.end };
            this.packed_update(
                solve,
                edge..edge,
                remaining,
                Passes {
                    id: k,
                    start: r.start,
                    end: r.end,
                    reverse,
                },
                false,
                Some(scale),
            );
            this.b.ins().jump(done, &[]);
            this.b.switch_to_block(done);
            Some(())
        })?;
        self.write(product.dst);
        self.b.def_var(resume, count);
        self.b.ins().jump(ordinary, &[]);
        self.b.switch_to_block(ordinary);
        Some(self.b.use_var(resume))
    }
}
