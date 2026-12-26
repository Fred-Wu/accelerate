//! Evaluate independent terms in pairs, then update each scalar in R
//! order. For s <- s + x[i] - y[i] both operations on row i precede
//! either operation on row i + 1.
use super::super::{
    DOUBLE, Emitter, Expr, I64, INTEGER, InstBuilder, LOGICAL, Local, Number, Stmt, Value,
};
use super::super::{
    dependence::Effects,
    simd::{tests_values, unchanged},
};

pub(in crate::jit) struct Fold<'a> {
    pub id: usize,
    pub at: &'a [Expr],
    pub members: Vec<usize>,
    // Scalar locals visible on exit and the step that supplied each one.
    pub saves: Vec<(usize, usize)>,
    pub steps: Vec<Step<'a>>,
}

pub(in crate::jit) struct Step<'a> {
    pub term: &'a Expr,
    pub(in crate::jit) op: &'a str,
    pub(in crate::jit) reversed: bool,
    products: [bool; 2],
    store: bool,
}

// Keep both occurrences of a fixed subscript structurally identical.
// The normal affine proof separately checks bounds and stability.
pub(super) fn same_index(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Scalar(i), Expr::Scalar(j)) => i == j,
        (Expr::Element(i, at), Expr::Element(j, other)) => i == j && same_cell(at, other),
        (Expr::Unary(op, x), Expr::Unary(other, y)) => op == other && same_index(x, y),
        (Expr::Literal(x, k), Expr::Literal(y, l)) => k == l && x == y,
        (Expr::Size(op, i), Expr::Size(other, j)) => op == other && i == j,
        (Expr::Binary(op, x, y), Expr::Binary(other, u, v)) => {
            op == other && same_index(x, u) && same_index(y, v)
        }
        _ => false,
    }
}

pub(in crate::jit) fn same_cell(at: &[Expr], other: &[Expr]) -> bool {
    at.len() == other.len() && at.iter().zip(other).all(|(a, b)| same_index(a, b))
}

impl<'a> Fold<'a> {
    fn new(id: usize, at: &'a [Expr]) -> Self {
        Self {
            id,
            at,
            members: vec![0],
            saves: Vec::new(),
            steps: Vec::new(),
        }
    }

    // Follow a private value from its seed back to the same scalar or
    // fixed cell. Grouped columns can interleave their statements. Move
    // an earlier term to the final assignment only if it still reads the
    // same inputs. The dependence scan rejects outside uses of the chain.
    pub(in crate::jit) fn chain(body: &[&'a Stmt]) -> Option<Self> {
        let Stmt::Set(start, at, rhs) = body.first()? else {
            return None;
        };
        let mut fold = Self::new(*start, at);
        let mut closed = fold.collect(rhs, *start, at);
        if !closed && !at.is_empty() {
            return None;
        }
        let mut previous = *start;
        let mut skipped = Effects::default();
        for (i, stmt) in body.iter().enumerate().skip(1) {
            let Stmt::Set(id, dst, value) = stmt else {
                break;
            };
            let prior = fold.steps.len();
            if closed {
                if *id == fold.id && same_cell(dst, fold.at) {
                    fold.mark_store();
                    if !fold.steps.iter().all(|s| unchanged(s.term, skipped))
                        || !fold.collect(value, *id, dst)
                    {
                        break;
                    }
                    fold.members.push(i);
                    skipped = Effects::default();
                    continue;
                }
            } else if fold.collect(value, previous, &[]) {
                fold.members.push(i);
                let mut seed = Self::new(*id, dst);
                if seed.collect(rhs, *id, dst) {
                    let initial = seed.steps.len();
                    let mut saves = vec![(*start, initial)];
                    saves.extend(fold.saves.iter().map(|(id, n)| (*id, n + initial)));
                    seed.steps.extend(fold.steps);
                    if !seed.steps[..initial + prior]
                        .iter()
                        .all(|s| unchanged(s.term, skipped))
                    {
                        return None;
                    }
                    fold = Self {
                        members: fold.members,
                        saves,
                        ..seed
                    };
                    closed = true;
                    skipped = Effects::default();
                } else {
                    if !dst.is_empty() {
                        return None;
                    }
                    fold.saves.push((*id, fold.steps.len()));
                    previous = *id;
                }
                continue;
            } else if *id == previous {
                return None;
            }
            skipped = skipped.after(stmt);
        }
        fold.mark_store();
        (closed && !fold.steps.is_empty()).then_some(fold)
    }

    // A fixed cell stays in a register between statements. Only a
    // completed replacement converts the result to the cell's type.
    fn mark_store(&mut self) {
        if !self.at.is_empty()
            && let Some(last) = self.steps.last_mut()
        {
            last.store = true;
        }
    }

    fn collect(&mut self, x: &'a Expr, id: usize, at: &[Expr]) -> bool {
        self.collect_input(x, &|v| match v {
            Expr::Scalar(i) => at.is_empty() && *i == id,
            Expr::Element(i, indices) => *i == id && same_cell(at, indices),
            _ => false,
        })
    }

    fn collect_input(&mut self, x: &'a Expr, input: &impl Fn(&Expr) -> bool) -> bool {
        if input(x) {
            return true;
        }
        let Expr::Binary(op, left, right) = x else {
            return false;
        };
        if !matches!(op.as_str(), "+" | "-" | "*" | "/") && !tests_values(op) {
            return false;
        }
        let (term, reversed) = if self.collect_input(left, input) {
            (&**right, false)
        } else if self.collect_input(right, input) {
            (&**left, true)
        } else {
            return false;
        };
        self.steps.push(Step {
            op,
            term,
            reversed,
            products: [left.as_ref(), right.as_ref()].map(super::super::arithmetic::multiply),
            store: false,
        });
        true
    }
}

impl Emitter<'_, '_> {
    pub(in crate::jit) fn fold_pair(
        &mut self,
        fold: &Fold,
        seed: Local,
        descending: Value,
    ) -> Option<()> {
        let mut acc = Number(self.scalar_value(seed), seed.kind);
        let mut terms = Vec::with_capacity(fold.steps.len());
        for step in &fold.steps {
            let Number(value, kind) = self.expr(step.term)?;
            let product = step.products[usize::from(!step.reversed)];
            let items = self.ordered_items(
                value,
                Some(descending),
                product && matches!(step.op, "+" | "-"),
            );
            terms.push((items, kind));
        }
        let mut first = acc.0;
        for lane in 0..2 {
            if lane == 1 {
                first = acc.0;
                self.save_fold(fold, 0, acc);
            }
            for (n, (step, &(values, kind))) in fold.steps.iter().zip(&terms).enumerate() {
                let item = Number(values[lane], kind);
                // Comparisons can hide an earlier NaN. Arithmetic alone
                // propagates it to the check after the last complete pair.
                if tests_values(step.op) {
                    self.require_value(acc);
                    self.require_value(item);
                }
                let (a, b) = if step.reversed {
                    (item, acc)
                } else {
                    (acc, item)
                };
                acc = self.infix(step.op, a, b, step.products)?;
                if lane == 1 {
                    self.save_fold(fold, n + 1, acc);
                }
                if step.store {
                    acc = acc.for_cell(seed.kind)?;
                }
            }
            if acc.1 != seed.kind {
                return None;
            }
        }
        // Subsequent expressions consume the exact value at each
        // iteration, including a dependent accumulator or an indexed store.
        let lo = self.b.ins().select(descending, acc.0, first);
        let hi = self.b.ins().select(descending, first, acc.0);
        let pair = self.pair(lo, hi);
        self.locals[fold.id].kind = seed.kind;
        self.b.def_var(self.locals[fold.id].scalar, pair);
        let result = match acc.1 {
            INTEGER => self.b.ins().fcvt_to_sint_sat(I64, acc.0),
            DOUBLE | LOGICAL => acc.0,
            _ => return None,
        };
        self.b.def_var(seed.scalar, result);
        Some(())
    }

    fn save_fold(&mut self, fold: &Fold, n: usize, acc: Number) {
        for &(id, step) in &fold.saves {
            if step == n {
                let last = self.splat_pair(acc.0);
                self.locals[id].kind = acc.1;
                self.b.def_var(self.locals[id].scalar, last);
            }
        }
    }
}
