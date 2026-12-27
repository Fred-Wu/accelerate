use super::{Effects, Expr, Stmt, multiply, unchanged};
use crate::ir::Binary;
pub(crate) struct Fold<'a> {
    pub id: usize,
    pub at: &'a [Expr],
    pub members: Vec<usize>,
    // Scalar locals visible on exit and the step that supplied each one.
    pub saves: Vec<(usize, usize)>,
    pub steps: Vec<Step<'a>>,
}

pub(crate) struct Step<'a> {
    pub term: &'a Expr,
    pub update: Binary,
    pub(crate) products: [bool; 2],
    pub(crate) store: bool,
}

// Keep both occurrences of a fixed subscript structurally identical.
// The normal affine proof separately checks bounds and stability.
pub(crate) fn same_index(a: &Expr, b: &Expr) -> bool {
    match (a, b) {
        (Expr::Scalar(i), Expr::Scalar(j)) => i == j,
        (Expr::Element(i, at), Expr::Element(j, other)) => i == j && same_cell(at, other),
        (Expr::Unary(op, x), Expr::Unary(other, y)) => op == other && same_index(x, y),
        // An enclosing operation can observe the sign of zero, even
        // deep inside a sequence bound or a coefficient subscript.
        (Expr::Literal(x, k), Expr::Literal(y, l)) => k == l && x.to_bits() == y.to_bits(),
        (Expr::Size(op, i), Expr::Size(other, j)) => op == other && i == j,
        (Expr::Binary(op, x, y), Expr::Binary(other, u, v)) => {
            op == other && same_index(x, u) && same_index(y, v)
        }
        _ => false,
    }
}

pub(crate) fn same_cell(at: &[Expr], other: &[Expr]) -> bool {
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
    pub(crate) fn chain(body: &[&'a Stmt]) -> Option<Self> {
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
        if !op.arithmetic() && !op.tests_values() {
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
            update: Binary { op: *op, reversed },
            term,
            products: [left.as_ref(), right.as_ref()].map(multiply),
            store: false,
        });
        true
    }
}
