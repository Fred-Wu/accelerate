use super::{Expr, Stmt};

#[derive(Clone, Copy, Default)]
pub(crate) struct Effects {
    written: u64,
    pub(crate) transfer: bool,
    pub(crate) nested: bool,
}

impl Effects {
    pub(crate) fn inspect(body: &[Stmt]) -> Self {
        let mut effects = Self::default();
        for stmt in body {
            effects.visit(stmt);
        }
        effects
    }

    pub(crate) fn with_counter(mut self, id: usize) -> Self {
        self.written |= 1 << id;
        self
    }

    pub(crate) fn without_counter(mut self, id: usize) -> Self {
        self.written &= !(1 << id);
        self
    }

    pub(crate) fn after(mut self, stmt: &Stmt) -> Self {
        self.visit(stmt);
        self
    }

    fn visit(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Set(id, ..) => self.written |= 1 << id,
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.visit(s);
                }
            }
            Stmt::If(_, yes, no) => {
                self.visit(yes);
                if let Some(no) = no {
                    self.visit(no);
                }
            }
            Stmt::For(_, _, inner) | Stmt::While(_, inner) => {
                // Nested writes remain visible. A break or next only
                // transfers control within the loop that owns it.
                let transfer = self.transfer;
                self.nested = true;
                if let Stmt::For(id, ..) = stmt {
                    self.written |= 1 << id;
                }
                self.visit(inner);
                self.transfer = transfer;
            }
            Stmt::Break | Stmt::Next => self.transfer = true,
            Stmt::Output(_) => {}
        }
    }

    pub(crate) fn writes(&self, id: usize) -> bool {
        self.changes(1 << id)
    }

    pub(crate) fn changes(&self, bindings: u64) -> bool {
        self.written & bindings != 0
    }

    // Indexed writes preserve the dimensions of a native buffer. An
    // element's value also requires unchanged contents and subscripts.
    pub(crate) fn invariant(&self, expr: &Expr) -> bool {
        self.stable(expr, &mut |_, _| false)
    }

    // A schedule that knows its physical stores can prove a particular
    // element unchanged even when it writes elsewhere in that binding.
    pub(crate) fn stable<'a>(
        &self,
        expr: &'a Expr,
        check: &mut impl FnMut(usize, &'a [Expr]) -> bool,
    ) -> bool {
        match expr {
            Expr::Literal(..) | Expr::Size(..) => true,
            Expr::Scalar(id) => !self.writes(*id),
            Expr::Element(id, at) => {
                at.iter().all(|i| self.stable(i, check)) && (!self.writes(*id) || check(*id, at))
            }
            Expr::Binary(op, a, b) if op.lazy() => {
                // A later overlap check cannot undo a speculative read of
                // a promise that the left operand would have skipped.
                self.invariant(a) && self.invariant(b)
            }
            Expr::Binary(_, a, b) => self.stable(a, check) && self.stable(b, check),
            Expr::Unary(_, arg) => self.stable(arg, check),
            _ => false,
        }
    }
}

// A layout read depends on the binding but survives element stores.
// Track the distinction even inside selectors and lazy operands.
#[derive(Default)]
pub(crate) struct Reads {
    values: u64,
    dimensions: u64,
    pub ordered: bool,
}

impl Reads {
    pub fn record(&mut self, x: &Expr) {
        match x {
            Expr::Literal(..) => {}
            Expr::Size(_, id) => self.dimensions |= 1 << id,
            Expr::Scalar(id) => self.values |= 1 << id,
            Expr::Element(id, at) => {
                self.values |= 1 << id;
                self.arguments(at);
            }
            Expr::Unary(_, x) => self.record(x),
            Expr::Binary(_, x, y) => {
                self.record(x);
                self.record(y);
            }
            Expr::Call(target, args) => {
                self.ordered |= !target.reorderable;
                self.arguments(args);
            }
            Expr::Stat(_) | Expr::Helper(..) => {
                self.values = u64::MAX;
                self.ordered = true;
            }
        }
    }

    fn arguments(&mut self, args: &[Expr]) {
        for x in args {
            self.record(x);
        }
    }

    pub fn bindings(x: &Expr) -> u64 {
        let mut reads = Self::default();
        reads.record(x);
        reads.values | reads.dimensions
    }

    pub fn uses(&self, id: usize) -> bool {
        self.values & (1 << id) != 0
    }

    pub fn stable(&self, writes: Effects) -> bool {
        !self.ordered && self.values & writes.written == 0
    }
}

// Fixed elements in a writable binding need an invocation-specific
// check against the region that the proposed schedule would write.
#[derive(Default)]
pub(crate) struct Selectors<'a>(pub(crate) Vec<(usize, &'a [Expr])>);

impl<'a> Selectors<'a> {
    pub(crate) fn collect(&mut self, effects: Effects, expr: &'a Expr) -> bool {
        effects.stable(expr, &mut |id, at| {
            self.0.push((id, at));
            true
        })
    }
}

// Keep the original address for emission. This mask follows private
// scalar definitions solely to identify the axes that select the cell.
pub(crate) struct Store<'a> {
    pub id: usize,
    pub at: &'a Vec<Expr>,
    pub indices: u64,
}

#[derive(Clone)]
struct Sources([u64; 64]);

impl Sources {
    fn resolve(&self, x: &Expr) -> u64 {
        let mut inputs = Reads::bindings(x);
        let mut sources = 0;
        while inputs != 0 {
            sources |= self.0[inputs.trailing_zeros() as usize];
            inputs &= inputs - 1;
        }
        sources
    }
}

// A conditional can supply an output only when both arms write
// the same location. Count repeated writes along a path, so mutually
// exclusive assignments still qualify for destination reuse.
#[derive(Default)]
pub(crate) struct Stores<'a> {
    pub guaranteed: Vec<Store<'a>>,
    pub repeated: u64,
    possible: u64,
}

impl<'a> Stores<'a> {
    pub fn inspect(stmts: &'a [Stmt], reads: &mut Reads) -> Option<Self> {
        let mut sources = Sources(std::array::from_fn(|id| 1 << id));
        Self::visit(stmts, reads, &mut sources, 0)
    }

    fn visit(
        stmts: &'a [Stmt],
        reads: &mut Reads,
        sources: &mut Sources,
        control: u64,
    ) -> Option<Self> {
        let mut out = Self::default();
        for stmt in stmts {
            let part = match stmt {
                Stmt::Set(id, at, value) => {
                    reads.record(value);
                    reads.arguments(at);
                    let mut part = Self {
                        possible: 1 << id,
                        ..Self::default()
                    };
                    if at.is_empty() {
                        sources.0[*id] = control | sources.resolve(value);
                    } else {
                        let indices = at.iter().fold(0, |mask, x| mask | sources.resolve(x));
                        part.guaranteed.push(Store {
                            id: *id,
                            at,
                            indices,
                        });
                    }
                    part
                }
                Stmt::Block(body) => Self::visit(body, reads, sources, control)?,
                Stmt::If(test, yes, no) => {
                    reads.record(test);
                    let branch = control | sources.resolve(test);
                    let mut other = sources.clone();
                    let mut a = Self::visit(super::statements(yes), reads, sources, branch)?;
                    let b = Self::visit(
                        no.as_deref().map_or(&[], super::statements),
                        reads,
                        &mut other,
                        branch,
                    )?;
                    for (dst, src) in sources.0.iter_mut().zip(other.0) {
                        *dst |= src;
                    }
                    a.guaranteed.retain_mut(|store| {
                        let Some(matched) = b.guaranteed.iter().find(|other| {
                            store.id == other.id && super::same_cell(store.at, other.at)
                        }) else {
                            return false;
                        };
                        store.indices |= matched.indices;
                        true
                    });
                    a.possible |= b.possible;
                    a.repeated |= b.repeated;
                    a
                }
                _ => return None,
            };
            out.guaranteed.extend(part.guaranteed);
            out.repeated |= part.repeated | (part.possible & out.possible);
            out.possible |= part.possible;
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{INTEGER, ir::Sequence};

    fn one() -> Expr {
        Expr::Literal(1., INTEGER)
    }

    #[test]
    fn nested_assignments_change_contents_and_selectors() {
        let body = Stmt::For(
            3,
            Sequence::Count(one()),
            Box::new(Stmt::If(
                one(),
                Box::new(Stmt::Set(63, vec![one()], one())),
                Some(Box::new(Stmt::While(
                    Some(one()),
                    Box::new(Stmt::Set(2, vec![], one())),
                ))),
            )),
        );
        let effects = Effects::inspect(&[body]).with_counter(0);
        assert!(effects.nested);
        assert!(effects.invariant(&Expr::Size(crate::ir::Dimension::Length, 63)));
        assert!(!effects.invariant(&Expr::Element(63, vec![one()])));
        for id in [0, 2, 3] {
            assert!(!effects.invariant(&Expr::Element(1, vec![Expr::Scalar(id)])));
        }
        assert!(effects.invariant(&Expr::Element(1, vec![Expr::Scalar(4)])));
    }
}
