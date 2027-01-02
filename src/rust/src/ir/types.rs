//! Specialise storage for this input signature. A variable can have several
//! reaching definitions, including its incoming value on a skipped path.
use super::{Expr, Op, Sequence, Stmt};
use crate::{DOUBLE, INTEGER, LOGICAL, Slot, UNBOUND};

// Primitive result kinds are monotone in R's logical < integer < double
// order. The endpoints suffice to prove a unique type at any operation.
#[derive(Clone, Copy, Default, PartialEq)]
struct Kinds(i32, i32);

impl Kinds {
    fn one(k: i32) -> Self {
        Self(k, k)
    }

    fn merge(self, other: Self) -> Self {
        if self.0 == UNBOUND {
            other
        } else if other.0 == UNBOUND {
            self
        } else {
            Self(self.0.min(other.0), self.1.max(other.1))
        }
    }

    fn result(self, op: Op, rhs: Self) -> Self {
        if self.0 == UNBOUND || rhs.0 == UNBOUND {
            return Self::default();
        }
        Self(op.result(self.0, rhs.0), op.result(self.1, rhs.1))
    }

    fn varies(self) -> bool {
        self.0 != self.1
    }
}

pub(crate) struct Storage {
    pub id: usize,
    pub kind: i32,
    pub tagged: bool,
}

struct Inference {
    values: Vec<Kinds>,
    writes: Vec<Kinds>,
    sensitive: Vec<bool>,
}

pub(crate) fn infer(body: &Stmt, slots: &[Slot]) -> Vec<Storage> {
    let mut state = Inference {
        values: slots.iter().map(|s| Kinds::one(s.kind)).collect(),
        writes: vec![Kinds::default(); slots.len()],
        sensitive: vec![false; slots.len()],
    };
    // Each pass adds definitions to a finite lattice. Back edges, early
    // exits and nested loops can only expand the set of reaching types.
    loop {
        let prior = state.values.clone();
        state.visit(body, false);
        if prior == state.values {
            break;
        }
    }
    let mut storage = Vec::new();
    for (id, kinds) in state.values.iter().enumerate() {
        if kinds.varies() {
            // A single wider definition may share the incoming register
            // when no use can observe the earlier type. The dirty flag
            // still decides whether to publish the wider binding.
            let tagged = state.sensitive[id] || state.writes[id] != Kinds::one(kinds.1);
            storage.push(Storage {
                id,
                kind: kinds.1,
                tagged,
            });
        }
    }
    storage
}

impl Inference {
    fn record(&mut self, id: usize, kinds: Kinds, conditional: bool) {
        self.writes[id] = self.writes[id].merge(kinds);
        self.values[id] = self.values[id].merge(kinds);
        self.sensitive[id] |= conditional;
    }

    fn visit(&mut self, stmt: &Stmt, conditional: bool) {
        match stmt {
            Stmt::Block(stmts) => {
                for stmt in stmts {
                    self.visit(stmt, conditional);
                }
            }
            Stmt::Output(x) => {
                let kind = self.expr(x, true);
                self.record(self.values.len() - 1, kind, conditional);
            }
            Stmt::Set(id, at, rhs) => {
                let mut kind = self.expr(rhs, true);
                for index in at {
                    self.expr(index, true);
                }
                if !at.is_empty() {
                    let old = self.values[*id];
                    kind = Kinds(old.0.max(kind.0), old.1.max(kind.1));
                }
                self.record(*id, kind, conditional);
            }
            Stmt::If(test, yes, no) => {
                self.expr(test, true);
                self.visit(yes, true);
                if let Some(no) = no {
                    self.visit(no, true);
                }
            }
            Stmt::While(test, body) => {
                if let Some(test) = test {
                    self.expr(test, true);
                }
                self.visit(body, conditional);
            }
            Stmt::For(id, seq, body) => {
                let int = Kinds::one(INTEGER);
                let kind = match seq {
                    Sequence::Count(n) => {
                        self.expr(n, true);
                        int
                    }
                    Sequence::Elements(src) => {
                        self.sensitive[*src] = true;
                        self.values[*src]
                    }
                    Sequence::Range(a, b) => {
                        self.expr(a, true);
                        self.expr(b, true);
                        int
                    }
                    Sequence::Seq {
                        from,
                        to,
                        by,
                        seq_int,
                        ..
                    } => {
                        let a = self.expr(from, true);
                        let b = self.expr(to, true);
                        if let Some(step) = by {
                            let c = self.expr(step, true);
                            if *seq_int && matches!(super::step_value(step), Some(1 | -1)) {
                                int
                            } else {
                                let steps = a.result(Op::Add, b).result(Op::Add, c);
                                // A singleton takes its type from one endpoint,
                                // even when the step itself is a double.
                                if a.varies() || b.varies() || c.varies() {
                                    steps.merge(a).merge(b)
                                } else {
                                    steps
                                }
                            }
                        } else {
                            int
                        }
                    }
                };
                self.record(*id, kind, conditional);
                self.visit(body, conditional);
            }
            Stmt::Break | Stmt::Next => {}
        }
    }

    fn expr(&mut self, x: &Expr, sensitive: bool) -> Kinds {
        match x {
            Expr::Literal(_, kind) => Kinds::one(*kind),
            Expr::Size(..) => Kinds::one(INTEGER),
            Expr::Scalar(id) | Expr::Element(id, _) => {
                if let Expr::Element(_, at) = x {
                    for index in at {
                        self.expr(index, true);
                    }
                }
                self.sensitive[*id] |= sensitive;
                self.values[*id]
            }
            Expr::Temporary(_, x) => self.expr(x, true),
            Expr::Unary(op, x) => {
                let k = self.expr(x, true);
                k.result(*op, k)
            }
            Expr::Binary(op, x, y) => {
                let a = self.expr(x, !op.arithmetic());
                let b = self.expr(y, !op.arithmetic());
                let result = a.result(*op, b);
                // An integer intermediate can overflow before a later
                // operation promotes its result. Preserve its operand tags.
                if result.varies() || result.0 == UNBOUND {
                    for arg in [x, y] {
                        if let Expr::Scalar(id) | Expr::Element(id, _) = &**arg {
                            self.sensitive[*id] = true;
                        }
                    }
                }
                result
            }
            Expr::Call(target, args) => {
                let mut kind = Kinds::one(target.draw_kind.unwrap_or(DOUBLE));
                if target.preserve_integer {
                    kind = Kinds::one(INTEGER);
                }
                for arg in args {
                    let k = self.expr(arg, true);
                    if target.preserve_integer {
                        kind = kind.result(Op::Add, k);
                    }
                }
                kind
            }
            Expr::Helper(_, args) => {
                for arg in args {
                    self.expr(arg, true);
                }
                Kinds(LOGICAL, DOUBLE)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promotion_respects_the_first_integer_operation() {
        let slots = [Slot {
            kind: INTEGER,
            ..Slot::default()
        }];
        let add = |rhs| Expr::Binary(Op::Add, Box::new(Expr::Scalar(0)), Box::new(rhs));
        let half = |x| Expr::Binary(Op::Div, Box::new(x), Box::new(Expr::Literal(2., DOUBLE)));
        let plan = |x| infer(&Stmt::Set(0, vec![], x), &slots);
        let one = Expr::Literal(1., INTEGER);
        let stable = plan(add(half(one.clone())));
        assert_eq!(stable[0].kind, DOUBLE);
        assert!(!stable[0].tagged);
        let changing = plan(half(add(one)));
        assert_eq!(changing[0].kind, DOUBLE);
        assert!(changing[0].tagged);
    }
}
