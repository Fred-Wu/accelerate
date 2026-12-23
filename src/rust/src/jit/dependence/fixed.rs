//! Stable scalar expressions and the local definitions visible at each
//! use. A fixed element in a writable buffer requires a disjointness check.
use super::{Effects, Emitter, Expr, InstBuilder, Number, Stmt, Value};
use crate::jit::{I32, Local};

#[derive(Default)]
struct Inputs<'a> {
    locals: Vec<(usize, usize)>,
    elements: Vec<(usize, &'a [Expr], usize)>,
}

struct Node<'a> {
    expr: &'a Expr,
    inputs: Inputs<'a>,
    value: Option<Number>,
}

pub(super) struct Fixed<'a> {
    nodes: Vec<Node<'a>>,
    definitions: Vec<Option<usize>>,
    effects: Effects,
    statement: usize,
}

// A counted step or post-test may read scalar temporaries assigned
// earlier in the body. Keep every selector read during replay,
// including ones reached through other captured local definitions.
pub(in crate::jit) struct Capture<'a> {
    fixed: Fixed<'a>,
    value: usize,
    pub(super) selectors: Vec<(usize, Value, usize)>,
}

impl<'a> Capture<'a> {
    pub(in crate::jit) fn new(body: &[&'a Stmt], effects: Effects, expr: &'a Expr) -> Option<Self> {
        let mut fixed = Fixed::new(&[], effects, 64);
        for &stmt in body {
            fixed.scan(std::slice::from_ref(stmt));
        }
        fixed.statement += 1;
        let value = fixed.visit(expr)?;
        Some(Self {
            fixed,
            value,
            selectors: Vec::new(),
        })
    }

    pub(in crate::jit) fn evaluate(&mut self, e: &mut Emitter) -> Option<Number> {
        self.fixed.evaluate(self.value, e, &mut self.selectors)
    }
}

impl<'a> Fixed<'a> {
    pub(super) fn new(body: &'a [Stmt], effects: Effects, slots: usize) -> Self {
        let mut fixed = Self {
            nodes: Vec::new(),
            definitions: vec![None; slots],
            effects,
            statement: 0,
        };
        fixed.scan(body);
        fixed
    }

    fn scan(&mut self, body: &'a [Stmt]) {
        for stmt in body {
            match stmt {
                Stmt::Block(stmts) => self.scan(stmts),
                Stmt::Set(id, at, rhs) => {
                    self.statement += 1;
                    let value = self.visit(rhs);
                    if at.is_empty() {
                        self.definitions[*id] = value;
                    }
                    for index in at {
                        self.visit(index);
                    }
                }
                _ => {}
            }
        }
    }

    // Visit all children, even when a sibling varies with the counter.
    // Scalar versions link to previous nodes instead of copying subtrees.
    fn visit(&mut self, expr: &'a Expr) -> Option<usize> {
        let mut inputs = Inputs::default();
        let mut child = |this: &mut Self, x| {
            let Some(i) = this.visit(x) else {
                return false;
            };
            let prior = &this.nodes[i].inputs;
            inputs.locals.extend_from_slice(&prior.locals);
            inputs.elements.extend_from_slice(&prior.elements);
            true
        };
        match expr {
            Expr::Literal(..) | Expr::Size(..) => {}
            Expr::Scalar(id) if self.effects.writes(*id) => {
                inputs.locals.push((*id, self.definitions[*id]?));
            }
            Expr::Scalar(_) => {}
            Expr::Unary(_, arg) if child(self, arg) => {}
            Expr::Binary(op, a, b) if !matches!(op.as_str(), "&&" | "||") => {
                if !(child(self, a) & child(self, b)) {
                    return None;
                }
            }
            Expr::Call(target, args) if target.pure_numeric => {
                let mut stable = true;
                for arg in args {
                    stable &= child(self, arg);
                }
                if !stable {
                    return None;
                }
            }
            Expr::Element(id, at) => {
                let mut stable = true;
                for arg in at {
                    stable &= child(self, arg);
                }
                if !stable {
                    return None;
                }
                if self.effects.writes(*id) {
                    inputs.elements.push((*id, at, self.statement));
                }
            }
            _ => return None,
        }
        inputs.locals.sort_unstable();
        inputs.locals.dedup();
        let id = self.nodes.len();
        self.nodes.push(Node {
            expr,
            inputs,
            value: None,
        });
        Some(id)
    }

    pub(super) fn expressions(&self) -> Vec<&'a Expr> {
        self.nodes.iter().map(|node| node.expr).collect()
    }

    pub(super) fn lookup(&self, expr: &Expr) -> Option<usize> {
        self.nodes
            .iter()
            .position(|node| std::ptr::eq(node.expr, expr))
    }

    pub(super) fn reads_prior_store(&self, id: usize, written: impl Fn(usize) -> bool) -> bool {
        self.nodes[id]
            .inputs
            .elements
            .iter()
            .any(|(slot, ..)| written(*slot))
    }

    pub(super) fn evaluate(
        &mut self,
        id: usize,
        e: &mut Emitter,
        selectors: &mut Vec<(usize, Value, usize)>,
    ) -> Option<Number> {
        if let Some(value) = self.nodes[id].value {
            return Some(value);
        }
        let mut bindings = Vec::new();
        for (slot, version) in self.nodes[id].inputs.locals.clone() {
            let value = self.evaluate(version, e, selectors)?;
            let zero = e.b.ins().iconst(I32, 0);
            bindings.push((slot, Local::new(e.b, 0, value, zero)));
        }
        // Bind the captured versions only for scalar evaluation. Keep
        // subscript caches and caller-visible dirty bits independent.
        let mut swap = |e: &mut Emitter| {
            for (slot, local) in &mut bindings {
                e.offsets.invalidate(*slot);
                std::mem::swap(&mut e.locals[*slot], local);
            }
        };
        swap(e);
        let node = &mut self.nodes[id];
        for &(slot, at, statement) in &node.inputs.elements {
            selectors.push((slot, e.element_index(slot, at)?, statement));
        }
        node.value = e.expr(node.expr);
        swap(e);
        node.value
    }
}
