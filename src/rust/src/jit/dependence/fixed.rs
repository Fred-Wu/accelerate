//! Stable scalar expressions and the local definitions visible at each
//! use. A fixed element in a writable buffer requires a disjointness check.
use super::{Effects, Emitter, Expr, I, I64, InstBuilder, Number, Selector, Slot, Stmt, Value};
use crate::jit::{I32, Local};
use std::mem::offset_of;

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

struct Store {
    slot: usize,
    statement: usize,
    indices: Vec<usize>,
    value: usize,
    position: Option<Value>,
}

pub(super) struct Fixed<'a> {
    stores: Vec<Store>,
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
    pub(super) selectors: Vec<Selector>,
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
            stores: Vec::new(),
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
                        continue;
                    }
                    // Scan each axis even if another axis varies.
                    let indices: Vec<_> = at.iter().filter_map(|i| self.visit(i)).collect();
                    if let Some(value) = value
                        && indices.len() == at.len()
                    {
                        self.stores.push(Store {
                            slot: *id,
                            statement: self.statement,
                            indices,
                            value,
                            position: None,
                        });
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

    // Compute a prior store's physical position with the definitions
    // visible at that store. Linear and two-axis spellings can alias.
    fn position(
        &mut self,
        store: usize,
        e: &mut Emitter,
        selectors: &mut Vec<Selector>,
    ) -> Option<Value> {
        if let Some(pos) = self.stores[store].position {
            return Some(pos);
        }
        let slot = self.stores[store].slot;
        let indices = self.stores[store].indices.clone();
        let mut offset = |index, dim| {
            let number = self.evaluate(index, e, selectors)?;
            let n = e.exact_integer(number)?;
            let pos = e.b.ins().iadd_imm_s(n, -1);
            let size = e.dim(slot, dim);
            let fits = e.b.ins().icmp(I::UnsignedLessThan, pos, size);
            e.guard(fits);
            Some(pos)
        };
        let pos = match indices.as_slice() {
            [i] => offset(*i, offset_of!(Slot, len))?,
            [i, j] => {
                let row = offset(*i, offset_of!(Slot, rows))?;
                let col = offset(*j, offset_of!(Slot, cols))?;
                let pitch = e.dim(slot, offset_of!(Slot, rows));
                let base = e.b.ins().imul(pitch, col);
                e.b.ins().iadd(base, row)
            }
            _ => return None,
        };
        self.stores[store].position = Some(pos);
        Some(pos)
    }

    pub(super) fn evaluate(
        &mut self,
        id: usize,
        e: &mut Emitter,
        selectors: &mut Vec<Selector>,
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
        // Prepare earlier definitions before rebinding any local. Store
        // order makes this graph acyclic, and each expression is cached.
        let mut reads = Vec::new();
        for (slot, at, read) in self.nodes[id].inputs.elements.clone() {
            let mut prior = Vec::new();
            for i in 0..self.stores.len() {
                let store = &self.stores[i];
                if store.statement >= read {
                    break;
                }
                if store.slot != slot {
                    continue;
                }
                let statement = store.statement;
                let value = self.evaluate(store.value, e, selectors)?;
                let pos = self.position(i, e, selectors)?;
                prior.push((statement, pos, value.0));
            }
            reads.push((slot, at, read, prior));
        }
        // Bind the captured versions only for scalar evaluation.
        let mut swap = |e: &mut Emitter| {
            for (slot, local) in &mut bindings {
                e.offsets.invalidate(*slot);
                std::mem::swap(&mut e.locals[*slot], local);
            }
        };
        swap(e);
        let saved = e.forwarded.len();
        for (slot, at, read, prior) in reads {
            let pos = e.element_index(slot, at)?;
            let source = if prior.is_empty() {
                None
            } else {
                let address = e.element_address(slot, pos);
                let mut value = e.load_element(slot, address);
                let mut source = e.b.ins().iconst(I64, 0);
                for (statement, other, rhs) in prior {
                    let same = e.b.ins().icmp(I::Equal, pos, other);
                    value.0 = e.b.ins().select(same, rhs, value.0);
                    let index = e.b.ins().iconst(I64, statement as i64);
                    source = e.b.ins().select(same, index, source);
                }
                e.offsets.invalidate(slot);
                e.forwarded.push((at.as_ptr(), value));
                Some(source)
            };
            selectors.push(Selector {
                id: slot,
                pos,
                read,
                source,
            });
        }
        let node = &mut self.nodes[id];
        node.value = e.expr(node.expr);
        e.forwarded.truncate(saved);
        for &(slot, ..) in &node.inputs.elements {
            e.offsets.invalidate(slot);
        }
        swap(e);
        node.value
    }
}
