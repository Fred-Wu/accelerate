//! Reuse validated dynamic offsets along one straight-line execution path.
//! The table holds Cranelift values during compilation, never R data.
use super::{Block, Emitter, Expr, InstBuilder, Value, bounds};
use crate::ir::Op;
use crate::{DOUBLE, INTEGER};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Key {
    vector: usize,
    dimension: usize,
    counter: usize,
    // For x[rows[i + d] + n], track rows and d in addition to i and n.
    source: Option<(usize, i64)>,
    shift: i64,
}

#[derive(Default)]
pub(super) struct Offsets {
    block: Option<Block>,
    known: Vec<(Key, Value)>,
}

impl Offsets {
    // A successful guard has exactly one predecessor. Other branches,
    // joins and loop back edges start with no inherited addresses.
    pub(super) fn guard(&mut self, current: Option<Block>, pass: Block) {
        if current == self.block {
            self.block = Some(pass);
        }
    }

    pub(super) fn invalidate(&mut self, id: usize) {
        self.known.retain(|(key, _)| {
            key.counter != id && !key.source.is_some_and(|(source, _)| source == id)
        });
    }

    pub(super) fn get(&self, current: Option<Block>, key: Key) -> Option<Value> {
        if current != self.block {
            return None;
        }
        self.known.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    pub(super) fn insert(&mut self, current: Option<Block>, key: Key, offset: Value) {
        if self.block != current {
            self.known.clear();
            self.block = current;
        }
        self.known.push((key, offset));
    }
}

impl Emitter<'_, '_> {
    pub(super) fn offset_key(&self, expr: &Expr, vector: usize, dimension: usize) -> Option<Key> {
        let (base, shift) = bounds::split_shift(expr);
        let (counter, source) = match base {
            Expr::Scalar(i) => (*i, None),
            Expr::Element(id, indices)
                if self.locals[*id].tag.is_none()
                    && matches!(self.locals[*id].kind, INTEGER | DOUBLE) =>
            {
                let [index] = indices.as_slice() else {
                    return None;
                };
                let (i, delta) = bounds::shifted(index)?;
                (i, Some((*id, delta)))
            }
            _ => return None,
        };
        let local = self.locals[counter];
        // Logical indexing has different semantics from integer arithmetic.
        if local.index.is_none() && (local.tag.is_some() || !matches!(local.kind, INTEGER | DOUBLE))
        {
            return None;
        }
        Some(Key {
            vector,
            dimension,
            counter,
            source,
            shift,
        })
    }

    // A changing counter can still be proven valid by an explicit pair
    // of tests in the current iteration. Do not evaluate the tests again.
    pub(super) fn assume_bounds(&mut self, test: &Expr, truth: bool) {
        let Expr::Binary(op, a, b) = test else { return };
        if !matches!((truth, *op), (true, Op::AndThen) | (false, Op::OrElse)) {
            return;
        }
        for (low, high) in [(a, b), (b, a)] {
            let (Expr::Binary(lo, i, n), Expr::Binary(hi, j, size)) = (&**low, &**high) else {
                continue;
            };
            let (Expr::Scalar(id), Expr::Scalar(other), Expr::Size(name, vector)) =
                (&**i, &**j, &**size)
            else {
                continue;
            };
            let dimension = name.offset();
            let positive = matches!(
                (truth, *lo, bounds::literal(n)),
                (true, Op::Gt, Some(0))
                    | (true, Op::Ge, Some(1))
                    | (false, Op::Le, Some(0))
                    | (false, Op::Lt, Some(1))
            );
            let bounded = matches!(
                (truth, *hi),
                (true, Op::Le | Op::Lt) | (false, Op::Gt | Op::Ge)
            );
            if id != other || !positive || !bounded {
                continue;
            }
            let local = self.locals[*id];
            let value = if let Some(index) = local.index {
                index.one_based
            } else if local.kind == INTEGER && local.tag.is_none() {
                self.b.use_var(local.scalar)
            } else {
                continue;
            };
            let offset = self.b.ins().iadd_imm_s(value, -1);
            let key = Key {
                vector: *vector,
                dimension,
                counter: *id,
                source: None,
                shift: 0,
            };
            self.offsets.insert(self.b.current_block(), key, offset);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indirect_offset_tracks_control_flow_and_writes() {
        let key = Key {
            vector: 0,
            dimension: 1,
            counter: 2,
            source: Some((3, 1)),
            shift: -1,
        };
        let mut offsets = Offsets::default();
        let entry = Block::from_u32(0);
        let pass = Block::from_u32(1);
        let offset = Value::from_u32(0);
        offsets.insert(Some(entry), key, offset);
        offsets.guard(Some(entry), pass);
        offsets.invalidate(key.vector);
        assert_eq!(offsets.get(Some(pass), key), Some(offset));
        assert_eq!(offsets.get(Some(entry), key), None);
        assert_eq!(offsets.get(Some(pass), Key { shift: 0, ..key }), None);
        offsets.invalidate(3);
        assert_eq!(offsets.get(Some(pass), key), None);
        offsets.insert(Some(pass), key, offset);
        offsets.invalidate(key.counter);
        assert_eq!(offsets.get(Some(pass), key), None);
    }
}
