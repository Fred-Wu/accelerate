//! Loop unswitching for packed contractions. Split only tests of stable
//! bindings and elements. The original loop remains the common checked path.
use super::products::Nest;
use super::transform::Transform;
use super::{Emitter, Expr, I, InstBuilder, Stmt, Value};
use crate::ir::{
    Effects, Op, Sequence, forward_condition, forward_saved, same_cell, same_index, single,
    statements,
};
use crate::jit::{INTEGER, UNBOUND};

// Bound the number of versions before emitting any machine code.
const MAX_PATHS: usize = 64;

#[derive(Clone, Default)]
struct Path<'a> {
    moving: bool,
    tests: Vec<(&'a Expr, bool)>,
    body: Vec<Stmt>,
}

fn paths(stmt: &Stmt, effects: Effects) -> Option<Vec<Path<'_>>> {
    match stmt {
        Stmt::If(test, yes, no) => {
            let stable = effects.invariant(test);
            let mut result = Vec::new();
            for (take, arm) in [(true, Some(yes.as_ref())), (false, no.as_deref())] {
                let branches = if let Some(body) = arm {
                    paths(body, effects)?
                } else {
                    // The continuation may still contain a complete
                    // product using the value preceding this condition.
                    vec![Path::default()]
                };
                if branches.len() + result.len() > MAX_PATHS {
                    return None;
                }
                for mut path in branches {
                    if stable {
                        path.tests.insert(0, (test, take));
                    } else {
                        // A moving condition can select a version only
                        // when every visited position takes the same arm.
                        let predicate = if take {
                            test.clone()
                        } else {
                            Expr::Unary(Op::Not, Box::new(test.clone()))
                        };
                        let body = Stmt::Block(std::mem::take(&mut path.body));
                        path.moving = true;
                        path.body.push(Stmt::If(predicate, Box::new(body), None));
                    }
                    result.push(path);
                }
            }
            Some(result)
        }
        Stmt::For(id, seq, inner) => {
            let mut result = paths(inner, effects)?;
            for path in &mut result {
                let body = Stmt::Block(std::mem::take(&mut path.body));
                path.body.push(Stmt::For(*id, seq.clone(), Box::new(body)));
            }
            Some(result)
        }
        Stmt::Block(body) => {
            let mut result = vec![Path::default()];
            for stmt in body {
                let next = paths(stmt, effects)?;
                if result.len() * next.len() > MAX_PATHS {
                    return None;
                }
                // Clone a prefix only if a branch needs another version.
                // The common straight-line case moves each statement once.
                let mut branches = next.into_iter();
                let last = branches.next_back()?;
                let mut extra = Vec::new();
                for b in branches {
                    for a in &result {
                        let mut path = a.clone();
                        path.moving |= b.moving;
                        path.tests.extend_from_slice(&b.tests);
                        path.body.extend_from_slice(&b.body);
                        extra.push(path);
                    }
                }
                let mut prefixes = result.iter_mut();
                let tail = prefixes.next_back()?;
                for a in prefixes {
                    a.moving |= last.moving;
                    a.tests.extend_from_slice(&last.tests);
                    a.body.extend_from_slice(&last.body);
                }
                tail.moving |= last.moving;
                tail.tests.extend(last.tests);
                tail.body.extend(last.body);
                result.extend(extra);
            }
            Some(result)
        }
        _ => Some(vec![Path {
            moving: false,
            tests: Vec::new(),
            body: vec![stmt.clone()],
        }]),
    }
}

// A bound defined for each outer iteration can be a constant, a stable
// binding, a dimension, or the outer index itself. Substitute only whole
// endpoints. The original assignments publish the last iteration's values.
fn forward(stmt: &mut Stmt, defs: &[Stmt], mask: u64) -> Option<()> {
    let replace = |x: &mut Expr| {
        if let Expr::Scalar(id) = x
            && let Some(Stmt::Set(_, _, value)) = defs
                .iter()
                .rev()
                .find(|s| matches!(s, Stmt::Set(t, ..) if t == id))
        {
            // Sequence arithmetic has its own rounding rules. Only
            // substitute simple, already exact values into endpoints.
            if !matches!(value, Expr::Scalar(_) | Expr::Literal(..) | Expr::Size(..)) {
                return None;
            }
            *x = value.clone();
        }
        (x.bindings() & mask == 0).then_some(())
    };
    match stmt {
        Stmt::For(id, seq, inner) if mask & (1 << *id) == 0 => {
            match seq {
                Sequence::Range(a, b)
                | Sequence::Seq {
                    from: a,
                    to: b,
                    by: None,
                    ..
                } => {
                    replace(a)?;
                    replace(b)?;
                }
                Sequence::Count(n) => replace(n)?,
                Sequence::Seq {
                    from,
                    to,
                    by: Some(step),
                    ..
                } if step.bindings() & mask == 0 => {
                    replace(from)?;
                    replace(to)?;
                }
                _ => return None,
            }
            forward(inner, defs, mask)
        }
        Stmt::Block(body) => body.iter_mut().try_for_each(|s| forward(s, defs, mask)),
        Stmt::Set(id, at, x) if mask & (1 << *id) == 0 => {
            // A stable scalar may supply both an endpoint and a factor.
            // Substitution leaves the original assignment for final replay.
            for value in at.iter_mut().chain([x]) {
                if value.bindings() & mask != 0 {
                    forward_saved(value, defs, &mut 0)?;
                    if value.bindings() & mask != 0 {
                        return None;
                    }
                }
            }
            Some(())
        }
        Stmt::If(test, yes, None) if test.bindings() & mask == 0 => forward(yes, defs, mask),
        _ => None,
    }
}

fn stable_scalar(rhs: &Expr, counters: &[usize], effects: Effects) -> bool {
    matches!(rhs, Expr::Scalar(i) if counters.contains(i)) || effects.invariant(rhs)
}

// Put pass-local broadcasts alongside the other saved operands of
// the selected product. Only the copied plan changes. The original
// traversal handles empty spans and any failed guard.
fn pass_factors(body: &mut Vec<Stmt>, outer: usize, effects: Effects) -> Option<bool> {
    let Some((Stmt::For(mid, _, inner), setup)) = body.split_last_mut() else {
        return Some(false);
    };
    if setup.is_empty() {
        return Some(false);
    }
    let Stmt::Block(region) = &mut **inner else {
        return Some(false);
    };
    let writes = Effects::inspect(region).with_counter(*mid);
    let mut factors = Vec::new();
    let mut bounds = Vec::new();
    let mut moved = 0u64;
    let mut stayed = 0u64;
    for (index, stmt) in setup.iter().enumerate() {
        let Stmt::Set(id, at, rhs) = stmt else {
            continue;
        };
        if !at.is_empty() || stable_scalar(rhs, &[outer], effects) {
            if at.is_empty() {
                bounds.push(stmt.clone());
            }
            stayed |= 1 << id;
            continue;
        }
        let mut value = rhs.clone();
        forward_saved(&mut value, &setup[..index], &mut 0)?;
        if *id == outer || writes.writes(*id) || !effects.without_counter(outer).invariant(&value) {
            return None;
        }
        moved |= 1 << id;
        // Resolve stable scalars where this assignment occurs. Later
        // definitions stay outside the loop and must not reach this use.
        // Keep references to earlier factors in their original order.
        let mut captured = rhs.clone();
        forward_saved(&mut captured, &bounds, &mut 0)?;
        factors.push(Stmt::Set(*id, vec![], captured));
    }
    if moved & stayed != 0 {
        return None;
    }
    if moved != 0 {
        region.splice(..0, factors);
        body.retain(|s| !matches!(s,Stmt::Set(id,..) if moved & (1<<id)!=0));
    }
    Some(moved != 0)
}

fn prepare(body: &mut [Stmt], outer: usize, effects: Effects) -> Option<usize> {
    let n = body
        .iter()
        .take_while(|s| matches!(s, Stmt::Set(_, at, _) if at.is_empty()))
        .count();
    if n > 0 {
        let (defs, loops) = body.split_at_mut(n);
        let mut mask = 0;
        for def in &*defs {
            let Stmt::Set(id, _, rhs) = def else {
                return None;
            };
            if *id == outer || !stable_scalar(rhs, &[outer], effects) {
                return None;
            }
            mask |= 1 << *id;
        }
        for stmt in loops {
            forward(stmt, defs, mask)?;
        }
    }
    Some(n)
}

// Keep the reduction seed beside its loop. Other stable scalars can
// supply endpoints, coefficients and the final store. Check the whole
// nest for uses before their definition and conflicting stores.
fn middle_scalars(body: &mut [Stmt], outer: usize, effects: Effects) -> Option<Vec<Stmt>> {
    let mut defs = Vec::new();
    let Some(Stmt::For(mid, _, inner)) = body.last_mut() else {
        return Some(defs);
    };
    let Stmt::Block(block) = &mut **inner else {
        return Some(defs);
    };
    let Some(index) = block.iter().position(|s| matches!(s, Stmt::For(..))) else {
        return Some(defs);
    };
    let Stmt::For(_, seq, _) = &block[index] else {
        return None;
    };
    let Some((lo, hi)) = seq.bounds() else {
        return Some(defs);
    };
    let endpoints = [lo, hi].iter().fold(0u64, |bits, x| match x {
        Expr::Scalar(id) => bits | (1 << id),
        _ => bits,
    });
    let reduction = index + 1 < block.len();
    let writes = Effects::inspect(&block[index..]);
    let mut mask = 0u64;
    for stmt in &mut block[..index] {
        if let Stmt::Set(id, at, rhs) = stmt
            && at.is_empty()
        {
            if rhs.bindings() & mask != 0 {
                forward_saved(rhs, &defs, &mut 0)?;
            }
            if endpoints & (1 << *id) != 0 || (reduction && !writes.writes(*id)) {
                if *id == outer || *id == *mid || !stable_scalar(rhs, &[outer, *mid], effects) {
                    return None;
                }
                mask |= 1 << *id;
                defs.push(stmt.clone());
            }
        }
    }
    if mask != 0 {
        for stmt in &mut block[index..] {
            forward(stmt, &defs, mask)?;
        }
        let mut seen = 0;
        block.retain(|stmt| {
            seen += 1;
            seen > index || !matches!(stmt,Stmt::Set(id,..) if mask & (1<<id)!=0)
        });
        for stmt in body {
            forward(stmt, &[], mask)?;
        }
    }
    Some(defs)
}

// A conjunction may mention all axes even when its individual terms
// each need at most two. Stop before evaluating a later term if any
// earlier one failed. A genuinely three-axis scan would duplicate the
// full product and stays on the ordinary traversal.
fn preflight(nest: &mut Nest, test: Expr) -> Option<()> {
    let reads = test.bindings();
    if nest.axes.iter().all(|(axis, ..)| reads & (1 << axis) != 0) {
        let (left, right) = match test {
            Expr::Binary(Op::AndThen | Op::And, left, right) => (*left, *right),
            // A false disjunction requires both operands to be false.
            Expr::Unary(Op::Not, x) => match *x {
                Expr::Binary(Op::OrElse | Op::Or, left, right) => {
                    (Expr::Unary(Op::Not, left), Expr::Unary(Op::Not, right))
                }
                Expr::Unary(Op::Not, inner) => return preflight(nest, *inner),
                _ => return None,
            },
            _ => return None,
        };
        preflight(nest, left)?;
        preflight(nest, right)
    } else {
        if nest.active.len() >= MAX_PATHS {
            return None;
        }
        nest.active.push(test);
        Some(())
    }
}

// Extract predicates from the selected copy of the nest. Each test
// sees only assignments preceding it in this iteration. Keeping the
// predicates separate preserves short circuiting across different axes.
#[derive(Default)]
struct Predicates {
    checks: Vec<Expr>,
    inputs: u64,
    saved: Vec<Stmt>,
    saved_mask: u64,
}

impl Predicates {
    fn collect(
        &mut self,
        body: &mut Vec<Stmt>,
        stable: Effects,
        mut defs: Vec<Stmt>,
    ) -> Option<()> {
        let block = |stmt: Stmt| match stmt {
            Stmt::Block(body) => body,
            stmt => vec![stmt],
        };
        let mut candidates = Vec::new();
        let mut defined = 0u64;
        let mut blocked = 0u64;
        let mut rest = std::mem::take(body).into_iter();
        while let Some(stmt) = rest.next() {
            match stmt {
                Stmt::If(mut test, yes, None) => {
                    if self.checks.len() >= MAX_PATHS {
                        return None;
                    }
                    self.inputs |= forward_condition(&mut test, &defs)?;
                    if !stable.invariant(&test) {
                        return None;
                    }
                    self.checks.push(test);
                    // The selected arm and its continuation form one
                    // straight-line sequence after a successful scan.
                    let mut selected = block(*yes);
                    selected.extend(rest);
                    rest = selected.into_iter();
                }
                Stmt::For(id, sequence, inner) => {
                    let mut nested = block(*inner);
                    let writes = Effects::inspect(&nested).with_counter(id);
                    defs.retain(|s| matches!(s, Stmt::Set(slot,..) if !writes.writes(*slot)));
                    self.collect(&mut nested, stable.without_counter(id), defs.clone())?;
                    body.push(Stmt::For(id, sequence, Box::new(Stmt::Block(nested))));
                }
                stmt => {
                    if let Stmt::Set(id, at, rhs) = &stmt
                        && at.is_empty()
                    {
                        // A refinement can replace the preceding assignment
                        // only if that value was checked by an earlier scan
                        // or the new expression necessarily consumes it.
                        let bit = 1 << id;
                        let mut prior = defined & !self.inputs & bit;
                        let mut value = rhs.clone();
                        if forward_saved(&mut value, &defs, &mut prior).is_some()
                            && prior == 0
                            && stable.invariant(&value)
                        {
                            candidates.push((*id, value));
                        } else {
                            blocked |= bit;
                        }
                        defined |= bit;
                        self.inputs &= !bit;
                        defs.push(stmt.clone());
                    }
                    body.push(stmt);
                }
            }
        }
        // A group of predicate aliases can refer to earlier values of
        // each other. Keep every binding needed by the arithmetic, then
        // propagate that requirement to its dependencies until stable.
        let mut removable = self.inputs & defined & !(self.saved_mask | blocked);
        let selected = |s: &Stmt, mask: u64| matches!(s, Stmt::Set(id, at, _) if at.is_empty() && mask & (1 << id) != 0);
        loop {
            let before = removable;
            for stmt in &mut *body {
                if !selected(stmt, removable) && forward(stmt, &[], removable).is_none() {
                    let mut bits = removable;
                    while bits != 0 {
                        let bit = 1u64 << bits.trailing_zeros();
                        if forward(stmt, &[], bit).is_none() {
                            removable &= !bit;
                        }
                        bits &= !bit;
                    }
                }
            }
            if removable == 0 {
                return Some(());
            }
            if before == removable {
                break;
            }
        }
        body.retain(|s| !selected(s, removable));
        for (id, value) in candidates.into_iter().rev() {
            let bit = 1 << id;
            if removable & bit != 0 {
                self.saved_mask |= bit;
                self.saved.push(Stmt::Set(id, Vec::new(), value));
                removable &= !bit;
            }
        }
        Some(())
    }
}

fn same_sequence(a: &Sequence, b: &Sequence) -> bool {
    match (a, b) {
        (Sequence::Count(x), Sequence::Count(y)) => same_index(x, y),
        (Sequence::Range(a, b), Sequence::Range(c, d)) => same_index(a, c) && same_index(b, d),
        (
            Sequence::Seq {
                from: a,
                to: b,
                by: x,
                seq_int: p,
                order: o,
            },
            Sequence::Seq {
                from: c,
                to: d,
                by: y,
                seq_int: q,
                order: r,
            },
        ) => {
            p == q
                && o == r
                && same_index(a, c)
                && same_index(b, d)
                && match (x, y) {
                    (None, None) => true,
                    (Some(u), Some(v)) => same_index(u, v),
                    _ => false,
                }
        }
        _ => false,
    }
}

impl Emitter<'_, '_> {
    // A speculative layout, bound or predicate may read a promise that
    // the selected traversal skips. Commit reads only from the path taken.
    pub(super) fn product_reads(&mut self) -> Vec<Value> {
        self.locals
            .iter()
            .map(|local| self.b.use_var(local.read))
            .collect()
    }

    pub(super) fn restore_product_reads(&mut self, reads: &[Value]) {
        for (local, &value) in self.locals.iter().zip(reads) {
            self.b.def_var(local.read, value);
        }
    }

    fn prepared_nest<'a>(
        &self,
        outer: usize,
        seq: &'a Sequence,
        body: &'a [Stmt],
        effects: Effects,
        predicates: Predicates,
    ) -> Option<Nest<'a>> {
        let (product, init) = body.split_last()?;
        let mut nest = self.product_nest(outer, seq, product, predicates.inputs)?;
        for test in predicates.checks {
            preflight(&mut nest, test)?;
        }
        if init.is_empty() {
            return Some(nest);
        }
        let [Stmt::For(row, extent, fill)] = init else {
            return None;
        };
        // The matched update already proves the destination axes and
        // shifts. Initialization must cover exactly those cells.
        let (i, range, cell) = nest.update?;
        let Stmt::Set(dst, at, seed) = single(fill) else {
            return None;
        };
        if *row != i
            || !same_sequence(extent, range)
            || *dst != nest.product.dst
            || !same_cell(at, cell)
        {
            return None;
        }
        if effects.invariant(seed) {
            nest.seed = Some(seed);
        } else {
            let (Expr::Element(id, pos), map) = Transform::read(seed, effects)? else {
                return None;
            };
            if id != dst || !same_cell(at, pos) {
                return None;
            }
            nest.transforms[2] = Some(map);
        }
        Some(nest)
    }

    pub(in crate::jit) fn guarded_products(
        &mut self,
        outer: usize,
        seq: &Sequence,
        body: &Stmt,
        start: Value,
        ordinary: impl FnOnce(&mut Self) -> Option<()>,
    ) -> Option<()> {
        let effects = Effects::inspect(statements(body)).with_counter(outer);
        if !effects.nested
            || effects.transfer
            || self.checked_path
            || self.counts.is_some()
            || self.prefer_indexed()
            || !cfg!(any(target_arch = "aarch64", target_arch = "x86_64"))
        {
            return ordinary(self);
        }
        let Some(mut paths) = paths(body, effects) else {
            return ordinary(self);
        };
        let mut exits = None;
        for path in &mut paths {
            let mut predicates = Predicates::default();
            if path.moving
                && predicates
                    .collect(&mut path.body, effects.without_counter(outer), Vec::new())
                    .is_none()
            {
                continue;
            }
            let saved = std::mem::take(&mut predicates.saved);
            let mask = predicates.saved_mask;
            if mask != 0
                && (mask & (1 << outer) != 0
                    || path
                        .body
                        .iter_mut()
                        .any(|s| forward(s, &[], mask).is_none()))
            {
                continue;
            }
            let Some(moved) = pass_factors(&mut path.body, outer, effects) else {
                continue;
            };
            let Some(scalars) = middle_scalars(&mut path.body, outer, effects) else {
                continue;
            };
            let Some(n) = prepare(&mut path.body, outer, effects) else {
                continue;
            };
            if n == 0
                && !moved
                && scalars.is_empty()
                && path.tests.is_empty()
                && path.body.len() == 1
                && predicates.checks.is_empty()
            {
                continue;
            }
            let (defs, loops) = path.body.split_at(n);
            let Some(nest) = self.prepared_nest(outer, seq, loops, effects, predicates) else {
                continue;
            };
            let mut kinds = self.locals.iter().map(|l| l.kind).collect::<Vec<_>>();
            for (axis, ..) in nest.axes {
                kinds[axis] = INTEGER;
            }
            if defs.iter().chain(&scalars).chain(&saved).any(|stmt| {
                let Stmt::Set(id, _, x) = stmt else {
                    return true;
                };
                let kind = self.locals[*id].kind;
                let value = x.storage(&kinds).unwrap_or(UNBOUND);
                value == UNBOUND
                    || (kind != UNBOUND && kind != value)
                    || self.locals[*id].index.is_some()
            }) {
                continue;
            }
            let (fallback, done, reads) = exits.get_or_insert_with(|| {
                (
                    self.b.create_block(),
                    self.b.create_block(),
                    self.product_reads(),
                )
            });
            let next = self.b.create_block();
            for &(test, positive) in &path.tests {
                // A speculative condition can be invalid on a skipped
                // pass. Let the ordinary traversal decide whether it runs.
                let bail = std::mem::replace(&mut self.bail, *fallback);
                let test = self.condition(test)?;
                self.bail = bail;
                let ok = if positive {
                    test
                } else {
                    self.b.ins().icmp_imm_s(I::Equal, test, 0)
                };
                self.loop_test(ok, next);
            }
            // Forwarded coefficients must round the same way in a test,
            // a seed, an output expression and the final scalar bindings.
            // The dot product itself retains the requested arithmetic.
            let mode = self.arithmetic;
            let forwarded = defs.iter().chain(&scalars).any(|s| {
                matches!(
                    s,
                    Stmt::Set(_, _, Expr::Unary(..) | Expr::Binary(..) | Expr::Element(..))
                )
            });
            let capture = if forwarded {
                crate::jit::Arithmetic::Strict
            } else {
                mode
            };
            self.with_arithmetic(capture, |e| e.emit_product(nest, start, next, mode))?;
            self.with_strict_arithmetic(|e| {
                e.block(defs, None)?;
                e.block(&scalars, None)?;
                e.block(&saved, None)
            })?;
            self.b.ins().jump(*done, &[]);
            self.b.switch_to_block(next);
            self.restore_product_reads(reads);
        }
        if let Some((fallback, done, reads)) = exits {
            self.b.ins().jump(fallback, &[]);
            self.b.switch_to_block(fallback);
            self.restore_product_reads(&reads);
            ordinary(self)?;
            self.b.ins().jump(done, &[]);
            self.b.switch_to_block(done);
            Some(())
        } else {
            ordinary(self)
        }
    }
}
