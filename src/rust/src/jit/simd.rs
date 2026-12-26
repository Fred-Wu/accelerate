//! One packed loop for shape-checked maps and independent indexed loops.
//! The callers supply the addresses and prove both lanes are in bounds.
use super::{DOUBLE, Emitter, Expr, F64, I, I32, I64, InstBuilder, Local, Number, Stmt, Value};
use crate::jit::{lanes::Cells, range::LoopCost};
use crate::{INTEGER, functions::Target};

#[derive(Clone, Copy)]
pub(super) enum Input {
    Fresh,
    Scalar,
    Buffer(Stream),
    Narrow(Stream, i32),
    Gather(usize),
    Recycle(super::Variable),
    Steps(super::sequence::Items, Value),
    Row {
        first: Value,
        step: Value,
        kind: i32,
    },
    Shared(usize),
    Packed(Value),
}

#[derive(Clone, Copy)]
pub(super) struct Stream {
    pub base: Value,
    // Bytes between consecutive cells. None denotes contiguous doubles.
    pub pitch: Option<Value>,
}

impl Stream {
    fn cells(self, e: &mut Emitter, delta: Value) -> Cells {
        match self.pitch {
            None => {
                let bytes = e.b.ins().imul_imm_s(delta, 8);
                Cells::Pair(e.b.ins().iadd(self.base, bytes), 0)
            }
            Some(step) => {
                let bytes = e.b.ins().imul(delta, step);
                Cells::Strided(e.b.ins().iadd(self.base, bytes), step)
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Output {
    Buffer(Stream),
    Scatter(usize),
    Map(Value),
    Last,
}

// A write can feed a later read through a different subscript. Both
// expressions have already passed all of their own dimension checks.
pub(super) enum Alias {
    Parallel(Value),
    Crossing { gap: Value, step: Value },
}

impl Alias {
    fn forward(&self, e: &mut Emitter, delta: Value, new: Value, old: Value) -> Value {
        match *self {
            Self::Parallel(same) => e.b.ins().select(same, new, old),
            Self::Crossing { gap, step } => {
                let offset = e.b.ins().imul(delta, step);
                let lo = e.b.ins().iadd(gap, offset);
                let hi = e.b.ins().iadd(lo, step);
                let [a, b] = e.unpack_pair(new);
                let [x, y] = e.unpack_pair(old);
                let a = e.b.ins().select(lo, x, a);
                let b = e.b.ins().select(hi, y, b);
                e.pair(a, b)
            }
        }
    }
}

pub(super) struct Selector {
    pub stream: Stream,
    pub double: bool,
    pub limit: Value,
    pub scale: Value,
}

pub(super) struct Indirect {
    pub id: usize,
    pub base: Stream,
    pub axes: Vec<Selector>,
    // Reuse the validated addresses for a read-modify-write pair.
    pub destination: Option<[Value; 2]>,
}

impl Indirect {
    fn addresses(&self, e: &mut Emitter, delta: Value) -> Option<[Value; 2]> {
        let Cells::Strided(lo, step) = self.base.cells(e, delta) else {
            return None;
        };
        let mut addresses = [lo, e.b.ins().iadd(lo, step)];
        for axis in &self.axes {
            let Cells::Strided(a, step) = axis.stream.cells(e, delta) else {
                return None;
            };
            let b = e.b.ins().iadd(a, step);
            for (addr, p) in addresses.iter_mut().zip([a, b]) {
                let index = if axis.double {
                    let x = e.b.ins().load(F64, super::MEM, p, 0);
                    let (n, valid) = e.whole_number(x);
                    e.guard(valid);
                    n
                } else {
                    let raw = e.b.ins().load(I32, super::MEM, p, 0);
                    e.b.ins().uextend(I64, raw)
                };
                let i = e.b.ins().iadd_imm_s(index, -1);
                let valid = e.b.ins().icmp(I::UnsignedLessThan, i, axis.limit);
                e.guard(valid);
                let offset = e.b.ins().imul(i, axis.scale);
                *addr = e.b.ins().iadd(*addr, offset);
            }
        }
        Some(addresses)
    }
}

pub(super) struct Plan<'a> {
    pub indirect: Vec<Indirect>,
    pub selection: Option<(&'a Expr, Option<&'a Expr>)>,
    pub invert: bool,
    pub sizes: u64,
    pub scan: Option<(super::Variable, &'a str, bool)>,
    pub folds: Vec<super::reduction::Fold<'a>>,
    pub uses_prefix: bool,
    pub forwards: Vec<(usize, usize, Alias)>,
    pub inputs: Vec<Input>,
    // Register, original R slot, destination.
    pub outputs: Vec<(usize, usize, Output)>,
    reads: Vec<usize>,
    pub(super) statements: Vec<(usize, &'a Expr)>,
    pub(super) operations: usize,
}

pub(super) fn square<'a>(target: &Target, args: &'a [Expr]) -> Option<&'a Expr> {
    match args {
        [base, Expr::Literal(2., DOUBLE | INTEGER)] if target.power => Some(base),
        _ => None,
    }
}

// Only operations that propagate a missing double through every enclosing
// expression can defer the validity check to the next assignment.
// Count the numeric operations while proving that every access is safe.
pub(super) fn arithmetic_cost(
    expr: &Expr,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    arithmetic(expr, None, access)
}

// Only move packed terms past definitions that cannot change their
// inputs, including every subscript and the base of a square.
pub(super) fn unchanged(expr: &Expr, writes: super::dependence::Effects) -> bool {
    arithmetic(expr, Some(&mut 0), &mut |id, at| {
        !writes.writes(id) && at.iter().all(|x| writes.invariant(x))
    })
    .is_some()
}

// These operations can discard a NaN. Check inputs before using them.
pub(super) fn tests_values(op: &str) -> bool {
    matches!(
        op,
        "min" | "max" | "==" | "!=" | "<" | "<=" | ">" | ">=" | "&" | "|" | "xor"
    )
}

pub(super) fn arithmetic(
    expr: &Expr,
    mut sizes: Option<&mut u64>,
    access: &mut impl FnMut(usize, &[Expr]) -> bool,
) -> Option<usize> {
    match expr {
        Expr::Literal(_, kind) if sizes.is_some() || *kind == DOUBLE => Some(0),
        Expr::Size(_, id) => {
            *sizes? |= 1 << id;
            Some(0)
        }
        Expr::Scalar(id) => access(*id, &[]).then_some(0),
        Expr::Element(id, at) => access(*id, at).then_some(0),
        Expr::Call(target, args) => Some(1 + arithmetic(square(target, args)?, sizes, access)?),
        Expr::Unary(op, x)
            if matches!(op.as_str(), "+" | "-" | "abs") || (sizes.is_some() && op == "!") =>
        {
            Some(1 + arithmetic(x, sizes.as_deref_mut(), access)?)
        }
        Expr::Binary(op, x, y)
            if matches!(op.as_str(), "+" | "-" | "*" | "/")
                || (sizes.is_some() && tests_values(op)) =>
        {
            // Allow less duplication for a high-latency packed divide.
            let cost = if op == "/" { 4 } else { 1 };
            Some(
                cost + arithmetic(x, sizes.as_deref_mut(), access)? + arithmetic(y, sizes, access)?,
            )
        }
        _ => None,
    }
}

impl<'a> Plan<'a> {
    pub(super) fn analyze(
        slots: usize,
        body: &'a [Stmt],
        output: Option<usize>,
        mut access: impl FnMut(usize, &[Expr], bool) -> Option<usize>,
    ) -> Option<Self> {
        let mut plan = Self::new(slots)?;
        plan.scan(body, output, &mut access)?;
        Some(plan)
    }

    pub(super) fn new(slots: usize) -> Option<Self> {
        if !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            return None;
        }
        Some(Self {
            indirect: Vec::new(),
            selection: None,
            invert: false,
            sizes: 0,
            scan: None,
            folds: Vec::new(),
            uses_prefix: false,
            forwards: Vec::new(),
            inputs: vec![Input::Fresh; slots],
            outputs: Vec::new(),
            reads: Vec::new(),
            statements: Vec::new(),
            operations: 0,
        })
    }

    fn cost(&self) -> LoopCost {
        // Budget for a comparison and mask update per assignment.
        // Scalar broadcasts live across copies.
        LoopCost {
            operations: self.operations
                + self.outputs.len()
                + 2 * (self.statements.len() - self.folds.len()),
            loads: self
                .inputs
                .iter()
                .map(|i| match i {
                    Input::Gather(..) => 4,
                    Input::Recycle(_)
                    | Input::Narrow(..)
                    | Input::Row { .. }
                    | Input::Buffer(Stream { pitch: Some(_), .. }) => 2,
                    Input::Buffer(_) => 1,
                    _ => 0,
                })
                .sum(),
            live: 1
                + self.folds.len()
                + self
                    .inputs
                    .iter()
                    .filter(|i| matches!(i, Input::Scalar | Input::Packed(_)))
                    .count(),
        }
    }

    fn unroll_factor(&self) -> i64 {
        let ordered = !self.folds.is_empty() || self.scan.is_some();
        let cost = self.cost();
        let factor = cost.factor(ordered);
        // AArch64 can cover a second pair across contiguous streams.
        // Allow for three additional validity chains and avoid duplicating
        // a chain of assignments to the same destination.
        if cfg!(target_arch = "aarch64")
            && factor == 1
            && !ordered
            && self.forwards.is_empty()
            && cost.operations + cost.loads <= 32
            && cost.live + 2 * cost.loads + 3 <= super::range::registers(true)
            && self.statements.len() == self.outputs.len()
            && self
                .outputs
                .iter()
                .filter(|(_, _, out)| matches!(out, Output::Buffer(Stream { pitch: None, .. })))
                .count()
                >= 2
        {
            return 2;
        }
        factor
    }

    pub(super) fn scan(
        &mut self,
        body: &'a [Stmt],
        output: Option<usize>,
        access: &mut impl FnMut(usize, &[Expr], bool) -> Option<usize>,
    ) -> Option<()> {
        for stmt in body {
            let (id, indices, rhs) = match stmt {
                Stmt::Block(stmts) => {
                    self.scan(stmts, output, access)?;
                    continue;
                }
                Stmt::Set(id, at, rhs) => (*id, at.as_slice(), rhs),
                Stmt::Output(rhs) => (output?, &[][..], rhs),
                _ => return None,
            };
            self.scan_value(id, indices, rhs, output.is_some(), access)?;
        }
        Some(())
    }

    pub(super) fn scan_value(
        &mut self,
        id: usize,
        indices: &[Expr],
        rhs: &'a Expr,
        typed: bool,
        access: &mut impl FnMut(usize, &[Expr], bool) -> Option<usize>,
    ) -> Option<()> {
        // Visit elements in the same order as expr(), including a
        // single read for a squared base.
        let mut tested_scalars = 0u64;
        let mut read = |id: usize, at: &[Expr]| {
            let Some(reg) = access(id, at, false) else {
                return false;
            };
            if !at.is_empty() {
                self.reads.push(reg);
            } else if self.selection.is_some() {
                tested_scalars |= 1 << id;
            }
            true
        };
        if let Some(fold) = self.folds.iter().find(|f| f.id == id) {
            for step in &fold.steps {
                self.operations += 1 + arithmetic(step.term, Some(&mut self.sizes), &mut read)?;
            }
        } else {
            self.operations += arithmetic(rhs, typed.then_some(&mut self.sizes), &mut read)?;
        }
        if let Some((yes, no)) = self.selection {
            // Both arms may reuse operands that the predicate already
            // evaluated. No other argument, index or cell can be forced.
            let tested = self.reads.len();
            let mut sizes = 0;
            for branch in [Some(yes), no].into_iter().flatten() {
                self.operations += arithmetic(branch, Some(&mut sizes), &mut |src, at| {
                    if at.is_empty() {
                        return tested_scalars & (1 << src) != 0;
                    }
                    let Some(reg) = access(src, at, false) else {
                        return false;
                    };
                    if !self.reads[..tested].contains(&reg) {
                        return false;
                    }
                    self.reads.push(reg);
                    true
                })?;
            }
            if sizes & !self.sizes != 0 {
                return None;
            }
        }
        self.statements.push((access(id, indices, true)?, rhs));
        Some(())
    }
}

impl Emitter<'_, '_> {
    pub(super) fn packed_body(
        &mut self,
        plan: &Plan,
        delta: Value,
        descending: Option<Value>,
        propagate: bool,
    ) -> Option<Vec<Local>> {
        let clean = self.b.ins().iconst(I32, 0);
        let empty = self.b.ins().f64const(0.);
        let mut packed = Vec::with_capacity(plan.inputs.len());
        for (id, input) in plan.inputs.iter().copied().enumerate() {
            let mut kind = DOUBLE;
            let value = match input {
                // A complete fill may have uninitialised output storage.
                Input::Fresh => self.broadcast(empty),
                Input::Scalar => {
                    let local = self.locals[id];
                    kind = local.kind;
                    let scalar = if let Some(index) = local.index {
                        kind = INTEGER;
                        self.b.ins().fcvt_from_sint(F64, index.one_based)
                    } else {
                        self.scalar_value(local)
                    };
                    self.broadcast(scalar)
                }
                Input::Row {
                    first,
                    step,
                    kind: ty,
                } => {
                    kind = ty;
                    let offset = self.b.ins().imul(delta, step);
                    let lo = self.b.ins().iadd(first, offset);
                    let hi = self.b.ins().iadd(lo, step);
                    let lo = self.b.ins().fcvt_from_sint(F64, lo);
                    let hi = self.b.ins().fcvt_from_sint(F64, hi);
                    self.pair(lo, hi)
                }
                Input::Steps(items, start) => {
                    let lo = self.b.ins().iadd(start, delta);
                    let hi = self.b.ins().iadd_imm_s(lo, 1);
                    let a = self.step_value(items, lo);
                    let b = self.step_value(items, hi);
                    self.pair(a, b)
                }
                Input::Gather(pos) => {
                    let indirect = &plan.indirect[pos];
                    let source = indirect.id;
                    kind = self.locals[source].kind;
                    let [lo, hi] = match indirect.destination {
                        Some(pair) => pair,
                        None => indirect.addresses(self, delta)?,
                    };
                    let mut load = |address| {
                        let item = self.load_element(source, address);
                        if kind != DOUBLE {
                            self.require_value(item);
                        }
                        item.0
                    };
                    let a = load(lo);
                    let b = load(hi);
                    self.pair(a, b)
                }
                Input::Narrow(stream, ty) => {
                    kind = ty;
                    let Cells::Strided(lo, step) = stream.cells(self, delta) else {
                        return None;
                    };
                    let hi = self.b.ins().iadd(lo, step);
                    let mut load = |address| {
                        let x = self.b.ins().load(I32, super::MEM, address, 0);
                        // A skipped cell is copied unchanged, including the
                        // integer NA sentinel. The predicate still checks it
                        // when it also supplies the comparison input.
                        if !matches!(plan.selection, Some((_, None))) || plan.reads.contains(&id) {
                            let valid = self.b.ins().icmp_imm_s(I::NotEqual, x, i32::MIN as i64);
                            self.guard(valid);
                        }
                        self.b.ins().fcvt_from_sint(F64, x)
                    };
                    let a = load(lo);
                    let b = load(hi);
                    self.pair(a, b)
                }
                Input::Recycle(cursor) => {
                    kind = self.locals[id].kind;
                    let len = self.locals[id].buffer?.1;
                    let zero = self.b.ins().iconst(I64, 0);
                    let mut next = || {
                        let pos = self.recycle_index(cursor, len, zero);
                        let address = self.element_address(id, pos);
                        let item = self.load_element(id, address);
                        if kind != DOUBLE {
                            self.require_value(item);
                        }
                        item.0
                    };
                    let lo = next();
                    let hi = next();
                    self.pair(lo, hi)
                }
                Input::Packed(value) => value,
                Input::Shared(owner) => {
                    kind = self.locals[owner].kind;
                    self.scalar_value(packed[owner])
                }
                Input::Buffer(stream) => {
                    let cells = stream.cells(self, delta);
                    self.load_cells(cells)
                }
            };
            // Integer and logical inputs are widened exactly for the packed
            // arithmetic. Retain their R type for intermediate overflow checks.
            let mut local = Local::new(self.b, 0, Number(value, DOUBLE), clean);
            local.kind = kind;
            if id < self.locals.len() && plan.sizes & (1 << id) != 0 {
                local.buffer = self.locals[id].buffer;
            }
            packed.push(local);
        }
        for &(reg, id, output) in &plan.outputs {
            if matches!(output, Output::Buffer(_) | Output::Scatter(_)) {
                packed[reg].kind = self.locals[id].kind;
            }
        }
        let original = std::mem::replace(&mut self.locals, packed);
        self.packed_reads.extend(plan.reads.iter().rev());
        for &(id, rhs) in &plan.statements {
            if let Some(fold) = plan.folds.iter().find(|f| f.id == id) {
                self.fold_pair(fold, original[id], descending?)?;
                continue;
            }
            let mut result = self.expr(rhs)?;
            if let Some((yes, no)) = plan.selection {
                let test = self.truth(result.0);
                let test = if plan.invert {
                    self.b.ins().bnot(test)
                } else {
                    test
                };
                let kind = self.locals[id].kind;
                let mut arm = |expr: &Expr, invert: bool| {
                    let mask = if invert {
                        self.b.ins().bnot(test)
                    } else {
                        test
                    };
                    self.lane_mask.as_mut()?.active = Some(mask);
                    let value = self.expr(expr)?.for_cell(kind)?.0;
                    if !matches!(expr, Expr::Literal(..) | Expr::Element(..)) {
                        self.check_lanes(value);
                    }
                    self.lane_mask.as_mut()?.active = None;
                    Some(value)
                };
                let left = arm(yes, false)?;
                let right = if let Some(no) = no {
                    arm(no, true)?
                } else {
                    let selected = self.b.ins().vany_true(test);
                    let dirty = self.b.ins().uextend(I32, selected);
                    self.b.def_var(self.locals[id].dirty, dirty);
                    self.scalar_value(self.locals[id])
                };
                result = Number(self.select_pair(test, left, right), kind);
            }
            if let Some((sum, op, reversed)) = plan.scan {
                let reverse = descending?;
                let product = super::arithmetic::multiply(rhs) && matches!(op, "+" | "-");
                let [first, second] = self.ordered_items(result.0, Some(reverse), product);
                let mut acc = self.b.use_var(sum);
                let mut step = |x| {
                    let (s, t) = (Number(acc, DOUBLE), Number(x, result.1));
                    acc = if reversed {
                        self.infix(op, t, s, [product, false])?
                    } else {
                        self.infix(op, s, t, [false, product])?
                    }
                    .0;
                    Some(acc)
                };
                let first = step(first)?;
                let second = step(second)?;
                self.b.def_var(sum, second);
                let lo = self.b.ins().select(reverse, second, first);
                let hi = self.b.ins().select(reverse, first, second);
                result = Number(self.pair(lo, hi), DOUBLE);
            }
            if plan.selection.is_none() && (plan.scan.is_some() || !propagate) {
                self.check_lanes(result.0);
            }
            // A store into a double buffer promotes integer data. Only
            // temporary scalar bindings retain the expression's type.
            if id < original.len() {
                self.locals[id].kind = result.1;
            } else {
                result = result.for_cell(self.locals[id].kind)?;
            }
            self.b.def_var(self.locals[id].scalar, result.0);
            for (src, dst, alias) in &plan.forwards {
                if *src == id {
                    let old = self.scalar_value(self.locals[*dst]);
                    let value = alias.forward(self, delta, result.0, old);
                    self.b.def_var(self.locals[*dst].scalar, value);
                }
            }
        }
        debug_assert!(self.packed_reads.is_empty());
        let packed = std::mem::replace(&mut self.locals, original);
        Some(packed)
    }

    // The original scalar loop handles an odd tail and failed proofs.
    pub(super) fn simd_prefix(
        &mut self,
        mut plan: Plan,
        count: Value,
        direction: Value,
        revisit: bool,
    ) -> Option<Value> {
        let zero = self.b.ins().iconst(I64, 0);
        let limit = self.b.ins().band_imm_s(count, -2);
        let descending = self.b.ins().icmp_imm_s(I::SignedLessThan, direction, 0);
        let propagate = matches!(plan.statements.as_slice(), [(_, x)] if self.propagates(x))
            && plan.folds.is_empty()
            && matches!(
                plan.outputs.as_slice(),
                [(_, _, Output::Map(_) | Output::Buffer(_))]
            );
        if !revisit && self.can_sum(&plan) {
            return self.sum_folds(plan, limit, direction);
        }
        let factor = plan.unroll_factor();
        let conflict = plan
            .outputs
            .iter()
            .any(|(_, _, o)| matches!(o, Output::Scatter(_)))
            .then(|| (self.b.create_block(), super::variable(self.b, zero)));
        let emit = |this: &mut Self, k| {
            let k = if let Some(offset) = this.map_start {
                this.b.ins().iadd(offset, k)
            } else {
                k
            };
            let delta = this.b.ins().imul(k, direction);
            // Check for conflicts before changing either lane, including
            // scalar recurrences. The checked loop resumes at this pair.
            if let Some((tail, processed)) = conflict {
                this.b.def_var(processed, k);
                for &(_, _, out) in &plan.outputs {
                    if let Output::Scatter(pos) = out {
                        let [x, y] = plan.indirect[pos].addresses(this, delta)?;
                        let distinct = this.b.ins().icmp(I::NotEqual, x, y);
                        this.loop_test(distinct, tail);
                        plan.indirect[pos].destination = Some([x, y]);
                    }
                }
            }
            let packed = this.packed_body(&plan, delta, Some(descending), propagate)?;
            for &(register, id, output) in &plan.outputs {
                let value = this.scalar_value(packed[register]);
                let kind = packed[register].kind;
                let stream = match output {
                    Output::Buffer(stream) => stream,
                    Output::Scatter(pos) => {
                        let [x, y] = plan.indirect[pos].destination?;
                        let [a, b] = this.unpack_pair(value);
                        this.store(x, kind, a);
                        this.store(y, kind, b);
                        this.write(id);
                        continue;
                    }
                    Output::Map(base) => Stream {
                        base,
                        pitch: (kind != DOUBLE).then(|| this.b.ins().iconst(I64, 4)),
                    },
                    Output::Last => {
                        let [lo, hi] = this.unpack_pair(value);
                        let last = this.b.ins().select(descending, lo, hi);
                        let mask = this.lane_mask.take();
                        this.assign(id, &[], Number(last, packed[register].kind))?;
                        this.lane_mask = mask;
                        continue;
                    }
                };
                let cells = stream.cells(this, delta);
                if kind == DOUBLE {
                    this.store_cells(cells, value);
                } else {
                    let Cells::Strided(lo, step) = cells else {
                        return None;
                    };
                    let hi = this.b.ins().iadd(lo, step);
                    let [a, b] = this.unpack_pair(value);
                    this.store(lo, kind, a);
                    this.store(hi, kind, b);
                }
                if matches!(plan.selection, Some((_, None))) {
                    this.offsets.invalidate(id);
                    let selected = this.b.use_var(packed[register].dirty);
                    for flag in [this.locals[id].read, this.locals[id].dirty] {
                        let prior = this.b.use_var(flag);
                        let changed = this.b.ins().bor(prior, selected);
                        this.b.def_var(flag, changed);
                    }
                } else {
                    this.write(id);
                }
            }
            Some(())
        };
        let mut completed = limit;
        if let Some((tail, processed)) = conflict {
            self.with_pairs(|this| {
                this.for_range(zero, limit, 2, emit)?;
                this.b.def_var(processed, limit);
                this.b.ins().jump(tail, &[]);
                this.b.switch_to_block(tail);
                Some(())
            })?;
            completed = self.b.use_var(processed);
        } else if revisit {
            // Visit the recently read end of a panel first. Each tile
            // streams forward. Keep the last tile (including the last
            // pair) in place for scalar outputs and the odd tail.
            let rows = super::hardware::HOST.revisit;
            let step = self.b.ins().iconst(I64, rows);
            let prev = self.b.ins().iadd_imm_s(limit, -1);
            let full = self.b.ins().band_imm_s(prev, -rows);
            self.block_range(zero, limit, step, |this, (a, b)| {
                this.count_one(this.blocked_panels);
                let tail = this.b.ins().icmp(I::Equal, b, limit);
                let x = this.b.ins().isub(full, b);
                let y = this.b.ins().isub(full, a);
                let start = this.b.ins().select(tail, a, x);
                let end = this.b.ins().select(tail, b, y);
                this.pair_range(start, end, factor, emit)
            })?;
        } else {
            self.pair_range(zero, limit, factor, emit)?;
        }
        for fold in &plan.folds {
            let local = self.locals[fold.id];
            if local.kind == DOUBLE {
                let sum = self.scalar_value(local);
                self.checked(sum, DOUBLE);
            }
            self.write(fold.id);
        }
        self.add_count(self.simd_elements, completed);
        Some(completed)
    }
}
