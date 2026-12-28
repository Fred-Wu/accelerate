//! Loop versioning across independent destination columns. Resolve stable
//! scalar branches against the current invocation and prove the complete
//! address ranges before scheduling any stores. The original Cranelift
//! loop runs the suffix, including the last definition of every live local.
pub(crate) mod contraction;
pub(crate) mod sweep;

use super::MatrixInput;
use crate::Slot;
use crate::ir::{Effects, Expr, Op, Sequence, Stmt, cell, cost::prepared, shifted, statements};
use crate::syntax::Program;
use crate::{DOUBLE, FILLS, INDEX, VECTOR, WRITE};

#[derive(Clone, Copy)]
struct Domain<'a> {
    slots: &'a [Slot],
    effects: Effects,
    j: usize,
    dst: usize,
    cols: usize,
    rows: usize,
    fuse: bool,
    roles: &'a [u8],
    selected: bool,
    planned_product: bool,
    transposed: bool,
    counted_axes: u64,
    post_tested: u64,
}

fn scalar(x: &Expr, id: usize) -> bool {
    matches!(x, Expr::Scalar(s) if *s == id)
}

fn number(n: i64) -> Expr {
    Expr::Literal(n as f64, crate::INTEGER)
}

fn unequal(test: &Expr, value: i64) -> Option<&Expr> {
    let Expr::Binary(Op::Ne, a, b) = test else {
        return None;
    };
    if super::literal(b) == Some(value) {
        Some(a)
    } else if super::literal(a) == Some(value) {
        Some(b)
    } else {
        None
    }
}

fn element(x: &Expr, id: usize, i: usize, j: usize) -> bool {
    matches!(x, Expr::Element(s, at) if *s == id && cell(at,i,j))
}

// Identify a factor by its role, preserving the surrounding expression
// and the rounding point of the multiplication.
fn other_factor<'a>(a: &'a Expr, b: &'a Expr, known: impl Fn(&Expr) -> bool) -> Option<&'a Expr> {
    if known(a) {
        Some(b)
    } else {
        known(b).then_some(a)
    }
}

// Resolve only already prepared scalars and fixed extents. Preserve R's
// short circuiting, intermediate integer checks and signed double zero.
// Leave expressions subject to contraction to the original emitter.
fn stable(d: &Domain, x: &Expr) -> Option<(f64, i32)> {
    use crate::{INTEGER, LOGICAL, ir::Dimension};
    let value = |x| stable(d, x);
    let (n, kind) = match x {
        Expr::Literal(n, kind) => (*n, *kind),
        Expr::Scalar(s) if !d.effects.writes(*s) => (d.slots[*s].scalar, d.slots[*s].kind),
        Expr::Size(dim, s) if d.slots[*s].kind != crate::UNBOUND => {
            let slot = d.slots[*s];
            let n = match dim {
                Dimension::Length => slot.len,
                Dimension::Rows if slot.matrix != 0 => slot.rows,
                Dimension::Columns if slot.matrix != 0 => slot.cols,
                _ => return None,
            };
            (f64::from(n), INTEGER)
        }
        Expr::Unary(op, x) => {
            let (n, ty) = value(x)?;
            let result = match op {
                Op::Not => f64::from(n == 0.),
                Op::Sub => -n,
                Op::Add => n,
                Op::Abs => n.abs(),
                Op::Finite => f64::from(n.is_finite()),
                Op::Infinite => f64::from(n.is_infinite()),
                Op::IsNa | Op::IsNan => 0.,
                _ => return None,
            };
            (result, op.result(ty, ty))
        }
        Expr::Binary(op, lhs, rhs) => {
            let (a, left) = value(lhs)?;
            match op {
                Op::AndThen if a == 0. => return Some((0., LOGICAL)),
                Op::OrElse if a != 0. => return Some((1., LOGICAL)),
                Op::Add | Op::Sub if d.fuse && (super::multiply(lhs) || super::multiply(rhs)) => {
                    return None;
                }
                _ => {}
            }
            let (b, right) = value(rhs)?;
            let result = match op {
                Op::AndThen | Op::And => f64::from(a != 0. && b != 0.),
                Op::OrElse | Op::Or => f64::from(a != 0. || b != 0.),
                Op::Xor => f64::from((a != 0.) != (b != 0.)),
                Op::Eq => f64::from(a == b),
                Op::Ne => f64::from(a != b),
                Op::Lt => f64::from(a < b),
                Op::Gt => f64::from(a > b),
                Op::Le => f64::from(a <= b),
                Op::Ge => f64::from(a >= b),
                Op::Add => a + b,
                Op::Sub => a - b,
                Op::Mul => a * b,
                Op::Div => a / b,
                Op::Min => {
                    if b < a {
                        b
                    } else {
                        a
                    }
                }
                Op::Max => {
                    if b > a {
                        b
                    } else {
                        a
                    }
                }
                _ => return None,
            };
            (result, op.result(left, right))
        }
        _ => return None,
    };
    match kind {
        INTEGER if n.abs() <= f64::from(i32::MAX) => Some((f64::from(n as i32), kind)),
        DOUBLE | LOGICAL if !n.is_nan() => Some((n, kind)),
        _ => None,
    }
}

// A traversal is described in logical positions. Check the last
// *visited* coordinate, since seq(..., by=) can stop before its bound.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct Axis {
    pub len: usize,
    pub first: usize,
    pub step: i64,
}

impl Axis {
    fn dense(len: usize) -> Self {
        Self {
            len,
            first: 0,
            step: 1,
        }
    }

    pub fn at(self, pos: usize) -> usize {
        debug_assert!(pos < self.len);
        (self.first as i64 + self.step * pos as i64) as usize
    }

    fn shifted(self, delta: i64) -> Option<usize> {
        let lo = self.first.min(self.at(self.len - 1));
        if lo as i64 + delta < 0 {
            return None;
        }
        (self.bound() as i64 + delta).try_into().ok()
    }

    fn bound(self) -> usize {
        self.first.max(self.at(self.len - 1)) + 1
    }
}

impl Domain<'_> {
    // Workers use coordinates only. The original suffix publishes the
    // index type, including seq.int's special case for a singleton.
    fn stride(&self, seq: &Sequence, reverse: bool) -> Option<i64> {
        match seq {
            Sequence::Seq { by: Some(x), .. } if self.effects.invariant(x) => {
                prepared(x, self.slots)
            }
            Sequence::Seq { by: Some(_), .. } => None,
            _ => Some(if reverse { -1 } else { 1 }),
        }
    }

    fn unit_step(&self, seq: &Sequence, reverse: bool) -> bool {
        self.stride(seq, reverse) == Some(if reverse { -1 } else { 1 })
    }

    fn axis(&self, seq: &Sequence) -> Option<Axis> {
        let (lo, hi) = seq.bounds()?;
        let first = self.size(lo)?.checked_sub(1)?;
        let last = self.size(hi)?.checked_sub(1)?;
        let step = self.stride(seq, first > last)?;
        if step == 0 || (first != last && (step < 0) != (first > last)) {
            return None;
        }
        let len = 1 + first.abs_diff(last) / step.unsigned_abs() as usize;
        Some(Axis { len, first, step })
    }

    fn destination(
        &self,
        id: usize,
        at: &[Expr],
        i: usize,
        axes: [Axis; 2],
    ) -> Option<MatrixInput> {
        let (dst, delta) = MatrixInput::subscripts(id, at, i, self.j)?;
        if !matches!(self.slots[id].kind, DOUBLE | crate::INTEGER)
            || self.roles[id] & (VECTOR | WRITE | FILLS) != VECTOR | WRITE
            || dst.transposed != self.transposed
        {
            return None;
        }
        Self { dst: id, ..*self }.view(dst, delta, axes)
    }

    // Canonicalise a proved induction for scheduling only. The original
    // loop still executes the suffix with its own test, step and exit.
    fn counted(&self, plan: &super::Counted, init: &Expr, outer: bool) -> Option<Sequence> {
        if !plan.selectors.0.is_empty() || !self.effects.invariant(plan.step.0) {
            return None;
        }
        let step = prepared(plan.step.0, self.slots)?;
        let step = if plan.step.1 { -step } else { step };
        if !outer && (!self.effects.invariant(init) || !self.effects.invariant(plan.stop)) {
            return self.moving(plan, init, step);
        }
        if !self.effects.invariant(plan.stop) {
            return None;
        }
        let first = prepared(init, self.slots)?;
        let bound = prepared(plan.stop, self.slots)?;
        let count = i64::try_from(plan.visits(first, bound, step)?).ok()?;
        if count == 0 || step == 0 {
            return None;
        }
        let exit = first.checked_add(step.checked_mul(count)?)?;
        if exit.unsigned_abs() > i32::MAX as u64 {
            return None;
        }
        let start = first + if plan.leading { step } else { 0 };
        let end = exit - if plan.leading { 0 } else { step };
        if start.min(end) < 1 || start.max(end) > i32::MAX as i64 {
            return None;
        }
        Some(Self::sequence(number(start), number(end), step))
    }

    // An enclosing index can move either end of a triangle. Normalise
    // only unit steps. The row or sweep proof must still identify the
    // enclosing counter, direction, and both ends of the visited range.
    fn moving(&self, plan: &super::Counted, init: &Expr, step: i64) -> Option<Sequence> {
        let inclusive = match (step, plan.enter) {
            (1, Op::Le) | (-1, Op::Ge) => true,
            (1, Op::Lt) | (-1, Op::Gt) | (1 | -1, Op::Ne) => false,
            _ => return None,
        };
        let endpoint = |x: &Expr, delta: i64| {
            if self.effects.invariant(x) {
                let n = prepared(x, self.slots)? + delta;
                return (1..i64::from(i32::MAX)).contains(&n).then(|| number(n));
            }
            let (id, shift) = shifted(x)?;
            // A matrix with multiple rows and columns leaves room for
            // one step beyond either edge in R's integer range.
            if id == plan.id || shift.abs() > 1 || (shift + delta).abs() > 1 {
                return None;
            }
            let base = Expr::Scalar(id);
            Some(match shift + delta {
                0 => base,
                n => Expr::Binary(Op::Add, Box::new(base), Box::new(number(n))),
            })
        };
        let advance = if plan.leading { step } else { 0 };
        let from = endpoint(init, advance)?;
        let to = endpoint(plan.stop, advance - if inclusive { 0 } else { step })?;
        Some(Self::sequence(from, to, step))
    }

    fn sequence(from: Expr, to: Expr, step: i64) -> Sequence {
        Sequence::Seq {
            from,
            to,
            by: Some(number(step)),
            seq_int: true,
            order: [0, 1, 2],
        }
    }

    fn select(&mut self, stmt: &Stmt) -> Option<Vec<Stmt>> {
        let mut out = Vec::new();
        for stmt in statements(stmt) {
            match stmt {
                Stmt::Block(_) => out.extend(self.select(stmt)?),
                Stmt::If(test, yes, no) => {
                    if let Some((v, _)) = stable(self, test) {
                        self.selected = true;
                        if v != 0. {
                            out.extend(self.select(yes)?);
                        } else if let Some(other) = no {
                            out.extend(self.select(other)?);
                        }
                    } else if no.is_none() {
                        out.push(Stmt::If(
                            test.clone(),
                            Box::new(Stmt::Block(self.select(yes)?)),
                            None,
                        ));
                    } else {
                        return None;
                    }
                }
                Stmt::For(i, seq, inner) => out.push(Stmt::For(
                    *i,
                    seq.clone(),
                    Box::new(Stmt::Block(self.select(inner)?)),
                )),
                Stmt::While(test, body) => {
                    let plan = super::Counted::parse(test.as_ref(), body, false)?;
                    let Stmt::Set(id, at, init) = out.pop()? else {
                        return None;
                    };
                    if id != plan.id || !at.is_empty() {
                        return None;
                    }
                    let seq = self.counted(&plan, &init, false)?;
                    self.counted_axes |= 1 << id;
                    if plan.after {
                        self.post_tested |= 1 << id;
                    }
                    let body = self.select(&Stmt::Block(plan.payload.to_vec()))?;
                    out.push(Stmt::For(id, seq, Box::new(Stmt::Block(body))));
                    self.selected = true;
                }
                Stmt::Set(s, at, _) if self.roles[*s] & INDEX == 0 => {
                    if !at.is_empty() {
                        self.dst = *s;
                    }
                    out.push(stmt.clone());
                }
                _ => return None,
            }
        }
        Some(out)
    }

    fn number(&self, x: &Expr) -> Option<f64> {
        match x {
            Expr::Scalar(s) if !self.effects.writes(*s) && self.slots[*s].kind == DOUBLE => {
                Some(self.slots[*s].scalar)
            }
            _ => x.double_literal(),
        }
    }

    fn size(&self, x: &Expr) -> Option<usize> {
        if !self.effects.invariant(x) {
            return None;
        }
        prepared(x, self.slots)?.try_into().ok()
    }

    fn integer(&self, x: &Expr) -> bool {
        match x {
            Expr::Size(..) | Expr::Literal(_, crate::INTEGER) => true,
            Expr::Scalar(s) => self.slots[*s].kind == crate::INTEGER,
            _ => false,
        }
    }

    fn extent(&self, seq: &Sequence) -> Option<(usize, bool)> {
        let (a, b) = seq.bounds()?;
        let (a, b) = (self.size(a)?, self.size(b)?);
        (a.min(b) == 1 && self.unit_step(seq, a > b)).then_some((a.max(b), a > b))
    }

    fn matrix(&self, id: usize, rows: usize, cols: usize, trans: bool) -> Option<MatrixInput> {
        let s = self.slots[id];
        let (m, n) = if trans { (cols, rows) } else { (rows, cols) };
        if s.matrix == 0
            || s.data.is_null()
            || m > s.rows as usize
            || n > s.cols as usize
            || (id != self.dst && self.effects.writes(id))
        {
            return None;
        }
        Some(MatrixInput {
            offset: 0,
            slot: id,
            transposed: trans,
        })
    }

    fn input(&self, x: &Expr, [i, j]: [usize; 2], [m, n]: [usize; 2]) -> Option<MatrixInput> {
        let input = MatrixInput::read(x, i, j)?;
        if input.slot == self.dst {
            return None;
        }
        self.matrix(input.slot, m, n, input.transposed)
    }

    fn window(&self, x: &Expr, [i, j]: [usize; 2], axes: [Axis; 2]) -> Option<MatrixInput> {
        let (input, delta) = MatrixInput::layout(x, i, j)?;
        if input.slot == self.dst {
            return None;
        }
        self.view(input, delta, axes)
    }

    fn view(&self, input: MatrixInput, [u, v]: [i64; 2], [a, b]: [Axis; 2]) -> Option<MatrixInput> {
        let mut matrix = self.matrix(input.slot, a.shifted(u)?, b.shifted(v)?, input.transposed)?;
        let (row, col) = if matrix.transposed { (v, u) } else { (u, v) };
        matrix.offset = (row + col * i64::from(self.slots[input.slot].rows))
            .try_into()
            .ok()?;
        Some(matrix)
    }

    fn narrow(&self, m: MatrixInput) -> bool {
        self.slots[m.slot].kind != DOUBLE
    }
}

pub(crate) struct Plan {
    pub outer: usize,
    pub induction_step: Option<i64>,
    pub columns: usize,
    pub reverse_columns: Option<usize>,
    pub schedule: Schedule,
    // For a row- or pass-outer nest, peel the final outer iteration
    // before handing the disjoint columns to the scheduler.
    pub completed: Option<usize>,
}

pub(crate) enum Schedule {
    Product(Box<contraction::Product>),
    Sweep(sweep::Sweep),
    Columns(sweep::Columns),
}

// Compute structural facts once per compiled kernel. No array addresses
// or branch outcomes survive the invocation that supplied them.
pub(crate) struct Candidate {
    planned_product: bool,
    dst: usize,
    multiple: bool,
    effects: Effects,
}

fn assigns_counter(body: &[Stmt], axes: u64) -> bool {
    body.iter().any(|s| match s {
        Stmt::Set(id, ..) => axes & (1 << id) != 0,
        Stmt::Block(block) => assigns_counter(block, axes),
        Stmt::If(_, inner, None) | Stmt::For(_, _, inner) => {
            assigns_counter(statements(inner), axes)
        }
        _ => true,
    })
}

impl Candidate {
    pub(crate) fn inspect(program: &Program, planned_product: bool) -> Option<Self> {
        let (Stmt::For(_, _, body) | Stmt::While(_, body)) = &program.body else {
            return None;
        };
        if !Effects::default().after(body).nested {
            return None;
        }
        let mut outputs = program
            .roles
            .iter()
            .enumerate()
            .filter(|(_, r)| **r & (VECTOR | WRITE) == VECTOR | WRITE);
        let (dst, role) = outputs.next()?;
        let multiple = outputs.clone().next().is_some();
        if role & FILLS != 0 || outputs.any(|(_, r)| r & FILLS != 0) {
            return None;
        }
        Some(Self {
            planned_product,
            dst,
            multiple,
            effects: Effects::default().after(&program.body),
        })
    }
    pub(crate) fn plan(&self, program: &Program, slots: &[Slot], fuse: bool) -> Option<Plan> {
        let mut counted = None;
        let j = match &program.body {
            Stmt::For(j, ..) => *j,
            Stmt::While(test, body) => {
                let p = super::Counted::parse(test.as_ref(), body, false)?;
                let id = p.id;
                counted = Some(p);
                id
            }
            _ => return None,
        };
        let dst = self.dst;
        let eligible = |z: Slot| {
            matches!(z.kind, DOUBLE | crate::INTEGER)
                && z.matrix != 0
                && z.cols >= 8
                && i64::from(z.rows) >= super::cost::MIN_PRODUCT_AXIS
        };
        if !self.multiple && !eligible(slots[dst]) {
            return None;
        }
        let effects = self.effects;
        let mut d = Domain {
            slots,
            roles: &program.roles,
            selected: false,
            planned_product: self.planned_product,
            transposed: false,
            counted_axes: 0,
            post_tested: 0,
            effects,
            j,
            dst,
            cols: 0,
            rows: 0,
            fuse,
        };
        let converted;
        let (seq, body) = match &program.body {
            Stmt::For(_, seq, body) => (seq, &**body),
            Stmt::While(..) => {
                let p = counted?;
                if !matches!(slots[j].kind, crate::INTEGER | DOUBLE) {
                    return None;
                }
                let seq = d.counted(&p, &Expr::Scalar(j), true)?;
                d.counted_axes |= 1 << j;
                converted = (seq, Stmt::Block(p.payload.to_vec()));
                d.selected = true;
                (&converted.0, &converted.1)
            }
            _ => return None,
        };
        let columns = d.axis(seq)?;
        if columns.len < 8 {
            return None;
        }
        let body = d.select(body)?;
        // The first syntactic destination may be inactive. Use a store
        // from the selected body and check every output against its own
        // physical dimensions. Only selected writes constrain inputs.
        let z = slots[d.dst];
        if self.multiple {
            if !eligible(z) {
                return None;
            }
            if d.selected {
                d.effects = Effects::inspect(&body).with_counter(j);
            }
        }
        d.cols = z.cols as usize;
        d.rows = z.rows as usize;
        // After removing each proved reset and step, a counted index
        // must have no ordinary assignments anywhere in the selected tree.
        // Such an assignment could otherwise be mistaken for a scale or seed.
        if d.counted_axes != 0 && assigns_counter(&body, d.counted_axes) {
            return None;
        }
        // Counter reuse in disjoint loops is fine. A binding doubling as
        // an ordinary local can introduce a dependence across columns.
        if program
            .roles
            .iter()
            .enumerate()
            .any(|(i, r)| r & INDEX != 0 && slots[i].start != 0)
        {
            return None;
        }
        let induction_step = matches!(program.body, Stmt::While(..)).then_some(columns.step);
        if let Some(mut plan) = contraction::direct(&d, seq, &body) {
            plan.induction_step = induction_step;
            return Some(plan);
        }
        let product = |rows, transposed| {
            let view = Domain {
                rows,
                cols: columns.bound(),
                transposed,
                ..d
            };
            contraction::plan(&view, &body, columns)
        };
        if let Some(schedule) = product(d.rows, false).or_else(|| product(d.cols, true)) {
            return Some(Plan {
                outer: j,
                induction_step,
                columns: columns.len,
                reverse_columns: None,
                schedule,
                completed: None,
            });
        }
        if z.kind != DOUBLE || columns.bound() > d.cols {
            return None;
        }
        d.cols = columns.bound();
        let (cols, rev) = d.extent(seq)?;
        if let Some(schedule) = sweep::columns(&d, &body, rev) {
            return Some(Plan {
                outer: j,
                induction_step,
                columns: d.rows,
                reverse_columns: None,
                schedule,
                completed: None,
            });
        }
        let schedule = sweep::plan(&d, &body)?;
        Some(Plan {
            outer: j,
            induction_step,
            columns: cols,
            reverse_columns: rev.then_some(cols),
            schedule,
            completed: None,
        })
    }
}

impl Schedule {
    pub(crate) fn work(&self) -> usize {
        match self {
            Self::Product(p) => p
                .rows
                .len
                .saturating_mul(p.passes.len)
                .saturating_mul(p.terms.len()),
            Self::Sweep(p) => p.rows * p.rows / 2,
            Self::Columns(p) => p.pivots * p.pivots / 2,
        }
    }
}
