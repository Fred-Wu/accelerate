//! Split a pointwise update into a borrowed input and a private output.
//! The counter tuple identifies one cell per iteration. A value read
//! after an assignment still belongs to the private output.
use super::{Effects, Expr, Sequence, Stmt, cost, statements, step_value};
use crate::{FILLS, READ_ELEMENTS, Slot, VECTOR, WRITE};
use std::ops::Range;

pub(crate) struct Fill {
    pub id: usize,
    pub borrowed: bool,
    // None for linear indexing, otherwise true when rows vary first.
    inner_rows: Option<bool>,
}

fn unit(sequence: &Sequence) -> bool {
    match sequence {
        Sequence::Elements(_) => false,
        Sequence::Seq { by: Some(by), .. } => matches!(step_value(by), Some(-1 | 1)),
        _ => true,
    }
}

fn axes(body: &Stmt) -> Option<(&Sequence, Option<&Sequence>)> {
    let Stmt::For(_, outer, block) = body else {
        return None;
    };
    let inner = match statements(block) {
        [Stmt::For(_, sequence, _)] => Some(sequence),
        _ => None,
    };
    Some((outer, inner))
}

#[derive(Default)]
pub(crate) struct Coverage {
    rows: Range<usize>,
    columns: Range<usize>,
    pitch: usize,
}

impl Coverage {
    pub fn len(&self) -> usize {
        self.rows.len() * self.columns.len()
    }

    // Coalesce full adjacent columns. For a partial rectangle, copy
    // the gaps between written ranges in physical storage order.
    pub fn gaps(self, len: usize, mut copy: impl FnMut(Range<usize>)) {
        let mut start = 0;
        for column in self.columns {
            let base = column * self.pitch;
            if start < base + self.rows.start {
                copy(start..base + self.rows.start);
            }
            start = base + self.rows.end;
        }
        if start < len {
            copy(start..len);
        }
    }
}

impl Fill {
    pub fn coverage(&self, body: &Stmt, slots: &[Slot]) -> Option<Coverage> {
        let extent = |seq: &Sequence, len: i32| {
            let (from, to) = seq.bounds()?;
            let a = cost::prepared(from, slots)?;
            let b = cost::prepared(to, slots)?;
            let lo = a.min(b);
            let hi = a.max(b);
            (lo >= 1 && hi <= i64::from(len)).then(|| (lo - 1) as usize..hi as usize)
        };
        let slot = &slots[self.id];
        let (outer, inner) = axes(body)?;
        let linear = |rows| Coverage {
            rows,
            columns: 0..1,
            pitch: 0,
        };
        let Some(inner_rows) = self.inner_rows else {
            return Some(linear(extent(outer, slot.len)?));
        };
        let (rows, cols) = if inner_rows {
            (inner?, outer)
        } else {
            (outer, inner?)
        };
        let range = extent(rows, slot.rows)?;
        let columns = extent(cols, slot.cols)?;
        let pitch = slot.rows as usize;
        Some(if range == (0..pitch) {
            linear(columns.start * pitch..columns.end * pitch)
        } else {
            Coverage {
                rows: range,
                columns,
                pitch,
            }
        })
    }
}

struct Cells<'a> {
    id: usize,
    outer: usize,
    inner: Option<usize>,
    rows: Option<bool>,
    reads: Vec<&'a mut usize>,
}

impl<'a> Cells<'a> {
    fn cell(&mut self, at: &[Expr]) -> Option<()> {
        match (self.inner, at) {
            (None, [Expr::Scalar(i)]) if *i == self.outer => Some(()),
            (Some(i), [Expr::Scalar(row), Expr::Scalar(col)]) => {
                let inner_rows = (*row, *col) == (i, self.outer);
                if !inner_rows && (*row, *col) != (self.outer, i) {
                    return None;
                }
                self.rows
                    .replace(inner_rows)
                    .is_none_or(|r| r == inner_rows)
                    .then_some(())
            }
            _ => None,
        }
    }

    fn expr(&mut self, x: &'a mut Expr, defined: bool) -> Option<()> {
        match x {
            Expr::Element(id, at) if *id == self.id => {
                self.cell(at)?;
                if !defined {
                    self.reads.push(id);
                }
                Some(())
            }
            Expr::Element(_, args) | Expr::Call(_, args) | Expr::Helper(_, args) => {
                args.iter_mut().try_for_each(|a| self.expr(a, defined))
            }
            Expr::Unary(_, arg) => self.expr(arg, defined),
            Expr::Binary(_, a, b) => {
                self.expr(a, defined)?;
                self.expr(b, defined)
            }
            Expr::Stat(call) => {
                for arg in &mut call.args {
                    match arg {
                        crate::syntax::StatArg::Scalar(x) => self.expr(x, defined)?,
                        crate::syntax::StatArg::Vector(id) if *id == self.id => return None,
                        _ => (),
                    }
                }
                Some(())
            }
            _ => Some(()),
        }
    }

    fn visit(&mut self, stmt: &'a mut Stmt, defined: bool) -> Option<bool> {
        match stmt {
            Stmt::Block(body) => body.iter_mut().try_fold(defined, |d, s| self.visit(s, d)),
            Stmt::If(test, yes, no) => {
                self.expr(test, defined)?;
                let a = self.visit(yes, defined)?;
                let b = if let Some(no) = no {
                    self.visit(no, defined)?
                } else {
                    defined
                };
                (a == b).then_some(a)
            }
            // An inner computation can supply the value for an outer
            // store. A possibly empty loop cannot define the cell, and
            // any writes inside it would change later iterations' reads.
            Stmt::For(counter, seq, inner)
                if *counter != self.outer
                    && Some(*counter) != self.inner
                    && super::fixed_sequence(seq, Effects::default().with_counter(self.id))
                    && !Effects::inspect(statements(inner)).writes(self.id) =>
            {
                self.visit(inner, defined)?;
                Some(defined)
            }
            Stmt::While(test, inner) if !Effects::inspect(statements(inner)).writes(self.id) => {
                if let Some(test) = test {
                    self.expr(test, defined)?;
                }
                self.visit(inner, defined)?;
                Some(defined)
            }
            Stmt::Set(id, at, x) => {
                self.expr(x, defined)?;
                if *id == self.id {
                    self.cell(at)?;
                    Some(true)
                } else {
                    at.iter_mut().try_for_each(|a| self.expr(a, defined))?;
                    Some(defined)
                }
            }
            _ => None,
        }
    }
}

// The shadow slots have no R binding. They are populated from the original
// object at invocation time and participate in normal scheduling and SIMD.
pub(crate) fn analyse(root: &mut Stmt, roles: &mut Vec<u8>) -> Vec<Fill> {
    let mut fills = Vec::new();
    let Stmt::For(outer, seq, block) = root else {
        return fills;
    };
    let effects = Effects::inspect(statements(block)).with_counter(*outer);
    if !unit(seq) || !super::fixed_sequence(seq, effects) {
        return fills;
    }
    let block = match block.as_mut() {
        Stmt::Block(b) if b.len() == 1 => &mut b[0],
        other => other,
    };
    let (inner, body) = match block {
        Stmt::For(i, range, body)
            if i != outer && unit(range) && super::fixed_sequence(range, effects) =>
        {
            (Some(*i), body.as_mut())
        }
        other => (None, other),
    };
    for id in 0..roles.len() {
        if roles[id] & (VECTOR | WRITE) != (VECTOR | WRITE) {
            continue;
        }
        let mut cells = Cells {
            id,
            outer: *outer,
            inner,
            rows: None,
            reads: Vec::new(),
        };
        if cells.visit(body, false) != Some(true) {
            continue;
        }
        let borrowed = !cells.reads.is_empty();
        if borrowed {
            if roles.len() == 64 {
                continue;
            }
            for read in cells.reads {
                *read = roles.len();
            }
            roles.push(VECTOR | READ_ELEMENTS);
        }
        roles[id] |= FILLS;
        fills.push(Fill {
            id,
            borrowed,
            inner_rows: cells.rows,
        });
    }
    fills
}
