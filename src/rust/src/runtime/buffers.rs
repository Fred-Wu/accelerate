//! Loop-free function calls borrow their arguments and own just the result.
//! Input shapes are validated before the cache is consulted. No cached
//! object retains an R data pointer or a particular matrix extent.
use super::{
    DELAYED, FORCED, Invocation, Layout, Program, Shape, Slot, UNBOUND, VALUE, binding, ffi,
    literal, peek, value,
};
use crate::ir::Stmt;
use crate::ir::shape::Access;
use crate::{DOUBLE, INTEGER, LOGICAL};
use extendr_api::prelude::*;
use extendr_ffi::SEXPTYPE;

pub enum FunctionCall {
    Compiled(Invocation),
    Statements,
}

fn argument(
    name: &Symbol,
    frame: &Environment,
    saved: Option<&Robj>,
) -> Option<(Slot, Robj, Shape)> {
    let mut slot = Slot::default();
    let x = if let Some(saved) = saved {
        saved.clone()
    } else {
        match binding(name, frame) {
            DELAYED => {
                slot.delayed = true;
                peek(name, frame)?
            }
            VALUE | FORCED => value(name, frame),
            _ => return None,
        }
    };
    let shape = slot.describe(&x)?;
    if shape == Shape::Scalar {
        slot.scalar = literal(&x)?.0;
    }
    Some((slot, x, shape))
}

impl Invocation {
    pub fn prepare_function(
        program: &Program,
        frame: &Environment,
        operands: &[Robj],
    ) -> Option<FunctionCall> {
        let scalar = program.scalar.as_ref()?;
        let arity = scalar.arity;
        // Compiled local variables must never shadow an existing binding.
        if operands.len() > arity
            || program.vars[arity..]
                .iter()
                .any(|name| binding(name, frame) != UNBOUND)
        {
            return None;
        }
        // An already forced argument could have exposed this function's
        // frame. Leave observable bindings and control flow to R.
        let fuse = scalar.has_assignments
            && matches!(&program.body, Stmt::Block(body) if matches!(body.last(), Some(Stmt::Output(_))))
            && program.vars[..arity]
                .iter()
                .all(|name| matches!(binding(name, frame), DELAYED | VALUE));
        let mut slots = Vec::with_capacity(program.roles.len());
        let mut roots = Vec::with_capacity(arity + 1);
        let mut shapes = Vec::with_capacity(arity);
        // Saved eager operands occupy the leading parameter slots. All
        // other inputs and operator bindings belong to the original frame.
        for (i, name) in program.vars[..arity].iter().enumerate() {
            let Some((slot, x, shape)) = argument(name, frame, operands.get(i)) else {
                // A later promise can require R even when the first array
                // expression can run natively on its own.
                return (scalar.has_assignments && shapes.iter().any(|&s| s != Shape::Scalar))
                    .then_some(FunctionCall::Statements);
            };
            if shape != Shape::Scalar && scalar.has_assignments && !fuse {
                // R binds each array result before the next expression.
                // Later arguments need only be inspected if they are read.
                return Some(FunctionCall::Statements);
            }
            shapes.push(shape);
            roots.push(x);
            slots.push(slot);
        }
        // All other slots represent private locals and the final expression.
        slots.resize_with(program.roles.len(), Slot::default);
        let layout = if shapes.iter().all(|&s| s == Shape::Scalar) {
            None
        } else {
            let mut layout = match Layout::infer(program, &shapes) {
                Some(layout) => layout,
                None if fuse => return Some(FunctionCall::Statements),
                None => return None,
            };
            for (i, x) in roots.iter().enumerate() {
                let access = layout.inputs[i];
                if !matches!(access, Access::Linear | Access::Recycle) {
                    continue;
                }
                // Compare R object identities before requesting data. The cache
                // key records slot relationships, never addresses or contents.
                let owner = (0..i)
                    .find(|&j| layout.inputs[j] == access && unsafe { roots[j].get() == x.get() });
                if let Some(j) = owner {
                    layout.inputs[i] = Access::Shared(j.try_into().ok()?);
                    slots[i].data = slots[j].data;
                } else {
                    slots[i].data = unsafe { ffi::DATAPTR_RO(x.get()).cast_mut() };
                }
            }
            Some(layout)
        };
        Some(FunctionCall::Compiled(Self {
            slots,
            copied_bytes: 0,
            skipped_bytes: 0,
            roots,
            layout,
            inlined: None,
        }))
    }

    // A successful straight-line region has read every argument. Preserve
    // those reads before subsequent R statements can rebind their sources.
    pub fn commit_inputs(&self, program: &Program, frame: &Environment) {
        for (name, slot) in program.vars.iter().zip(&self.slots) {
            if slot.delayed {
                value(name, frame);
            }
        }
    }

    // The scalar emitter determines the storage type, including promotions.
    // Allocate after compilation so the shape pass need not duplicate it.
    pub fn allocate_output(&mut self, kind: i32) -> Option<()> {
        let shape = self.layout.as_ref()?.output;
        let storage = match kind {
            DOUBLE => SEXPTYPE::REALSXP,
            INTEGER => SEXPTYPE::INTSXP,
            LOGICAL => SEXPTYPE::LGLSXP,
            _ => return None,
        };
        let mut output = Robj::alloc_vector(storage, shape.len() as usize);
        if let Shape::Matrix { rows, cols } = shape {
            output.set_attrib(dim_symbol(), r!([rows, cols])).ok()?;
        }
        let slot = self.slots.last_mut()?;
        slot.kind = kind;
        slot.len = shape.len();
        slot.data = slot.writable_data(&output);
        self.roots.push(output);
        Some(())
    }

    pub fn result(mut self) -> Robj {
        if self.layout.is_some() {
            self.roots.pop().unwrap()
        } else {
            self.slots.last().unwrap().result()
        }
    }
}
