//! Loop-free function calls borrow their arguments and own just the result.
//! Input shapes are validated before the cache is consulted. No cached
//! object retains an R data pointer or a particular matrix extent.
use super::{
    DELAYED, FORCED, Invocation, Layout, Program, R_MakeDelayedBinding, R_getRegisteredNamespace,
    Shape, Slot, UNBOUND, VALUE, binding, ffi, literal, peek, value,
};
use crate::shape::Access;
use crate::syntax::Scalar;
use crate::{DOUBLE, INTEGER, LOGICAL};
use extendr_api::prelude::*;
use extendr_ffi::SEXPTYPE;

impl Invocation {
    pub fn prepare_function(
        program: &Program,
        frame: &Environment,
        operands: &[Robj],
    ) -> Option<Self> {
        let arity = program.scalar.as_ref()?.arity;
        // A partial block runs in an existing frame. A private local must
        // never replace an existing binding, including an active setter.
        if operands.len() > arity
            || program.vars[arity..]
                .iter()
                .any(|name| binding(name, frame) != UNBOUND)
        {
            return None;
        }
        let mut slots = Vec::with_capacity(program.roles.len());
        let mut roots = Vec::with_capacity(arity + 1);
        let mut shapes = Vec::with_capacity(arity);
        // Saved eager operands occupy the leading parameter slots. All
        // other inputs and operator bindings belong to the original frame.
        for (i, name) in program.vars[..arity].iter().enumerate() {
            let mut slot = Slot::default();
            let x = if let Some(saved) = operands.get(i) {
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
            shapes.push(shape);
            roots.push(x);
            slots.push(slot);
        }
        // All other slots represent private locals and the final expression.
        slots.resize_with(program.roles.len(), Slot::default);
        let layout = if shapes.iter().all(|&s| s == Shape::Scalar) {
            None
        } else {
            let mut layout = Layout::infer(program, &shapes)?;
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
        Some(Self {
            slots,
            roots,
            layout,
            inlined: None,
        })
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

    // A preceding R call may have saved parent.frame(). Give observers
    // access to the original values without allocating intermediate vectors
    // on the normal path. Each promise shares the same input snapshot.
    pub fn retain_locals(&self, program: &Program, scalar: &Scalar, frame: &Environment) {
        let parent = if program.stats.is_empty() {
            base_env()
        } else {
            // eligible() checked this namespace and its exports before entry.
            unsafe { Robj::from_sexp(R_getRegisteredNamespace(c"stats".as_ptr())) }
                .as_environment()
                .unwrap()
        };
        let snapshot = Environment::new_with_capacity(parent, program.vars.len());
        for (name, input) in program.vars[..scalar.arity].iter().zip(&self.roots) {
            snapshot.set_local(name.clone(), input.clone());
        }
        for (name, expr) in program.vars[scalar.arity..].iter().zip(&scalar.definitions) {
            // Definitions can refer to earlier temporaries. Resolve those
            // against the snapshot even if an observer rebinds a variable.
            unsafe {
                R_MakeDelayedBinding(name.get(), expr.get(), snapshot.get(), snapshot.get());
                R_MakeDelayedBinding(name.get(), name.get(), snapshot.get(), frame.get());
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
