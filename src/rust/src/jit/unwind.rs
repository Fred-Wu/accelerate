//! Windows x64 walks the stack on a nonlocal jump to an R condition
//! handler. Register every generated frame before entering the kernel.
use cranelift_codegen::{Context, isa::unwind::UnwindInfo};
use cranelift_jit::JITModule;
use cranelift_module::{DataDescription, FuncId, Module};
use windows_sys::Win32::System::Diagnostics::Debug::{
    IMAGE_RUNTIME_FUNCTION_ENTRY as Function, IMAGE_RUNTIME_FUNCTION_ENTRY_0 as Unwind,
    RtlAddFunctionTable, RtlDeleteFunctionTable,
};

pub(super) struct Table(Box<[Function]>);

pub(super) fn finalize<'a>(
    module: &mut JITModule,
    functions: impl Iterator<Item = (FuncId, &'a Context)>,
) -> Option<Table> {
    let mut frames = Vec::new();
    for (id, ctx) in functions {
        let code = ctx.compiled_code()?;
        let UnwindInfo::WindowsX64(info) = code.create_unwind_info(module.isa()).ok()?? else {
            return None;
        };
        // Keep the aligned unwind records in the module's read-only memory.
        let mut bytes = vec![0; info.emit_size()];
        info.emit(&mut bytes);
        let mut data = DataDescription::new();
        data.set_align(4);
        data.define(bytes.into_boxed_slice());
        let record = module.declare_anonymous_data(false, false).ok()?;
        module.define_data(record, &data).ok()?;
        frames.push((id, code.code_buffer().len(), record));
    }
    module.finalize_definitions().ok()?;

    // Windows uses sorted 32-bit offsets relative to one common base.
    let mut base = usize::MAX;
    let mut addresses = Vec::with_capacity(frames.len());
    for (id, len, record) in frames {
        let start = module.get_finalized_function(id) as usize;
        let info = module.get_finalized_data(record).0 as usize;
        base = base.min(start).min(info);
        addresses.push((start, start.checked_add(len)?, info));
    }
    let offset = |addr: usize| u32::try_from(addr - base).ok();
    let mut entries = Vec::with_capacity(addresses.len());
    for (start, end, info) in addresses {
        entries.push(Function {
            BeginAddress: offset(start)?,
            EndAddress: offset(end)?,
            Anonymous: Unwind {
                UnwindData: offset(info)?,
            },
        });
    }
    entries.sort_unstable_by_key(|f| f.BeginAddress);
    let table = Table(entries.into_boxed_slice());
    // Windows retains the table pointer until RtlDeleteFunctionTable.
    unsafe { RtlAddFunctionTable(table.0.as_ptr(), table.0.len() as u32, base as u64) }
        .then_some(table)
}

impl Table {
    pub(super) fn unregister(&self) {
        unsafe { RtlDeleteFunctionTable(self.0.as_ptr()) };
    }
}
