//! The same cached function can see different extents on later calls.
//! Keep small groups in registers for the general arithmetic emitter.
use super::{
    COLUMNS, Emitter, F64, F64X2, I, I64, Input, InstBuilder, MEM, Passes, Slot, Source, Update,
    Value,
};
use std::mem::offset_of;

#[derive(Clone, Copy)]
enum Lanes {
    Columns,
    Rows,
    // One remaining column. The upper lane addresses the last logical row,
    // which duplicates the lower lane when there is just one row.
    Tail(Value),
}

impl Emitter<'_, '_> {
    pub(super) fn register_columns(
        &mut self,
        plan: &mut Update,
        rows: Value,
        full: Value,
        len: Value,
        pass: Passes,
    ) -> Option<()> {
        let zero = self.b.ins().iconst(I64, 0);
        let tail = self.b.create_block();
        let finish = self.b.create_block();
        let groups = self.b.ins().icmp_imm_s(I::NotEqual, full, 0);
        self.loop_test(groups, tail);

        let two = self.b.create_block();
        let join = self.b.create_block();
        let single = self.b.ins().icmp_imm_s(I::Equal, rows, 1);
        self.loop_test(single, two);
        let passes = self.b.ins().isub(pass.end, pass.start);
        let elements = self.b.ins().imul(full, passes);
        self.add_count(self.simd_elements, elements);
        self.register_range(plan, pass, zero, full, Lanes::Columns)?;
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(two);
        self.register_range(plan, pass, zero, full, Lanes::Rows)?;
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        let more = self.b.ins().icmp(I::UnsignedLessThan, full, len);
        self.b.ins().brif(more, tail, &[], finish, &[]);

        self.b.switch_to_block(tail);
        let last = self.b.ins().iadd_imm_s(rows, -1);
        let bytes = self.b.ins().imul_imm_s(last, 8);
        self.register_range(plan, pass, full, len, Lanes::Tail(bytes))?;
        self.b.ins().jump(finish, &[]);
        self.b.switch_to_block(finish);
        Some(())
    }

    pub(super) fn load_pair(&mut self, base: Value, step: Value) -> Value {
        let high = self.b.ins().iadd(base, step);
        let lo = self.b.ins().load(F64, MEM, base, 0);
        let hi = self.b.ins().load(F64, MEM, high, 0);
        let pair = self.b.ins().scalar_to_vector(F64X2, lo);
        self.b.ins().insertlane(pair, hi, 1)
    }

    fn lane_stride(&mut self, id: usize, lanes: Lanes) -> Value {
        match lanes {
            Lanes::Columns => {
                let rows = self.dim(id, offset_of!(Slot, rows));
                self.b.ins().imul_imm_s(rows, 8)
            }
            Lanes::Rows => self.b.ins().iconst(I64, 8),
            Lanes::Tail(bytes) => bytes,
        }
    }

    fn shared_rows(&mut self, addr: Value, lanes: Lanes) -> Value {
        match lanes {
            Lanes::Columns => {
                let value = self.b.ins().load(F64, MEM, addr, 0);
                self.b.ins().splat(F64X2, value)
            }
            Lanes::Rows => self.b.ins().load(F64X2, MEM, addr, 0),
            Lanes::Tail(step) => self.load_pair(addr, step),
        }
    }

    fn register_range(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        start: Value,
        stop: Value,
        lanes: Lanes,
    ) -> Option<()> {
        let width = if matches!(lanes, Lanes::Tail(_)) {
            1
        } else {
            COLUMNS
        };
        let zero = self.b.ins().iconst(I64, 0);
        self.nonempty_range(start, stop, width, |this, first| {
            this.register_group(plan, pass, first, lanes, width, zero)
        })
    }

    fn register_group(
        &mut self,
        plan: &mut Update,
        pass: Passes,
        first: Value,
        lanes: Lanes,
        width: i64,
        zero: Value,
    ) -> Option<()> {
        let step = if matches!(lanes, Lanes::Columns) {
            2
        } else {
            1
        };
        let stride = self.lane_stride(plan.dst, lanes);
        let mut groups = Vec::new();
        for c in (0..width).step_by(step) {
            let j = self.b.ins().iadd_imm_s(first, c);
            let dst = self.column_base(plan.dst, j);
            let initial = self.load_pair(dst, stride);
            let acc = self.b.declare_var(F64X2);
            self.b.def_var(acc, initial);
            // Capture pass-invariant inputs separately for each accumulator.
            let mut fixed = Vec::new();
            for (id, src) in plan.sources.iter().copied().enumerate() {
                let value = match src {
                    Some(Source::Cell) if id != plan.dst => {
                        let base = self.column_base(id, j);
                        let bytes = self.lane_stride(id, lanes);
                        self.load_pair(base, bytes)
                    }
                    Some(Source::Column) if matches!(lanes, Lanes::Columns) => {
                        let addr = self.element_address(id, j);
                        self.b.ins().load(F64X2, MEM, addr, 0)
                    }
                    Some(s @ (Source::Column | Source::Scalar)) => {
                        self.column_value(s, id, j, None)?
                    }
                    Some(Source::Row) => {
                        let addr = self.element_address(id, zero);
                        self.shared_rows(addr, lanes)
                    }
                    _ => continue,
                };
                fixed.push((id, value));
            }
            groups.push((j, dst, acc, fixed));
        }

        self.begin_pairs();
        self.each_pass(pass, |this, k| {
            for (id, src) in plan.sources.iter().copied().enumerate() {
                if src == Some(Source::RowByPass) {
                    let addr = this.column_base(id, k);
                    plan.pairs.inputs[id] = Input::Packed(this.shared_rows(addr, lanes));
                }
            }
            for &(j, _, acc, ref fixed) in &groups {
                for &(id, value) in fixed {
                    plan.pairs.inputs[id] = Input::Packed(value);
                }
                plan.pairs.inputs[plan.dst] = Input::Packed(this.b.use_var(acc));
                for (id, src) in plan.sources.iter().copied().enumerate() {
                    let value = match src {
                        Some(Source::ColumnByPass) if matches!(lanes, Lanes::Columns) => {
                            let addr = this.matrix_address(id, j, k);
                            this.b.ins().load(F64X2, MEM, addr, 0)
                        }
                        Some(Source::PassByColumn) if matches!(lanes, Lanes::Columns) => {
                            let addr = this.matrix_address(id, k, j);
                            let step = this.lane_stride(id, lanes);
                            this.load_pair(addr, step)
                        }
                        Some(s @ (Source::ColumnByPass | Source::PassByColumn)) => {
                            this.column_value(s, id, j, Some(k))?
                        }
                        _ => continue,
                    };
                    plan.pairs.inputs[id] = Input::Packed(value);
                }
                let values = this.packed_values(&plan.pairs, zero)?;
                let result = this.scalar_value(values[plan.dst]);
                this.b.def_var(acc, result);
            }
            Some(())
        })?;
        self.finish_pairs()?;
        for (_, dst, acc, _) in groups {
            let result = self.b.use_var(acc);
            let lo = self.b.ins().extractlane(result, 0);
            let hi = self.b.ins().extractlane(result, 1);
            let high = self.b.ins().iadd(dst, stride);
            self.b.ins().store(MEM, lo, dst, 0);
            self.b.ins().store(MEM, hi, high, 0);
        }
        Some(())
    }
}
