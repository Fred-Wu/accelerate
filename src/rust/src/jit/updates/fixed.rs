//! Emit one guarded specialization for the first short rectangle. Each lane
//! owns one complete ordered sum. The number of passes remains dynamic.
use super::{
    Emitter, Expr, F64, F64X2, I, I64, InstBuilder, MEM, Passes, REGISTER_COLUMNS, Slot, Source,
    Stmt, Update, Value, prepared_count,
};
use crate::jit::{Block, F, Variable};
use std::mem::offset_of;

struct Product {
    dst: usize,
    x: usize,
    y: usize,
    by_column: bool,
    height: i64,
    width: i64,
}

impl Update<'_> {
    // update_plan has already proven that each slot has a single access
    // pattern. Match the exact expression, including the operand order.
    fn product(&self, slots: &[Slot]) -> Option<Product> {
        let Stmt::Set(_, _, Expr::Binary(add, a, term)) = self.store else {
            return None;
        };
        let (Expr::Element(dst, _), Expr::Binary(mul, x, y)) = (&**a, &**term) else {
            return None;
        };
        let (Expr::Element(x, _), Expr::Element(y, _)) = (&**x, &**y) else {
            return None;
        };
        if add != "+"
            || mul != "*"
            || *dst != self.dst
            || self.sources[*x] != Some(Source::RowByPass)
        {
            return None;
        }
        let by_column = match self.sources[*y]? {
            Source::ColumnByPass => false,
            Source::PassByColumn => true,
            _ => return None,
        };
        let height = prepared_count(self.rows, slots)?;
        let width = prepared_count(self.repeat?.1, slots)?;
        if !(1..=4).contains(&height) || !(1..=REGISTER_COLUMNS as u64).contains(&width) {
            return None;
        }
        Some(Product {
            dst: self.dst,
            x: *x,
            y: *y,
            by_column,
            height: height as i64,
            width: width as i64,
        })
    }
}

// A full row pair occupies the two lanes of one column. The odd row
// instead pairs cells in adjacent columns. Only an odd final cell is scalar.
enum Cells {
    Rows,
    Columns,
    Single,
}

struct Sum {
    row: usize,
    col: usize,
    offset: i32,
    cells: Cells,
    value: Variable,
}

impl Emitter<'_, '_> {
    pub(super) fn fixed_update(
        &mut self,
        plan: &Update,
        rows: Value,
        columns: Value,
        pass: Passes,
        done: Block,
    ) -> Option<()> {
        let Some(product) = plan.product(self.initial_slots) else {
            return Some(());
        };
        let Product { height, width, .. } = product;
        // The caller checked the logical spans. Also validate the strides
        // used as constants below, since backing matrices may have padding.
        let mut fits = self.b.ins().icmp_imm_s(I::Equal, columns, width);
        for r in [
            rows,
            self.dim(product.dst, offset_of!(Slot, rows)),
            self.dim(product.x, offset_of!(Slot, rows)),
        ] {
            let ok = self.b.ins().icmp_imm_s(I::Equal, r, height);
            fits = self.b.ins().band(fits, ok);
        }
        if !product.by_column {
            let stride = self.dim(product.y, offset_of!(Slot, rows));
            let packed = self.b.ins().icmp_imm_s(I::Equal, stride, width);
            fits = self.b.ins().band(fits, packed);
        }
        let general = self.b.create_block();
        self.loop_test(fits, general);

        // Keep at most eight live vector sums and generate at most two pass
        // loops. An even tile width leaves at most one unpaired cell overall.
        let tile = match height {
            1 => 16,
            2 => 8,
            _ => 4,
        };
        let zero = self.b.ins().iconst(I64, 0);
        let full = width / tile * tile;
        if full > tile {
            let end = self.b.ins().iconst(I64, full);
            let step = self.b.ins().iconst(I64, tile);
            self.block_range(zero, end, step, |this, (col, _)| {
                this.fixed_tile(&product, col, tile, pass)
            })?;
        } else if full == tile {
            self.fixed_tile(&product, zero, tile, pass)?;
        }
        if full < width {
            let col = self.b.ins().iconst(I64, full);
            self.fixed_tile(&product, col, width - full, pass)?;
        }
        // The common epilogue counts complete pairs of rows. Add the paired
        // columns of the last row here, excluding an unpaired scalar.
        if height % 2 != 0 {
            let passes = self.b.ins().isub(pass.end, pass.start);
            let elements = self.b.ins().imul_imm_s(passes, width & !1);
            self.count_simd(elements);
        }
        self.count_register_columns(columns);
        let count = self.b.use_var(self.fixed_updates);
        let next = self.b.ins().iadd_imm_s(count, 1);
        self.b.def_var(self.fixed_updates, next);
        self.b.ins().jump(done, &[]);
        self.b.switch_to_block(general);
        Some(())
    }

    fn tile_sums(&mut self, dst: Value, height: i64, width: i64) -> Vec<Sum> {
        let mut sums = Vec::new();
        for row in (0..height).step_by(2) {
            let odd = row + 1 == height;
            for col in (0..width).step_by(if odd { 2 } else { 1 }) {
                let offset = ((col * height + row) * 8) as i32;
                let (cells, init) = if !odd {
                    (Cells::Rows, self.b.ins().load(F64X2, MEM, dst, offset))
                } else if col + 1 == width {
                    (Cells::Single, self.b.ins().load(F64, MEM, dst, offset))
                } else if height == 1 {
                    (Cells::Columns, self.b.ins().load(F64X2, MEM, dst, offset))
                } else {
                    let addr = self.b.ins().iadd_imm_s(dst, i64::from(offset));
                    let step = self.b.ins().iconst(I64, height * 8);
                    (Cells::Columns, self.load_pair(addr, step))
                };
                let value = self.b.declare_var(self.b.func.dfg.value_type(init));
                self.b.def_var(value, init);
                sums.push(Sum {
                    row: row as usize,
                    col: col as usize,
                    offset,
                    cells,
                    value,
                });
            }
        }

        sums
    }

    fn fixed_tile(&mut self, p: &Product, first: Value, width: i64, pass: Passes) -> Option<()> {
        let dst = self.column_base(p.dst, first);
        let sums = self.tile_sums(dst, p.height, width);
        // y[k,j] advances one double within each column. y[j,k] advances
        // by the width of the whole rectangle, even for a partial tile.
        let mut bases = Vec::new();
        if p.by_column {
            for j in 0..width {
                let col = self.b.ins().iadd_imm_s(first, j);
                bases.push(self.column_base(p.y, col));
            }
        } else {
            bases.push(self.element_address(p.y, first));
        }
        self.each_pass(pass, |this, k| {
            let i = this.b.ins().imul_imm_s(k, p.height);
            let left = this.element_address(p.x, i);
            let mut x = Vec::new();
            for row in (0..p.height).step_by(2) {
                let ty = if row + 1 == p.height { F64 } else { F64X2 };
                x.push(this.b.ins().load(ty, MEM, left, (8 * row) as i32));
            }
            let step = if p.by_column { 8 } else { 8 * p.width };
            let bytes = this.b.ins().imul_imm_s(k, step);
            let packed = !p.by_column && p.height == 1;
            let mut y = Vec::new();
            if p.by_column {
                for &base in &bases {
                    let addr = this.b.ins().iadd(base, bytes);
                    y.push(this.b.ins().load(F64, MEM, addr, 0));
                }
            } else {
                let right = this.b.ins().iadd(bases[0], bytes);
                for j in (0..width).step_by(if packed { 2 } else { 1 }) {
                    let ty = if packed && j + 1 < width { F64X2 } else { F64 };
                    y.push(this.b.ins().load(ty, MEM, right, (8 * j) as i32));
                }
            }
            for sum in &sums {
                let a = x[sum.row / 2];
                let j = if packed { sum.col / 2 } else { sum.col };
                let (lhs, rhs) = match sum.cells {
                    Cells::Rows => (a, this.b.ins().splat(F64X2, y[j])),
                    Cells::Columns => {
                        let values = if packed {
                            y[j]
                        } else {
                            let lo = this.b.ins().scalar_to_vector(F64X2, y[j]);
                            this.b.ins().insertlane(lo, y[j + 1], 1)
                        };
                        (this.b.ins().splat(F64X2, a), values)
                    }
                    Cells::Single => (a, y[j]),
                };
                let term = this.b.ins().fmul(lhs, rhs);
                let prior = this.b.use_var(sum.value);
                let update = this.b.ins().fadd(prior, term);
                this.b.def_var(sum.value, update);
            }
            Some(())
        })?;

        // In this exact recurrence a NaN persists through every later add.
        // A failed guard discards the entire private output, including tiles
        // that have already completed.
        for sum in sums {
            let value = self.b.use_var(sum.value);
            let ok = if matches!(sum.cells, Cells::Single) {
                self.b.ins().fcmp(F::Ordered, value, value)
            } else {
                let valid = self.b.ins().fcmp(F::Equal, value, value);
                self.b.ins().vall_true(valid)
            };
            self.guard(ok);
            if matches!(sum.cells, Cells::Columns) && p.height != 1 {
                let lo = self.b.ins().extractlane(value, 0);
                let hi = self.b.ins().extractlane(value, 1);
                self.b.ins().store(MEM, lo, dst, sum.offset);
                self.b
                    .ins()
                    .store(MEM, hi, dst, sum.offset + (p.height * 8) as i32);
            } else {
                self.b.ins().store(MEM, value, dst, sum.offset);
            }
        }
        Some(())
    }
}
