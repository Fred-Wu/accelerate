//! Emit one guarded specialization for the first short rectangle. Each lane
//! owns one complete ordered sum. The number of passes remains dynamic.
use super::{
    Emitter, I, I64, InstBuilder, Passes, REGISTER_COLUMNS, Slot, Update, Value, prepared_count,
};
use crate::ir::cost::LoopCost;
use crate::jit::{
    Block,
    lanes::{Accumulator, Cells},
};
use std::mem::offset_of;

struct Product {
    dst: usize,
    x: usize,
    y: usize,
    x_by_column: bool,
    by_column: bool,
    ops: crate::ir::FoldOps,
    height: i64,
    width: i64,
}

impl Update<'_> {
    // Use the same expression, sign and layout proof at every tile size.
    fn product(&self, slots: &[Slot]) -> Option<Product> {
        let product = self.packed_product(slots)?;
        let [(x, x_by_column), (y, by_column)] = product.factors();
        let height = prepared_count(self.rows, slots)?;
        let width = prepared_count(self.repeat?.columns, slots)?;
        if !(1..=4).contains(&height) || !(1..=REGISTER_COLUMNS as u64).contains(&width) {
            return None;
        }
        Some(Product {
            dst: self.dst,
            x,
            y,
            x_by_column,
            ops: product.ops,
            by_column,
            height: height as i64,
            width: width as i64,
        })
    }
}

// A full row pair occupies the two lanes of one column. The odd row
// instead pairs cells in adjacent columns. Only an odd final cell is scalar.
enum Axis {
    Rows,
    Columns,
    Single,
}

struct Sum {
    row: usize,
    col: usize,
    axis: Axis,
    acc: Accumulator,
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
        for r in [rows, self.dim(product.dst, offset_of!(Slot, rows))] {
            let ok = self.b.ins().icmp_imm_s(I::Equal, r, height);
            fits = self.b.ins().band(fits, ok);
        }
        if !product.x_by_column {
            let stride = self.dim(product.x, offset_of!(Slot, rows));
            let packed = self.b.ins().icmp_imm_s(I::Equal, stride, height);
            fits = self.b.ins().band(fits, packed);
        }
        if !product.by_column {
            let stride = self.dim(product.y, offset_of!(Slot, rows));
            let packed = self.b.ins().icmp_imm_s(I::Equal, stride, width);
            fits = self.b.ins().band(fits, packed);
        }
        let general = self.b.create_block();
        self.loop_test(fits, general);

        // Keep at most eight live vector sums per tile. An even tile
        // width leaves at most one unpaired cell overall.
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
            self.add_count(self.simd_elements, elements);
        }
        self.add_count(self.register_columns, columns);
        self.count_one(self.fixed_updates);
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
                let (axis, cells) = if !odd {
                    (Axis::Rows, Cells::Pair(dst, offset))
                } else if col + 1 == width {
                    (Axis::Single, Cells::Scalar(dst, offset))
                } else if height == 1 {
                    (Axis::Columns, Cells::Pair(dst, offset))
                } else {
                    let addr = self.b.ins().iadd_imm_s(dst, i64::from(offset));
                    let step = self.b.ins().iconst(I64, height * 8);
                    (Axis::Columns, Cells::Strided(addr, step))
                };
                let acc = self.accumulator(cells);
                self.resume_accumulator(acc);
                sums.push(Sum {
                    row: row as usize,
                    col: col as usize,
                    axis,
                    acc,
                });
            }
        }

        sums
    }

    // Pack consecutive inputs only when both cells belong to this tile.
    fn tile_inputs(&mut self, id: usize, base: Value, count: i64, packed: bool) -> Vec<Value> {
        (0..count)
            .step_by(if packed { 2 } else { 1 })
            .map(|i| {
                let offset = (self.element_width(id) * i) as i32;
                let cells = if packed && i + 1 < count {
                    Cells::Pair(base, offset)
                } else {
                    Cells::Scalar(base, offset)
                };
                self.load_numeric_cells(id, cells)
            })
            .collect()
    }

    fn fixed_tile(&mut self, p: &Product, first: Value, width: i64, pass: Passes) -> Option<()> {
        let dst = self.column_base(p.dst, first);
        let sums = self.tile_sums(dst, p.height, width);
        // y[k,j] advances one cell within each column. y[j,k] advances
        // by the width of the whole rectangle, even for a partial tile.
        let x_bytes = self.element_width(p.x);
        let y_bytes = self.element_width(p.y);
        let mut bases = Vec::new();
        if p.by_column {
            for j in 0..width {
                let col = self.b.ins().iadd_imm_s(first, j);
                bases.push(self.column_base(p.y, col));
            }
        } else {
            bases.push(self.element_address(p.y, first));
        }
        let x_columns = if p.x_by_column {
            (0..p.height)
                .map(|r| {
                    let col = self.b.ins().iconst(I64, r);
                    self.column_base(p.x, col)
                })
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let packed = !p.by_column && p.height == 1;
        // Count both operations in the fold. Budget one broadcast of
        // x for packed columns, otherwise one broadcast or insert per y.
        let inputs = (p.height + 1) / 2 + if packed { (width + 1) / 2 } else { width };
        let factor = LoopCost {
            operations: (p.ops.term.op.cost() + p.ops.update.op.cost()) * sums.len()
                + if packed { 1 } else { width as usize },
            loads: inputs as usize,
            live: sums.len(),
        }
        .factor(false);
        let update = |this: &mut Self, k, offset| {
            let x = if p.x_by_column {
                let bytes = this.b.ins().imul_imm_s(k, x_bytes);
                x_columns
                    .chunks(2)
                    .map(|cols| {
                        let mut load = |base| {
                            let address = this.b.ins().iadd(base, bytes);
                            this.load_numeric_cells(
                                p.x,
                                Cells::Scalar(address, (x_bytes * offset) as i32),
                            )
                        };
                        let a = load(cols[0]);
                        if cols.len() == 1 {
                            a
                        } else {
                            let b = load(cols[1]);
                            this.pair(a, b)
                        }
                    })
                    .collect()
            } else {
                let i = this.b.ins().imul_imm_s(k, p.height);
                let left = this.element_address(p.x, i);
                let left = this.b.ins().iadd_imm_s(left, offset * p.height * x_bytes);
                this.tile_inputs(p.x, left, p.height, true)
            };
            let step = if p.by_column {
                y_bytes
            } else {
                y_bytes * p.width
            };
            let bytes = this.b.ins().imul_imm_s(k, step);
            let y = if p.by_column {
                bases
                    .iter()
                    .map(|&base| {
                        let addr = this.b.ins().iadd(base, bytes);
                        this.load_numeric_cells(p.y, Cells::Scalar(addr, (offset * step) as i32))
                    })
                    .collect()
            } else {
                let right = this.b.ins().iadd(bases[0], bytes);
                let right = this.b.ins().iadd_imm_s(right, offset * step);
                this.tile_inputs(p.y, right, width, packed)
            };
            for sum in &sums {
                let a = x[sum.row / 2];
                let j = if packed { sum.col / 2 } else { sum.col };
                let (lhs, rhs) = match sum.axis {
                    Axis::Rows => (a, this.splat_pair(y[j])),
                    Axis::Columns => {
                        let values = if packed {
                            y[j]
                        } else {
                            this.pair(y[j], y[j + 1])
                        };
                        (this.splat_pair(a), values)
                    }
                    Axis::Single => (a, y[j]),
                };
                this.accumulate(sum.acc, lhs, rhs, p.ops);
            }
            Some(())
        };
        if factor == 1 {
            self.each_pass(pass, |this, k| update(this, k, 0))?;
        } else {
            self.unrolled_range(pass.start, pass.end, 1, factor, update)?;
        }

        // A failed guard discards earlier tiles in the private output too.
        for sum in sums {
            self.store_reduction(sum.acc);
        }
        Some(())
    }
}
