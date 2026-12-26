//! Correlate a 17×17 kernel in overlapping 256×256 frequency tiles.
//! The last tile on each axis has only 32 output pixels and 16 halo
//! pixels. Its zero padding is significant to single precision rounding.
use crate::{
    complex::{fft256, Complex},
    inverse::inverse,
    real::forward,
};
use std::sync::LazyLock;
const N: usize = 256;
const SIDE: usize = 512;
const VALID: usize = N - 16;
type Row = [Complex; 129];
type Col = [Complex; N];

fn kernel() -> Vec<Col> {
    let mut rows = vec![[[0.; 2]; 129]; N];
    let weights = crate::algorithm::mh_kernel();
    for (out, taps) in rows.iter_mut().zip(weights.chunks_exact(17)) {
        let mut pad = [0.; N];
        pad[..17].copy_from_slice(taps);
        *out = forward(&pad);
    }
    (0..129)
        .map(|i| {
            let mut col = std::array::from_fn(|j| rows[j][i]);
            fft256::<false>(&mut col);
            for [r, i] in &mut col {
                *r *= 1. / 65536.;
                *i *= 1. / 65536.;
            }
            col
        })
        .collect()
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn transform(rows: &mut [Row], mask: u16, sparse: bool) {
    static KERNEL: LazyLock<Vec<Col>> = LazyLock::new(kernel);
    for (x, factors) in KERNEL.iter().enumerate() {
        let mut col = std::array::from_fn(|j| rows[j][x]);
        if sparse {
            fft256::<true>(&mut col);
        } else {
            fft256::<false>(&mut col);
        }
        for ([r, i], [c, s]) in col.iter_mut().zip(factors) {
            let [a, b] = [f64::from(*r), f64::from(*i)];
            let [c, s] = [f64::from(*c), f64::from(*s)];
            *r = (a * c + b * s) as f32;
            *i = (b * c - a * s) as f32;
        }
        if x == 0 || x == 128 {
            col[0][1] = 0.;
            col[128][1] = 0.;
            for y in 129..256 {
                let [r, i] = col[256 - y];
                col[y] = [r, -i];
            }
        }
        crate::scaled::inverse(&mut col, mask);
        // Only these block rows feed the real inverse below. Each
        // column is independent, so the remaining rows can stay packed.
        let mut left = mask;
        while left != 0 {
            let k = left.trailing_zeros() as usize;
            left &= left - 1;
            let start = k * 16;
            for (row, mut v) in rows[start..start + 16]
                .iter_mut()
                .zip(col[start..start + 16].iter().copied())
            {
                // The two real-only bins discard any imaginary roundoff before
                // recovering the real row from the packed spectrum.
                if x == 0 || x == 128 {
                    v[1] = 0.;
                }
                row[x] = v;
            }
        }
    }
}

pub(crate) type Blocks = [[f32; 31]; 31];
type Requests = [[u16; 3]; 3];

// A perturbation of 2^-16 in the normalized frequency transform covers
// 256 single-precision rounding units over forward, product and inverse.
// Cauchy-Schwarz bounds its effect on a 16×16 sum by 16 times the L2
// error. Use the actual energy of each zero-padded tile and round the
// 17×17 kernel's absolute sum (1.447e9) upward.
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn bounds(src: &[u8]) -> [[f32; 3]; 3] {
    std::array::from_fn(|ty| {
        std::array::from_fn(|tx| {
            let x = tx * VALID;
            let y = ty * VALID;
            let w = (SIDE - x).min(VALID) + 16;
            let h = (SIDE - y).min(VALID) + 16;
            let x0 = x.saturating_sub(8);
            let x1 = (x + w - 8).min(SIDE);
            let y0 = y.saturating_sub(8);
            let y1 = (y + h - 8).min(SIDE);
            // Bound reflected border samples by the maximum intensity.
            let mut energy = (w * h - (x1 - x0) * (y1 - y0)) as u32 * 255 * 255;
            for row in src[y0 * SIDE..y1 * SIDE].chunks_exact(SIDE) {
                energy += row[x0..x1]
                    .iter()
                    .map(|&v| u32::from(v) * u32::from(v))
                    .sum::<u32>();
            }
            (energy as f32).sqrt() * (16. * 1.5e9 / 65536.)
        })
    })
}

fn requests(src: &[u8], blocks: &Blocks) -> Requests {
    let radii = bounds(src);
    let mut pending = [[0; 3]; 3];
    for y in (0..29).step_by(4) {
        for x in (0..29).step_by(4) {
            let values = blocks[y..y + 3].iter().flat_map(|row| row[x..x + 3].iter());
            let avg = (values.clone().map(|&v| f64::from(v)).sum::<f64>() / 9.) as f32;
            // A difference against the mean has weights 8/9 for the
            // tested cell and -1/9 for its eight neighbors. Their L2
            // norm is below one. Sum the bounds of all involved tiles.
            let mut guard = 0.;
            for row in &radii[y / 15..=(y + 2) / 15] {
                guard += row[x / 15..=(x + 2) / 15].iter().sum::<f32>();
            }
            if values.clone().any(|&v| (v - avg).abs() <= guard) {
                for i in y..y + 3 {
                    for mark in &mut pending[i / 15][x / 15..=(x + 2) / 15] {
                        *mark |= 1 << (i % 15);
                    }
                }
            }
        }
    }
    pending
}

pub(crate) fn refine(src: &[u8], blocks: &mut Blocks) {
    let pending = requests(src, blocks);
    if pending == [[0; 3]; 3] {
        return;
    }
    apply(src, blocks, pending);
}

fn apply(src: &[u8], blocks: &mut Blocks, pending: Requests) {
    // Each 240-pixel tile row owns fifteen consecutive block rows. Leave
    // one active row for the calling thread and skip empty rows entirely.
    let active = pending.iter().filter(|&&mask| mask != [0; 3]).count();
    let mut workers = active.min(crate::threads());
    let missing = std::thread::scope(|scope| {
        for (ty, (rows, masks)) in blocks.chunks_mut(15).zip(pending).enumerate() {
            if masks == [0; 3] {
                continue;
            }
            if workers > 1 {
                if std::thread::Builder::new()
                    .spawn_scoped(scope, move || apply_row(src, rows, ty, masks))
                    .is_err()
                {
                    return Some(ty);
                }
                workers -= 1;
            } else {
                apply_row(src, rows, ty, masks);
            }
        }
        None
    });
    if let Some(start) = missing {
        for (ty, (rows, masks)) in blocks.chunks_mut(15).zip(pending).enumerate().skip(start) {
            apply_row(src, rows, ty, masks);
        }
    }
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn apply_row(src: &[u8], blocks: &mut [[f32; 31]], ty: usize, tiles: [u16; 3]) {
    let mut rows = vec![[[0.; 2]; 129]; N];
    let y = ty * VALID;
    let h = (SIDE - y).min(VALID);
    for (tx, mask) in tiles.into_iter().enumerate() {
        if mask == 0 {
            continue;
        }
        let x = tx * VALID;
        let w = (SIDE - x).min(VALID);
        // Load the contiguous portion of each row in one pass, then
        // mirror just the halo at either edge (without repeating the
        // endpoint). The rest of the short last tile stays zero.
        let x0 = x.saturating_sub(8);
        let x1 = (x + w + 8).min(SIDE);
        let left = if x == 0 { 8 } else { 0 };
        let mut previous = &[][..];
        let mut a = [0.; N];
        for i in 0..h + 16 {
            let y0 = crate::algorithm::reflect((y + i) as isize - 8, SIDE) * SIDE;
            let line = &src[y0 + x0..y0 + x1];
            if line == previous {
                rows[i] = rows[i - 1];
                continue;
            }
            previous = line;
            for (v, &pixel) in a[left..].iter_mut().zip(line) {
                *v = f32::from(pixel);
            }
            if x == 0 {
                for j in 0..8 {
                    a[j] = a[16 - j];
                }
            } else if x + w == SIDE {
                for j in 0..8 {
                    a[w + 8 + j] = a[w + 6 - j];
                }
            }
            rows[i] = forward(&a);
        }
        rows[h + 16..].fill([[0.; 2]; 129]);
        transform(&mut rows, mask, h == 32);
        // Only materialize inverse rows needed by a close comparison.
        let mut needed = mask;
        while needed != 0 {
            let index = needed.trailing_zeros() as usize;
            needed &= needed - 1;
            let mut sums = [0.; 15];
            for row in &rows[index * 16..(index + 1) * 16] {
                let samples = inverse(row);
                for (sum, chunk) in sums.iter_mut().zip(samples[..w].chunks_exact(16)) {
                    for &sample in chunk {
                        *sum += f64::from(sample);
                    }
                }
            }
            for (value, sum) in blocks[index][tx * 15..].iter_mut().zip(sums) {
                *value = sum as f32;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn all_blocks(src: &[u8]) -> Blocks {
    let mut out = [[0.; 31]; 31];
    apply(src, &mut out, [[0x7fff; 3], [0x7fff; 3], [1; 3]]);
    out
}
