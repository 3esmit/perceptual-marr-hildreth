//! OpenCV MarrHildrethHash, using the default alpha = 2 and scale = 1.
//! The 64 neighborhoods each contribute nine bits, most significant first.
use crate::Rgb;
use perceptual_core::pixels::pack_hex;
use std::sync::OnceLock;

const SIDE: usize = 512;

// BORDER_REFLECT_101 excludes the edge pixel from the reflected copy.
pub(crate) fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let k = i.unsigned_abs() % period;
    k.min(period - k)
}

fn blur(image: &Rgb<'_>) -> Vec<u8> {
    blur_rgb(image.pixels, image.width, image.height)
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn blur_rgb(pixels: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut gray = vec![0u8; w * h];
    for (dst, &[r, g, b]) in gray.iter_mut().zip(pixels.as_chunks::<3>().0) {
        let [r, g, b] = [r, g, b].map(u32::from);
        *dst = ((9798 * r + 19235 * g + 3735 * b + 16384) >> 15) as u8;
    }
    // GaussianBlur(7, 7, sigma=0) uses exact multiples of 1/64.
    // Preserve the fractional bits until after both passes.
    let mut tmp = vec![0u16; w + 6];
    let mut blurred = vec![0u8; w * h];
    for (y, out) in blurred.chunks_exact_mut(w).enumerate() {
        let [a, b, c, d, e, f, g] = std::array::from_fn(|j| {
            let start = reflect((y + j) as isize - 3, h) * w;
            &gray[start..start + w]
        });
        for x in 0..w {
            tmp[x + 3] = 2 * (u16::from(a[x]) + u16::from(g[x]))
                + 7 * (u16::from(b[x]) + u16::from(f[x]))
                + 14 * (u16::from(c[x]) + u16::from(e[x]))
                + 18 * u16::from(d[x]);
        }
        // Reflect only the three samples on either side of the row. The
        // horizontal pass can then read seven contiguous values everywhere.
        for j in 0..3 {
            tmp[j] = tmp[3 + reflect(j as isize - 3, w)];
            tmp[w + 3 + j] = tmp[3 + reflect((w + j) as isize, w)];
        }
        for x in 0..w {
            let value = 2 * u32::from(tmp[x] + tmp[x + 6])
                + 7 * u32::from(tmp[x + 1] + tmp[x + 5])
                + 14 * u32::from(tmp[x + 2] + tmp[x + 4])
                + 18 * u32::from(tmp[x + 3]);
            out[x] = ((value + 2048) >> 12) as u8;
        }
    }
    blurred
}

// OpenCV cubic interpolation has A = -0.75, with replication at the edges.
fn cubic(n: usize, fixed: bool) -> Vec<[(usize, f32); 4]> {
    (0..SIDE)
        .map(|p| {
            let x = (p as f32 + 0.5) * n as f32 / SIDE as f32 - 0.5;
            let i = x.floor() as isize;
            let t = x - x.floor();
            let weights = if fixed {
                let center = |x: f32| ((1.25 * x - 2.25) * x) * x + 1.0;
                let v = t + 1.0;
                let a = ((-0.75 * v + 3.75) * v - 6.0) * v + 3.0;
                let b = center(t);
                let c = center(1.0 - t);
                [a, b, c, 1.0 - a - b - c].map(|v| (v * 2048.0).round_ties_even() / 2048.0)
            } else {
                // The optimized resize path rounds each coefficient once.
                let t = f64::from(t);
                let u = 1.0 - t;
                let center = |x: f64| ((1.25 * x - 2.25) * x) * x + 1.0;
                [-0.75 * t * u * u, center(t), center(u), -0.75 * u * t * t].map(|v| v as f32)
            };
            std::array::from_fn(|j| {
                (
                    (i + j as isize - 1).clamp(0, n as isize - 1) as usize,
                    weights[j],
                )
            })
        })
        .collect()
}

// When each group of four output pixels advances an integral number
// of source columns the cubic phases repeat every four positions.
#[inline(always)]
fn phase4<const STEP: usize>(padded: &[u8], phases: &[[f32; 4]; 4], out: &mut [f32; SIDE]) {
    for (x, dst) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let start = STEP * x;
        let samples = &padded[start..start + STEP + 4];
        for i in 0..4 {
            // The first tap is floor((i + 0.5) * STEP / 4 - 0.5) - 1.
            // The two replicated pixels on the left add two to its index.
            let j = ((2 * i + 1) * STEP + 4) / 8;
            let [a, b, c, d] = phases[i];
            dst[i] = (f32::from(samples[j]) * a + f32::from(samples[j + 1]) * b)
                + (f32::from(samples[j + 2]) * c + f32::from(samples[j + 3]) * d);
        }
    }
}

type Taps = [(usize, f32); 4];

// Two copies of each endpoint make even the clamped taps contiguous.
// When the third tap is zero the stencil starts at the first padding
// byte. Otherwise its start is one byte before the padded second tap.
// For width one, all four samples are identical at either offset.
fn padded_start(col: &Taps) -> u16 {
    if col[2].0 == 0 {
        0
    } else {
        (col[1].0 + 1) as u16
    }
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn resize_rows(src: &[u8], w: usize, offset: usize, ys: &[Taps], dst: &mut [u8]) {
    let h = src.len() / w;
    // When an axis cannot fit all four taps, OpenCV falls back to
    // the generic byte resize path with 11 fractional bits per weight.
    let fixed = w.min(h) < 4;
    let xs = cubic(w, fixed);
    let border = |taps: &[(usize, f32); 4]| taps[0].0 == taps[1].0 || taps[2].0 == taps[3].0;
    let margin = if fixed {
        0
    } else {
        xs.iter().take_while(|col| border(col)).count()
    };
    // Only the four rows of the current cubic stencil are live. Replicated
    // edge taps reference the same row. Each source row is processed once.
    let mut tmp = [[0.0f32; SIDE]; 4];
    let mut next = 0;
    let mut padded = [0u8; 2 * SIDE + 4];
    let runs: Vec<_> = if w.is_multiple_of(SIDE / 4) {
        Vec::new()
    } else {
        xs.iter()
            .map(|col| (padded_start(col), col.map(|(_, weight)| weight)))
            .collect()
    };
    let phases = std::array::from_fn(|i| xs[i].map(|(_, t)| t));
    for (out, taps) in dst.chunks_exact_mut(SIDE).zip(ys) {
        let row = taps.map(|(i, weight)| (i - offset, weight));
        while next <= row[3].0 {
            let input = &src[next * w..][..w];
            let horizontal = &mut tmp[next % 4];
            next += 1;
            if w == 2 * SIDE {
                padded[0] = input[0];
                padded[1..=w].copy_from_slice(input);
                padded[w + 1] = input[w - 1];
                for (x, sample) in horizontal.iter_mut().enumerate() {
                    let i = 2 * x;
                    let inner = i16::from(padded[i + 1]) + i16::from(padded[i + 2]);
                    let outer = i16::from(padded[i]) + i16::from(padded[i + 3]);
                    *sample = f32::from(19 * inner - 3 * outer) / 32.0;
                }
            } else {
                padded[..2].fill(input[0]);
                padded[2..w + 2].copy_from_slice(input);
                padded[w + 2..w + 4].fill(input[w - 1]);
                if w.is_multiple_of(SIDE / 4) {
                    match w / (SIDE / 4) {
                        1 => phase4::<1>(&padded, &phases, horizontal),
                        2 => phase4::<2>(&padded, &phases, horizontal),
                        3 => phase4::<3>(&padded, &phases, horizontal),
                        4 => phase4::<4>(&padded, &phases, horizontal),
                        5 => phase4::<5>(&padded, &phases, horizontal),
                        6 => phase4::<6>(&padded, &phases, horizontal),
                        7 => phase4::<7>(&padded, &phases, horizontal),
                        _ => unreachable!(),
                    }
                } else {
                    for (sample, &(start, [a, b, c, d])) in horizontal.iter_mut().zip(&runs) {
                        let start = usize::from(start);
                        let p = &padded[start..start + 4];
                        *sample = (f32::from(p[0]) * a + f32::from(p[1]) * b)
                            + (f32::from(p[2]) * c + f32::from(p[3]) * d);
                    }
                }
                // OpenCV adds alternating taps first for the last two
                // columns when the interior width is not divisible by four.
                if margin % 2 == 1 {
                    for x in SIDE - margin - 2..SIDE - margin {
                        let [a, b, c, d] = xs[x].map(|(i, weight)| f32::from(input[i]) * weight);
                        horizontal[x] = (a + c) + (b + d);
                    }
                }
            }
        }
        let [(a, wa), (b, wb), (c, wc), (d, wd)] = row.map(|(y, weight)| (&tmp[y % 4], weight));
        if fixed {
            for (x, pixel) in out.iter_mut().enumerate() {
                let v = a[x] * wa + (b[x] * wb + (c[x] * wc + d[x] * wd));
                *pixel = rounded_byte(v);
            }
            continue;
        }
        let edge = if border(&row) { SIDE / 2 } else { margin };
        if !border(&row) {
            // Evaluate a full row so the compiler can vectorize the interior.
            for x in 0..SIDE {
                let v = a[x].mul_add(wa, b[x] * wb) + c[x].mul_add(wc, d[x] * wd);
                out[x] = rounded_byte(v);
            }
        }
        // Replication on either axis switches both passes to the border path.
        // The optimized filter fuses the first product on the two inner
        // rows and the second on the two outer rows. Grouping all four
        // identically changes pixels that land right on a half step.
        for x in (0..edge).chain(SIDE - edge..SIDE) {
            let [(_, s), (_, t), (_, u), (_, v)] = xs[x];
            let horizontal = |i: usize| {
                let start = row[i].0 * w;
                let [a, b, c, d] = xs[x].map(|(j, _)| f32::from(src[start + j]));
                let ab = if i == 0 || i == 3 {
                    b.mul_add(t, a * s)
                } else {
                    a.mul_add(s, b * t)
                };
                d.mul_add(v, c.mul_add(u, ab))
            };
            let ac = horizontal(0) * wa + horizontal(2) * wc;
            let bd = horizontal(1) * wb + horizontal(3) * wd;
            out[x] = rounded_byte(ac + bd);
        }
    }
}

fn resize(src: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0; SIDE * SIDE];
    resize_rows(&src, w, 0, &cubic(h, w.min(h) < 4), &mut dst);
    dst
}

fn prepare(image: &Rgb<'_>) -> Vec<u8> {
    let (w, h) = (image.width, image.height);
    if w == SIDE && h == SIDE {
        return blur(image);
    }
    if w * h < 160_000 || crate::threads() == 1 {
        return resize(blur(image), w, h);
    }
    let ys = cubic(h, false);
    let mut dst = vec![0; SIDE * SIDE];

    // Split the output into horizontal strips. Keep the three extra input
    // rows on each side needed by the Gaussian blur, so only actual image
    // borders are reflected. All interpolation coordinates remain global.
    let strip = |i: usize, out: &mut [u8]| {
        let taps = &ys[i..i + out.len() / SIDE];
        let first = taps[0][0].0.saturating_sub(3);
        let end = (taps[taps.len() - 1][3].0 + 4).min(h);
        let slice = Rgb {
            width: w,
            height: end - first,
            pixels: &image.pixels[3 * w * first..3 * w * end],
        };
        resize_rows(&blur(&slice), w, first, taps, out);
    };
    let result = std::thread::scope(|scope| {
        let rows = if w * h >= 450_000 && crate::threads() >= 4 {
            128
        } else {
            256
        };
        let mut parts = dst.chunks_mut(SIDE * rows);
        let head = parts.next().unwrap();
        for (i, part) in parts.enumerate() {
            std::thread::Builder::new().spawn_scoped(scope, move || strip((i + 1) * rows, part))?;
        }
        strip(0, head);
        Ok::<_, std::io::Error>(())
    });
    if result.is_err() {
        // Fall back to one strip if the host could not create a thread.
        strip(0, &mut dst);
    }
    dst
}

// At 2^23 the spacing between adjacent f32 values is exactly one. Addition
// rounds ties to even, leaving the saturated byte in the low mantissa bits.
fn rounded_byte(v: f32) -> u8 {
    (v.clamp(0.0, 255.0) + 8_388_608.0).to_bits() as u8
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn equalize(data: &mut [u8]) {
    // Independent counters avoid a long dependency chain on flat fields.
    let mut bins = [[0u32; 256]; 4];
    for group in data.as_chunks::<4>().0 {
        for (table, &v) in bins.iter_mut().zip(group) {
            table[v as usize] += 1;
        }
    }
    let hist: [usize; 256] =
        std::array::from_fn(|i| bins.iter().map(|table| table[i] as usize).sum());
    let first = hist.iter().position(|&n| n != 0).unwrap();
    if hist[first] == data.len() {
        return;
    }
    let scale = 255.0 / (data.len() - hist[first]) as f32;
    let mut lut = [0u8; 256];
    let mut sum = 0;
    for i in first + 1..256 {
        sum += hist[i];
        lut[i] = (sum as f32 * scale).round_ties_even() as u8;
    }
    for v in data {
        *v = lut[*v as usize];
    }
}

pub(crate) fn mh_kernel() -> &'static [f32; 17 * 17] {
    static KERNEL: OnceLock<[f32; 17 * 17]> = OnceLock::new();
    KERNEL.get_or_init(|| {
        std::array::from_fn(|i| {
            let d = |v: usize| (v as f32 - 8.0) * 0.5;
            let x = d(i % 17);
            let y = d(i / 17);
            let a = x * x + y * y;
            // OpenCV uses a positive exponent here.
            (2.0 - a) * (a * 0.5).exp()
        })
    })
}

// Combine the 17x17 filter with the 16x16 sum before applying it. This
// gives a symmetric 32x32 kernel. Its upper-left quadrant consists of
// prefix sums of the original weights, mirrored on both axes at use time.
fn block_kernel() -> [[f64; 16]; 16] {
    let mut kernel = [[0.0; 16]; 16];
    let filter = mh_kernel();
    for y in 0..16 {
        for x in 0..16 {
            let weight = f64::from(filter[y * 17 + x]);
            for row in &mut kernel[y..] {
                for v in &mut row[x..] {
                    *v += weight;
                }
            }
        }
    }
    kernel
}

pub fn hash(image: &Rgb<'_>) -> Vec<String> {
    let mut data = prepare(image);
    equalize(&mut data);
    let mut blocks = direct(&data);
    crate::frequency::refine(&data, &mut blocks);
    pack_blocks(|x, y| std::array::from_fn(|dy| blocks[y + dy][x]))
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
fn direct(data: &[u8]) -> crate::frequency::Blocks {
    static KERNEL: OnceLock<[[f64; 16]; 16]> = OnceLock::new();
    let kernel = KERNEL.get_or_init(block_kernel);
    let mut blocks = [[0.; 31]; 31];
    // Each block dot product is symmetric both horizontally and vertically.
    // Add reflected byte pairs before weighting to save three quarters of
    // the multiplications. Four pixels sum to at most 1020, exact in u16.
    let mut row = [0u16; SIDE + 8];
    for (y, out) in blocks.iter_mut().enumerate() {
        if y % 4 == 3 {
            continue;
        }
        let mut acc = [[0.; 8]; 31];
        for (j, weights) in kernel.iter().enumerate() {
            let top = SIDE * (y * 16 + j).abs_diff(8);
            let bottom = SIDE * (y * 16 + 23 - j);
            let upper = &data[top..top + SIDE];
            let lower = &data[bottom..bottom + SIDE];
            for n in 0..SIDE {
                row[n + 8] = u16::from(upper[n]) + u16::from(lower[n]);
            }
            for n in 0..8 {
                row[n] = row[16 - n];
            }
            for (x, sum) in acc.iter_mut().enumerate() {
                if x % 4 == 3 {
                    continue;
                }
                let part = &row[x * 16..x * 16 + 32];
                for i in 0..16 {
                    let four = part[i] + part[31 - i];
                    sum[i % 8] += f64::from(four) * weights[i];
                }
            }
        }
        for (dst, vals) in out.iter_mut().zip(acc) {
            *dst = vals.iter().sum::<f64>() as f32;
        }
    }
    blocks
}

fn pack_blocks(column: impl Fn(usize, usize) -> [f32; 3]) -> Vec<String> {
    let mut bits = Vec::with_capacity(576);
    // fillBlocks passes the row as the x coordinate of the source ROI.
    for x in (0..29).step_by(4) {
        for y in (0..29).step_by(4) {
            let cells: [[f32; 3]; 3] = std::array::from_fn(|dx| column(x + dx, y));
            let avg = (cells.iter().flatten().map(|&v| f64::from(v)).sum::<f64>() / 9.0) as f32;
            bits.extend(cells.into_iter().flatten().map(|v| v > avg));
        }
    }
    vec![pack_hex(bits)]
}

#[test]
fn folded_blocks_match_individual_spatial_convolutions() {
    let data: Vec<_> = (0..SIDE * SIDE)
        .map(|i| ((i * 73) ^ (i / SIDE * 117) ^ (i / 11)) as u8)
        .collect();
    let blocks = direct(&data);
    let filter = mh_kernel();
    // Check the top and left reflections, an interior block, and the
    // last sampled corner against the unfused 17×17 spatial operation.
    for (x, y) in [(0, 0), (6, 0), (0, 8), (9, 14), (30, 30)] {
        let mut sum = 0.0;
        for dy in 0..16 {
            for dx in 0..16 {
                for (j, row) in filter.chunks_exact(17).enumerate() {
                    let sy = reflect((16 * y + dy + j) as isize - 8, SIDE);
                    for (i, &weight) in row.iter().enumerate() {
                        let sx = reflect((16 * x + dx + i) as isize - 8, SIDE);
                        sum += f64::from(data[sy * SIDE + sx]) * f64::from(weight);
                    }
                }
            }
        }
        assert_eq!(blocks[y][x], sum as f32);
    }
}

#[test]
fn selective_refinement_agrees_with_filtering_every_tile() {
    // Include noise, long flat runs and sharp borders in the same tile.
    let mut state = 73u32;
    let data: Vec<u8> = (0..SIDE * SIDE)
        .map(|n| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            if n % SIDE > 270 {
                57
            } else {
                (state >> 24) as u8
            }
        })
        .collect();
    let mut selected = direct(&data);
    crate::frequency::refine(&data, &mut selected);
    let full = crate::frequency::all_blocks(&data);
    let signature = |grid: &crate::frequency::Blocks| {
        pack_blocks(|x, y| std::array::from_fn(|dy| grid[y + dy][x]))
    };
    assert_eq!(signature(&selected), signature(&full));
}

#[test]
fn flat_fields_include_rounding_at_the_zero_padded_tiles() {
    let image = Rgb {
        width: 1,
        height: 1,
        pixels: &[85; 3],
    };
    // The final group on each axis overlaps the padded frequency tiles.
    assert_eq!(
        hash(&image),
        [format!(
            "{}000000000000000048",
            "000000000000000049".repeat(7)
        )]
    );
}

#[test]
fn diagonal_crosses_horizontal_and_vertical_tile_edges() {
    let pixels: Vec<_> = (0..128 * 128)
        .flat_map(|i| [if i % 128 <= i / 128 { 255 } else { 0 }; 3])
        .collect();
    let image = Rgb {
        width: 128,
        height: 128,
        pixels: &pixels,
    };
    // Full 72-byte Marr–Hildreth result from OpenCV 5.1 with IPP AVX2.
    assert_eq!(
        hash(&image),
        [concat!(
            "9b8100140120012400dfcdc080010001240013efe6e04120012400",
            "f869b7f370200124009b30d1bbf9b8100049ec370cd27dfcdc0800",
            "dcf220e091fefe6e04c3b3e9138fc6e37f37"
        )]
    );
}

#[test]
fn resize_matches_opencv_at_half_steps() {
    // A three-pixel row takes the fixed-point interpolation path.
    let narrow = vec![
        105, 107, 109, 104, 106, 107, 102, 103, 105, 101, 102, 103, 101, 101, 102, 102, 102, 101,
        104, 103, 102,
    ];
    assert_eq!(resize(narrow, 3, 7)[131 * SIDE + 214], 104);

    // The top and right edges repeat source samples in both directions.
    let mut corner = vec![0; 8 * 9];
    corner[5..8].copy_from_slice(&[148, 153, 154]);
    corner[13..16].copy_from_slice(&[147, 152, 153]);
    assert_eq!(resize(corner, 8, 9)[6 * SIDE + 422], 154);
}

#[test]
fn blur_reflects_rows_narrower_than_the_kernel() {
    let pixels = [0, 5, 100, 145, 254, 255].map(|v| [v; 3]);
    let image = Rgb {
        width: 2,
        height: 3,
        pixels: pixels.as_flattened(),
    };
    // The center row has a brightness of 125.5 after both passes.
    assert_eq!(blur(&image), [118, 118, 126, 126, 133, 133]);
}

#[test]
fn byte_rounding_saturates_and_preserves_half_steps() {
    for i in -1..=255 {
        let half = i as f32 + 0.5;
        for v in [half.next_down(), half, half.next_up()] {
            assert_eq!(rounded_byte(v), v.round_ties_even() as u8, "{v}");
        }
    }
}

#[test]
fn half_scale_matches_cubic_at_edges_and_interior() {
    let w = 2 * SIDE;
    for h in [3, 17] {
        let src: Vec<_> = (0..w * h).map(|i| (i * 37 + i / 53) as u8).collect();
        let dst = resize(src.clone(), w, h);
        let xs = cubic(w, h < 4);
        for (y, row) in cubic(h, h < 4).iter().enumerate() {
            for x in [0, 1, 122, 311, SIDE - 2, SIDE - 1] {
                let mut value = 0.0;
                for &(r, a) in row {
                    let sample = xs[x]
                        .iter()
                        .map(|&(c, b)| f32::from(src[r * w + c]) * b)
                        .sum::<f32>();
                    value += sample * a;
                }
                assert_eq!(dst[y * SIDE + x], value.round_ties_even() as u8);
            }
        }
    }
}

#[test]
fn white_single_pixel_has_no_contrast() {
    let image = Rgb {
        width: 1,
        height: 1,
        pixels: &[255; 3],
    };
    assert_eq!(hash(&image), ["00".repeat(72)]);
}

#[test]
fn matches_opencv_on_asymmetric_rgb() {
    let pixels: Vec<_> = (0..37 * 27 * 3).map(|i| i as u8).collect();
    let image = Rgb {
        width: 37,
        height: 27,
        pixels: &pixels,
    };
    assert_eq!(
        hash(&image),
        [concat!(
            "da32768c9db1242626da3276c490d899b3a41b93db7246ce",
            "91b326da491b3246cc9d923fd8491b23764edb92db64cd99",
            "3b664eca9ad964ed193b727b6e6cd96484c4ed99236748c9"
        )]
    );
}

#[test]
fn strip_boundaries_match_full_frame_blur_and_resize() {
    for (width, height) in [(611, 397), (701, 801), (1024, 768)] {
        let pixels: Vec<_> = (0..width * height * 3)
            .map(|i| (i * 73 + i / 31) as u8)
            .collect();
        let image = Rgb {
            width,
            height,
            pixels: &pixels,
        };
        assert_eq!(prepare(&image), resize(blur(&image), width, height));
    }
}

#[test]
fn grayscale_two_column_remainder_rounds_half_to_even() {
    let mut src = vec![69; 21 * 23];
    for j in 0..3 {
        src[(9 + j) * 21 + 18 + j..(10 + j) * 21].fill(70);
    }
    // Last two interior columns for width 21 are 473 and 474. Summing
    // adjacent taps here would produce 69.499985 instead of 69.5.
    assert_eq!(resize(src, 21, 23)[243 * SIDE + 473], 70);
}

#[test]
fn repeated_horizontal_phases_match_general_cubic_taps() {
    for step in 1..8 {
        let width = step * (SIDE / 4);
        let row: Vec<_> = (0..width).map(|x| ((x * 37) ^ (x / 13)) as u8).collect();
        let dst = resize(row.repeat(SIDE), width, SIDE);
        // At unit vertical scale the output is just the cubic sample
        // across the source row, including both replicated borders.
        for (x, taps) in cubic(width, false).iter().enumerate() {
            let sample = taps
                .iter()
                .map(|&(i, weight)| f32::from(row[i]) * weight)
                .sum::<f32>();
            assert_eq!(
                dst[SIDE * 256 + x],
                rounded_byte(sample),
                "width {width}, column {x}"
            );
        }
    }
}

#[test]
fn padded_windows_reproduce_every_clamped_tap() {
    for width in 1..=2 * SIDE {
        for col in cubic(width, width < 4) {
            let start = usize::from(padded_start(&col));
            assert!(start + 4 <= width + 4);
            let actual = std::array::from_fn(|j| (start + j).saturating_sub(2).min(width - 1));
            assert_eq!(actual, col.map(|(index, _)| index), "width {width}");
        }
    }
}
