//! OpenCV MarrHildrethHash, using the default alpha = 2 and scale = 1.
//! The 64 neighborhoods each contribute nine bits, most significant first.
use crate::Rgb;
use perceptual_core::pixels::pack_hex;
use std::sync::OnceLock;

const SIDE: usize = 512;

// BORDER_REFLECT_101 excludes the edge pixel from the reflected copy.
fn reflect(i: isize, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let k = i.unsigned_abs() % period;
    k.min(period - k)
}

fn blur(image: &Rgb<'_>) -> Vec<u8> {
    let (w, h) = (image.width, image.height);
    let gray: Vec<_> = image
        .pixels
        .chunks_exact(3)
        .map(|p| {
            ((9798 * p[0] as u32 + 19235 * p[1] as u32 + 3735 * p[2] as u32 + 16384) >> 15) as u8
        })
        .collect();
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
            let u = 1.0 - t;
            let center = |x: f32| ((1.25 * x - 2.25) * x) * x + 1.0;
            let mut weights = [-0.75 * t * u * u, center(t), center(u), -0.75 * u * t * t];
            if fixed {
                let v = t + 1.0;
                weights[0] = ((-0.75 * v + 3.75) * v - 6.0) * v + 3.0;
                weights[3] = 1.0 - weights[0] - weights[1] - weights[2];
                weights = weights.map(|v| (v * 2048.0).round_ties_even() / 2048.0);
            }
            std::array::from_fn(|j| {
                (
                    (i + j as isize - 1).clamp(0, n as isize - 1) as usize,
                    weights[j],
                )
            })
        })
        .collect()
}

fn resize(src: Vec<u8>, w: usize, h: usize) -> Vec<u8> {
    if w == SIDE && h == SIDE {
        return src;
    }
    // When an axis cannot fit all four taps, OpenCV falls back to
    // the generic byte resize path with 11 fractional bits per weight.
    let fixed = w.min(h) < 4;
    let mut tmp = vec![[0.0f32; SIDE]; h];
    if w == 2 * SIDE {
        // The scanner's 1024-wide thumbnails always land on half pixels.
        // The exact cubic weights are [-3, 19, 19, -3] / 32.
        let mut padded = [0u8; 2 * SIDE + 2];
        for (row, out) in src.chunks_exact(w).zip(&mut tmp) {
            padded[0] = row[0];
            padded[1..=w].copy_from_slice(row);
            padded[w + 1] = row[w - 1];
            for (x, sample) in out.iter_mut().enumerate() {
                let i = 2 * x;
                let inner = i16::from(padded[i + 1]) + i16::from(padded[i + 2]);
                let outer = i16::from(padded[i]) + i16::from(padded[i + 3]);
                *sample = f32::from(19 * inner - 3 * outer) / 32.0;
            }
        }
    } else {
        let xs = cubic(w, fixed);
        for (row, out) in src.chunks_exact(w).zip(&mut tmp) {
            for (sample, col) in out.iter_mut().zip(&xs) {
                *sample = col.iter().map(|&(x, a)| row[x] as f32 * a).sum();
            }
        }
    }
    let mut dst = vec![0; SIDE * SIDE];
    for (out, row) in dst.chunks_exact_mut(SIDE).zip(cubic(h, fixed)) {
        let [(a, wa), (b, wb), (c, wc), (d, wd)] = row.map(|(y, weight)| (&tmp[y], weight));
        for (x, pixel) in out.iter_mut().enumerate() {
            let v = a[x] * wa + b[x] * wb + c[x] * wc + d[x] * wd;
            *pixel = rounded_byte(v);
        }
    }
    dst
}

// At 2^23 the spacing between adjacent f32 values is exactly one. Addition
// rounds ties to even, leaving the saturated byte in the low mantissa bits.
fn rounded_byte(v: f32) -> u8 {
    (v.clamp(0.0, 255.0) + 8_388_608.0).to_bits() as u8
}

// Return false when every block has the same response.
fn equalize(data: &mut [u8]) -> bool {
    let mut hist = [0usize; 256];
    for &v in data.iter() {
        hist[v as usize] += 1;
    }
    let first = hist.iter().position(|&n| n != 0).unwrap();
    if hist[first] == data.len() {
        return false;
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
    true
}

// Combine the 17x17 filter with the 16x16 sum before applying it. This
// produces one 32x32 dot product per used block instead of 256 convolutions.
fn block_kernel() -> [[f64; 32]; 32] {
    let mut kernel = [[0.0; 32]; 32];
    for y in 0..17 {
        for x in 0..17 {
            let d = |v: usize| (v as f32 - 8.0) * 0.5;
            let a = d(x) * d(x) + d(y) * d(y);
            // OpenCV uses a positive exponent here.
            let weight = f64::from((2.0 - a) * (a * 0.5).exp());
            for row in &mut kernel[y..y + 16] {
                for v in &mut row[x..x + 16] {
                    *v += weight;
                }
            }
        }
    }
    kernel
}

pub fn hash(image: &Rgb<'_>) -> Vec<String> {
    let mut data = resize(blur(image), image.width, image.height);
    if !equalize(&mut data) {
        return vec!["00".repeat(72)];
    }
    static KERNEL: OnceLock<[[f64; 32]; 32]> = OnceLock::new();
    let kernel = KERNEL.get_or_init(block_kernel);
    // Accumulate three vertical neighbors together, preserving the order of
    // each floating-point sum. Only the top and left edges need reflection
    // since the last block ends at 30 * 16 + 31 - 8 = 503 on either axis.
    let column = |x: usize, y: usize| {
        let mut sums = [0.0; 3];
        for (j, row) in kernel.iter().enumerate() {
            let [a, b, c] = std::array::from_fn(|dy| {
                let start = SIDE * ((y + dy) * 16 + j).abs_diff(8);
                &data[start..start + SIDE]
            });
            for (i, &w) in row.iter().enumerate() {
                let col = (x * 16 + i).abs_diff(8);
                sums[0] += w * f64::from(a[col]);
                sums[1] += w * f64::from(b[col]);
                sums[2] += w * f64::from(c[col]);
            }
        }
        sums.map(|sum| sum as f32)
    };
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
