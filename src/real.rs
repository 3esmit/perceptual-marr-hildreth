//! Real, 256-point row transform. Pack the even and odd samples into the
//! real and imaginary parts of a 128-point complex transform, then recover
//! each pair of reflected bins from their difference.

use crate::complex::{real_fft, Complex};
use std::sync::LazyLock;

static WEIGHTS: LazyLock<[Complex; 64]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let angle = std::f64::consts::TAU * i as f64 / 256.0;
        let (sin, cos) = angle.sin_cos();
        // Round the sine to single precision before subtracting it from 1.
        [(1.0 - sin as f32) * 0.5, -(cos as f32) * 0.5]
    })
});

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(crate) fn forward(data: &[f32; 256]) -> [Complex; 129] {
    let mut packed = std::array::from_fn(|i| [data[2 * i], data[2 * i + 1]]);
    real_fft(&mut packed, false);
    let mut out = [[0.0; 2]; 129];
    let [even, odd] = packed[0];
    out[0][0] = even + odd;
    out[128][0] = even - odd;
    out[64] = [packed[64][0], -packed[64][1]];
    let weights = &*WEIGHTS;
    for k in 1..64 {
        let [a, b] = packed[k];
        let [c, d] = packed[128 - k];
        let [re, im] = weights[k];
        let x = a - c;
        let y = b + d;
        let u = re.mul_add(x, -im * y);
        let v = re.mul_add(y, im * x);
        out[k] = [c + u, v - d];
        out[128 - k] = [a - u, v - b];
    }
    out
}

#[test]
fn real_spectrum_matches_single_precision_rounding() {
    let row = std::array::from_fn(|i| ((i * 37 + 13) % 256) as f32);
    let spectrum = forward(&row);
    // DC, Nyquist and reflected bins from OpenCV 5.1 with IPP AVX2.
    for (k, re, im) in [
        (0, 0x46ff0000, 0x00000000),
        (1, 0xc2d1fff0, 0x42d737d8),
        (12, 0xc25effa8, 0xc3bbeaba),
        (31, 0x443924e1, 0x439ebac7),
        (63, 0x43038cd0, 0x3fcea622),
        (64, 0xc3000000, 0xc3000000),
        (65, 0xc0d989ff, 0xc40a7b9d),
        (127, 0xc32ea376, 0x432a676a),
        (128, 0x43000000, 0x00000000),
    ] {
        assert_eq!(spectrum[k].map(f32::to_bits), [re, im], "bin {k}");
    }
}
