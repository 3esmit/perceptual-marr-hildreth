use crate::complex::{real_fft, Complex};
use std::sync::LazyLock;
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(crate) fn inverse(data: &[Complex; 129]) -> [f32; 256] {
    static TW: LazyLock<[Complex; 128]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            let a = std::f64::consts::TAU * i as f64 / 256.;
            if i == 64 {
                [0., 1.]
            } else {
                [a.cos() as f32, a.sin() as f32]
            }
        })
    });
    let tw = &*TW;
    let mut z = std::array::from_fn(|i| {
        let [a, b] = data[i];
        let [c, d] = data[128 - i];
        let [r, s] = tw[i];
        let u = (a - c) * r - (b + d) * s;
        let v = (b + d) * r + (a - c) * s;
        [(a + c) - v, (b - d) + u]
    });
    real_fft(&mut z, true);
    std::array::from_fn(|i| z[i / 2][i % 2])
}
