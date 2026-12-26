//! Column transform for the inverse of the two-dimensional correlation.
//! The scaled inverse uses radix four throughout. Keep the final power-of-two
//! scaling outside this stage so all bins have the same magnitude convention.
use crate::complex::{conjugate, fft4, mul_real, short16, twiddle, Complex};
use std::sync::LazyLock;

static ROOTS: LazyLock<[Complex; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| match i {
        0 => [1.0, 0.0],
        64 => [0.0, -1.0],
        128 => [-1.0, 0.0],
        192 => [0.0, 1.0],
        _ => twiddle(256, i),
    })
});

// Combine four adjacent N-point transforms into one of length 4*N.
#[inline]
fn merge<const N: usize>(data: &mut [Complex], roots: &[Complex; 256]) {
    let (a, tail) = data.split_at_mut(N);
    let (b, tail) = tail.split_at_mut(N);
    let (c, d) = tail.split_at_mut(N);
    for i in 0..N {
        let k = i * (64 / N);
        let group = [
            a[i],
            mul_real(b[i], roots[k]),
            mul_real(c[i], roots[2 * k]),
            mul_real(d[i], roots[3 * k]),
        ];
        [a[i], b[i], c[i], d[i]] = fft4(group);
    }
}

pub(crate) fn inverse(data: &mut [Complex; 256]) {
    let roots = &*ROOTS;
    let mut work = [[0.0; 2]; 256];
    for (j, dst) in work.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        // Reverse the two outer radix-4 digits while gathering the rows.
        let offset = (j % 4) * 4 + j / 4;
        *dst = short16(std::array::from_fn(|i| {
            let [re, im] = data[16 * i + offset];
            [re, -im]
        }));
    }
    for block in work.chunks_exact_mut(64) {
        merge::<16>(block, roots);
    }
    merge::<64>(&mut work, roots);
    conjugate(&mut work);
    *data = work;
}

#[test]
fn normalized_inverse_column_before_scaling() {
    let mut data = std::array::from_fn(|i| [(i * 15 % 29) as f32, (i * 157 % 131) as f32]);
    inverse(&mut data);
    for (i, re, im) in [
        (0, 0x455e8000, 0x46822600),
        (1, 0x417c70a8, 0x41e23cf4),
        (22, 0x412fcbf8, 0xc313dce1),
        (137, 0x42c21d2d, 0xc3067908),
        (241, 0x42909016, 0xc2533de6),
        (255, 0xc28007a8, 0x41b1cf14),
    ] {
        assert_eq!(data[i].map(f32::to_bits), [re, im], "bin {i}");
    }
}
