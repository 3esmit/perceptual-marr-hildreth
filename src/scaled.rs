//! Column transform for the inverse of the two-dimensional correlation.
//! The scaled inverse uses radix four throughout. Keep the final power-of-two
//! scaling outside this stage so all bins have the same magnitude convention.
use crate::complex::{fft4, mul_real, short16, twiddle, Complex};
use std::sync::LazyLock;

// Store the three nontrivial factors of each radix-four stage in
// separate contiguous arrays. Each lane then reads the next factor.
fn roots<const N: usize>() -> [[Complex; N]; 3] {
    std::array::from_fn(|j| {
        std::array::from_fn(|k| match (j + 1) * k * (64 / N) {
            0 => [1.0, 0.0],
            64 => [0.0, -1.0],
            128 => [-1.0, 0.0],
            192 => [0.0, 1.0],
            i => twiddle(256, i),
        })
    })
}

// Combine four adjacent N-point transforms into one of length 4*N.
#[inline]
fn merge<const N: usize>(data: &mut [Complex], roots: &[[Complex; N]; 3]) {
    let (a, tail) = data.split_at_mut(N);
    let (b, tail) = tail.split_at_mut(N);
    let (c, d) = tail.split_at_mut(N);
    for i in 0..N {
        let group = [
            a[i],
            mul_real(b[i], roots[0][i]),
            mul_real(c[i], roots[1][i]),
            mul_real(d[i], roots[2][i]),
        ];
        [a[i], b[i], c[i], d[i]] = fft4(group);
    }
}

#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(crate) fn inverse(data: &mut [Complex; 256], mask: u16) {
    static LARGE: LazyLock<[[Complex; 64]; 3]> = LazyLock::new(roots::<64>);
    static SMALL: LazyLock<[[Complex; 16]; 3]> = LazyLock::new(roots::<16>);
    let factors = &*LARGE;
    let small = &*SMALL;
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
        merge::<16>(block, small);
    }
    // The last radix-four stage writes rows k, k+64, k+128 and k+192.
    // Each bit selects 16 rows. Skip a group only when none of its
    // four outputs will be read, keeping the same butterfly otherwise.
    for i in 0..4 {
        let needed = (mask >> i) & 0x1111;
        if needed == 0 {
            continue;
        }
        for k in i * 16..i * 16 + 16 {
            let results = fft4([
                work[k],
                mul_real(work[64 + k], factors[0][k]),
                mul_real(work[128 + k], factors[1][k]),
                mul_real(work[192 + k], factors[2][k]),
            ]);
            for (j, [r, im]) in results.into_iter().enumerate() {
                data[64 * j + k] = [r, -im];
            }
        }
    }
}

#[test]
fn normalized_inverse_column_before_scaling() {
    let mut data = std::array::from_fn(|i| [(i * 15 % 29) as f32, (i * 157 % 131) as f32]);
    inverse(&mut data, u16::MAX);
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

#[test]
fn requested_rows_match_the_full_column() {
    let data = std::array::from_fn(|i| [(i * 31 % 137) as f32, (i * 113 % 97) as f32]);
    let mut full = data;
    inverse(&mut full, u16::MAX);
    let single = (0..16).map(|index| 1u16 << index);
    for mask in single.chain([0x1111, 0x4444, 0x5555, 0x7fff]) {
        let mut subset = data;
        inverse(&mut subset, mask);
        for i in 0..256 {
            if mask & (1 << (i / 16)) != 0 {
                assert_eq!(
                    subset[i].map(f32::to_bits),
                    full[i].map(f32::to_bits),
                    "mask {mask:#06x}, row {i}"
                );
            }
        }
    }
}
