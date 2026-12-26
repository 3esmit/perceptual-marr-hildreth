//! Split-radix short transforms for the 256-point frequency tiles.
pub(crate) type Complex = [f32; 2];

pub(crate) fn add([a, b]: Complex, [c, d]: Complex) -> Complex {
    [a + c, b + d]
}
pub(crate) fn sub([a, b]: Complex, [c, d]: Complex) -> Complex {
    [a - c, b - d]
}
pub(crate) fn rot([a, b]: Complex) -> Complex {
    [b, -a]
}
#[inline(always)]
fn mix([a, b]: Complex, s: f32, [c, d]: Complex) -> Complex {
    [a.mul_add(s, c), b.mul_add(s, d)]
}
#[inline(always)]
pub(crate) fn fft4([a, b, c, d]: [Complex; 4]) -> [Complex; 4] {
    let p = add(a, c);
    let q = add(b, d);
    let r = sub(a, c);
    let s = rot(sub(b, d));
    [add(p, q), add(r, s), sub(p, q), sub(r, s)]
}
#[inline(always)]
fn eight(x: [Complex; 8]) -> [Complex; 8] {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    let even = fft4(std::array::from_fn(|i| add(x[i], x[i + 4])));
    let [a, b, c, d] = std::array::from_fn(|i| sub(x[i], x[i + 4]));
    let u = sub(b, d);
    let v = add(b, d);
    let p = mix(u, S, a);
    let q = mix(u, -S, a);
    let r = rot(mix(v, S, c));
    let s = rot(mix(v, -S, c));
    [
        even[0],
        add(p, r),
        even[1],
        sub(q, s),
        even[2],
        add(q, s),
        even[3],
        sub(p, r),
    ]
}
#[inline(always)]
fn sixteen(x: [Complex; 16]) -> [Complex; 16] {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const C: f32 = 0.923_879_5;
    const T: f32 = 0.414_213_57;
    let even = eight(std::array::from_fn(|i| add(x[i], x[i + 8])));
    let [a, b, c, d, e, g, h, j] = std::array::from_fn(|i| sub(x[i], x[i + 8]));
    let e1 = mix(g, -T, b);
    let e2 = mix(d, -T, j);
    let f1 = mix(b, T, g);
    let f2 = mix(j, T, d);
    let u = sub(c, h);
    let v = add(c, h);
    let p = mix(u, S, a);
    let q = mix(u, -S, a);
    let r = mix(v, S, e);
    let s = mix(v, -S, e);
    let i1 = mix(sub(e1, e2), C, p);
    let j1 = rot(mix(add(f1, f2), C, r));
    let i7 = mix(sub(e1, e2), -C, p);
    let j7 = rot(mix(add(f1, f2), -C, r));
    let i3 = mix(sub(f1, f2), C, q);
    let j3 = rot(mix(add(e1, e2), -C, s));
    let i5 = mix(sub(f1, f2), -C, q);
    let j5 = rot(mix(add(e1, e2), C, s));
    [
        even[0],
        add(i1, j1),
        even[1],
        sub(i3, j3),
        even[2],
        add(i5, j5),
        even[3],
        sub(i7, j7),
        even[4],
        add(i7, j7),
        even[5],
        sub(i5, j5),
        even[6],
        add(i3, j3),
        even[7],
        sub(i1, j1),
    ]
}
pub(crate) fn conjugate(data: &mut [Complex]) {
    for x in data {
        x[1] = -x[1];
    }
}
use std::sync::LazyLock;
pub(crate) fn twiddle(n: usize, k: usize) -> Complex {
    let angle = -std::f64::consts::TAU * k as f64 / n as f64;
    [angle.cos() as f32, angle.sin() as f32]
}
#[inline(always)]
pub(crate) fn mul_real([r, i]: Complex, [c, s]: Complex) -> Complex {
    [s.mul_add(-i, r * c), s.mul_add(r, i * c)]
}
// Fixed twiddles avoid multiplying by zero and keep the two radix-four
// stages small enough to inline. The real transform has a different
// rounding order from the split-radix forward column above.
#[inline(always)]
pub(crate) fn short16(x: [Complex; 16]) -> [Complex; 16] {
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2;
    const C: f32 = 0.923_879_5;
    const T: f32 = 0.382_683_43;
    let [a, b, c, d] = std::array::from_fn(|j| fft4(std::array::from_fn(|i| x[4 * i + j])));
    let g = [
        fft4([a[0], b[0], c[0], d[0]]),
        fft4([
            a[1],
            mul_real(b[1], [C, -T]),
            mul_real(c[1], [S, -S]),
            mul_real(d[1], [T, -C]),
        ]),
        fft4([
            a[2],
            mul_real(b[2], [S, -S]),
            rot(c[2]),
            mul_real(d[2], [-S, -S]),
        ]),
        fft4([
            a[3],
            mul_real(b[3], [T, -C]),
            mul_real(c[3], [-S, -S]),
            mul_real(d[3], [-C, T]),
        ]),
    ];
    std::array::from_fn(|k| g[k % 4][k / 4])
}
#[inline(always)]
pub(crate) fn short8(x: [Complex; 8]) -> [Complex; 8] {
    // The 8-point stage rounds this coefficient up one ULP.
    const S: f32 = std::f32::consts::FRAC_1_SQRT_2.next_up();
    let [a, b, c, d] = fft4([x[0], x[2], x[4], x[6]]);
    let [e, f, g, h] = fft4([x[1], x[3], x[5], x[7]]);
    let f = add(f.map(|x| x * S), rot(f).map(|x| x * S));
    let g = rot(g);
    let h = sub(rot(h).map(|x| x * S), h.map(|x| x * S));
    [
        add(a, e),
        add(b, f),
        add(c, g),
        add(d, h),
        sub(a, e),
        sub(b, f),
        sub(c, g),
        sub(d, h),
    ]
}
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(crate) fn real_fft(data: &mut [Complex; 128], inverse: bool) {
    static TW: LazyLock<[[Complex; 16]; 8]> = LazyLock::new(|| {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i * j == 32 {
                    [0., -1.]
                } else {
                    twiddle(128, i * j)
                }
            })
        })
    });
    let tw = &*TW;
    if inverse {
        conjugate(data);
    }
    let mut z = [[[0.; 2]; 8]; 16];
    for i in 0..8 {
        let y = short16(std::array::from_fn(|j| data[j * 8 + i]));
        for j in 0..16 {
            z[j][i] = mul_real(y[j], tw[i][j]);
        }
    }
    for j in 0..16 {
        let f = short8(z[j]);
        for i in 0..8 {
            data[i * 16 + j] = f[i];
        }
    }
    if inverse {
        conjugate(data);
    }
}
#[multiversion::multiversion(targets("x86_64+avx2+fma"))]
pub(crate) fn fft256<const SPARSE: bool>(data: &mut [Complex; 256]) {
    static TW: LazyLock<[[Complex; 16]; 16]> =
        LazyLock::new(|| std::array::from_fn(|i| std::array::from_fn(|j| twiddle(256, i * j))));
    let tw = &*TW;
    let mut z = [[[0.; 2]; 16]; 16];
    for i in 0..16 {
        // The final tile has 32 useful rows and 16 halo rows. After
        // gathering the stride-16 inputs only the first three are live.
        let y = sixteen(std::array::from_fn(|j| {
            if SPARSE && j >= 3 {
                [0.; 2]
            } else {
                data[j * 16 + i]
            }
        }));
        for j in 0..16 {
            let [r, im] = y[j];
            let [c, s] = tw[i][j];
            z[j][i] = [c.mul_add(r, -s * im), c.mul_add(im, s * r)];
        }
    }
    for j in 0..16 {
        let f = sixteen(z[j]);
        for i in 0..16 {
            data[i * 16 + j] = f[i];
        }
    }
}

#[test]
fn zero_padded_column_matches_full_transform() {
    let mut full = [[0.; 2]; 256];
    for (i, slot) in full[..48].iter_mut().enumerate() {
        *slot = [(i * 131 % 173) as f32, (i * 23 % 137) as f32];
    }
    let mut short = full;
    fft256::<false>(&mut full);
    fft256::<true>(&mut short);
    for i in 0..256 {
        assert_eq!(full[i].map(f32::to_bits), short[i].map(f32::to_bits));
    }
}
