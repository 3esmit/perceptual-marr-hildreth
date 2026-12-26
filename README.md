# perceptual-marr-hildreth

OpenCV-style Marr–Hildreth image hashing in Rust with a 576-bit fingerprint.

## Usage

Add the library to a Rust project with Cargo.

```sh
cargo add --git https://github.com/3esmit/perceptual-marr-hildreth.git perceptual-marr-hildreth
```

```rust
use perceptual_marr_hildreth::Rgb;

let rgb = vec![127; 64 * 64 * 3];
let image = Rgb { width: 64, height: 64, pixels: &rgb };
let signature = perceptual_marr_hildreth::hash(&image).unwrap();
```

Pass one decoded `Rgb` image with each dimension between 1 and 1024 pixels. Supply exactly `width * height * 3` bytes of packed RGB8 in row-major order, with orientation already applied.

The `Vec<String>` contains one 576-bit hash encoded as 144 hexadecimal digits. Compare the decoded bits by Hamming distance.

## Numerical compatibility

The default `hash` path runs entirely in Rust. Its reference is OpenCV 5.1 with Intel IPP AVX2 and the default alpha and scale (2 and 1). Build with `RUSTFLAGS="-C target-cpu=x86-64-v3"` on compatible processors for hardware fused multiply-add.

A small rounding change before a comparison can flip bits, especially on uniform regions. The implementation first evaluates each block using a combined spatial kernel. For close comparisons it recomputes the affected neighborhoods in overlapping 256×256 frequency tiles, including the zero padding at the right and bottom. The real rows and complex columns preserve the order of single-precision operations. Blocks sum the rounded samples in double precision.

On multicore hosts, large inputs use up to four threads for blur and resizing. Independent rows of frequency tiles run on up to three threads. These stages run in sequence, with one worker on single-CPU hosts.

## Development

Run `cargo test --all-features` with Rust 1.90 or later. This library can be built and used independently of PhotoPrism.

## References

- <https://github.com/opencv/opencv_contrib/tree/4.x/modules/img_hash/src>

## Origin and license

Extracted from the Rust similarity implementation in `3esmit/photoprism` at `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](https://github.com/3esmit/perceptual-marr-hildreth/blob/main/LICENSE).
