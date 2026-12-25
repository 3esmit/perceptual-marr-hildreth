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

The implementation combines convolution and block summation before comparing nine cells in each of 64 neighborhoods. Rounding can change the result. In the source project’s tests, a black-and-white split agreed with OpenCV on only 77.78% of bits.

## Development

Run `cargo test --all-features` with Rust 1.90 or later. This library can be built and used independently of PhotoPrism.

## References

- <https://github.com/opencv/opencv_contrib/tree/4.x/modules/img_hash/src>

## Origin and license

Extracted from the Rust similarity implementation in `3esmit/photoprism` at `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](LICENSE).
