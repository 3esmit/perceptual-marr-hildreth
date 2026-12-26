#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub use perceptual_core::Rgb;

mod algorithm;
mod complex;
mod frequency;
mod inverse;
mod real;
mod scaled;

/// Fingerprint a packed RGB8 image with 1 to 1024 pixels on each axis.
///
/// The entire calculation runs in Rust. Close comparisons use a tiled
/// frequency transform that preserves the original single-precision rounding.
pub fn hash(image: &Rgb<'_>) -> Result<Vec<String>, &'static str> {
    image.validate()?;
    Ok(algorithm::hash(image))
}

#[test]
fn rejects_incomplete_rgb_data() {
    let frame = Rgb {
        width: 1,
        height: 1,
        pixels: &[0, 1],
    };
    assert!(hash(&frame).is_err());
}
