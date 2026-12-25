#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]

pub use perceptual_core::Rgb;

mod algorithm;

pub use algorithm::hash_with_filter;

/// Fingerprint a packed RGB8 image with 1 to 1024 pixels on each axis.
///
/// This standalone path combines convolution and block summation. Use
/// [`hash_with_filter`] for comparisons with OpenCV-generated fingerprints.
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
