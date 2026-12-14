//! A stream whose prediction error takes one bit more than its samples, with and
//! without `set_tolerant_residuals`.

use truehd::process::{decode::Decoder, extract::Extractor, parse::Parser};
use truehd::utils::errors::ExtractError;

/// Two access units of 44.1 kHz mono noise. The second codes 25-bit residuals.
const STREAM: &[u8] = include_bytes!("assets/fba_mono_wide_residual.mlp");
/// The samples it was encoded from, as little-endian `i32`.
const SAMPLES: &[u8] = include_bytes!("assets/fba_mono_wide_residual.s32le");

/// The samples decoded up to the first access unit that fails, and whether one did.
fn decode(tolerant: bool) -> (Vec<i32>, bool, bool) {
    let mut parser = Parser::default();
    let mut decoder = Decoder::default();
    parser.set_tolerant_residuals(tolerant);
    decoder.set_tolerant_residuals(tolerant);

    let mut extractor = Extractor::default();
    extractor.push_bytes(STREAM);
    let mut samples = Vec::new();

    for frame in extractor {
        let frame = match frame {
            Ok(frame) => frame,
            Err(ExtractError::InsufficientData) => break,
            Err(error) => panic!("{error}"),
        };
        let Ok(access_unit) = parser.parse(&frame) else {
            return (samples, true, parser.used_tolerant_residuals());
        };
        let Ok(decoded) = decoder.decode_presentation(&access_unit, 0) else {
            return (samples, true, parser.used_tolerant_residuals());
        };
        samples.extend(
            decoded.pcm_data[..decoded.sample_length]
                .iter()
                .map(|row| row[0]),
        );
    }

    (samples, false, parser.used_tolerant_residuals())
}

#[test]
fn a_wide_residual_is_an_error_unless_asked_for() {
    let original: Vec<i32> = SAMPLES
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| i32::from_le_bytes(*bytes))
        .collect();

    let (samples, failed, used) = decode(false);
    assert!(failed && !used);
    assert_eq!(samples, original[..40]);

    let (samples, failed, used) = decode(true);
    assert!(!failed && used);
    assert_eq!(samples, original);
}
