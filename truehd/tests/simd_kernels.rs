//! Every kernel of the `simd` feature against the scalar code: the same samples
//! and the same errors, over whole streams and over damaged ones.
#![cfg(feature = "simd")]

use truehd::process::decode::{Decoder, Kernel};
use truehd::process::extract::Extractor;
use truehd::process::parse::Parser;
use truehd::utils::errors::ExtractError;

const STREAMS: &[(&str, &[u8])] = &[
    ("fba_176k", include_bytes!("assets/fba_176k.mlp")),
    ("fba_192k", include_bytes!("assets/fba_192k.mlp")),
    ("fba_192k_8ch", include_bytes!("assets/fba_192k_8ch.mlp")),
    ("fba_2ch", include_bytes!("assets/fba_2ch.mlp")),
    ("fba_atmos_cbi", include_bytes!("assets/fba_atmos_cbi.mlp")),
    (
        "fba_atmos_dimtrim",
        include_bytes!("assets/fba_atmos_dimtrim.mlp"),
    ),
    ("fba_atmos_obj", include_bytes!("assets/fba_atmos_obj.mlp")),
    (
        "fba_mono_wide_residual",
        include_bytes!("assets/fba_mono_wide_residual.mlp"),
    ),
    ("fba_spliced", include_bytes!("assets/fba_spliced.mlp")),
    ("fbb_6ch", include_bytes!("assets/fbb_6ch.mlp")),
    (
        "fbb_6ch_single",
        include_bytes!("assets/fbb_6ch_single.mlp"),
    ),
    ("fbb_copy", include_bytes!("assets/fbb_copy.mlp")),
    ("fbb_spliced", include_bytes!("assets/fbb_spliced.mlp")),
];

/// What an access unit decoded to: its samples, or the error it gave.
#[derive(Debug, PartialEq)]
enum Outcome {
    Samples {
        channels: usize,
        rows: Vec<[i32; 16]>,
        duplicate: bool,
        gap_before: usize,
    },
    ParseError(String),
    DecodeError(String),
}

/// Every access unit of `stream` at `presentation`, the decoder held to `kernel`.
fn decode(stream: &[u8], presentation: usize, kernel: Kernel, tolerant: bool) -> Vec<Outcome> {
    let mut parser = Parser::default();
    let mut decoder = Decoder::default();
    decoder.limit_kernel(kernel);
    assert_eq!(decoder.kernel(), kernel);
    parser.set_tolerant_residuals(tolerant);
    decoder.set_tolerant_residuals(tolerant);

    let mut extractor = Extractor::default();
    extractor.push_bytes(stream);
    let mut outcomes = Vec::new();

    for frame in extractor {
        let frame = match frame {
            Ok(frame) => frame,
            Err(ExtractError::InsufficientData) => break,
            Err(_) => continue,
        };
        let access_unit = match parser.parse(&frame) {
            Ok(access_unit) => access_unit,
            Err(error) => {
                outcomes.push(Outcome::ParseError(format!("{error:#}")));
                continue;
            }
        };

        outcomes.push(
            match decoder.decode_presentation(&access_unit, presentation) {
                Ok(decoded) => Outcome::Samples {
                    channels: decoded.channel_count,
                    rows: decoded.pcm_data[..decoded.sample_length].to_vec(),
                    duplicate: decoded.is_duplicate,
                    gap_before: decoded.gap_before,
                },
                Err(error) => {
                    parser.reset_for_next_major_sync();
                    decoder.reset_for_next_major_sync();
                    // The limit outlives the reset.
                    assert_eq!(decoder.kernel(), kernel);
                    Outcome::DecodeError(format!("{error:#}"))
                }
            },
        );
    }

    outcomes
}

/// The kernels this processor runs besides the scalar one.
fn kernels() -> Vec<Kernel> {
    [Kernel::Avx2, Kernel::Avx512]
        .into_iter()
        .filter(|&kernel| kernel <= Kernel::available())
        .collect()
}

#[test]
fn a_limit_never_widens_the_kernel() {
    let mut decoder = Decoder::default();
    assert_eq!(decoder.kernel(), Kernel::available());

    decoder.limit_kernel(Kernel::Avx512);
    assert_eq!(decoder.kernel(), Kernel::available());
    decoder.limit_kernel(Kernel::Scalar);
    assert_eq!(decoder.kernel(), Kernel::Scalar);
}

#[test]
fn every_kernel_decodes_the_streams_as_the_scalar_code_does() {
    for &(name, stream) in STREAMS {
        for presentation in 0..4 {
            let scalar = decode(stream, presentation, Kernel::Scalar, true);
            assert!(
                scalar
                    .iter()
                    .any(|outcome| matches!(outcome, Outcome::Samples { .. })),
                "{name} at {presentation} decodes nothing"
            );

            for kernel in kernels() {
                assert!(
                    decode(stream, presentation, kernel, true) == scalar,
                    "{name} at {presentation} with {kernel:?}"
                );
            }
        }
    }
}

/// Damage the parser lets through can send the filters out of their range,
/// where the lanes hand the block back to the scalar code: the errors have to be
/// the same ones, at the same access units, and the samples around them too.
/// Few blocks get that far, and the unit tests of the lanes cover the rest.
#[test]
fn every_kernel_fails_on_damaged_streams_as_the_scalar_code_does() {
    let mut errors = 0;

    for &(name, stream) in STREAMS {
        for damage in 0..6usize {
            let mut damaged = stream.to_vec();
            let mut seed = 0x9e37_79b9u32 ^ (damage as u32).wrapping_mul(0x85eb_ca6b);
            let mut random = || {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as usize
            };
            for _ in 0..1 + damaged.len() / 3000 {
                let at = random() % damaged.len();
                damaged[at] ^= 1 << (random() % 8);
            }

            for presentation in [0, 2, 3] {
                let scalar = decode(&damaged, presentation, Kernel::Scalar, false);
                errors += scalar
                    .iter()
                    .filter(|outcome| matches!(outcome, Outcome::DecodeError(_)))
                    .count();

                for kernel in kernels() {
                    assert!(
                        decode(&damaged, presentation, kernel, false) == scalar,
                        "{name}, damage {damage}, at {presentation} with {kernel:?}"
                    );
                }
            }
        }
    }

    assert!(errors > 0, "no decode error to compare");
}
