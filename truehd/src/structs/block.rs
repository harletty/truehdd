//! Audio block structures and compression parameters.
//!
//! TrueHD audio compression operates on blocks containing 8-160 samples per channel.
//! Each block contains optional restart header, block header, and compressed audio data.
//!
//! ## Block Structure
//!
//! - **Restart header**: Decoder initialization parameters
//! - **Block header**: Parameter updates controlled by guard flags
//! - **Compressed data**: Huffman-encoded audio samples
//! - **Error protection**: Optional CRC and length validation

use anyhow::{Result, anyhow, bail};
use log::Level::Warn;
use log::{info, trace, warn};

use crate::log_or_err;
use crate::process::decode::DecoderState;
use crate::process::parse::{ParserRestartState, ParserState, ResidualPolicy};
use crate::structs::channel::ChannelParams;
use crate::structs::matrix::Matrixing;
use crate::structs::restart_header::{Guards, GuardsField, RestartHeader};
use crate::utils::bitstream_io::{
    BitWindow, BsIoSliceReader, HUFFMAN_DEEPEST_CODE, HuffmanTable, huffman_table_of,
};
use crate::utils::errors::BlockError;
use crate::utils::perf::Timer;

/// Block header containing selective parameter updates.
///
/// Block headers provide incremental updates to decoding parameters controlled
/// by guard flags. Only parameters with enabled guards can be updated.
#[derive(Debug, Default)]
pub struct BlockHeader {
    pub guards: Option<Guards>,
    pub block_size: Option<usize>,
    pub matrixing: Option<Matrixing>,
    pub output_shift: [Option<i8>; 16],
    pub quantiser_step_size: [Option<u32>; 16],
    pub channel_params: [Option<ChannelParams>; 16],
}

/// Complete audio block with compressed data and decoding parameters.
///
/// Contains 8-160 samples per channel with optional restart header,
/// block header, and compressed audio data.
#[derive(Debug, Default)]
pub struct Block {
    pub restart_header: Option<RestartHeader>,
    pub block_header: Option<BlockHeader>,
    pub block_data_bits: Option<u16>,
    /// The bits each primitive matrix bypasses, one row per sample of the block.
    pub bypassed_lsb: Vec<[u8; 16]>,
    /// The residual of each channel, one row per sample of the block.
    pub block_data: Vec<[i32; 16]>,
    pub block_header_crc: u8,
}

/// How a channel's samples are read through a block: the constants of the
/// arithmetic, and whether the parameters allow reading a sample in one go.
#[derive(Clone, Copy, Default)]
struct SampleRead {
    /// Whether the fields below hold. Parameters out of their ranges are left to
    /// the reads that report them.
    plain: bool,
    table: Option<&'static HuffmanTable>,
    lsbs_bits: u32,
    /// The channel's offset, less what centres the code and the bits after it.
    bias: i32,
    quantiser_step_size: u32,
}

impl SampleRead {
    fn is_zero(&self) -> bool {
        self.plain && self.table.is_none() && self.lsbs_bits == 0 && self.bias == 0
    }

    fn new(huff_type: usize, huff_lsbs: u32, huff_offset: i32, quantiser_step_size: u32) -> Self {
        // A window consumes at most 31 bits. Reserve nine for a Huffman
        // code, but an uncoded 24-bit residual needs no prefix.
        if quantiser_step_size > huff_lsbs
            || (huff_lsbs - quantiser_step_size > 22 && !(huff_type == 0 && huff_lsbs <= 24))
            || huff_type > 3
        {
            return Self::default();
        }

        let lsbs_bits = huff_lsbs - quantiser_step_size;
        let centre = if huff_type != 0 {
            let shift = lsbs_bits as i32 + (2 - huff_type as i32);

            if shift < 0 { 0 } else { 1 << shift }
        } else if lsbs_bits > 0 {
            1 << (lsbs_bits - 1)
        } else {
            0
        };

        Self {
            plain: true,
            table: huffman_table_of(huff_type),
            lsbs_bits,
            bias: huff_offset.wrapping_sub(centre),
            quantiser_step_size,
        }
    }

    /// The caller checks `plain` before using the precomputed parameters.
    #[inline(always)]
    fn sample(&self, window: &mut BitWindow<'_>, checked: bool, bypass: u64) -> Option<i32> {
        static UNCODED: HuffmanTable = [(0, 0); 512];
        let loaded = window.load();
        let word = window.bits();
        let table = self.table.unwrap_or(&UNCODED);
        let (code, len) = table[(word >> 55) as usize];
        let size = u32::from(len) + self.lsbs_bits;
        let lsbs = ((word << len) >> 32 >> (32 - self.lsbs_bits)) as i32;
        let audio =
            (lsbs + (i32::from(code) << self.lsbs_bits) + self.bias) << self.quantiser_step_size;

        if i32::from(code) == HUFFMAN_DEEPEST_CODE
            || (checked
                && (!(-(1 << 23)..1 << 23).contains(&audio)
                    || size > 29
                    || u64::from(size) + bypass > 32))
        {
            return None;
        }
        if let Some(loaded) = loaded {
            window.consume(loaded, size);
        } else if !window.consume_buffered(size) {
            return None;
        }
        Some(audio)
    }
}

/// Two short uncoded residuals fit a single read. Commit the pair
/// together, leaving saturation diagnostics to the general reader.
fn read_uncoded_pair(
    window: &mut BitWindow<'_>,
    a: &SampleRead,
    b: &SampleRead,
    begin: usize,
    rows: &mut [[i32; 16]],
) -> usize {
    let width = a.lsbs_bits + b.lsbs_bits;
    let mask = (1u32 << b.lsbs_bits) - 1;
    let mut trial = window.clone();
    for (n, row) in rows.iter_mut().enumerate() {
        let Some(bits) = trial.take(width) else {
            return n;
        };
        let x = (((bits as u32 >> b.lsbs_bits) as i32) + a.bias) << a.quantiser_step_size;
        let y = (((bits as u32 & mask) as i32) + b.bias) << b.quantiser_step_size;
        if !(-(1 << 23)..1 << 23).contains(&x) || !(-(1 << 23)..1 << 23).contains(&y) {
            return n;
        }
        row[begin] = x;
        row[begin + 1] = y;
        *window = trial.clone();
    }
    rows.len()
}

/// A stereo matrix can take a bit before the residuals. Commit that
/// bit with the row, so a failed read replays both from the same place.
fn read_stereo_matrix(
    window: &mut BitWindow<'_>,
    params: &[SampleRead],
    begin: usize,
    matrix: usize,
    rows: &mut [[i32; 16]],
    bypassed: &mut [[u8; 16]],
) -> usize {
    let mut trial = window.clone();
    for (n, (row, bypass)) in rows.iter_mut().zip(bypassed).enumerate() {
        let Some(bit) = trial.take(1) else {
            return n;
        };
        let Some(left) = params[0].sample(&mut trial, true, 1) else {
            return n;
        };
        let Some(right) = params[1].sample(&mut trial, true, 0) else {
            return n;
        };
        row[begin] = left;
        row[begin + 1] = right;
        bypass[matrix] = bit as u8;
        *window = trial.clone();
    }
    rows.len()
}

/// Without matrix bypass bits the same short sequence of reads repeats
/// for every row. Commit only complete rows so the general reader can
/// replay the first exceptional one with all its diagnostics.
fn read_rows<const N: usize, const CHECKED: bool>(
    window: &mut BitWindow<'_>,
    params: &[SampleRead],
    begin: usize,
    rows: &mut [[i32; 16]],
) -> usize {
    let mut trial = window.clone();
    for (n, row) in rows.iter_mut().enumerate() {
        for (read, out) in params[..N].iter().zip(&mut row[begin..begin + N]) {
            let Some(sample) = read.sample(&mut trial, CHECKED, 0) else {
                return n;
            };
            *out = sample;
        }
        *window = trial.clone();
    }
    rows.len()
}

impl BlockHeader {
    /// Read a block header into `self`, which must be freshly defaulted. In place
    /// because a header is 5 KiB of mostly absent updates, which returning it
    /// would copy twice on the way to its block.
    fn read_into(
        &mut self,
        state: &mut ParserState,
        reader: &mut BsIoSliceReader,
        policy: &mut ResidualPolicy,
    ) -> Result<()> {
        let samples_per_au = state.samples_per_au;
        let restart = &mut state.substream_state_mut()?.restart;
        let max_shift = restart.max_shift;

        let bh = self;

        if restart.guards.need_change(GuardsField::Guards) {
            // new_guards
            if reader.get()? {
                restart.guards = Guards::read(reader)?;
            }
        }

        let guards = restart.guards;

        if guards.need_change(GuardsField::BlockSize) {
            // new_block_size
            if reader.get()? {
                let block_size = reader.get_n::<u16>(9)? as usize;
                if !(8..=160).contains(&block_size) {
                    bail!(BlockError::InvalidBlockSizeRange(block_size));
                } else if block_size > samples_per_au {
                    bail!(BlockError::BlockSizeExceedsAU {
                        max: samples_per_au,
                        actual: block_size
                    });
                } else if block_size & 7 != 0 {
                    warn!(
                        code = "block.block_size_not_multiple_of_8";
                        "Block size {block_size} is not a multiple of 8"
                    )
                }

                bh.block_size = Some(block_size);
                restart.block_size = block_size;
            }
        }

        if guards.need_change(GuardsField::Matrixing) {
            // new_matrixing
            if reader.get()? {
                bh.matrixing = Some(Matrixing::read(state, reader)?);
            }
        }

        let restart = &mut state.substream_state_mut()?.restart;

        if guards.need_change(GuardsField::OutputShift) {
            // new_output_shift
            if reader.get()? {
                for i in 0..=restart.max_matrix_chan {
                    let output_shift = reader.get_s(4)?;
                    if output_shift > max_shift {
                        bail!(BlockError::OutputShiftTooLarge {
                            index: i,
                            value: output_shift,
                            max: max_shift,
                            substream: state.substream_index
                        });
                    }

                    bh.output_shift[i] = Some(output_shift);
                    restart.output_shift[i] = output_shift;
                }
            }
        }

        if guards.need_change(GuardsField::QuantiserStepSize) {
            // new_quantiser_step_size
            if reader.get()? {
                for i in 0..=restart.max_chan {
                    let quantiser_step_size = reader.get_n(4)?;

                    bh.quantiser_step_size[i] = Some(quantiser_step_size);
                    restart.quantiser_step_size[i] = quantiser_step_size;
                }
            }
        }

        let channels = restart.min_chan..=restart.max_chan;
        for (chi, params) in channels.clone().zip(&mut bh.channel_params[channels]) {
            // params_for_this_chan
            if reader.get()? {
                *params = Some(ChannelParams::read_with_policy(state, reader, chi, policy)?);
            }
        }

        Ok(())
    }

    pub fn update_decoder_state(&self, state: &mut DecoderState) -> Result<()> {
        if let Some(block_size) = self.block_size {
            state.substream_state_mut()?.block_size = block_size;
        }

        if let Some(matrixing) = &self.matrixing {
            matrixing.update_decoder_state(state)?;
        }

        let ss_state = state.substream_state_mut()?;

        for (i, output_shift) in self.output_shift.iter().enumerate() {
            if let Some(output_shift) = output_shift {
                ss_state.output_shift[i] = *output_shift;
            }
        }

        for (i, quantiser_step_size) in self.quantiser_step_size.iter().enumerate() {
            if let Some(quantiser_step_size) = quantiser_step_size {
                ss_state.quantiser_step_size[i] = *quantiser_step_size;
            }
        }

        for (i, channel_param) in self.channel_params.iter().enumerate() {
            if let Some(channel_param) = channel_param {
                channel_param.update_decoder_state(state, i)?;
            }
        }

        Ok(())
    }
}

impl Block {
    pub fn read(state: &mut ParserState, reader: &mut BsIoSliceReader) -> Result<Self> {
        let mut b = Block::default();
        b.read_into(state, reader, &mut ResidualPolicy::default())?;
        Ok(b)
    }

    /// As [`Default`] gives it, but for its sample rows, which
    /// [`read_into`](Self::read_into) sizes and clears when it comes to them.
    pub(crate) fn reset(&mut self) {
        self.restart_header = None;
        self.block_header = None;
        self.block_data_bits = None;
        self.block_header_crc = 0;
    }

    /// [`Block::read`] into a block that is already where it will live. `self` must be
    /// freshly defaulted or [`reset`](Self::reset).
    pub(crate) fn read_into(
        &mut self,
        state: &mut ParserState,
        reader: &mut BsIoSliceReader,
        policy: &mut ResidualPolicy,
    ) -> Result<()> {
        let header_setup = Timer::start();
        let b = self;

        // block_header_exists
        if reader.get()? {
            // restart_header_exists
            if reader.get()? {
                b.restart_header = Some(RestartHeader::read(state, reader)?);
            }

            b.block_header
                .insert(BlockHeader::default())
                .read_into(state, reader, policy)?;
        }

        b.block_data_bits = if state.substream_state()?.restart.error_protect {
            let block_data_bits = reader.get_n(16)?;
            if block_data_bits > 16000 {
                bail!(BlockError::BlockDataBitsTooLarge(block_data_bits));
            }
            Some(block_data_bits)
        } else {
            None
        };

        // TODO: for all substreams
        if !state.has_parsed_substream && state.substream_state()?.restart.block_index == 0 {
            // latency
            let au_offset = state.au_counter - state.last_major_sync_index;
            let samples_per_au = state.samples_per_au;
            let sample_offset = au_offset * samples_per_au;

            let output_timing = state.output_timing;
            let input_timing = state.input_timing;

            trace!(
                "AU {}: au_offset = {}, samples_per_au = {}",
                // , wrapped output_timing = {}, wrapped input_timing = {}",
                state.au_counter,
                au_offset,
                samples_per_au,
                // output_timing,
                // input_timing
            );

            let mut prev_latency = state.substream_state()?.latency;
            let latency = sample_offset
                .wrapping_add(output_timing)
                .wrapping_sub(input_timing)
                & 0xFFFF;

            {
                let ss_state = state.substream_state_mut()?;
                ss_state.prev_latency = prev_latency;
                ss_state.latency = latency;
            }

            state.max_latency = state.max_latency.max(latency);

            if !state.is_major_sync {
                state.advance = latency.wrapping_sub(samples_per_au);
            }

            trace!(
                "AU {}: latency = {}, prev_latency = {}, advance = {}",
                state.au_counter, latency, prev_latency, state.advance
            );

            if state.flags & 0x8000 == 0 || (!state.has_parsed_au) {
                prev_latency = latency;
            } else if prev_latency != latency {
                log_or_err!(
                    state,
                    Warn,
                    anyhow!(BlockError::LatencyInconsistent {
                        substream: state.substream_index
                    }),
                    reader
                );
            }

            if state.fifo_duration > prev_latency {
                log_or_err!(
                    state,
                    Warn,
                    anyhow!(BlockError::DurationExceedsLatency {
                        duration: state.fifo_duration,
                        latency
                    }),
                    reader
                );
            }

            let samples_per_75ms =
                crate::structs::sync::samples_per_75ms(state.audio_sampling_frequency_1);

            if prev_latency as u32 > samples_per_75ms {
                log_or_err!(
                    state,
                    Warn,
                    anyhow!(BlockError::LatencyTooHigh {
                        latency: prev_latency,
                        samples: samples_per_75ms
                    }),
                    reader
                );
            }

            if prev_latency < samples_per_au {
                log_or_err!(
                    state,
                    Warn,
                    anyhow!(BlockError::LatencyTooLow {
                        latency: prev_latency,
                        au: samples_per_au
                    }),
                    reader
                );
            }

            // update output timing
            {
                let i = state.substream_state()?.history_index;
                let output_timing = if !state.has_parsed_au || state.segment_start {
                    state.output_timing
                } else {
                    let i = i.wrapping_sub(1) & 0x7F;

                    state.substream_state()?.output_timing_history[i] + state.samples_per_au
                };

                state.substream_state_mut()?.output_timing_history[i] = output_timing;

                let substream_size = if state.substream_index == 0 {
                    state.substream_state()?.substream_end_ptr
                } else {
                    let end_ptr = state.substream_state()?.substream_end_ptr;
                    let start_ptr =
                        state.substream_state[state.substream_index - 1].substream_end_ptr;
                    end_ptr.checked_sub(start_ptr).ok_or_else(|| {
                        anyhow!(BlockError::SubstreamSizeUnderflow {
                            substream: state.substream_index,
                            end_ptr,
                            start_ptr,
                        })
                    })?
                };

                state.substream_state_mut()?.substream_size_history[i] =
                    (substream_size as usize) << 1;

                state.substream_state_mut()?.history_index = i.wrapping_add(1) & 0x7F;

                trace!(
                    "AU {}: unwrapped_output_timing = {}",
                    // , substream_size = {}, history_index = {}",
                    state.au_counter,
                    // state.substream_index,
                    output_timing,
                    // state.substream_state()?.substream_size_history[i],
                    // state.substream_state()?.history_index
                );
            }
        }

        let ParserRestartState {
            restart_sync_word,
            min_chan,
            max_chan,
            max_lsbs,
            block_size,
            error_protect,

            primitive_matrices,

            huff_offset,
            huff_lsbs,
            huff_type,
            lsb_bypass_used,
            lsb_bypass_bit_count,
            quantiser_step_size,
            ..
        } = state.substream_state()?.restart;

        let block_data_start_pos = reader.position()?;

        for (chi, &lsbs) in huff_lsbs
            .iter()
            .enumerate()
            .take(max_chan + 1)
            .skip(min_chan)
        {
            // The quantiser can change without a new channel header.
            if lsbs > max_lsbs
                || (lsbs == 25
                    && restart_sync_word != 0x31ec
                    && (huff_type[chi] != 0
                        || quantiser_step_size[chi] != 0
                        || !policy.permits(state)))
            {
                bail!(BlockError::HuffLsbsTooLarge {
                    channel: chi,
                    actual: lsbs as usize,
                    max: max_lsbs as usize
                });
            }
        }

        // Over the rows of the block read here before, where there was one.
        b.bypassed_lsb.clear();
        b.bypassed_lsb.resize(block_size, [0; 16]);
        b.block_data.clear();
        b.block_data.resize(block_size, [0; 16]);

        header_setup.record(&mut state.perf.block_header_setup);

        // What a sample of each channel takes to read, settled once for the block.
        let mut sample_reads = [SampleRead::default(); 16];
        for chi in min_chan..max_chan + 1 {
            sample_reads[chi & 15] = SampleRead::new(
                huff_type[chi],
                huff_lsbs[chi],
                huff_offset[chi],
                quantiser_step_size[chi],
            );
        }

        // The matrices that bypass bits, and how many: the count each states in
        // a substream that has counts, one bit where it has a flag.
        let mut bypassing = [(0usize, 0u32); 16];
        let mut bypassing_len = 0;
        for pmi in 0..primitive_matrices.min(16) {
            let bits = if restart_sync_word == 0x31EC {
                lsb_bypass_bit_count[pmi] as u32
            } else {
                lsb_bypass_used[pmi] as u32
            };

            if bits != 0 {
                bypassing[bypassing_len] = (pmi, bits);
                bypassing_len += 1;
            }
        }
        let bypassing = &bypassing[..bypassing_len];
        let checked = restart_sync_word != 0x31EC;

        let mut window = reader.window();

        let huffman = Timer::start();
        // Zero-width uncoded residuals with no offset are already in the
        // cleared rows. They take no bits. Keep min_chan for the limit
        // on the first channel's combined sample and matrix bypass bits.
        let mut params = sample_reads.get(min_chan..=max_chan).unwrap_or_default();
        let mut begin = min_chan;
        while let [first, rest @ ..] = params
            && first.is_zero()
        {
            params = rest;
            begin += 1;
        }
        while let [rest @ .., last] = params
            && last.is_zero()
        {
            params = rest;
        }
        let end = begin + params.len();
        let start = if checked
            && let [(matrix, 1)] = bypassing
            && params.len() == 2
            && params.iter().all(|r| r.plain)
        {
            read_stereo_matrix(
                &mut window,
                params,
                begin,
                *matrix,
                &mut b.block_data,
                &mut b.bypassed_lsb,
            )
        } else if bypassing.is_empty() && params.iter().all(|r| r.plain) {
            let rows = &mut b.block_data;
            if params.is_empty() {
                rows.len()
            } else if params.iter().all(|r| r.table.is_none() && r.lsbs_bits == 0) {
                let mut row = [0; 16];
                for (out, r) in row[begin..end].iter_mut().zip(params) {
                    *out = r.bias << r.quantiser_step_size;
                }
                if !checked || row.iter().all(|x| (-(1 << 23)..1 << 23).contains(x)) {
                    rows.fill(row);
                    rows.len()
                } else {
                    0
                }
            } else {
                match (checked, params.len()) {
                    (true, 2)
                        if params[0].table.is_none()
                            && params[1].table.is_none()
                            && params[0].lsbs_bits + params[1].lsbs_bits <= 31 =>
                    {
                        read_uncoded_pair(&mut window, &params[0], &params[1], begin, rows)
                    }
                    (true, 1) => read_rows::<1, true>(&mut window, params, begin, rows),
                    (true, 2) => read_rows::<2, true>(&mut window, params, begin, rows),
                    (true, 3) => read_rows::<3, true>(&mut window, params, begin, rows),
                    (true, 4) => read_rows::<4, true>(&mut window, params, begin, rows),
                    (true, 5) => read_rows::<5, true>(&mut window, params, begin, rows),
                    (true, 6) => read_rows::<6, true>(&mut window, params, begin, rows),
                    (true, 7) => read_rows::<7, true>(&mut window, params, begin, rows),
                    (true, 8) => read_rows::<8, true>(&mut window, params, begin, rows),
                    (false, 1) => read_rows::<1, false>(&mut window, params, begin, rows),
                    (false, 2) => read_rows::<2, false>(&mut window, params, begin, rows),
                    (false, 3) => read_rows::<3, false>(&mut window, params, begin, rows),
                    (false, 4) => read_rows::<4, false>(&mut window, params, begin, rows),
                    (false, 5) => read_rows::<5, false>(&mut window, params, begin, rows),
                    (false, 6) => read_rows::<6, false>(&mut window, params, begin, rows),
                    (false, 7) => read_rows::<7, false>(&mut window, params, begin, rows),
                    (false, 8) => read_rows::<8, false>(&mut window, params, begin, rows),
                    _ => 0,
                }
            }
        } else {
            0
        };
        huffman.record(&mut state.perf.block_huffman_decode);

        for blki in start..block_size {
            // bypassed_lsb
            let bypassed_lsb = Timer::start();
            let bypassed_lsb_row = &mut b.bypassed_lsb[blki];
            let mut bypassed_lsb_bits = 0;

            if restart_sync_word == 0x31EC {
                for &(pmi, count) in bypassing {
                    bypassed_lsb_row[pmi] = if count <= 8
                        && let Some(bits) = window.take(count)
                    {
                        bits as u8
                    } else {
                        reader.resume(&window);
                        let bits = reader.get_n::<u8>(count)?;
                        window = reader.window();
                        bits
                    };
                    bypassed_lsb_bits += count as u64;
                }
            } else {
                // All of them out of one look at the stream.
                if let Some(bits) = window.take(bypassing.len() as u32) {
                    for (read, &(pmi, _)) in bypassing.iter().enumerate() {
                        bypassed_lsb_row[pmi] = ((bits >> (bypassing.len() - 1 - read)) & 1) as u8;
                    }
                } else {
                    reader.resume(&window);
                    for &(pmi, _) in bypassing {
                        bypassed_lsb_row[pmi] = reader.get_n::<u8>(1)?;
                    }
                    window = reader.window();
                }
                bypassed_lsb_bits += bypassing.len() as u64;
            }

            bypassed_lsb.record(&mut state.perf.block_bypassed_lsb);
            let block_data = &mut b.block_data[blki];

            let huffman = Timer::start();
            // huff decode
            for chi in begin..end {
                let read = &sample_reads[chi & 15];

                // The code and the bits after it, out of one look at the stream.
                // A sample that anything is to be said about is left to the reads
                // below, which say it.
                let bypass = if chi == min_chan {
                    bypassed_lsb_bits
                } else {
                    0
                };
                if read.plain
                    && let Some(audio) = read.sample(&mut window, checked, bypass)
                {
                    block_data[chi] = audio;
                    continue;
                }

                reader.resume(&window);

                let huff_offset = huff_offset[chi];
                let huff_type = huff_type[chi];
                let huff_lsbs = huff_lsbs[chi];
                let quantiser_step_size = quantiser_step_size[chi];
                if quantiser_step_size > huff_lsbs {
                    bail!(BlockError::QuantiserStepTooLarge);
                }

                let lsbs_bits = huff_lsbs - quantiser_step_size;
                let huff_start_pos = reader.position()?;

                let mut audio_data = if huff_type != 0 {
                    let huff_code = reader.get_huffman(huff_type)?;

                    // Every table reaches its deepest leaf through a nine-bit code whose
                    // ninth bit it ignores, and only 1 is legal there.
                    if huff_code == HUFFMAN_DEEPEST_CODE {
                        reader.seek(-1)?;

                        if !reader.get()? {
                            log_or_err!(
                                state,
                                Warn,
                                anyhow!(BlockError::HuffmanNinthBitMissing),
                                reader
                            );
                        }
                    }

                    let lsbs = if lsbs_bits > 0 {
                        reader.get_n::<u32>(lsbs_bits)? as i32
                    } else {
                        0
                    };
                    let shift = lsbs_bits as i32 + (2 - huff_type as i32);

                    lsbs + (huff_code << lsbs_bits) - if shift < 0 { 0 } else { 1 << shift }
                } else {
                    let lsbs = if lsbs_bits > 0 {
                        reader.get_n::<u32>(lsbs_bits)? as i32
                    } else {
                        0
                    };
                    lsbs - (if lsbs_bits > 0 {
                        1 << (lsbs_bits - 1)
                    } else {
                        0
                    })
                };

                audio_data += huff_offset;
                audio_data <<= quantiser_step_size;

                if checked {
                    let huff_size = reader.position()? - huff_start_pos;

                    if !(-(1 << 23)..1 << 23).contains(&audio_data) {
                        let error = if audio_data < 0 {
                            BlockError::HuffmanNegativeSaturation
                        } else {
                            BlockError::HuffmanPositiveSaturation
                        };
                        // A prediction error can be wider than both the input
                        // and the reconstructed sample. Do not mask it down.
                        if quantiser_step_size != 0
                            || !(24..=25).contains(&max_lsbs)
                            || !(-(1 << 24)..1 << 24).contains(&audio_data)
                            || !policy.permits(state)
                        {
                            bail!(error);
                        }
                        if policy.report(state) {
                            log_or_err!(state, Warn, anyhow!(error), reader);
                        }
                    }

                    if chi == min_chan && huff_size + bypassed_lsb_bits > 32 {
                        warn!(
                            code = "block.lsb_and_huffman_bits_exceed_32";
                            "Channel {chi}: LSB + Huffman bits ({}) exceed 32-bit limit",
                            huff_size + bypassed_lsb_bits
                        )
                    }

                    if huff_size > 29 {
                        bail!(BlockError::HuffmanSampleTooLong);
                    }
                }

                block_data[chi] = audio_data;
                window = reader.window();
            }

            huffman.record(&mut state.perf.block_huffman_decode);
        }

        reader.resume(&window);

        if let Some(block_data_bits) = b.block_data_bits {
            let actual_block_data_bits = reader.position()? - block_data_start_pos;
            if actual_block_data_bits != block_data_bits as u64 {
                bail!(BlockError::BlockDataBitCountMismatch {
                    expected: block_data_bits,
                    actual: actual_block_data_bits,
                });
            }
        }

        let checks = Timer::start();
        if error_protect {
            b.block_header_crc = reader.get_n(8)?;
            info!(
                "Block header CRC found: {:#04X} (error protection enabled)",
                b.block_header_crc
            );
        }

        checks.record(&mut state.perf.block_checks);

        Ok(())
    }

    pub fn update_decoder_state(&self, state: &mut DecoderState) -> Result<()> {
        if let Some(restart_header) = &self.restart_header {
            restart_header.update_decoder_state(state)?;
        } else if state.substream_state()?.decoded_sample_len == 0 {
            let samples_per_au = state.samples_per_au as u16;
            let output_timing = &mut state.substream_state_mut()?.output_timing;

            *output_timing = output_timing.wrapping_add(samples_per_au);
        }

        if let Some(block_header) = &self.block_header {
            block_header.update_decoder_state(state)?;
        }

        // The samples stay in the block: the decoder reads them from it.
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stereo_matrix_commits_its_bit_only_with_both_samples() {
        // One matrix bit, three uncoded bits and a one-bit symbol.
        // On the next row the symbol takes the exceptional nine-bit code.
        let mut data = [0; 32];
        data[0] = 0b1101_1100;
        let mut reader = BsIoSliceReader::from_slice(&data);
        let mut window = reader.window();
        let params = [SampleRead::new(0, 3, 0, 0), SampleRead::new(3, 0, 0, 0)];
        let mut rows = [[0; 16]; 2];
        let mut bypass = [[0; 16]; 2];
        assert_eq!(
            read_stereo_matrix(&mut window, &params, 3, 2, &mut rows, &mut bypass),
            1
        );
        assert_eq!(rows[0][3..5], [1, 0]);
        assert_eq!(bypass[0][2], 1);
        assert_eq!(bypass[1][2], 0);
        reader.resume(&window);
        assert_eq!(reader.position().unwrap(), 5);
        assert!(reader.get().unwrap());
        assert_eq!(reader.get_n::<u8>(3).unwrap(), 0);
        assert_eq!(reader.get_huffman(3).unwrap(), HUFFMAN_DEEPEST_CODE);
    }

    #[test]
    fn zero_edges_keep_the_middle_channel_and_matrix_bits_in_place() {
        for active in [true, false] {
            let mut state = ParserState {
                substreams: Some(1),
                ..Default::default()
            };
            let restart = &mut state.substream_state[0].restart;
            restart.block_index = 1;
            restart.restart_sync_word = 0x31eb;
            restart.max_lsbs = 24;
            restart.min_chan = 5;
            restart.max_chan = 7;
            restart.huff_lsbs[5..=7].fill(0);
            restart.huff_lsbs[6] = u32::from(active);
            restart.primitive_matrices = 1;
            restart.lsb_bypass_used[0] = true;
            // Header flag, then alternating one and zero.
            let mut reader = BsIoSliceReader::from_slice(&[0x55; 3]);
            let block = Block::read(&mut state, &mut reader).unwrap();
            let mut expected = [0; 16];
            expected[6] = -i32::from(active);
            assert_eq!(block.block_data, [expected; 8]);
            for (i, row) in block.bypassed_lsb.iter().enumerate() {
                assert_eq!(row[0], u8::from(active || i % 2 == 0));
            }
            assert_eq!(reader.position().unwrap(), if active { 17 } else { 9 });
        }
    }

    #[test]
    fn uncoded_pairs_match_individual_reads() {
        let data: [u8; 128] = std::array::from_fn(|i| (i * 73 + 19) as u8);
        for left in 0..=24 {
            for right in 0..=24.min(31 - left) {
                let mut reader = BsIoSliceReader::from_slice(&data);
                reader.skip_n(5).unwrap();
                let mut expected = reader.clone();
                let mut window = reader.window();
                let a = SampleRead::new(0, left, i32::from(left == 0), 0);
                let shift = u32::from(right < 24);
                let b = SampleRead::new(0, right + shift, -i32::from(right == 0), shift);
                let mut rows = [[0; 16]; 20];
                assert_eq!(read_uncoded_pair(&mut window, &a, &b, 14, &mut rows), 20);
                reader.resume(&window);
                for row in rows {
                    let x = expected.get_n::<u32>(left).unwrap() as i32;
                    let y = expected.get_n::<u32>(right).unwrap() as i32;
                    assert_eq!(row[14..], [x + a.bias, (y + b.bias) << shift]);
                }
                assert_eq!(reader.position().unwrap(), expected.position().unwrap());
            }
        }
    }

    #[test]
    fn saturation_on_the_right_leaves_both_samples_unread() {
        let mut data = [0; 32];
        data[3..6].fill(0xff);
        let mut reader = BsIoSliceReader::from_slice(&data);
        let mut window = reader.window();
        let a = SampleRead::new(0, 0, 1, 0);
        let b = SampleRead::new(0, 24, 1, 0);
        let mut rows = [[0; 16]; 2];
        assert_eq!(read_uncoded_pair(&mut window, &a, &b, 0, &mut rows), 1);
        assert_eq!(rows[0][..2], [1, -8_388_607]);
        assert_eq!(rows[1], [0; 16]);
        reader.resume(&window);
        assert_eq!(reader.position().unwrap(), 24);
    }

    #[test]
    fn short_codes_use_the_last_window_without_guessing_missing_bits() {
        let mut reader = BsIoSliceReader::from_slice(&[0xff; 8]);
        let mut window = reader.window();
        let read = SampleRead::new(2, 0, 0, 0);
        let mut rows = [[0; 16]; 32];
        assert_eq!(read_rows::<1, true>(&mut window, &[read], 0, &mut rows), 27);
        reader.resume(&window);
        assert_eq!(reader.position().unwrap(), 54);
        assert_eq!(reader.get_huffman(2).unwrap(), 1);
    }

    #[test]
    fn zero_width_rows_keep_offsets_and_consume_only_bypass_bits() {
        for bypass in [false, true] {
            let mut state = ParserState {
                substreams: Some(1),
                ..Default::default()
            };
            let restart = &mut state.substream_state[0].restart;
            restart.block_index = 1;
            restart.restart_sync_word = 0x31eb;
            restart.max_lsbs = 24;
            restart.min_chan = 6;
            restart.max_chan = 9;
            restart.huff_lsbs[6..10].fill(3);
            restart.quantiser_step_size[6..10].fill(3);
            restart.huff_offset[6..10].copy_from_slice(&[-2, 0, 3, 5]);
            restart.primitive_matrices = 1;
            restart.lsb_bypass_used[0] = bypass;
            let mut reader = BsIoSliceReader::from_slice(&[0x7f, 0x80]);
            let block = Block::read(&mut state, &mut reader).unwrap();
            let mut expected = [0; 16];
            expected[6..10].copy_from_slice(&[-16, 0, 24, 40]);
            assert_eq!(block.block_data, [expected; 8]);
            assert_eq!(reader.position().unwrap(), if bypass { 9 } else { 1 });
            assert!(
                block
                    .bypassed_lsb
                    .iter()
                    .all(|row| row[0] == u8::from(bypass))
            );
        }
    }

    #[test]
    fn zero_width_rows_still_report_saturation() {
        let mut state = ParserState {
            substreams: Some(1),
            ..Default::default()
        };
        let restart = &mut state.substream_state[0].restart;
        restart.block_index = 1;
        restart.restart_sync_word = 0x31eb;
        restart.max_lsbs = 24;
        restart.huff_lsbs[0] = 15;
        restart.quantiser_step_size[0] = 15;
        restart.huff_offset[0] = 256;
        let mut reader = BsIoSliceReader::from_slice(&[0]);
        let error = Block::read(&mut state, &mut reader).unwrap_err();
        assert!(matches!(
            error.downcast_ref::<BlockError>(),
            Some(BlockError::HuffmanPositiveSaturation)
        ));
    }

    #[test]
    fn short_rows_match_individual_bit_reads() {
        fn compare<const N: usize, const CHECKED: bool>() {
            let data: [u8; 512] = std::array::from_fn(|i| (i * 73 + 19) as u8);
            for offset in 0..8 {
                let mut reader = BsIoSliceReader::from_slice(&data);
                reader.skip_n(offset).unwrap();
                let mut expected = reader.clone();
                let mut window = reader.window();
                let params: [_; N] =
                    std::array::from_fn(|i| SampleRead::new(i % 4, (i % 6 * 3 + 2) as u32, 7, 1));
                let mut rows = [[0; 16]; 40];
                let begin = 16 - N;
                let n = read_rows::<N, CHECKED>(&mut window, &params, begin, &mut rows);
                assert!(n > 0);
                reader.resume(&window);
                for row in &rows[..n] {
                    assert_eq!(&row[..begin], &[0; 16][..begin]);
                    for (i, read) in params.iter().enumerate() {
                        let code = if i % 4 == 0 {
                            0
                        } else {
                            expected.get_huffman(i % 4).unwrap()
                        };
                        let low = expected.get_n::<u32>(read.lsbs_bits).unwrap() as i32;
                        let value = (low + (code << read.lsbs_bits) + read.bias) << 1;
                        assert_eq!(row[begin + i], value);
                    }
                }
                assert_eq!(reader.position().unwrap(), expected.position().unwrap());
            }
        }
        compare::<1, true>();
        compare::<2, true>();
        compare::<3, true>();
        compare::<4, true>();
        compare::<5, true>();
        compare::<6, true>();
        compare::<7, true>();
        compare::<8, true>();
        compare::<1, false>();
        compare::<2, false>();
        compare::<3, false>();
        compare::<4, false>();
        compare::<5, false>();
        compare::<6, false>();
        compare::<7, false>();
        compare::<8, false>();
    }

    #[test]
    fn exceptional_sample_leaves_the_whole_row_for_the_diagnostic_reader() {
        // Eight uncoded bits and a one-bit symbol, then eight bits and
        // the deepest code. Its ninth bit needs the diagnostic reader.
        let mut data = [0; 32];
        data[1] = 0x80;
        let mut reader = BsIoSliceReader::from_slice(&data);
        let mut window = reader.window();
        let params = [SampleRead::new(0, 8, 0, 0), SampleRead::new(3, 0, 0, 0)];
        let mut rows = [[0; 16]; 2];
        assert_eq!(read_rows::<2, true>(&mut window, &params, 0, &mut rows), 1);
        reader.resume(&window);
        assert_eq!(reader.position().unwrap(), 9);
        assert_eq!(reader.get_n::<u8>(8).unwrap(), 0);
        assert_eq!(reader.get_huffman(3).unwrap(), HUFFMAN_DEEPEST_CODE);
    }

    #[test]
    fn saturation_does_not_consume_a_checked_row() {
        let data = [0xff; 32];
        let mut reader = BsIoSliceReader::from_slice(&data);
        let mut window = reader.window();
        let params = [SampleRead::new(0, 24, 1, 0); 4];
        let mut rows = [[0; 16]; 1];
        assert_eq!(read_rows::<4, true>(&mut window, &params, 0, &mut rows), 0);
        reader.resume(&window);
        assert_eq!(reader.position().unwrap(), 0);
        assert_eq!(read_rows::<4, false>(&mut window, &params, 0, &mut rows), 1);
        assert_eq!(&rows[0][..4], &[1 << 23; 4]);
    }

    #[test]
    fn plain_residuals_fit_the_window_through_24_bits() {
        for width in [23, 24] {
            for shift in 0..=width - 23 {
                let bits = width - shift;
                for offset in [-16384, 0, 16383] {
                    let read = SampleRead::new(0, width, offset, shift);
                    assert!(read.plain && read.table.is_none());
                    assert_eq!(read.lsbs_bits, bits);
                    for raw in [
                        0,
                        1,
                        (1 << (bits - 1)) - 1,
                        1 << (bits - 1),
                        (1 << bits) - 1,
                    ] {
                        let word = (raw as u64) << (64 - bits);
                        let low = (word >> 32 >> (32 - read.lsbs_bits)) as i32;
                        let got = (low + read.bias) << read.quantiser_step_size;
                        let expected = (raw - (1 << (bits - 1)) + offset) << shift;
                        assert_eq!(got, expected);
                    }
                }
            }
            for table in 1..=3 {
                assert!(!SampleRead::new(table, width, 0, 0).plain);
            }
        }
        assert!(!SampleRead::new(0, 25, 0, 0).plain);
        assert!(!SampleRead::new(0, 23, 0, 24).plain);
    }
}
