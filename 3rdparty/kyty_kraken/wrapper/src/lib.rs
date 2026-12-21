#![allow(clippy::missing_safety_doc)]
use oozextract::Extractor;

/// Decode one headerless PFS/NAPS Kraken block.
/// flags follow the PFS boundary nibble convention kept by NAPS:
///   bit0 literal sub/delta for chunk0, bit1 LZ chunk0,
///   bit4 literal sub/delta for chunk1, bit5 LZ chunk1.
/// Returns 0 on success, negative on malformed/unsupported input.
#[no_mangle]
pub unsafe extern "C" fn kyty_kraken_decode_pfs_block(
    payload: *const u8,
    payload_len: usize,
    uncompressed_len: usize,
    flags: i32,
    first_chunk_comp: usize,
    out: *mut u8,
    out_cap: usize,
) -> i32 {
    if payload.is_null() || out.is_null() || uncompressed_len == 0 || uncompressed_len > out_cap || uncompressed_len > 0x40000 {
        return -1;
    }
    let payload = std::slice::from_raw_parts(payload, payload_len);
    let out = std::slice::from_raw_parts_mut(out, uncompressed_len);
    match decode_block(payload, out, flags, first_chunk_comp) {
        Ok(()) => 0,
        Err(code) => -code,
    }
}

fn decode_block(payload: &[u8], out: &mut [u8], flags: i32, first_chunk_comp: usize) -> Result<(), i32> {
    const CHUNK_MAX: usize = 0x20000;
    let u = out.len();
    let d0 = u.min(CHUNK_MAX);
    let d1 = u - d0;
    let c0 = if d1 == 0 { payload.len() } else { first_chunk_comp };
    if c0 == 0 || c0 > payload.len() || (d1 == 0 && c0 != payload.len()) {
        return Err(10);
    }
    let c1 = payload.len() - c0;
    if d1 == 0 && c1 != 0 {
        return Err(11);
    }

    // Rebuild an Oodle LZ block frame: 2-byte block header + 3-byte quantum header.
    let mut stream = Vec::with_capacity(payload.len() + 16);
    stream.push(0x8C); // restart, LARGE_BLOCK
    stream.push(0x06); // Kraken, no checksums

    let lz0 = (flags & 0x02) != 0;
    let sub0 = (flags & 0x01) != 0;
    let lz1 = (flags & 0x20) != 0;
    let sub1 = (flags & 0x10) != 0;

    let mut body = Vec::with_capacity(payload.len() + 8);
    append_chunk(&mut body, &payload[..c0], d0, lz0, sub0)?;
    if d1 > 0 {
        append_chunk(&mut body, &payload[c0..], d1, lz1, sub1)?;
    }
    if body.len() < 0x3FFFF {
        let q = (body.len() - 1) as u32;
        stream.push(((q >> 16) & 0xFF) as u8);
        stream.push(((q >> 8) & 0xFF) as u8);
        stream.push((q & 0xFF) as u8);
    } else {
        return Err(12);
    }
    stream.extend_from_slice(&body);

    let mut ex = Extractor::new();
    match ex.read_from_slice(&stream, out) {
        Ok(n) if n == u => Ok(()),
        Ok(n) => { if std::env::var("KYTY_KRAKEN_DEBUG").is_ok() { eprintln!("kraken short n={} u={}", n, u); } Err(20) },
        Err(e) => { if std::env::var("KYTY_KRAKEN_DEBUG").is_ok() { eprintln!("kraken err {:?}", e); } Err(21) },
    }
}

fn append_chunk(body: &mut Vec<u8>, src: &[u8], dst_len: usize, lz: bool, sub_literals: bool) -> Result<(), i32> {
    if src.len() == dst_len {
        // verbatim copy form: newLZ header with mode=0 and src_used == dst_count
        let hdr = 0x800000u32 | (src.len() as u32 & 0x7FFFF);
        body.extend_from_slice(&hdr.to_be_bytes()[1..]);
        body.extend_from_slice(src);
        return Ok(());
    }
    if src.len() > 0x7FFFF {
        return Err(13);
    }
    if lz {
        let mode: u32 = if sub_literals { 0 } else { 1 };
        let hdr = 0x800000u32 | (mode << 19) | (src.len() as u32 & 0x7FFFF);
        body.extend_from_slice(&hdr.to_be_bytes()[1..]);
        body.extend_from_slice(src);
    } else {
        // bare entropy array: its own header starts the chunk; decoder checks bit 23 clear
        if src.is_empty() || (src[0] & 0x80) != 0 {
            return Err(14);
        }
        body.extend_from_slice(src);
    }
    Ok(())
}
