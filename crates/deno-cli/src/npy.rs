//! NumPy's file format 1.0, as much of it as the lab's files use: little-endian numbers in C
//! order, a header saying their type and shape.

use std::io::{self, Read, Write};

const MAGIC: &[u8; 8] = b"\x93NUMPY\x01\x00";

/// The header for values of type `descr` ("<f4", "<u2") in `shape`.
pub fn write_header(out: &mut impl Write, descr: &str, shape: &[usize]) -> io::Result<()> {
    let sides: String = shape.iter().map(|side| format!("{side}, ")).collect();
    let mut header =
        format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({sides}), }}");
    // Magic, version and length take 10 bytes; the whole header is a multiple of 64.
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    out.write_all(MAGIC)?;
    out.write_all(&(header.len() as u16).to_le_bytes())?;
    out.write_all(header.as_bytes())
}

/// A whole file of float32 values.
pub fn write_f32(out: &mut impl Write, values: &[f32], shape: &[usize]) -> io::Result<()> {
    write_header(out, "<f4", shape)?;
    for value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}

/// Reads a header of float32 values in C order and gives their shape. The values follow.
pub fn read_f32_header(input: &mut impl Read) -> io::Result<Vec<usize>> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("npy: {what}"));
    let mut start = [0; 10];
    input.read_exact(&mut start)?;
    if &start[..8] != MAGIC {
        return Err(bad("not a NumPy file of version 1.0"));
    }
    let mut header = vec![0; usize::from(u16::from_le_bytes([start[8], start[9]]))];
    input.read_exact(&mut header)?;
    let header = String::from_utf8(header).map_err(|_| bad("header is not text"))?;
    let compact: String = header.chars().filter(|c| !c.is_whitespace()).collect();
    if !compact.contains("'descr':'<f4'") {
        return Err(bad("values are not float32"));
    }
    if !compact.contains("'fortran_order':False") {
        return Err(bad("values are not in C order"));
    }
    let sides = compact
        .split_once("'shape':(")
        .and_then(|(_, rest)| rest.split_once(')'))
        .ok_or_else(|| bad("no shape"))?
        .0;
    sides
        .split(',')
        .filter(|side| !side.is_empty())
        .map(|side| side.parse().map_err(|_| bad("shape is not numbers")))
        .collect()
}

/// The next `count` float32 values.
pub fn read_f32(input: &mut impl Read, count: usize) -> io::Result<Vec<f32>> {
    let mut bytes = vec![0; count * 4];
    input.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks()
        .0
        .iter()
        .map(|four| f32::from_le_bytes(*four))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_have_numpys_header() {
        let mut out = Vec::new();
        write_f32(&mut out, &[1.0, -2.5], &[1, 1, 2]).unwrap();
        assert_eq!(&out[..8], MAGIC);
        let length = usize::from(u16::from_le_bytes([out[8], out[9]]));
        assert_eq!((10 + length) % 64, 0);
        let header = std::str::from_utf8(&out[10..10 + length]).unwrap();
        assert!(
            header.starts_with("{'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 2, ), }")
        );
        assert!(header.ends_with('\n'));
        assert_eq!(
            &out[10 + length..],
            [1.0_f32, -2.5].map(f32::to_le_bytes).as_flattened()
        );
    }

    #[test]
    fn what_is_written_reads_back() {
        let mut out = Vec::new();
        write_f32(&mut out, &[0.5, 3.0, -1.0], &[3]).unwrap();
        let mut input = out.as_slice();
        assert_eq!(read_f32_header(&mut input).unwrap(), [3]);
        assert_eq!(read_f32(&mut input, 3).unwrap(), [0.5, 3.0, -1.0]);
    }

    #[test]
    fn numpys_own_headers_are_understood() {
        // As numpy 2 writes them: no space before the closing parenthesis of a shape.
        for (header, shape) in [
            (
                "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4, 8, 8), }",
                &[2, 4, 8, 8][..],
            ),
            (
                "{'descr': '<f4', 'fortran_order': False, 'shape': (5,), }",
                &[5][..],
            ),
        ] {
            let mut file = MAGIC.to_vec();
            file.extend((header.len() as u16).to_le_bytes());
            file.extend(header.as_bytes());
            assert_eq!(read_f32_header(&mut file.as_slice()).unwrap(), shape);
        }
        let mut other = Vec::new();
        write_header(&mut other, "<f8", &[1]).unwrap();
        assert!(read_f32_header(&mut other.as_slice()).is_err());
        assert!(read_f32_header(&mut &b"not numpy at all"[..]).is_err());
    }
}
