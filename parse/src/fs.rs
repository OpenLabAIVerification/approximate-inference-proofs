use std::fs::File;
use std::io::{self, Read, Write};
use std::io::{BufReader, BufWriter};
use std::path::Path;

use crate::mat::{Matrix, MatrixData};
use rayon::prelude::*;
use stream::bigvec::BigVec;

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}
fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
fn read_index<R: Read>(reader: &mut R, index_type: u8) -> io::Result<usize> {
    match index_type {
        0 => Ok(read_u32(reader)? as usize),
        1 => Ok(read_u64(reader)? as usize),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid indexing data type",
        )),
    }
}

fn read_f32<R: Read>(reader: &mut R) -> io::Result<f32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(f32::from_le_bytes(buf))
}
fn read_f64<R: Read>(reader: &mut R) -> io::Result<f64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(f64::from_le_bytes(buf))
}
fn read_float<R: Read>(reader: &mut R, value_type: u8) -> io::Result<f64> {
    match value_type {
        0x00 => Ok(read_f32(reader)? as f64),
        0x01 => Ok(read_f64(reader)?),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Invalid numeric data type",
        )),
    }
}

pub trait NumericType: Clone + Default + Sized + PartialEq + Send + Sync {
    fn read_val<R: Read>(reader: &mut R, value_type: u8) -> io::Result<Self>;
    fn to_le_bytes(&self) -> Vec<u8>;
    fn is_zero(&self) -> bool;
}

impl NumericType for f64 {
    fn read_val<R: Read>(reader: &mut R, value_type: u8) -> io::Result<Self> {
        read_float(reader, value_type)
    }

    fn to_le_bytes(&self) -> Vec<u8> {
        f64::to_le_bytes(*self).to_vec()
    }
    fn is_zero(&self) -> bool {
        *self == 0.0
    }
}

impl NumericType for u64 {
    fn read_val<R: Read>(reader: &mut R, value_type: u8) -> io::Result<Self> {
        match value_type {
            0x10 => Ok(read_u32(reader)? as u64),
            0x11 => Ok(read_u64(reader)?),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid numeric data type",
            )),
        }
    }

    fn to_le_bytes(&self) -> Vec<u8> {
        u64::to_le_bytes(*self).to_vec()
    }

    fn is_zero(&self) -> bool {
        *self == 0
    }
}

impl<T: NumericType> Matrix<T> {
    pub fn from_file(filename: &Path) -> io::Result<(Option<u8>, Self)> {
        Self::from_file_with(filename, true)
    }

    /// [`Self::from_file`], with `bulk = false` forcing the artifact's original entry-by-entry
    /// loop (the reference for the bulk path in tests).
    pub fn from_file_with(filename: &Path, bulk: bool) -> io::Result<(Option<u8>, Self)> {
        // open the file and extract the header
        let file = File::open(filename)?;
        let mut reader = BufReader::new(file);
        let mut header = [0u8; 88];
        reader.read_exact(&mut header)?;

        // Parse the header
        let file_type = header[0];
        let index_type = header[1];
        let value_type = header[2];
        let den_bits = if header[3] > 0 {
            Some(header[3])
        } else {
            None // If den_bits is 0, we treat it as None
        };
        let comment = String::from_utf8_lossy(&header[4..64]).trim().to_string();
        let num_entries = usize::from_le_bytes(header[64..72].try_into().unwrap());
        let width = usize::from_le_bytes(header[72..80].try_into().unwrap());
        let height = usize::from_le_bytes(header[80..88].try_into().unwrap());

        // The entries are fixed-size records, so read them in one go and decode them
        // in parallel, with the same readers on each record. Other cases take the loop below.
        if !bulk {
        } else if let Some(m) = Self::read_bulk(&mut reader, file_type, index_type, value_type, num_entries, width, height)? {
            return Ok((den_bits, Matrix::new(m, width, height, None, comment)));
        }

        // Read data entries
        if file_type == 0 {
            // Dense matrix
            let mut values = BigVec::new(width * height).unwrap();
            for i in 0..(width * height) {
                values[i] = T::read_val(&mut reader, value_type)?;
            }
            let data = MatrixData::Dense(values);
            Ok((den_bits, Matrix::new(data, width, height, None, comment)))
        } else if file_type == 1 {
            // COO matrix
            // TO DO, later directly construct into BigVec without Vec intermediary
            // when we are assured no zeros are present
            let mut values = Vec::new();
            for _ in 0..num_entries {
                let row = read_index(&mut reader, index_type)?;
                let col = read_index(&mut reader, index_type)?;
                let value = T::read_val(&mut reader, value_type)?;
                values.push((row, col, value));
            }
            let data = MatrixData::COO(BigVec::from_vec(values));
            Ok((den_bits, Matrix::new(data, width, height, None, comment)))
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid file type",
            ))
        }
    }
    /// The bulk path of [`Self::from_file`]: `Ok(None)` when it does not apply (unknown index or
    /// value type, or an empty matrix), so that the original loop handles those, errors included.
    fn read_bulk<R: Read>(
        reader: &mut R,
        file_type: u8,
        index_type: u8,
        value_type: u8,
        num_entries: usize,
        width: usize,
        height: usize,
    ) -> io::Result<Option<MatrixData<T>>> {
        // The value's size in bytes, found by reading one from zeros.
        let zeros = [0u8; 16];
        let mut probe: &[u8] = &zeros;
        if T::read_val(&mut probe, value_type).is_err() {
            return Ok(None);
        }
        let val_size = 16 - probe.len();
        let idx_size = match index_type {
            0 => 4,
            1 => 8,
            _ => return Ok(None),
        };
        let (n, rec) = match file_type {
            0 => (width * height, val_size),
            1 => (num_entries, 2 * idx_size + val_size),
            _ => return Ok(None),
        };
        if n == 0 {
            return Ok(None);
        }
        let mut bytes = vec![0u8; n * rec];
        reader.read_exact(&mut bytes)?;
        const MIN: usize = 1 << 14;
        if file_type == 0 {
            let mut values = BigVec::new(n).unwrap();
            values
                .as_mut_slice()
                .par_iter_mut()
                .zip(bytes.par_chunks_exact(rec))
                .with_min_len(MIN)
                .try_for_each(|(o, mut r)| -> io::Result<()> {
                    *o = T::read_val(&mut r, value_type)?;
                    Ok(())
                })?;
            Ok(Some(MatrixData::Dense(values)))
        } else {
            let mut values = BigVec::new(n).unwrap();
            values
                .as_mut_slice()
                .par_iter_mut()
                .zip(bytes.par_chunks_exact(rec))
                .with_min_len(MIN)
                .try_for_each(|(o, mut r)| -> io::Result<()> {
                    let row = read_index(&mut r, index_type)?;
                    let col = read_index(&mut r, index_type)?;
                    let value = T::read_val(&mut r, value_type)?;
                    *o = (row, col, value);
                    Ok(())
                })?;
            Ok(Some(MatrixData::COO(values)))
        }
    }

    pub fn to_file(&self, filename: &Path, den_bits: Option<u8>) -> io::Result<()> {
        let file = File::create(filename)?;
        let mut writer = BufWriter::new(&file);

        // Write header
        let file_type = match &self.data() {
            MatrixData::Dense(_) => 0u8,
            MatrixData::COO(_) => 1u8,
        };
        let index_type = if self.width() <= u32::MAX as usize {
            0u8 // u32
        } else {
            1u8 // u64
        };
        let value_type = 1u8; // f64
        let den_bits = den_bits.unwrap_or(0u8); // Default to 0 if not provided
        let comment = self.comment().as_bytes();
        let comment_padded = {
            let mut padded = vec![b' '; 60];
            let len = comment.len().min(60);
            padded[..len].copy_from_slice(&comment[..len]);
            padded
        };

        writer.write_all(&[file_type, index_type, value_type, den_bits])?;
        writer.write_all(&comment_padded)?;

        let num_entries = match &self.data() {
            MatrixData::Dense(values) => values.len(),
            MatrixData::COO(entries) => entries.len(),
        };
        writer.write_all(&(num_entries as u64).to_le_bytes())?;
        writer.write_all(&(self.width() as u64).to_le_bytes())?;
        writer.write_all(&(self.height() as u64).to_le_bytes())?;

        match &self.data() {
            MatrixData::Dense(values) => {
                for value in values.iter() {
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
            MatrixData::COO(entries) => {
                for (row, col, value) in entries.iter() {
                    if index_type == 0 {
                        writer.write_all(&(*row as u32).to_le_bytes())?;
                        writer.write_all(&(*col as u32).to_le_bytes())?;
                    } else {
                        writer.write_all(&(*row as u64).to_le_bytes())?;
                        writer.write_all(&(*col as u64).to_le_bytes())?;
                    }
                    writer.write_all(&value.to_le_bytes())?;
                }
            }
        }
        // Return success
        Ok(())
    }
}

#[cfg(test)]
mod b5_tests {
    //! The bulk reader against the original loop.
    use super::*;

    fn same<T: NumericType + std::fmt::Debug>(a: &Matrix<T>, b: &Matrix<T>) {
        assert_eq!((a.width(), a.height(), a.comment()), (b.width(), b.height(), b.comment()));
        match (a.data(), b.data()) {
            // Bit patterns, since the data holds NaNs.
            (MatrixData::Dense(x), MatrixData::Dense(y)) => {
                assert!(x.iter().map(|v| v.to_le_bytes()).eq(y.iter().map(|v| v.to_le_bytes())))
            }
            (MatrixData::COO(x), MatrixData::COO(y)) => assert!(
                x.iter().map(|(r, c, v)| (*r, *c, v.to_le_bytes())).eq(y.iter().map(|(r, c, v)| (*r, *c, v.to_le_bytes())))
            ),
            _ => panic!("different kinds"),
        }
    }

    #[test]
    fn bulk_reader_matches_the_loop() {
        let dir = std::env::temp_dir().join(format!("b5_fs_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = 0x2545f4914f6cdd1du64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for (h, w, n) in [(1usize, 1usize, 1usize), (3, 5, 7), (1000, 70000, 50000), (64, 64, 100)] {
            // COO f64 (u32 indices for these widths) with odd values: −0, subnormals, NaN bits.
            let entries: Vec<(usize, usize, f64)> = (0..n)
                .map(|i| {
                    let v = match i % 7 {
                        0 => -0.0,
                        1 => f64::from_bits(1),
                        2 => f64::from_bits(rnd() | 0x7ff0_0000_0000_0001),
                        _ => f64::from_bits(rnd()),
                    };
                    ((rnd() as usize) % h, (rnd() as usize) % w, v)
                })
                .collect();
            let m = Matrix::new(MatrixData::COO(BigVec::from_vec(entries)), w, h, None, "coo".into());
            let p = dir.join("coo.bin");
            m.to_file(&p, Some(75)).unwrap();
            let (d1, a) = Matrix::<f64>::from_file_with(&p, true).unwrap();
            let (d2, b) = Matrix::<f64>::from_file_with(&p, false).unwrap();
            assert_eq!(d1, d2);
            same(&a, &b);
            // Dense f64 and u64.
            let vals: Vec<f64> = (0..w.min(4096) * h.min(64)).map(|_| f64::from_bits(rnd())).collect();
            let m = Matrix::new(MatrixData::Dense(BigVec::from_vec(vals)), w.min(4096), h.min(64), None, "dense".into());
            let p = dir.join("dense.bin");
            m.to_file(&p, None).unwrap();
            same(&Matrix::<f64>::from_file_with(&p, true).unwrap().1, &Matrix::<f64>::from_file_with(&p, false).unwrap().1);
            // `to_file` always writes value type f64, which `u64` does not read: both paths refuse.
            assert!(Matrix::<u64>::from_file_with(&p, true).is_err());
            assert!(Matrix::<u64>::from_file_with(&p, false).is_err());
        }
        // A truncated file fails in both.
        let p = dir.join("coo.bin");
        let bytes = std::fs::read(&p).unwrap();
        std::fs::write(&p, &bytes[..bytes.len() - 3]).unwrap();
        assert!(Matrix::<f64>::from_file_with(&p, true).is_err());
        assert!(Matrix::<f64>::from_file_with(&p, false).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
