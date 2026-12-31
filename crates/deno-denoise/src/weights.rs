//! Reads a trained network from its file.
//!
//! The file: `BGPW`, a little endian u32 header length, a JSON header of that length, then
//! every tensor as little endian f32. The header gives the number of levels, the width of each
//! step of the U-Net, and where each tensor starts (in numbers from the start of the data) with
//! its shape as PyTorch has it: out, in, kh, kw for a convolution and in, out, kh, kw for a
//! transposed one. Anything unexpected is an error, so a file for another network is never run.
//!
//! `model` says which network it is: "bgp", or "bgpp", which also has a pilot head and gives
//! `win`, the side of the window that measures the noise against the pilot.

use std::collections::BTreeMap;

use serde::Deserialize;

use crate::Error;

const MAGIC: &[u8; 4] = b"BGPW";
/// Gains per pixel that each head gives: four colour channels times sixteen DCT coefficients.
pub const GAINS: usize = 64;
/// Channels the network sees: four stabilised colours and the noise level.
pub const INPUTS: usize = 5;
/// Channels of the pilot: the four colours of the photo.
pub const PILOT: usize = 4;
/// The largest noise window a file may ask for.
const WIDEST: usize = 31;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    format: u32,
    model: String,
    levels: usize,
    widths: Vec<usize>,
    slope: f32,
    tensors: BTreeMap<String, Tensor>,
    win: Option<usize>,
}

/// Which network a file holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// Each head gives the gains straight away.
    Bgp,
    /// A pilot head makes a rough clean photo. The gains are those of a Wiener filter, from the
    /// noise seen against the pilot in a window of `win` by `win`, and each head only nudges
    /// them.
    Bgpp { win: usize },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Tensor {
    offset: usize,
    shape: Vec<usize>,
}

/// A trained network, checked and ready to go to the card.
#[derive(Debug)]
pub struct Weights {
    pub model: Model,
    /// Bands of the Laplacian pyramid.
    pub levels: usize,
    /// Channels at each scale of the U-Net, finest first.
    pub widths: Vec<usize>,
    /// Of the leaky ReLU.
    pub slope: f32,
    /// Every tensor, one after the other.
    pub values: Vec<f32>,
    offsets: BTreeMap<String, usize>,
}

fn bad(reason: impl Into<String>) -> Error {
    Error::Weights(reason.into())
}

impl Weights {
    pub fn parse(bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 8 || &bytes[..4] != MAGIC {
            return Err(bad("not a weights file (it does not start with BGPW)"));
        }
        let length = u32::from_le_bytes(bytes[4..8].try_into().expect("four bytes")) as usize;
        let rest = &bytes[8..];
        if length > rest.len() {
            return Err(bad("the file is cut short inside its header"));
        }
        let header: Header = serde_json::from_slice(&rest[..length])
            .map_err(|error| bad(format!("the header is not valid: {error}")))?;
        let data = &rest[length..];
        if !data.len().is_multiple_of(4) {
            return Err(bad("the data is not a whole number of floats"));
        }
        let values: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|four| f32::from_le_bytes(*four))
            .collect();
        Self::check(header, values)
    }

    fn check(header: Header, values: Vec<f32>) -> Result<Self, Error> {
        if header.format != 1 {
            return Err(bad(format!(
                "format {} is not known, only 1",
                header.format
            )));
        }
        let model = model(&header)?;
        let widths = &header.widths;
        if widths.is_empty() || widths.contains(&0) {
            return Err(bad("widths must be one or more numbers above 0"));
        }
        if header.levels < widths.len() || header.levels > 8 {
            return Err(bad(format!(
                "{} levels do not fit {} widths (levels must be at least the widths, at most 8)",
                header.levels,
                widths.len()
            )));
        }
        if !header.slope.is_finite() {
            return Err(bad("the slope is not a number"));
        }
        let expected = expected_tensors(model, header.levels, widths);
        let mut offsets = BTreeMap::new();
        let mut used = 0;
        for (name, shape) in &expected {
            let Some(tensor) = header.tensors.get(name) else {
                return Err(bad(format!("tensor {name} is missing")));
            };
            if &tensor.shape != shape {
                return Err(bad(format!(
                    "tensor {name} has shape {:?}, expected {shape:?}",
                    tensor.shape
                )));
            }
            let count: usize = shape.iter().product();
            let end = tensor.offset.checked_add(count);
            if end.is_none_or(|end| end > values.len()) {
                return Err(bad(format!("tensor {name} runs past the end of the file")));
            }
            offsets.insert(name.clone(), tensor.offset);
            used += count;
        }
        if let Some(name) = header
            .tensors
            .keys()
            .find(|name| !offsets.contains_key(*name))
        {
            return Err(bad(format!("tensor {name} is not part of this network")));
        }
        if used != values.len() {
            return Err(bad(format!(
                "the file holds {} floats but the tensors need {used}",
                values.len()
            )));
        }
        if values.iter().any(|value| !value.is_finite()) {
            return Err(bad("some weights are not numbers"));
        }
        Ok(Self {
            model,
            levels: header.levels,
            widths: header.widths,
            slope: header.slope,
            values,
            offsets,
        })
    }

    /// Where a tensor starts in `values`. Only for names the file was checked to have.
    pub fn offset(&self, name: &str) -> u32 {
        self.offsets[name] as u32
    }

    /// Channels of the features that the head of band `level` reads.
    pub fn head_width(&self, level: usize) -> usize {
        self.widths[level.min(self.widths.len() - 1)]
    }
}

/// The model the header names, with its window.
fn model(header: &Header) -> Result<Model, Error> {
    match (header.model.as_str(), header.win) {
        ("bgp", None) => Ok(Model::Bgp),
        ("bgp", Some(_)) => Err(bad("a \"bgp\" file has no win")),
        ("bgpp", Some(win)) if win % 2 == 1 && win <= WIDEST => Ok(Model::Bgpp { win }),
        ("bgpp", Some(win)) => Err(bad(format!(
            "win {win} is not an odd number from 1 to {WIDEST}"
        ))),
        ("bgpp", None) => Err(bad("a \"bgpp\" file must give win")),
        (other, _) => Err(bad(format!(
            "model \"{other}\" is not known, only \"bgp\" and \"bgpp\""
        ))),
    }
}

/// Every tensor the network has, with its shape.
pub fn expected_tensors(
    model: Model,
    levels: usize,
    widths: &[usize],
) -> Vec<(String, Vec<usize>)> {
    let conv = |out: usize, inputs: usize, size: usize| vec![out, inputs, size, size];
    let mut tensors = Vec::new();
    let mut block = |prefix: String, inputs: usize, out: usize| {
        tensors.push((format!("{prefix}.0.weight"), conv(out, inputs, 3)));
        tensors.push((format!("{prefix}.0.bias"), vec![out]));
        tensors.push((format!("{prefix}.2.weight"), conv(out, out, 3)));
        tensors.push((format!("{prefix}.2.bias"), vec![out]));
    };
    let mut inputs = INPUTS;
    for (n, &width) in widths.iter().enumerate() {
        block(format!("unet.enc.{n}"), inputs, width);
        inputs = width;
    }
    for (n, step) in (1..widths.len()).rev().enumerate() {
        block(
            format!("unet.dec.{n}"),
            widths[step - 1] * 2,
            widths[step - 1],
        );
    }
    for (n, step) in (1..widths.len()).rev().enumerate() {
        let (from, to) = (widths[step], widths[step - 1]);
        tensors.push((format!("unet.upc.{n}.weight"), vec![from, to, 2, 2]));
        tensors.push((format!("unet.upc.{n}.bias"), vec![to]));
    }
    for level in 0..levels {
        let width = widths[level.min(widths.len() - 1)];
        tensors.push((format!("heads.{level}.weight"), conv(GAINS, width, 1)));
        tensors.push((format!("heads.{level}.bias"), vec![GAINS]));
    }
    if let Model::Bgpp { .. } = model {
        tensors.push(("pilot_head.weight".into(), conv(PILOT, widths[0], 1)));
        tensors.push(("pilot_head.bias".into(), vec![PILOT]));
    }
    tensors
}

/// A weights file as the exporter writes it, from tensors made by `value(name, index)`.
#[cfg(test)]
pub fn encode(levels: usize, widths: &[usize], value: impl Fn(&str, usize) -> f32) -> Vec<u8> {
    encode_model(Model::Bgp, levels, widths, value)
}

/// As `encode`, for either model.
#[cfg(test)]
pub fn encode_model(
    model: Model,
    levels: usize,
    widths: &[usize],
    value: impl Fn(&str, usize) -> f32,
) -> Vec<u8> {
    let mut tensors = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, shape) in expected_tensors(model, levels, widths) {
        let count: usize = shape.iter().product();
        tensors.insert(
            name.clone(),
            serde_json::json!({"offset": data.len(), "shape": shape}),
        );
        data.extend((0..count).map(|n| value(&name, n)));
    }
    let mut header = serde_json::json!({
        "format": 1, "model": "bgp", "levels": levels, "widths": widths, "slope": 0.1,
        "tensors": tensors,
    });
    if let Model::Bgpp { win } = model {
        header["model"] = "bgpp".into();
        header["win"] = win.into();
    }
    let header = serde_json::to_vec(&header).expect("json");
    let mut bytes = MAGIC.to_vec();
    bytes.extend((header.len() as u32).to_le_bytes());
    bytes.extend(header);
    bytes.extend(data.iter().flat_map(|value| value.to_le_bytes()));
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small() -> Vec<u8> {
        encode(3, &[4, 8], |_, n| n as f32 * 0.01)
    }

    fn error(bytes: &[u8]) -> String {
        Weights::parse(bytes).unwrap_err().to_string()
    }

    /// The same file with its header changed by `edit`.
    fn edited(edit: impl Fn(&mut serde_json::Value)) -> Vec<u8> {
        let bytes = small();
        let length = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let mut header: serde_json::Value = serde_json::from_slice(&bytes[8..8 + length]).unwrap();
        edit(&mut header);
        let text = serde_json::to_vec(&header).unwrap();
        let mut out = MAGIC.to_vec();
        out.extend((text.len() as u32).to_le_bytes());
        out.extend(text);
        out.extend(&bytes[8 + length..]);
        out
    }

    #[test]
    fn the_shipped_weights_read() {
        let weights = Weights::parse(crate::DEFAULT_WEIGHTS).unwrap();
        // Levels and widths come from the file, so new weights need no code change.
        assert!((weights.widths.len()..=8).contains(&weights.levels));
        assert_eq!(weights.widths.len(), 4);
        assert!(weights.widths.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(weights.slope, 0.1);
        assert_eq!(weights.offset("unet.enc.0.0.weight"), 0);
    }

    #[test]
    fn other_sizes_need_no_code() {
        let weights = Weights::parse(&small()).unwrap();
        assert_eq!(
            (weights.levels, weights.widths.as_slice()),
            (3, &[4, 8][..])
        );
        assert_eq!(weights.head_width(2), 8);
        let head = weights.offset("heads.2.bias") as usize;
        assert_eq!(weights.values[head + 5], 5.0 * 0.01);
        assert_eq!(head + GAINS, weights.values.len());
    }

    #[test]
    fn broken_files_say_what_is_wrong() {
        assert!(error(b"PNG\x89....").contains("BGPW"));
        assert!(error(&small()[..20]).contains("cut short"));
        let mut long = small();
        long.extend([0; 4]);
        assert!(error(&long).contains("floats"));
        let mut odd = small();
        odd.pop();
        assert!(error(&odd).contains("whole number"));
        let short = &small()[..small().len() - 4];
        assert!(error(short).contains("runs past"));
        assert!(error(&edited(|h| h["format"] = 2.into())).contains("format 2"));
        assert!(error(&edited(|h| h["model"] = "unet".into())).contains("\"unet\""));
        assert!(error(&edited(|h| h["levels"] = 1.into())).contains("levels"));
        assert!(error(&edited(|h| h["widths"] = serde_json::json!([]))).contains("widths"));
        let missing = edited(|h| {
            h["tensors"].as_object_mut().unwrap().remove("heads.1.bias");
        });
        assert!(error(&missing).contains("heads.1.bias is missing"));
        let shape = edited(|h| h["tensors"]["heads.0.bias"]["shape"] = serde_json::json!([63]));
        assert!(error(&shape).contains("heads.0.bias has shape [63]"));
        let extra = edited(|h| h["tensors"]["extra"] = h["tensors"]["heads.0.bias"].clone());
        assert!(error(&extra).contains("extra is not part"));
        let unknown = edited(|h| h["colour"] = 1.into());
        assert!(error(&unknown).contains("header is not valid"));
    }

    #[test]
    fn the_header_picks_the_model() {
        let weights = Weights::parse(include_bytes!("../tests/data/bgpp.weights")).unwrap();
        assert_eq!(weights.model, Model::Bgpp { win: 9 });
        assert_eq!(weights.widths, [32, 64, 96, 128]);
        assert_eq!(weights.offset("unet.enc.0.0.weight"), 0);
        let shipped = Weights::parse(crate::DEFAULT_WEIGHTS).unwrap();
        assert_eq!(shipped.model, Model::Bgpp { win: 9 });
        let small = encode_model(Model::Bgpp { win: 5 }, 3, &[4, 8], |_, _| 0.0);
        let small = Weights::parse(&small).unwrap();
        assert_eq!(small.model, Model::Bgpp { win: 5 });
        let pilot = small.offset("pilot_head.bias") as usize;
        assert_eq!(pilot + PILOT, small.values.len());
    }

    #[test]
    fn the_window_must_fit_the_model() {
        assert!(error(&edited(|h| h["win"] = 9.into())).contains("has no win"));
        let bgpp = |win: Option<usize>| {
            edited(move |h| {
                h["model"] = "bgpp".into();
                if let Some(win) = win {
                    h["win"] = win.into();
                }
            })
        };
        assert!(error(&bgpp(None)).contains("must give win"));
        assert!(error(&bgpp(Some(8))).contains("win 8"));
        assert!(error(&bgpp(Some(33))).contains("win 33"));
        // A bgp file called bgpp lacks the pilot head.
        assert!(error(&bgpp(Some(9))).contains("pilot_head.weight is missing"));
    }

    #[test]
    fn weights_must_be_numbers() {
        let bytes = encode(1, &[4], |name, n| {
            if name == "heads.0.bias" && n == 3 {
                f32::NAN
            } else {
                0.0
            }
        });
        assert!(error(&bytes).contains("not numbers"));
    }
}
