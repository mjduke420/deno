//! Where the tiles go: square pieces that overlap, blended with linear ramps, as the lab's
//! `denoise_full` does it.

/// How a photo is cut up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    /// Side of a tile, in packed pixels.
    pub tile: usize,
    /// Width of the ramp from one tile to the next.
    pub overlap: usize,
    /// Mirrored around the whole photo first, so its edges behave like the inside.
    pub border: usize,
}

impl Default for Tiling {
    fn default() -> Self {
        Self {
            tile: 512,
            overlap: 48,
            border: 32,
        }
    }
}

/// One tile's span along one side of the mirrored photo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub length: usize,
    /// Touches the start or the end of the mirrored photo.
    pub first: bool,
    pub last: bool,
}

impl Tiling {
    /// Spans along a side of `size` (mirrored) pixels.
    pub fn spans(&self, size: usize) -> Vec<Span> {
        let step = self.tile - 2 * self.overlap;
        (0..size)
            .step_by(step)
            .map(|start| {
                let end = (start + self.tile).min(size);
                let start = end.saturating_sub(self.tile);
                Span {
                    start,
                    length: end - start,
                    first: start == 0,
                    last: end == size,
                }
            })
            .collect()
    }

    /// Weight of pixel `n` of a span when blending. The shader has the same.
    pub fn weight(&self, span: Span, n: usize) -> f32 {
        let ramp = |n: usize| (n + 1).min(self.overlap) as f32 / self.overlap as f32;
        let half = span.length / 2;
        if (span.first && n < half) || (span.last && n >= half) || (span.first && span.last) {
            return 1.0;
        }
        ramp(n).min(ramp(span.length - 1 - n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_cover_everything_and_end_at_the_edge() {
        let tiling = Tiling::default();
        let spans = tiling.spans(3064);
        assert_eq!(spans.len(), 8);
        assert_eq!(spans[0].start, 0);
        assert!(spans.iter().all(|span| span.length == 512));
        let last = spans.last().unwrap();
        assert_eq!(last.start + last.length, 3064);
        assert!(last.last && !spans[1].first && !spans[1].last);
        let mut total = vec![0.0_f32; 3064];
        for span in &spans {
            for n in 0..span.length {
                total[span.start + n] += tiling.weight(*span, n);
            }
        }
        // Every pixel has some weight, so dividing by the total is safe.
        assert!(total.iter().all(|&sum| sum >= 1.0));
    }

    #[test]
    fn a_small_photo_is_one_tile_weighted_one() {
        let tiling = Tiling::default();
        let spans = tiling.spans(300);
        assert_eq!(
            spans,
            [Span {
                start: 0,
                length: 300,
                first: true,
                last: true
            }]
        );
        assert!((0..300).all(|n| tiling.weight(spans[0], n) == 1.0));
    }
}
