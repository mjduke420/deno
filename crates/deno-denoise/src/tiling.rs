//! Where the tiles go: square pieces that overlap, blended with linear ramps. Each tile's inner
//! sides have a halo that the network sees but that does not count, since near a cut the
//! network lacks what lies beyond. With no halo this is the lab's `denoise_full`.

/// How a photo is cut up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tiling {
    /// Side of a tile, in packed pixels.
    pub tile: usize,
    /// Pixels along the inner sides of a tile that the network sees but that do not count: near
    /// a cut the network lacks what lies beyond it.
    pub halo: usize,
    /// Width of the ramp from one tile to the next, inside the halo.
    pub overlap: usize,
    /// Mirrored around the whole photo first, so its edges behave like the inside.
    pub border: usize,
}

impl Default for Tiling {
    fn default() -> Self {
        Self {
            tile: 512,
            halo: 32,
            overlap: 16,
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
    /// The tiling for a network that halves the image `levels` times. Up to 4 levels this is
    /// the default. Each level more doubles how far the coarse bands reach, so the halo grows by
    /// 32 pixels a level and tiles are 768, to keep the share of work spent on halos small.
    /// With 6 levels on a real photo at ISO 102400 this is within 2.3 DN (mean 0.05) of tiles
    /// of 2048 with a halo of 320 (the lab's `seams_full.py`, session 3). A 24 megapixel photo
    /// then takes 1.6 s and 2.1 GB of card memory; tiles of 1024 take 1.4 s but 2.6 GB.
    pub fn for_levels(levels: usize) -> Self {
        if levels <= 4 {
            return Self::default();
        }
        let halo = 32 * (levels - 3);
        // The mirror round the photo as wide as the halo: with a border of 32, the edges of a
        // 6 level network's result moved by up to 25 DN with the border and with where the last
        // tile ended (lab critic 3); with 96, about 4 to 6 DN.
        Self {
            tile: 768,
            halo,
            overlap: 16,
            border: halo,
        }
    }

    /// Spans along a side of `size` (mirrored) pixels. Every tile starts at a multiple of
    /// `align`: the network halves the image several times, so it gives a slightly different
    /// answer for the same pixels shifted by an amount that is not a multiple of that. Aligned,
    /// a tile sees the photo just as one tile for the whole photo would. The last tile ends at
    /// the edge and may be shorter.
    pub fn spans(&self, size: usize, align: usize) -> Vec<Span> {
        let step = self.step(align);
        let mut spans = Vec::new();
        let mut start = 0;
        loop {
            let end = (start + self.tile).min(size);
            spans.push(Span {
                start,
                length: end - start,
                first: start == 0,
                last: end == size,
            });
            if end == size {
                return spans;
            }
            start += step;
        }
    }

    /// From the start of one tile to the next: whole multiples of `align`, so 0 if the tile is
    /// too small for its halo, overlap and that.
    pub fn step(&self, align: usize) -> usize {
        let step = self.tile.saturating_sub(2 * (self.halo + self.overlap));
        step / align.max(1) * align.max(1)
    }

    /// Weight of pixel `n` of a span when blending. The shader has the same.
    pub fn weight(&self, span: Span, n: usize) -> f32 {
        let ramp = |n: usize| {
            (n + 1).saturating_sub(self.halo).min(self.overlap) as f32 / self.overlap as f32
        };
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
        let spans = tiling.spans(3064, 16);
        assert_eq!(spans.len(), 8);
        assert!(spans.iter().all(|span| span.start % 16 == 0));
        assert!(spans[..7].iter().all(|span| span.length == 512));
        let last = spans.last().unwrap();
        assert_eq!(last.start + last.length, 3064);
        assert!(last.length > 2 * (tiling.halo + tiling.overlap));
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
    fn more_levels_get_a_wider_halo() {
        assert_eq!(Tiling::for_levels(4), Tiling::default());
        let six = Tiling::for_levels(6);
        assert_eq!(
            (six.tile, six.halo, six.overlap, six.border),
            (768, 96, 16, 96)
        );
        // Still room to step on the grid of whole levels, even for the most levels a file may have.
        assert!(Tiling::for_levels(8).step(1 << 8) > 0);
    }

    #[test]
    fn a_small_photo_is_one_tile_weighted_one() {
        let tiling = Tiling::default();
        let spans = tiling.spans(300, 16);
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

    #[test]
    fn the_halo_never_counts_and_the_weights_cover_everything() {
        let tiling = Tiling {
            tile: 192,
            halo: 32,
            overlap: 16,
            border: 32,
        };
        for size in [193, 300, 424, 1000] {
            let spans = tiling.spans(size, 16);
            let mut total = vec![0.0_f32; size];
            for span in &spans {
                for n in 0..span.length {
                    let weight = tiling.weight(*span, n);
                    let inner_start = !span.first && n < tiling.halo;
                    let inner_end = !span.last && n >= span.length - tiling.halo;
                    if inner_start || inner_end {
                        assert_eq!(weight, 0.0, "size {size} span {span:?} n {n}");
                    }
                    total[span.start + n] += weight;
                }
            }
            assert!(total.iter().all(|&sum| sum >= 1.0), "size {size}");
        }
    }
}
