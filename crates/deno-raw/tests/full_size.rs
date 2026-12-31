//! Full-size decodes against recorded ones from LibRaw. The two fill in missing colours differently
//! (RCD here, AHD there), so single pixels may differ, but not the photo as a whole.

use std::time::Instant;

use deno_gpu::Gpu;
use deno_raw::{Demosaicer, read};

#[test]
#[ignore = "needs the recorded references: see crates/deno-reference/README.md"]
fn colours_match_and_it_is_quick() {
    let gpu = Gpu::new().unwrap();
    let demosaicer = Demosaicer::new(&gpu).unwrap();
    let mut all_times = Vec::new();
    for reference in deno_reference::all() {
        let photo = read(&reference.info.path).unwrap();
        // The middle one of three: now and then the driver stops to tidy up its memory.
        let mut times = [(); 3].map(|()| {
            let start = Instant::now();
            let _kept = demosaicer.run(&gpu, &photo).unwrap();
            gpu.finish().unwrap();
            start.elapsed().as_secs_f64() * 1000.0
        });
        times.sort_by(f64::total_cmp);
        let time = times[1];
        all_times.push(time);

        let ours = demosaicer.image(&gpu, &photo).unwrap();
        let theirs = reference.pixels("decode_full.npy");
        assert_eq!((ours.width, ours.height), (theirs.width, theirs.height));
        let (mut sums, mut expected, mut difference) = ([0.0_f64; 3], [0.0_f64; 3], 0.0_f64);
        for (ours, theirs) in ours.pixels.iter().zip(theirs.values.as_chunks::<3>().0) {
            for channel in 0..3 {
                let theirs = f64::from(theirs[channel]) / 65535.0;
                sums[channel] += f64::from(ours[channel]);
                expected[channel] += theirs;
                difference += (f64::from(ours[channel]) - theirs).abs();
            }
        }
        let ratios = [0, 1, 2].map(|channel| sums[channel] / expected[channel]);
        println!(
            "{:<14} {time:5.1} ms  brightness R {:.4} G {:.4} B {:.4}  pixels differ by {:.2}%",
            reference.name,
            ratios[0],
            ratios[1],
            ratios[2],
            100.0 * difference / expected.iter().sum::<f64>()
        );
        // In dark photos above ISO 16000, noise that falls below black is cut off, which raises
        // the average, of blue most. This method undoes some of that and AHD doesn't, so ours is
        // darker there and closer to what the sensor measured (checked with the cut-off removed).
        let noisy = reference.info.iso.is_some_and(|iso| iso > 16000.0);
        for (ratio, limit) in
            ratios
                .into_iter()
                .zip(if noisy { [0.01, 0.01, 0.04] } else { [0.01; 3] })
        {
            assert!(
                (ratio - 1.0).abs() < limit,
                "{}: {ratios:?}",
                reference.name
            );
        }
    }
    // Typical, not slowest: the driver sometimes takes twice as long for no reason of ours.
    all_times.sort_by(f64::total_cmp);
    let (typical, slowest) = (
        all_times[all_times.len() / 2],
        all_times[all_times.len() - 1],
    );
    println!(
        "typical {typical:.1} ms, slowest {slowest:.1} ms on {}",
        gpu.name
    );
    assert!(typical < 100.0);
}
