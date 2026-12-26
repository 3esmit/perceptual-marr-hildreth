# perceptual-marr-hildreth

OpenCV-style Marr–Hildreth image hashing in Rust with a 576-bit fingerprint.

## Usage

Add the library to a Rust project with Cargo.

```sh
cargo add --git https://github.com/3esmit/perceptual-marr-hildreth.git perceptual-marr-hildreth
```

```rust
use perceptual_marr_hildreth::Rgb;

let rgb = vec![127; 64 * 64 * 3];
let image = Rgb { width: 64, height: 64, pixels: &rgb };
let signature = perceptual_marr_hildreth::hash(&image).unwrap();
```

Pass one decoded `Rgb` image with each dimension between 1 and 1024 pixels. Supply exactly `width * height * 3` bytes of packed RGB8 in row-major order, with orientation already applied.

The `Vec<String>` contains one 576-bit hash encoded as 144 hexadecimal digits. Compare the decoded bits by Hamming distance.

## Numerical compatibility

The default `hash` path runs entirely in Rust. Its reference is OpenCV 5.1 with Intel IPP AVX2 and the default alpha and scale (2 and 1). On x86-64, `multiversion` selects the AVX2 and FMA kernels when both instruction sets are available. Other CPUs use the portable implementation. Both paths use the same explicit single-precision fused multiply-add operations. No special build flags are required.

A small rounding change before a comparison can flip bits, especially on uniform regions. The implementation first evaluates each block using a combined 32×32 spatial kernel. The kernel is symmetric about both axes, so each of 256 weights multiplies the exact sum of four pixels. For close comparisons it recomputes the affected neighborhoods in overlapping 256×256 frequency tiles, including the zero padding at the right and bottom. The real rows and complex columns preserve the order of single-precision operations. Blocks sum the rounded samples in double precision.

Cubic resizing keeps only four horizontally filtered rows at a time. For widths divisible by 128 the weights repeat every four output columns, so the inner loop can reuse them while preserving the rounding of the general case.

On multicore hosts, large inputs use up to four threads for blur and resizing. Independent rows of frequency tiles run on up to three threads. These stages run in sequence, with one worker on single-CPU hosts.

## Implementation notes

At 512×512 the Gaussian output already has the target size. The current implementation stores rotation factors contiguously and skips final inverse FFT groups whose rows will never be read. The last tile row has only 48 populated rows including its halo, so the forward transform supplies the remaining 208 zeros directly. These changes keep the refinement threshold, order of operations and rounding of every requested result. For widths that are not multiples of 128, the resize precomputes one position and four weights per output column. Replicating the two edge pixels lets it read four adjacent samples with a single bounds check. This table costs 10 KiB per active resize strip and is skipped for 512×512.

### Lossless index storage

An index can store each 144-digit hexadecimal value as 72 bytes, halving the payload. Keep the original byte order and restore leading zeros when formatting the string. Round-trip checks recovered every tested value. This is an optional storage format. The public API and hashing cost are unchanged.

### Experimental trade-off

An isolated build skipped frequency refinement. At 512×512 it was 2.30× as fast on noise and 1.96× as fast on the flower photo, with no gain on the geometric pattern. It changed 150 of 349 stress-test signatures. Vertical stripes four and eight pixels wide, originally 54 bits apart, produced identical signatures.

Both builds ranked the source first for 139 of 156 edited queries against a gallery of 26 originals. Across 3,900 comparisons against other candidates, the correct source won 3,698 times with refinement and 3,691 without it. The small gallery and the observed collision rule out a claim of lossless perceptual performance. The public API retains the refinement step and provides no approximate mode.

## Performance and resource use

The v7 run checked all 12 cases below against freshly executed references and the v6 outputs. The v6 column gives the earlier Rust median for the same input. The two runs were independent, so changes between releases also reflect machine load.

Tests used Rust 1.90.0 in release mode on Linux x86-64 with an Intel Xeon Platinum 8370C. Each process ran on one logical CPU. Different cases could run concurrently. Times are per call. Noise uses NumPy 2.3.5 with a fresh default_rng(51979) for each RGB size. The photo is the scikit-learn flower sample. Low contrast uses RGB values 126 through 128 with seed 81227. The pattern combines gradients, XOR and products of pixel coordinates. RGB to BGR conversion occurs before the OpenCV timer. Rust returns hexadecimal strings. The reference timing excludes conversion to hexadecimal.

CPU is mean process time per call. Peak RSS includes the input, libraries and runtime. PSS counts a proportional share of resident pages. VM includes virtual reservations. Rust used one thread.

### `hash` and OpenCV 5.1.0 IPP AVX2

All 12 outputs matched. Rust had a lower median in 12 of 12 cases. Each row uses 51 warm Rust calls and 21 reference calls. A ratio above 1 favors Rust.

| Input | v6 µs | v7 µs | v7 p95 µs | Ref µs | Ref p95 µs | Ref / Rust | Calls/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 656.0 | 1261.8 | 1841.4 | 8414.8 | 12,609 | 6.669× | 792.5 |
| 128×96 noise | 1571.4 | 2207.1 | 3987.6 | 5293.4 | 16,133 | 2.398× | 453.1 |
| 256×256 noise | 1053.6 | 1379.4 | 2415.8 | 7956.7 | 10,906 | 5.768× | 724.9 |
| 512×512 noise | 1376.4 | 1493.8 | 2320.7 | 8006.2 | 10,457 | 5.360× | 669.4 |
| 512×512 low contrast | 2755.0 | 3429.4 | 4883.8 | 14,261 | 28,056 | 4.158× | 291.6 |
| 512×512 pattern | 648.6 | 726.1 | 1027.7 | 8286.9 | 10,107 | 11.412× | 1377.2 |
| 512×512 photo | 1127.0 | 1467.8 | 2448.1 | 5289.2 | 6848.6 | 3.603× | 681.3 |
| 512×512 uniform | 2634.7 | 3045.8 | 4525.4 | 5421.8 | 8471.1 | 1.780× | 328.3 |
| 640×480 noise | 2203.8 | 2325.8 | 4249.5 | 8670.7 | 10,144 | 3.728× | 430.0 |
| 737×933 noise | 3057.1 | 4241.9 | 12,945 | 6572.0 | 7557.8 | 1.549× | 235.7 |
| 761×581 noise | 2548.7 | 2902.3 | 4131.3 | 9154.3 | 14,504 | 3.154× | 344.6 |
| 1024×1024 noise | 4644.6 | 5400.5 | 7718.8 | 11,864 | 15,688 | 2.197× | 185.2 |

| Input | CPU µs | Ref CPU µs | Peak RSS MiB | Ref RSS MiB | End PSS MiB | Peak VM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1149.0 | 8954.7 | 2.58 | 45.26 | 1.85 | 7.49 |
| 128×96 noise | 2960.9 | 7618.7 | 3.13 | 45.40 | 1.84 | 8.30 |
| 256×256 noise | 2156.6 | 8337.0 | 3.54 | 45.73 | 2.21 | 8.55 |
| 512×512 noise | 1572.5 | 7994.1 | 4.15 | 46.66 | 3.41 | 9.23 |
| 512×512 low contrast | 4063.0 | 14,288 | 3.98 | 46.64 | 3.24 | 9.23 |
| 512×512 pattern | 1087.4 | 7907.6 | 3.45 | 46.66 | 2.41 | 8.72 |
| 512×512 photo | 1498.3 | 5597.3 | 4.09 | 46.55 | 3.35 | 9.23 |
| 512×512 uniform | 2980.2 | 5769.8 | 4.07 | 46.63 | 3.33 | 9.23 |
| 640×480 noise | 2365.1 | 8689.8 | 4.41 | 47.77 | 3.67 | 9.52 |
| 737×933 noise | 7163.7 | 6676.5 | 6.62 | 50.48 | 4.72 | 11.54 |
| 761×581 noise | 2859.9 | 10,602 | 5.03 | 48.78 | 4.29 | 10.64 |
| 1024×1024 noise | 5395.6 | 11,884 | 8.22 | 53.41 | 5.70 | 14.22 |

<details>
<summary>Rust allocations, throughput and operating system counters</summary>

Each heap column is in bytes. The allocation counts separate new allocations and reallocations. Growth sums requests plus positive resize increments. Output is live heap held by the returned value.

| Input | Input B | First peak | Warm peak | Alloc / realloc | Growth | Output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 12,288 | 342,016 | 342,016 | 11 / 4 | 347,124 | 168 |
| 128×96 noise | 36,864 | 1,054,808 | 526,376 | 13 / 4 | 881,820 | 168 |
| 256×256 noise | 196,608 | 1,054,808 | 526,376 | 12 / 4 | 724,380 | 168 |
| 512×512 noise | 786,432 | 1,054,808 | 526,376 | 11 / 4 | 1,318,812 | 168 |
| 512×512 low contrast | 786,432 | 1,054,808 | 526,376 | 11 / 4 | 1,318,812 | 168 |
| 512×512 pattern | 786,432 | 525,324 | 525,324 | 7 / 4 | 526,196 | 168 |
| 512×512 photo | 786,432 | 1,054,808 | 526,376 | 10 / 4 | 1,054,620 | 168 |
| 512×512 uniform | 786,432 | 1,054,808 | 526,376 | 11 / 4 | 1,318,812 | 168 |
| 640×480 noise | 921,600 | 1,054,808 | 634,880 | 14 / 4 | 1,736,860 | 168 |
| 737×933 noise | 2,062,863 | 1,376,728 | 1,376,728 | 14 / 4 | 2,243,944 | 168 |
| 761×581 noise | 1,326,423 | 1,054,808 | 885,816 | 15 / 4 | 2,017,224 | 168 |
| 1024×1024 noise | 3,145,728 | 2,099,212 | 2,099,212 | 14 / 4 | 3,220,380 | 168 |

The first call includes lazy initialization. The last two columns count minor page faults and involuntary context switches across the CPU batch. The rate uses the supplied input bytes.

| Input | First µs | MiB/s | User µs | System µs | CPU use | Batch calls | Faults | Switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1097.1 | 9.29 | 1149.0 | 0 | 100.01% | 39 | 0 | 0 |
| 128×96 noise | 2760.8 | 15.93 | 2641.9 | 319.0 | 99.99% | 22 | 2266 | 1 |
| 256×256 noise | 1737.4 | 135.9 | 1466.1 | 690.5 | 100.00% | 36 | 4608 | 0 |
| 512×512 noise | 1986.8 | 502.1 | 1572.5 | 0 | 100.01% | 33 | 0 | 0 |
| 512×512 low contrast | 4116.8 | 218.7 | 4056.4 | 6.57 | 100.01% | 14 | 0 | 0 |
| 512×512 pattern | 800.2 | 1032.9 | 955.3 | 132.1 | 100.00% | 68 | 6596 | 0 |
| 512×512 photo | 1832.8 | 511.0 | 1497.4 | 0.882 | 100.01% | 34 | 0 | 0 |
| 512×512 uniform | 4466.0 | 246.2 | 2980.2 | 0 | 100.01% | 16 | 0 | 0 |
| 640×480 noise | 3736.1 | 377.9 | 2365.1 | 0 | 100.01% | 21 | 0 | 0 |
| 737×933 noise | 4862.5 | 463.8 | 6942.2 | 221.5 | 100.01% | 11 | 3344 | 0 |
| 761×581 noise | 4082.8 | 435.8 | 2859.9 | 0 | 100.01% | 17 | 0 | 0 |
| 1024×1024 noise | 6638.1 | 555.5 | 5395.6 | 0 | 100.01% | 9 | 4320 | 0 |

Initial RSS includes the input. Private memory and the mapped stack are end-of-batch values. Retained bytes count live heap after dropping the first result, including any lazy tables.

| Input | Initial RSS MiB | End RSS MiB | Private MiB | Mapped stack KiB | Retained B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 1.84 | 2.58 | 1.81 | 132 | 0 |
| 128×96 noise | 1.69 | 2.59 | 1.80 | 132 | 264,240 |
| 256×256 noise | 2.12 | 2.95 | 2.16 | 132 | 264,240 |
| 512×512 noise | 2.63 | 4.15 | 3.36 | 132 | 264,240 |
| 512×512 low contrast | 2.53 | 3.98 | 3.20 | 132 | 264,240 |
| 512×512 pattern | 2.73 | 3.14 | 2.37 | 132 | 0 |
| 512×512 photo | 2.64 | 4.09 | 3.30 | 132 | 264,240 |
| 512×512 uniform | 2.68 | 4.07 | 3.28 | 132 | 264,240 |
| 640×480 noise | 2.73 | 4.41 | 3.62 | 132 | 264,240 |
| 737×933 noise | 3.95 | 5.46 | 4.68 | 132 | 264,240 |
| 761×581 noise | 3.16 | 5.03 | 4.24 | 132 | 264,240 |
| 1024×1024 noise | 4.93 | 6.45 | 5.66 | 132 | 264,240 |

Disk traffic, block I/O operations and scheduling counters below cover the full CPU batch. Swap is measured at the end.

| Input | Read B | Write B | Blocks in / out | Major faults | Voluntary switches | Swap KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 128×96 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 256×256 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 low contrast | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 pattern | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 photo | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 512×512 uniform | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 640×480 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 737×933 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 761×581 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |
| 1024×1024 noise | 0 | 0 | 0 / 0 | 0 | 0 | 0 |

</details>

<details>
<summary>Additional comparison with OpenCV 4.14.0 IPP AVX2 on the same inputs</summary>

Each row uses 21 warm calls. Match compares the complete output against the selected reference.

| Input | Median µs | p95 µs | CPU µs | Peak RSS MiB | Match |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 6961.0 | 12,358 | 7597.1 | 48.27 | yes |
| 128×96 noise | 9856.6 | 15,724 | 10,434 | 48.31 | yes |
| 256×256 noise | 15,345 | 32,052 | 17,539 | 48.73 | yes |
| 512×512 noise | 7248.9 | 9083.8 | 7275.9 | 49.22 | yes |
| 512×512 low contrast | 7711.7 | 12,328 | 8909.4 | 49.23 | yes |
| 512×512 pattern | 7355.8 | 9346.7 | 7550.9 | 49.22 | yes |
| 512×512 photo | 6749.3 | 9811.7 | 7348.6 | 49.23 | yes |
| 512×512 uniform | 11,264 | 15,618 | 11,420 | 49.23 | yes |
| 640×480 noise | 7147.6 | 10,289 | 7705.7 | 50.53 | yes |
| 737×933 noise | 10,497 | 33,854 | 15,012 | 53.42 | yes |
| 761×581 noise | 7717.1 | 36,406 | 11,868 | 51.50 | yes |
| 1024×1024 noise | 11,499 | 18,042 | 11,593 | 56.24 | yes |

</details>

<details>
<summary>Measurement method</summary>

The Rust timer covers the public call on in-memory input after five warm-ups. It excludes startup, input loading, result checks and destruction. First call reports one cold measurement. A separate CPU batch includes result destruction. Calls/s is the reciprocal of the median. The p95 column uses nearest rank.

A separate Rust executable records live heap bytes above the pre-call baseline. The input, stack space and allocator overhead are excluded. All 11 warm allocation checks agreed. Exact agreement applies to the cases and reference versions shown.

</details>

<details>
<summary>Earlier optimization study · v1, v2 and v3</summary>

The earlier study compared v1, v2 and v3 using 36 batches of 13 calls per implementation and input. These medians are in µs. Wins count batches with a lower median than the preceding Rust implementation. The earlier study used separate paired runs.

| Input | First Rust | Previous Rust | Optimized Rust | OpenCV 5.1 | Time saved | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64×64 noise | 750.5 | 671.6 | 643.1 | 4146.8 | 4.25% | 32/36 |
| 128×96 noise | 2067.4 | 2041.9 | 1671.7 | 3886.8 | 18.13% | 35/36 |
| 256×256 noise | 1363.9 | 1221.8 | 1057.5 | 4174.3 | 13.45% | 28/36 |
| 512×512 noise | 1599.8 | 1580.9 | 1351.3 | 4245.2 | 14.52% | 36/36 |
| 512×512 low contrast | 3432.9 | 3424.7 | 2864.5 | 4471.2 | 16.36% | 36/36 |
| 512×512 pattern | 647.6 | 649.7 | 629.2 | 4037.2 | 3.15% | 27/36 |
| 512×512 photo | 1328.4 | 1321.5 | 1167.9 | 4112.1 | 11.62% | 32/36 |
| 512×512 uniform | 3312.5 | 3359.0 | 2763.4 | 4371.2 | 17.73% | 35/36 |
| 640×480 noise | 2838.5 | 2479.2 | 2185.2 | 4376.1 | 11.86% | 35/36 |
| 737×933 noise | 3252.0 | 3424.5 | 3032.2 | 5338.9 | 11.45% | 36/36 |
| 761×581 noise | 3074.1 | 2938.0 | 2513.1 | 4702.1 | 14.46% | 35/36 |
| 1024×1024 noise | 5557.2 | 4810.5 | 4398.7 | 5486.8 | 8.56% | 31/36 |

</details>

## Development

Run `cargo test --all-features` with Rust 1.90 or later.

## References

- <https://github.com/opencv/opencv_contrib/tree/4.x/modules/img_hash/src>

## Origin and license

Original Rust implementation at revision `cf2593cf24a7f5633393ce2afda87690086749eb`. See [AGPL-3.0-or-later](https://github.com/3esmit/perceptual-marr-hildreth/blob/main/LICENSE).
