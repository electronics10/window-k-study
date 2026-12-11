# Does a scatter-predicting neural network do better when it sees more neighbouring slices?

*A window-size study on a PET scatter-correction prototype.*

The model and training pipeline are Wei-Cheng's prototype (`pet-scatter-correction`).
This comparison was run on that prototype in the lab, on simulated data. Every number
below comes from a real run: `results/metrics.json` (sinogram scores),
`results/metrics_split.json` (independent-noise scores), `results/recon_metrics.json`
(images), `results/sss_info.json` (SSS), and the training histories in `runs/`. The
figures are in `results/`.

## Summary

**Question.** A neural network estimates the scatter in PET data one sinogram plane at a
time. Does it do better when it also sees neighbouring planes? Five otherwise identical
networks were trained, seeing k = 1, 3, 5, 7 or 9 planes, and tested on 10 simulated scans
they had never seen.

**Answer: yes, but only a little.**

1. **Every network beats a simple no-network estimate.** The error in the *shape* of the
   scatter drops from 29 % (baseline) to 19–21 % (networks).
2. **More neighbours help slightly.** k = 7 and 9 are about 2 percentage points better
   than k = 1 (about 19 % against 21 %), and they stay ahead in every check: scoring
   against independent noise, taking the last instead of the best epoch, and comparing
   with a second training of k = 1. Training the same network twice changed its score by
   only about 0.5 points, so a 2-point gain is not luck of training. k = 3 is just as good
   at its best epoch but loses its lead at the last one. k = 5 is no better than k = 1,
   in both of its two trainings, for a reason this study did not find. Scans differ far
   more from each other (± 10 points) than the k values do.
3. **The bigger problem is the *amount* of scatter, not its shape.** Every network
   predicts roughly the same scatter fraction, 13–24 %, whatever the scan really has
   (11–25 %). Scans with little scatter get too much, scans with a lot get too little,
   and the weakest scan gets 1.7 to 2.7 times too much. Changing k does not fix this.
4. **In the reconstructed images, any network correction removes most of the error.**
   Without scatter correction the activity is 16.5 % too high on average. With a network
   correction the bias is between −1 % and −6 %, and the RMS difference from the ideal
   image falls from 17 % to 6–8 %. k = 7 gives the best image numbers (bias −1.1 %,
   RMS 6.3 %), but again within the scan-to-scan spread.
5. **Side check against the standard physics method (single scatter simulation, SSS), on
   3 scans:** SSS matched or beat every network on every measure.
6. **The ranking is not an artefact of noise.** Scoring against independent noise (to rule
   out a network that simply copies noise) raises every error by 1–3 points but keeps the
   same picture.

**Take-home message.** The window size is a minor design choice for this network. A
window of 7 to 9 planes is the most consistent choice, but the main room for improvement
is in getting the overall scatter level right for each scan.

Main figures: Figure 2 (error vs k), Figure 4 (the level problem), Figure 9 (images).

---

## 1. Why this matters

PET scans show **where in the body a radioactive tracer collects**. Doctors use them to
find cancer, to check whether a treatment works, and to study the heart and the brain.
For these uses the image must be **quantitative**: a brighter spot must really mean more
tracer, so that a doctor can compare two scans and say "the tumour took up 30 % less
tracer than last month".

One of the main things that spoils this is **scatter**. In a typical patient scan, a
large share of the recorded events (often 30 % to 50 % in whole-body scans) are photons
that bounced inside the body before they were detected. If nothing is done, they add a
haze of false activity, reduce contrast, and make the tracer amounts wrong. Every
modern PET scanner therefore runs a **scatter correction**: it estimates how much scatter
is in the data and subtracts it during image reconstruction.

Scatter correction is hard because the scanner cannot tell a scattered event from a good
one. It has to *estimate* the scatter. This study looks at one way to do that, a neural
network, and asks one question about how to design it.

---

## 2. The physics

### 2.1 How PET works

The tracer contains atoms that release **positrons** (anti-electrons). A positron
travels less than a millimetre, meets an electron, and both disappear. Their mass turns
into **two gamma photons of 511 keV each, flying off in opposite directions**
(E = mc² for one electron mass is 511 keV).

A ring of detectors surrounds the patient. When two detectors fire at the same moment
(a *coincidence*), the scanner knows a positron disappeared somewhere on the straight
line between them. This line is called a **line of response**. A scan collects many
millions of such lines from every direction, and a computer combines them into a 3D
image, much like a CT scan.

### 2.2 What scatter is

On its way out of the body, a photon can hit an electron and **bounce off in a new
direction**. This is called **Compton scattering**. The scanner cannot see the bounce.
It still draws a straight line between the two detectors that fired, but now that line
**misses the place where the positron disappeared** (Figure A). The event carries wrong
information.

![True vs scattered coincidence](results/figA_true_vs_scatter.png)

*Figure A. Left: a true coincidence; the line passes through the source (red star).
Right: one photon bounces (orange dot); the recorded line (purple, dashed) misses the
source.*

### 2.3 Why the scanner cannot simply throw scatter away

A photon loses energy when it bounces. For a 511 keV photon that bounces by an angle θ,
the energy afterwards is

> E' = 511 keV / (2 − cos θ)

A small bounce (θ near 0°) costs almost nothing. A full reversal (θ = 180°) leaves only
170 keV. So the scanner keeps only photons with energies inside an **energy window**,
here 358 to 664 keV, and discards the rest.

This removes the hard bounces but not the gentle ones. Solving the formula for
E' = 358 keV gives θ ≈ 55°: **any photon that bounced by less than about 55° still
passes the window** (Figure E, left). The detector also measures energy imperfectly
(about 15 % blur), so the boundary is fuzzy too (Figure E, right). The scatter that
survives the window must be removed by calculation.

![Compton energy and the energy window](results/figE_compton_energy.png)

*Figure E. Left: energy after a Compton bounce, by angle; the green band is the energy
window. Right: the energy of every photon detected in one simulated scan. The window
keeps the 511 keV peak but also some scattered photons.*

In the simulated scans used here, **11 % to 25 % of the events inside the window are
scatter**. This is lower than in human scans because the simulated objects are small
(the scanner is only 80 mm wide). Less tissue means fewer bounces.

### 2.4 How the data is stored: the sinogram

The scanner sorts its events into a table called a **sinogram**. One *sinogram plane*
holds the lines between one pair of detector rings. Within a plane, each row is one
direction of the line (angle), and each column is how far the line passes from the
centre (radial position). Each cell (a *bin*) counts how many events fell on that line.

![Sinogram = trues + scatter](results/figB_sinogram_trues_scatter.png)

*Figure B. One sinogram plane from the simulation. The measured data (left) is the sum
of true events (useful) and scatter (unwanted). Scatter is smooth and spreads wide, even
past the edges of the object. In a simulation we know which counts are scatter; in a
real scanner we do not.*

The simulated scanner has 75 detector rings, so there are 75 × 75 = 5,625 ring pairs,
each with 160 angles × 193 radial positions: about **174 million bins per scan**. The two
orderings of a ring pair (ring 3 with ring 7, and ring 7 with ring 3) describe the same
lines, so they are added together, which leaves **2,850 planes**.

---

## 3. How scatter is usually estimated, and why try a network

There are three main approaches.

1. **Full Monte Carlo simulation.** Follow millions of virtual photons through a model
   of the patient using the laws of physics, and count which ones scatter. This is the
   most accurate method, but it is slow, and it needs a good model of the patient's
   body and tracer distribution.
2. **Single scatter simulation (SSS).** The standard method on clinical scanners. It
   calculates scatter with the physics formulas, but assumes each photon bounces at most
   once, then rescales the result to match the measured data at the edges. It is fast
   and reliable, but it is an approximation.
3. **Deep learning.** Train a neural network on many examples where the true scatter is
   known (from Monte Carlo simulation), so that it learns to recognise scatter directly
   in the measured data. Once trained, it is very fast. The open questions are how
   accurate it is and how to design it.

This study is about approach 3. The training examples come from **MCGPU-PET**, a Monte
Carlo simulator that runs on a graphics card. Because it follows every photon, it knows
exactly which recorded events are scatter, which gives the network its "answer key".

---

## 4. The network and the question

### 4.1 What the network does

The network is a **U-Net**, a common design for image-to-image tasks. It takes measured
sinogram data as input and outputs its estimate of the scatter in one sinogram plane.
It has about **1.9 million adjustable numbers** (weights).

It learns by example. It sees a measured plane, makes a guess, and compares the guess
with the true scatter from the simulation. The mismatch is measured by the **mean
squared error** (MSE): the average, over all bins, of (guess − truth)². Then every
weight is nudged a little in the direction that makes the error smaller. One pass over
all training planes is called an **epoch**. After many epochs the guesses improve.

A useful fact explains why this works even though each simulated scatter count is
noisy: **the guess that minimises the squared error on average is the average value**
(the expected scatter), not any single noisy sample. So, given enough examples, the
network learns the smooth, true scatter pattern rather than the random noise.

### 4.2 What "window k" means

The planes form stacks: neighbouring planes in a stack look at neighbouring slices of
the body along the scanner's length. Scatter changes slowly from slice to slice, so the
neighbours might help. Feeding several neighbouring planes into a 2D network is called
**2.5D**: more than one slice, but not a full 3D model.

**The window k is how many planes the network sees at once**: the plane it must predict
plus (k − 1)/2 neighbours on each side (Figure C).

![Window k](results/figC_window_k.png)

*Figure C. With k = 1 the network sees only the plane it predicts. With k = 9 it also
sees four neighbours on each side.*

An everyday comparison: a smudged word is easier to read when you can also see the words
around it. More context should help, but it also gives the network more to process, and
far-away neighbours may be less related. So the question is:

> **Does the network predict scatter better when it sees more neighbouring planes?**

Five networks were trained, with **k = 1, 3, 5, 7 and 9**. Everything else was kept
identical: the same data, the same training settings, the same random starting point.

---

## 5. The experiment

### 5.1 The simulated scans

The lab has 3,278 simulated scans. Each one is a **phantom** (a made-up test object)
built from a few random shapes (cylinders and ellipsoids) with random sizes, positions,
tissue types (water-like, fat, bone-like) and tracer amounts. Each scan lasts 100
seconds.

This study used **70 scans**, the same 70 as in earlier pilot trials of the prototype:

| Set | Scans | Used for |
|---|---|---|
| Training | 50 | the network learns from these |
| Validation | 10 | choosing which epoch's network to keep |
| Test | 10 | the final score; never seen during training |

Whole scans were assigned to one set, so no part of a test phantom was ever seen during
training. Figure D shows the 10 test phantoms.

![Test phantoms](results/figD_test_phantoms.png)

*Figure D. The 10 test phantoms, seen from the end and from the side. Brighter means more
true events came from there. Some fill the scanner; others (run_00138, run_00043) occupy
only a short stretch of it, so most of their planes are nearly empty.*

### 5.2 Training

Each network was trained for 15 epochs (15 passes over the 50 training scans) on one
graphics card, which took 2.1 hours for k = 1 and about 3 hours for k = 9. After each epoch
the network was checked on the 10 validation scans, and the epoch with the lowest
validation error was kept (Figure 1).

![Loss curves](results/fig01_loss_curves.png)

*Figure 1. Left: training error. Right: validation error; the star marks the epoch kept
for each k. Larger k gives a lower number here, but these numbers cannot be compared
across k, because the error is measured in units that depend on k (Appendix A.4). Only
the test scores in Section 6 compare k fairly.*

Two things are visible. First, the validation error jumps around from epoch to epoch,
because the learning rate is never reduced. Second, all five networks spike at the same
epoch (14). They all saw the training samples in the same order, so this is a property of
the training run, not of k. Keeping the best epoch avoids the spikes.

### 5.3 How the predictions were scored

**Why bin-by-bin comparison fails.** Counting random events follows a simple rule: if a
bin expects N counts, the actual count varies by about √N, so the relative noise is about
1/√N. Here most scatter bins expect far less than one count, so almost every bin holds 0
or 1. Even a *perfect* estimate would look about 96 % "wrong" bin by bin. That number
measures random noise, not quality.

**The fix: add up bins first.** If you add up a block of bins that together expect N = 100
counts, the relative noise drops to 1/√100 = 10 %. With 10,000 counts it drops to 1 %.
So the scoring adds bins into **blocks of 8 planes × 8 angles × 8 radial positions** (512
bins) before comparing. Every test scan has at least about 20 scatter counts per block on
average. The scoring rules follow the lab's own guidelines.

Three numbers are reported for each test scan:

- **Shape error.** First the prediction is multiplied by one number per scan, the
  **scale c**, chosen to best match the true total. Then

  > shape error = size of (c × prediction − truth) / size of truth,

  where "size" is the square root of the sum of squares over all blocks. This measures
  whether the **pattern** is right, regardless of the overall amount. Beside it is the
  **noise floor**: the shape error that a perfect estimate would still show because of
  the leftover counting noise. A score is only meaningful when it sits well above its
  floor.
- **Plane-total error.** Add up all the scatter in each plane, and compare the
  predicted totals with the true totals, plane by plane, **without** any rescaling. This
  checks whether the network puts the right **amount** of scatter at the right **place
  along the scanner**.
- **Scale c.** c = 1 means the overall amount was right. c = 0.5 means the network
  predicted twice too much; c = 2 means half too little.

**A reference to beat.** Every table also shows a **no-network baseline**: "scatter is a
fixed fraction of what was measured, bin by bin", using the *true* scatter fraction of
that scan (which a real scanner would not know). A useful network must beat this on
shape. On the plane totals the baseline has an unfair advantage, because it is told the
right total.

**Images.** The scores above judge the sinogram. What a doctor sees is the image, so each
test scan was also reconstructed into a 3D image seven times: without scatter correction,
with each network's estimate (k = 1, 3, 5, 7, 9), and with the true scatter from the
simulation (the **oracle**, the best any method could do). Each image is compared with
the oracle image, inside the object only:

- **bias**: how much the average activity differs from the oracle image (+ means too
  bright);
- **RMS difference**: the typical voxel-by-voxel difference from the oracle image,
  relative to its size.

No rescaling is allowed, because a scatter error shows up mainly as a smooth, overall
offset, and rescaling would hide it.

---

## 6. Results

### 6.1 Every network beats the baseline on shape; more neighbours help a little

| | baseline | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|---|---|
| Shape error, mean ± SD over 10 scans | 28.9 ± 9.7 % | 20.8 ± 9.0 % | **18.6** ± 10.5 % | 20.4 ± 9.3 % | 19.1 ± 11.7 % | 18.8 ± 11.0 % |
| Shape error, median | 26.8 % | 17.6 % | **15.8 %** | 18.0 % | 16.0 % | 16.5 % |
| Change vs k = 1 (paired, mean) | | | −2.3 points | −0.4 | −1.7 | −2.0 |
| Scans where it beats k = 1 | | | 7 of 10 | 5 of 10 | 9 of 10 | 8 of 10 |
| Plane-total error, median | 19.5 % | 22.8 % | 27.3 % | 19.8 % | **18.6 %** | 21.6 % |
| Scale c, mean (1 = right amount) | 0.84 | 0.92 | 0.80 | 0.92 | **1.01** | 0.87 |

The noise floor (the shape error a perfect estimate would still show) is 3.3 %. Every
network is far above it, so the scores measure real errors, not counting noise.

![Error vs k](results/fig02_error_vs_k.png)

*Figure 2. Left: shape error. Right: plane-total error. Each grey line is one test scan;
black is the mean ± SD. The dashed blue line is the noise floor. One scan (run_00043, the
weakest) is off the scale; it is discussed in Section 6.3.*

**How to read this.** Going from k = 1 to k = 3, 7 or 9 lowers the shape error by about
2 points, and most scans agree (grey lines mostly slope down from k = 1). That is a real
but small gain. A typical paired difference is about 2 points ± 3 points (SD), so with
10 scans the gain for k = 3 is about 2.6 standard errors from zero, for k = 9 about 2.1,
and for k = 7 about 1.6 (though k = 7 wins on 9 of the 10 scans). The odd one is k = 5, which is barely better than k = 1. Nothing in the method
treats k = 5 differently. A second training of k = 1 and k = 5 with a different random
seed (Section 6.8) shows that this is not luck of training.

**What the table does not show is a trend.** If more context helped steadily, the error
would fall from k = 1 to k = 9. Instead, k = 3, 7 and 9 are tied within noise. The useful
context seems to be the nearest neighbours; more beyond that adds nothing measurable.

### 6.2 Where in the data the errors are

![Error by ring difference](results/fig03_error_by_ring_difference.png)

*Figure 3. Shape error for groups of planes, from straight-across planes (d = 0–9, left)
to very oblique planes (d = 50–74, right). The labels give the share of all scatter in
each group.*

The networks are fairly uniform for the straight and moderately oblique planes (d up to
about 30), which hold three quarters of the scatter. Errors grow for the very oblique
planes. These sit in short stacks, so a large window there is padded with copies of the
end plane (Appendix A.1). In the two most oblique groups, k = 3 is the best and k = 7 and
9 are slightly worse than k = 1, which fits that picture: extra neighbours that are
really copies do not help. These groups hold only 12 % of the scatter, so the effect on
the overall score is small.

### 6.3 The bigger problem: the amount of scatter

The shape error forgives a wrong overall amount, because it rescales the prediction
first. The plane-total error and the scale c do not, and they show a different story:
**the networks are worse than the baseline at getting the amount right** (median
plane-total error 19–27 % against 19.5 %; remember the baseline is given the true
total).

Figure 4 shows why.

![Scatter fraction](results/fig04_scatter_fraction.png)

*Figure 4. Left: the scatter fraction each network predicts for each test scan, against
the true one. A perfect network would put every dot on the dashed line. Right: predicted
total scatter divided by the true total, against the total number of counts in the scan.*

The predicted scatter fraction hardly changes from scan to scan. The true fractions run
from 11 % to 25 %, but the predictions stay between about 13 % and 24 % (excluding the
weakest scan), so the networks **pull every scan towards a typical value**. Scans with
little scatter get too much, scans with a lot get too little. A slope of 1 would mean
the network follows the truth; the fitted slopes are only 0.2–0.4 for every k.

The weakest scans are the worst: run_00043 (31 million counts; the median test scan has
about 790 million) gets 1.7 to 2.7 times too much scatter, and run_00138
(97 million) 1.2 to 1.5 times. A likely contributor is the brightness normalisation
(Appendix A.3): in planes with almost no counts a fixed floor replaces the real
brightness, and in run_00043 that happens for about a third of all planes. This was not
tested further.

This pattern is the same for all five k. **The window size does not fix the level
problem, and the level problem is larger than the differences between k.**

### 6.4 What the predictions look like

![One sinogram plane](results/fig05_sinogram_plane.png)

*Figure 5. One plane of one test scan. Top: the network's input, the true scatter (one
noisy random sample), and the true scatter blurred to show its smooth pattern. Bottom: the
five networks' predictions on the same colour scale.*

All five networks find the broad scatter pattern. Three faults are visible:

- **The predictions are grainy.** The true expected scatter is smooth, but the predictions
  carry pixel-level noise from the input. The network passes some of the input's random
  noise through to its output.
- **They echo the object.** The dark curved band on the right of each prediction follows
  the outline of the object in the input. The true scatter has no such band. The network
  partly confuses the strong true signal with scatter.
- **A bright stripe in the last column** (the thin line at the right edge). This is a
  programming bug, not a learned effect (Figure 6 and Appendix A.2).

![Radial profile](results/fig06_radial_profile.png)

*Figure 6. The same plane, summed over all angles. Inside the object the networks differ
mostly in level (k = 3 high, k = 7 low on this scan), not in shape. The spike at the last
bin is the bug.*

![Axial profile](results/fig07_axial_profile.png)

*Figure 7. Total scatter in each straight-across plane along the scanner, for the same
scan. Every network follows the shape of the true profile closely; they differ by an
almost constant factor, which is the level problem of Section 6.3.*

### 6.5 Does the network score well by copying noise?

The network's input contains the very scatter counts that it is scored against. A
network could lower its score by copying part of that noise, and a network with more
input planes could, in principle, do this differently. To check, every test scan was
split into two independent halves (each count randomly sent to half A or half B). The
network saw half A and was scored against the scatter of half B, whose noise it cannot
know (Appendix A.4).

![Noise copy check](results/fig08_noise_copy_check.png)

*Figure 8. Solid bars: scored against the same noisy scatter that the input contains.
Hatched bars: scored against an independent half.*

| Shape error | baseline | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|---|---|
| Same noise | 28.9 % | 20.8 % | 18.6 % | 20.4 % | 19.1 % | 18.8 % |
| Independent half | 29.1 % | 23.1 % | 21.1 % | 22.3 % | 20.7 % | **19.9 %** |

Every network loses 1–3 points with independent noise. Part of this is from the halved
input (half the counts), but it is also consistent with a little noise copying, as seen
in Figure 5. The order does not change much: k = 3, 7 and 9 still beat k = 1 (by 2.0, 2.4
and 3.2 points, on 7, 9 and 7 of 10 scans), and k = 5 is still close to k = 1. With
independent noise, k = 9 comes out narrowly best. **Noise copying does not explain the
results.**

### 6.6 In the images

![Reconstructed slices](results/fig09_recon_slices.png)

*Figure 9. One slice of test scan run_01691. Top: without scatter correction, with the
k = 1 and k = 7 networks, and with the true scatter (oracle). Bottom: difference from the
oracle image (red = too bright, blue = too dark). Without correction the whole object is
too bright, most of all in its centre. Both networks remove most of this.*

![Image metrics](results/fig10_recon_metrics.png)

*Figure 10. Bias and RMS difference from the oracle image, for all 10 test scans (bars:
mean ± SD; dots: individual scans).*

| | none | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|---|---|
| Bias, mean ± SD | +16.5 ± 7.4 % | −3.5 ± 7.4 % | −5.8 ± 3.9 % | −3.2 ± 7.1 % | **−1.1** ± 5.8 % | −4.0 ± 4.9 % |
| Size of bias, mean | 16.5 % | 5.9 % | 6.0 % | 5.4 % | **4.2 %** | 5.0 % |
| RMS difference, mean ± SD | 16.8 ± 7.8 % | 7.6 ± 2.9 % | 8.1 ± 1.8 % | 7.2 ± 2.7 % | **6.3** ± 2.1 % | 6.9 ± 2.1 % |

Without scatter correction, every image is too bright, by 6 % to 29 % depending on how
much scatter the scan has. On average, any network correction cuts the error by more
than half.
Between networks the differences are small: k = 7 is best, with an RMS difference 1.3
points lower than k = 1, but it wins on only 6 of the 10 scans.

The sign of each network's image bias follows its level error from Section 6.3. Where a
network predicts too much scatter, it subtracts too much, and the image comes out too
dark. The weakest scan, run_00043, is 12 % to 20 % too dark with every network, even
though it is only 6 % too bright without any correction. **For that scan, no correction
would have been better than the network correction.**

*These image numbers come from the prototype's reconstruction code, which leaves out some
physics (Section 8.2). They are good for ranking the methods against each other, but not
as exact values.*

### 6.7 Side check: the standard physics method (SSS)

Single scatter simulation is what clinical scanners use (Section 3). The prototype
contains a version of it. It is slow here (4 to 17 minutes per scan, depending on what
else the machine was doing), so it was run on 3 test scans only: the first three in the
fixed test list, not picked by hand.

![SSS side check](results/fig11_sss_side_check.png)

*Figure 11. The networks against SSS on 3 test scans. Bars: mean; dots: each scan.*

| 3 scans | baseline / none | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 | SSS |
|---|---|---|---|---|---|---|---|
| Shape error | 26.3 % | 18.1 % | 14.5 % | 17.8 % | 15.8 % | 16.4 % | **13.7 %** |
| Plane-total error | 15.5 % | 22.7 % | 24.9 % | 20.1 % | 20.0 % | 25.0 % | **13.5 %** |
| Image bias | +18.2 % | +0.4 % | −3.8 % | +0.2 % | +1.5 % | −3.1 % | −1.4 % |
| Image RMS difference | 19.2 % | 5.9 % | 7.0 % | 5.9 % | 5.8 % | 6.6 % | **3.7 %** |

SSS has the lowest error on every measure except the mean image bias. There, some networks
average near zero only because a too-bright scan and a too-dark scan cancel; scan by scan,
SSS's bias is smaller (between −0.8 % and −2.3 %). Two things favour SSS here:

- **It gets the level right.** SSS fits its overall scale to the measured counts just
  outside the object, where only scatter can be. Its total came within 4 % of the truth
  on all three scans. That is exactly where the networks are weakest (Section 6.3).
- **These are clean, full-count scans**, which suits SSS.

With only 3 scans this is an indication, not a measurement. It does not include the
weakest scans, where the networks do worst.

### 6.8 How solid is the ranking?

Training a network involves chance: random starting weights and a random order of
training examples. To measure how much that alone moves the score, k = 1 and k = 5 were
trained a second time with a different random seed (all other settings
unchanged). The same table also shows the other checks.

| Shape error, change vs k = 1 (scans where better) | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|
| Main result (best epoch, same noise) | −2.3 (7/10) | −0.4 (5/10) | −1.7 (9/10) | −2.0 (8/10) |
| Independent noise (Section 6.5) | −2.0 (7/10) | −0.8 (6/10) | −2.4 (9/10) | −3.2 (7/10) |
| Last epoch (15) instead of best epoch | +0.6 (4/10) | −0.2 (8/10) | −1.8 (6/10) | −2.5 (10/10) |
| Against the average of both k = 1 trainings | −2.1 (7/10) | −0.5 (4/10)* | −1.5 (8/10) | −1.8 (8/10) |

\* k = 5 here also uses the average of its two trainings.

**Training luck is small.** The second training of k = 1 scored 20.4 % against 20.8 % for
the first; for k = 5, 19.9 % against 20.4 %. On single scans the two trainings usually
agree within 1 point. So the gain of about 2 points for k = 7 and 9 is several times
larger than training luck, and it survives every check. The level problem of Section 6.3
also repeats almost exactly: the second k = 1 network gets each scan's total wrong by
nearly the same factor as the first (for example 2.78 against 2.68 on the weakest scan).
It is a property of the method, not of one training.

**k = 3 is less solid.** It is best in the main result but falls behind k = 1 when the
last epoch is used instead of the best one. Its good score depends partly on which epoch
was kept.

**k = 5 really is no better than k = 1**, with both trainings. Nothing in the method
explains this. It may be chance in a more subtle way (both k = 5 trainings share the
same training scans and settings), or something specific to this window size that this
study did not find.

**The last epoch is worse for every k** (by 1–4 points), which confirms that 15 epochs
with a constant learning rate do not settle (Figure 1). The ordering at the last epoch is
k = 9 < 7 < 5 < 1 < 3.

---

## 7. Discussion

**Does a wider window help?** Slightly. Going from 1 plane to 7 or 9 lowers the shape
error by about 2 points out of 20, consistently across scans, scoring methods and
trainings. k = 3 can do as well but less reliably, and k = 5 does not. With 10 test
scans, no difference between 7 and 9 can be measured, and there is no sign that the gain
keeps growing with k. Scatter
changes slowly along the scanner, so the nearest neighbours carry most of the useful
extra information, and more distant planes add little. In very oblique planes, a large
window is mostly filled with copies, which explains why large k does a little worse
there.

**Why is the gain so small?** The network already sees a whole plane of 160 × 192 bins,
and scatter is smooth inside it. Within one plane there is already a lot of information
about the local scatter level. Neighbouring planes give more counts from nearly the same
place, which helps against noise, but the remaining errors are mostly not noise. They are
errors in the level (Section 6.3) and in telling scatter apart from the object's true
signal (Figure 5). Neither is a problem that more neighbouring planes can solve.

**What matters more than k?** The overall level. Each network predicts a typical scatter
fraction instead of the scan's own, and this error is larger than any difference between
k. It moves straight into the image as a bias of several percent. Two likely causes are
the per-window normalisation, which removes absolute brightness, and the training loss,
which treats every plane separately and never checks the scan's total. A simple fix, as
SSS does, would be to rescale each predicted scan so that it matches the measured counts
outside the object.

**What to recommend for the prototype.** Use k = 7 or 9. They are the most consistent
choice, and they cost little extra: the network has the same size, and training took
about 3 hours instead of 2. Put the real effort into the level problem rather than into
the window.

---

---

## 8. Limitations

### 8.1 The simulation is an idealised scanner

All training and test data come from MCGPU-PET, which simulates an idealised scanner:

- **Ideal detectors.** A photon counts as detected where its straight path meets an
  ideal detector cylinder. There is no crystal material, no depth of interaction, no
  dead time and no gaps between detectors.
- **Simplified energy blur.** The energy blur is a Gaussian whose width is a fixed
  fraction of the photon's energy, σ = (0.15 / 2.35) × E. A real detector's blur grows
  more like √E, so at lower energies the simulation blurs too little. This may slightly
  change how much scatter passes the energy window.
- **No positron range.** The distance a positron travels before it annihilates is not
  simulated. Photon acollinearity (the two photons are not exactly opposite) is.
- **"Scatter" means all scatter.** The target is the simulator's scatter sinogram, which
  counts every coincidence where either photon interacted: single Compton, Rayleigh,
  multiple scatter, and pairs where both photons scattered. The network therefore learns
  *total* scatter, not only single scatter (which is what SSS models).
- **Clean, uniform inputs.** The inputs are full-count simulated scans, far cleaner than a
  real low-dose scan, and the energy window and resolution are the same in every scan.

A network trained this way is untested on real data or on other scanner settings. All
of these points are the same for every k, so **they limit how far the result carries to a
real scanner, but they do not bias the comparison between k values**.

### 8.2 Limits of this study

- **Ten test scans, few trainings per k.** Differences of 1–2 points between k are at the
  edge of what 10 scans can resolve. Only k = 1 and k = 5 were trained a second time
  (Section 6.8); for k = 3, 7 and 9 the training-to-training spread is assumed to be
  similar.
- **Short training, no learning-rate schedule.** 15 epochs with a constant learning rate.
  The validation error was still jumping from epoch to epoch (Figure 1). Longer training
  with a decaying learning rate could change the numbers, though it would likely affect
  all k alike.
- **Small, simple phantoms.** The test objects are a few geometric shapes in a scanner
  80 mm wide, with 11–25 % scatter. Human-sized patients scatter more and have more
  complicated shapes. The value of context could be different there.
- **The image numbers use the prototype's reconstruction.** The newer, rewritten
  codebase documents three ways in which the prototype's projector differs from the
  simulated scanner: it leaves out the geometric sensitivity of each line of response
  (the solid-angle factor, which falls off as cos⁴ of the line's tilt), the projection
  library it uses has a known transpose error at 45°, and the attenuation of merged
  mirror planes is approximated. All seven reconstructions of a scan share these errors,
  so the comparison between them is fair, but the absolute bias values are not exact.
- **The SSS check is small.** 3 scans, the prototype's own SSS implementation (single
  scatter only), and a scale fitted outside the object. The networks are trained on total
  scatter (Section 8.1), so SSS is being judged against a target that includes multiple
  scatter it does not model.
- **Bugs and shortcuts found in the prototype and left in place**, because fixing them
  would have meant retraining:
  - the last radial bin of every prediction holds a false value (Appendix A.2);
  - the training input contains the noise of the target (Section 6.5 checks the impact);
  - the brightness floor affects nearly empty planes (Section 6.3).

---

## 9. Possible next steps

1. **Fix the level.** Rescale each predicted scan to match the measured counts outside the
   object (as SSS does), or add a loss term on the plane or scan totals. Section 6.3
   suggests that this would gain more than any choice of k.
2. **Train with independent halves** (`split: True`), so that the network cannot learn to
   copy noise, and check whether the grainy texture in Figure 5 goes away.
3. **Fix the last-column bug** (one line, Appendix A.2), and retrain.
4. **More seeds and more test scans** if the window question needs a firmer answer. With
   the present spread, telling apart differences of 1 point would need several times more
   test scans.
5. **A full 3D network**, or one with a much longer schedule, would answer whether the
   2.5D design is the limit.
6. **Test on more realistic data**: larger phantoms, lower counts, and eventually a real
   scanner (Section 8.1).

---

## Appendix A. Technical details

This appendix is for readers who want the exact method. The main text does not depend on
it.

### A.1 Data representation

**Mirror merge.** MCGPU-PET stores ring pair (a, b) and (b, a) as two planes. Both hold
the same physical lines of response, and the simulator assigns events to them 50/50. The
sum of two Poisson counts with the same mean is again Poisson, so adding the two planes
loses no information. 5,625 ordered planes become M = 2,850 merged planes (75 direct
planes with a = b, and 2,775 oblique pairs).

**Coordinates.** Each merged plane is labelled by its ring difference d = |a − b| and
its axial position s = a + b. Planes with the same d form a **segment**, an axial stack
sorted by s. Segment d holds 75 − d planes: 75 for d = 0, 1 for d = 74.

**Windows.** The sample for plane j of segment d is the stack of planes j − h … j + h of
the same segment, with h = (k − 1)/2. Near the ends of a segment the missing neighbours
are replaced by copies of the end plane (replicate padding). Short segments therefore get
little real context from a large k:

| k | planes whose window contains copies | window slots that are copies |
|---|---|---|
| 1 | 0 % | 0 % |
| 3 | 5.2 % | 1.8 % |
| 5 | 10.3 % | 3.1 % |
| 7 | 15.3 % | 4.5 % |
| 9 | 20.1 % | 5.8 % |

### A.2 Network

A 3-level 2D U-Net (`UNet2p5D`):

- **Input:** k + 1 channels of 160 × 192: the k window planes, plus one constant channel
  holding d / 74 so the network knows how oblique the plane is. The radial axis (193
  bins) is cropped to 192 so it halves cleanly three times.
- **Encoder:** three blocks of (3×3 conv → BatchNorm → ReLU) × 2, with 32, 64 and 128
  channels, each followed by 2×2 max-pooling; a 256-channel bottleneck block.
- **Decoder:** three 2×2 transposed convolutions, each concatenated with the matching
  encoder output (skip connection) and followed by the same double-conv block.
- **Output:** a 1×1 convolution to one channel, then **softplus**, log(1 + eᶻ), which
  keeps the predicted scatter non-negative.
- **Size:** 1,928,129 weights for k = 1, up to 1,930,433 for k = 9. Only the first layer
  grows with k (by 288 weights per extra plane), so all five networks have essentially the
  same capacity.

**Last-column bug.** The network works on 192 radial bins, and its output is padded back
to 193. The padding adds a column of zeros to the raw output **before** softplus, so the
last bin becomes softplus(0) = ln 2 ≈ 0.69 in scaled units, multiplied by the window's
brightness s. It is the same for every k. In the test scans, this bin holds 1.6–2.0 % of
all predicted scatter, against 0.012 % of the true scatter. The shape error excludes this
bin (Appendix A.5). It is included in the plane totals and in the images. In one check
on one scan, removing it changed the plane-total error by about 1.5 points. The fix is to
pad after softplus, or to pad with zeros the output itself.

### A.3 Normalisation

Total counts differ by more than a factor of 100 between scans. Each window is divided by
a scale

> s = max( mean of the window, 0.05 )

and the label (true scatter of the centre plane) is divided by the same s. The network
predicts in these scaled units, and the prediction is multiplied by s afterwards. This
makes the network insensitive to overall brightness.

Two consequences:

1. The training loss is the MSE in scaled units, (prediction − label)² / s². Planes with
   few counts (small s) therefore weigh more per count than bright planes.
2. For nearly empty planes, the floor 0.05 replaces the real mean. In an earlier trial,
   dividing by the raw mean (plus a tiny ε) made such planes explode and the validation
   loss swung between 1 and 774. The floor fixed that. In this study `predict.py` was
   changed to use the same floor as training (it used mean + 10⁻⁶ before).

### A.4 Training

| Setting | Value |
|---|---|
| Loss | MSE in scaled units |
| Optimiser | Adam, learning rate 10⁻³, no schedule |
| Batch | 16 planes, all from the same scan (BatchNorm statistics are per scan) |
| Epochs | 15 (one epoch = all 142,500 training planes) |
| Checkpoint kept | the epoch with the lowest validation loss |
| Seed | 0 for weight initialisation and sample order, identical for every k |
| Hardware | one NVIDIA TITAN RTX; about 10 minutes per epoch |

The validation loss is in scaled units, and the scale depends on k (it is the mean of a
k-plane window). It is good for choosing the epoch within one k, but **not for comparing
k values**. Only the test metrics in Section 6 compare k.

**Label–input dependence.** Training used `split: False`: the input (prompts = trues +
scatter) contains the very scatter counts that form the label. A network could therefore
lower its error by passing part of the centre plane's random noise straight through, and
an evaluation against the same scatter realisation would reward that. The alternative
(`split: True`) builds the input and the label from independent halves of the counts
(Poisson thinning; the Noise2Noise idea). To check whether noise copying distorts the k
comparison, every test scan was also scored with independent halves:

- each bin's trues t and scatter s are split by binomial thinning with p = ½:
  t = t_A + t_B, s = s_A + s_B;
- input = t_A + s_A; target = s_B.

s_B has the same expected value as s_A but noise independent of the input, so copying
cannot help. The price is an input with half the counts. That is still inside the range
of the training scans, which differ in total counts by more than a factor of 100.

### A.5 Metrics

Let Y be the true scatter and S the prediction, both in merged planes sorted by (d, s).
**Aggregation** sums blocks of 8 planes × 8 angles × 8 radial bins (the last radial bin
is dropped so 193 → 192 divides by 8), giving Yₐ and Sₐ.

- Scale: c = Σ Sₐ Yₐ / Σ Sₐ² (least squares)
- Shape error: E = ‖c Sₐ − Yₐ‖ / ‖Yₐ‖
- Poisson floor: F = √( Σ Yₐ / Σ Yₐ² ). If the prediction were the exact mean m, then
  E[‖m − Yₐ‖²] = Σ m ≈ Σ Yₐ, which gives F. Every test scan has a floor well below its
  error at this block size.
- Noise-debiased error (check only): √( max(Σ(cSₐ − Yₐ)² − ΣYₐ, 0) / (ΣYₐ² − ΣYₐ) )
- Plane-total error: with Pₚ = Σ over angles and radial bins of plane p,
  E_axial = ‖P(S) − P(Y)‖ / ‖P(Y)‖, with no scale fit.
- By ring difference: the same shape error inside groups of segments (d = 0–9, 10–19,
  …, 50–74), using each scan's global c.
- Sensitivity: blocks of 16 × 16 × 16; last epoch instead of best epoch; same-realisation
  vs independent-half targets.

**Image domain.** Each test scan's prompts were reconstructed with 23 MLEM iterations,
attenuation correction from the simulation's own material map (μ/ρ at 511 keV: air
0.087, water 0.096, adipose 0.094, spongiosa 0.093 cm²/g), and a sensitivity floor of
7 %. The reconstruction runs seven times, changing only the additive scatter term: none,
each k, and the oracle (the true scatter sinogram). Inside the object (all non-air voxels
of the phantom):

- bias = (mean(x) − mean(x_oracle)) / mean(x_oracle)
- relative RMS = ‖x − x_oracle‖ / ‖x_oracle‖

No scale matching is applied. Scale matching would hide exactly the smooth, global bias
that a scatter error causes.

**SSS side check.** The prototype's single scatter simulation (one Compton bounce per
photon, Klein–Nishina cross-section) was run on an activity image from 10 MLEM iterations
without scatter correction, with the attenuation map from the phantom, sampling every 8th
detector, 15 ring samples and every 4th scatter point. Its overall scale was fitted to the
measured prompts in the sinogram tails (bins whose lines miss the object). On the 3 scans
this scale was within 4 % of the scale that would match the true scatter total exactly.
The SSS estimate was scored exactly like a network (sinogram and image).

**Statistics.** All k are scored on the same 10 test scans, so differences are reported
**paired** (k versus k = 1, scan by scan), with the number of scans where k wins. With one
training seed per k, a difference smaller than the seed-to-seed spread (k = 1 and k = 5
trained twice) counts as no measurable difference.

### A.6 Changes from the prototype's defaults

- `predict.py` uses the training scale floor (Section A.3).
- The model's weights are seeded; the prototype's training loop did not seed them.
- Merged sinograms are cached once per scan, which makes data loading about 50 times
  faster. The values are identical.
- The trial1 split and settings were reused (MSE, `split: False`, base 32, learning rate
  10⁻³, batch 16).
