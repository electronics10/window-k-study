# Does a scatter-predicting neural network do better when it sees more neighbouring slices?

*A window-size study on a PET scatter-correction prototype.*

*A Traditional Chinese translation is in [`REPORT.zh-TW.md`](REPORT.zh-TW.md).*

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
2. **More neighbours help slightly, and only the widest window clearly.** Every network
   was trained twice. Averaged over both trainings, the shape error falls from 20.6 %
   (k = 1) to 19.1 % (k = 9), and k = 9 beats k = 1 in both trainings and in every check.
   k = 7 is a little better than k = 1 on average, but not in every training. k = 3
   looked best after the first training, but its second training was worse than k = 1:
   that was luck. k = 5 is no better than k = 1. Training the same network twice moved
   its score by 0.4 to 2.8 points, about as much as changing k. Scans differ far more
   from each other (± 10 points) than the k values do.
3. **The bigger problem is the *amount* of scatter, not its shape.** Every network
   predicts roughly the same scatter fraction, 13–24 %, whatever the scan really has
   (11–25 %). Scans with little scatter get too much, scans with a lot get too little,
   and the weakest scan gets 1.7 to 2.7 times too much. Changing k does not fix this.
4. **In the reconstructed images, any network correction removes most of the error.**
   Without scatter correction the activity is 16.5 % too high on average. With a network
   correction the bias is between −1 % and −7 %, and the RMS difference from the ideal
   image falls from 17 % to 6–8 %. k = 7 gives the lowest RMS difference in both
   trainings (6.3 % and 6.7 %, against 7.5 % and 7.6 % for k = 1), a small gain compared
   with the scan-to-scan spread.
5. **Side check against the standard physics method (single scatter simulation, SSS), on
   all 10 test scans:** SSS beat every network on every measure, on 8 or 9 of the 10
   scans. Its shape error was 12 % (networks 19–21 %) and its image RMS difference 3.6 %
   (networks 6.3–8.1 %). Its main advantage is that it gets the *amount* of scatter right.
6. **The ranking is not an artefact of noise.** Scoring against independent noise (to rule
   out a network that simply copies noise) raises every error by 1–3 points but keeps the
   same picture.

**Why the networks go wrong (Section 7).** How much a scan scatters is set mostly by
how thick the object is (correlation 0.91 over all 70 scans), and that is visible in the
data. Yet the networks follow only 20–40 % of the real differences between scans and
otherwise guess close to the training average. Three features of the training setup
explain this: the level is learned from only 50 different objects, each input is divided
by its own brightness, and every training batch comes from a single scan. The error sits
inside the object, so matching the measured edges afterwards, as SSS does, cannot repair
it. Separately, the networks copy part of the input's random noise into their output.
That is the mathematically best answer to the question the training asked, and training
against independent noise would remove it.

**Take-home message.** The window size is a minor design choice for this network. A
window of 7 to 9 planes is the best choice: 9 gives the most consistent sinogram
estimate, 7 the best images, in both trainings. The real room for improvement is
in the training setup: what the network is asked to predict, what it can see, and how
many different objects it learns from (Section 10 lists concrete fixes).

Main figures: Figure 2 (error vs k), Figure 4 (the level problem), Figure 9 (images),
Figure 12 (training luck), Figure F and Figures 13–17 (why it happens).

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
Later, all five were trained a second time from a different random starting point, to
see how much of the result is luck (Section 6.8).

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

*Figure 1. Training 1 of each network (the second trainings of Section 6.8 look alike).
Left: training error. Right: validation error; the star marks the epoch kept for each k.
Larger k gives a lower number here, but these numbers cannot be compared across k,
because the error is measured in units that depend on k (Appendix A.4). Only the test
scores in Section 6 compare k fairly.*

Two things are visible. First, the validation error jumps around from epoch to epoch,
because the learning rate is never reduced. Second, all five networks spike at the same
epoch (14). They all saw the training samples in the same order, so this is a property of
the training run, not of k. The second trainings (Section 6.8) used a different order, and
they all spike together at a different epoch (13). Keeping the best epoch avoids the spikes.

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
| *Shape error, average of two trainings (Section 6.8)* | | *20.6 %* | *20.0 %* | *20.2 %* | *19.7 %* | ***19.1 %*** |
| Shape error, median | 26.8 % | 17.6 % | **15.8 %** | 18.0 % | 16.0 % | 16.5 % |
| Change vs k = 1 (paired, mean) | | | −2.3 points | −0.4 | −1.7 | −2.0 |
| Scans where it beats k = 1 | | | 7 of 10 | 5 of 10 | 9 of 10 | 8 of 10 |
| Plane-total error, median | 19.5 % | 22.8 % | 27.3 % | 19.8 % | **18.6 %** | 21.6 % |
| Scale c, mean (1 = right amount) | 0.84 | 0.92 | 0.80 | 0.92 | **1.01** | 0.87 |

All rows except the second are the first training of each network. The noise floor (the
shape error a perfect estimate would still show) is 3.3 %. Every network is far above
it, so the scores measure real errors, not counting noise.

![Error vs k](results/fig02_error_vs_k.png)

*Figure 2. Left: shape error. Right: plane-total error. Each grey line is one test scan;
black is the mean ± SD. The dashed blue line is the noise floor. One scan (run_00043, the
weakest) is off the scale; it is discussed in Section 6.3.*

**How to read this.** In the first training, going from k = 1 to k = 3, 7 or 9 lowers
the shape error by about 2 points, and most scans agree (grey lines in Figure 2 mostly
slope down from k = 1). k = 5 is barely better than k = 1, although nothing in the method
treats k = 5 differently.

**But one training is not enough.** When every network was trained a second time
(Section 6.8), k = 3's lead disappeared and k = 7's shrank. The second row of the table
is the fairer summary: averaged over both trainings, the error falls weakly but steadily
with k, from 20.6 % to 19.1 %, and only k = 9 is clearly ahead of k = 1. The gain from a
wider window is real but small: about 1.5 points out of 20.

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
(97 million) 1.2 to 1.5 times. The brightness floor of the normalisation (Appendix A.3)
is not the main cause: the planes it affects hold at most 7 % of the scatter, even in
run_00043. Section 7 looks for the real causes.

This pattern is the same for all five k. **The window size does not fix the level
problem, and the level problem is larger than the differences between k.** Section 7
explains where it comes from.

### 6.4 What the predictions look like

![One sinogram plane](results/fig05_sinogram_plane.png)

*Figure 5. One plane of one test scan. Top: the network's input, the true scatter (one
noisy random sample), and the true scatter blurred to show its smooth pattern. Bottom: the
five networks' predictions on the same colour scale.*

All five networks find the broad scatter pattern. Three faults are visible:

- **The predictions are grainy.** The true expected scatter is smooth, but the predictions
  carry pixel-level noise from the input. The network passes some of the input's random
  noise through to its output (Section 7.4 explains why).
- **They echo the object.** The dark curved band on the right of each prediction follows
  the outline of the object in the input. The true scatter has no such band. The network
  partly confuses the strong true signal with scatter (Section 7.3).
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
| RMS difference, mean ± SD | 16.8 ± 7.8 % | 7.5 ± 2.9 % | 8.1 ± 1.8 % | 7.2 ± 2.7 % | **6.3** ± 2.1 % | 6.9 ± 2.1 % |
| *Training 2:* bias, mean | | −3.7 % | −6.9 % | −3.6 % | −3.6 % | −4.1 % |
| *Training 2:* RMS difference, mean | | 7.6 % | 8.2 % | 7.3 % | **6.7 %** | 6.9 % |

The upper three rows are the first training, the last two the second.

Without scatter correction, every image is too bright, by 6 % to 29 % depending on how
much scatter the scan has. On average, any network correction cuts the error by more
than half.

Between networks the differences are small. k = 7 has the lowest RMS difference in both
trainings (6.3 % and 6.7 %), about 1 point lower than k = 1, and better than k = 1 on 6
and 8 of the 10 scans. The two trainings agree closely on the images, with one
exception: k = 7's mean bias is −1.1 % in the first training but −3.6 % in the second.
Its near-zero bias in the first training was partly luck, the same luck that gave it the
best level in Section 6.8.

The sign of each network's image bias follows its level error from Section 6.3. Where a
network predicts too much scatter, it subtracts too much, and the image comes out too
dark. The weakest scan, run_00043, is 12 % to 21 % too dark with every network (both
trainings), even though it is only 6 % too bright without any correction. **For that scan, no correction
would have been better than the network correction.**

*These image numbers come from the prototype's reconstruction code, which leaves out some
physics (Section 9.2). They are good for ranking the methods against each other, but not
as exact values.*

### 6.7 Side check: the standard physics method (SSS)

Single scatter simulation is what clinical scanners use (Section 3). The prototype
contains a version of it. It is slower than a network (about 3 minutes per scan, 17 for
the first one while the machine was busy with other work), but it was run on all 10 test
scans and scored exactly like the networks.

![SSS side check](results/fig11_sss_side_check.png)

*Figure 11. The networks against SSS on all 10 test scans. Bars: mean; dots: each scan.*

| 10 scans | baseline / none | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 | SSS |
|---|---|---|---|---|---|---|---|
| Shape error | 28.9 % | 20.8 % | 18.6 % | 20.4 % | 19.1 % | 18.8 % | **12.2 %** |
| Plane-total error | 22.3 % | 38.0 % | 35.0 % | 33.3 % | 26.2 % | 30.2 % | **11.7 %** |
| Image bias, mean | +16.5 % | −3.5 % | −5.8 % | −3.2 % | −1.1 % | −4.0 % | −1.8 % |
| Image bias, range over scans | +5.9 to +29.2 % | −20.4 to +6.2 % | −12.3 to +0.9 % | −19.9 to +6.0 % | −14.1 to +6.8 % | −13.4 to +5.3 % | **−4.7 to −0.7 %** |
| Image RMS difference | 16.8 % | 7.5 % | 8.1 % | 7.2 % | 6.3 % | 6.9 % | **3.6 %** |
| Scans where SSS is better (shape / plane-total / image RMS) | | 9 / 9 / 8 | 8 / 8 / 10 | 9 / 8 / 8 | 8 / 8 / 9 | 8 / 8 / 8 | |

(The network columns are the first-training numbers from Sections 6.1 and 6.6; only
the SSS column is new.)

SSS has the lowest error on every measure. The only number where a network looks as good
is the *mean* image bias of k = 7 in its first training, and that is because too-bright
and too-dark scans cancel in the average (and partly luck, Section 6.6). Scan by scan, SSS's bias is always small: between −0.7 % and −4.7 %, while
every network has at least one scan off by 13 % or more.

Why SSS does so well here:

- **It gets the level right.** SSS fits its overall scale to the measured counts just
  outside the object, where only scatter can be. Its total scatter came within 5 % of the
  truth on 8 of the 10 scans, and within 10 % on all of them (range −5 % to +9 %). That is
  exactly where the networks are weakest (Section 6.3).
- **It has no trouble with the networks' hardest scan.** On run_00043, the low-scatter
  scan where every network predicts 1.7 to 2.7 times too much scatter, SSS's shape error is
  13 % (networks 44–51 %) and its image bias is −0.7 % (networks −13 % to −20 %). SSS
  computes the scatter of *this* object; it does not fall back on a training average.
- **These are clean, full-count simulated scans**, which suits SSS. It is also being
  scored against total scatter while it only models single scatter (Section 9.2).

Where SSS lost, it was mostly on one scan, run_02313. There its tail fit gave 9 % too
much scatter, and its image was the darkest of its ten (−4.7 %). SSS's image bias is
negative on every scan, so it consistently removes slightly too much; the reason was not
investigated.

The networks still have one practical advantage: speed. A network makes one pass through
the sinogram, while SSS here needs minutes per scan (network run time was not measured
separately in this study). But on accuracy, this prototype's networks are not yet better
than the physics method they are meant to replace or assist.
Section 10.1 suggests combining the two.

### 6.8 How solid is the ranking?

Training a network involves chance: random starting weights and a random order of
training examples. To measure how much that alone moves the score, **every network was
trained a second time** with a different random seed, all other settings unchanged
("training 2"). Both trainings were scored on the same 10 test scans.

![Two trainings](results/fig12_two_trainings.png)

*Figure 12. Left: shape error of each training (circle: training 1, square: training 2)
and their average (black line). Middle: change compared with k = 1 (the average of its
two trainings); below zero is better. Error bars: ± 1 standard error over the 10 scans;
labels: number of scans where k beats k = 1. Right: predicted ÷ true total scatter on
every test scan, training 1 against training 2. Points on the dashed line mean both
trainings made exactly the same level error.*

| Shape error | k = 1 | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|---|
| Training 1 | 20.8 % | 18.6 % | 20.4 % | 19.1 % | 18.8 % |
| Training 2 | 20.4 % | 21.4 % | 19.9 % | 20.3 % | 19.3 % |
| Difference between the trainings | 0.4 | **2.8** | 0.5 | 1.2 | 0.5 |
| Same scan, typical difference between trainings (median) | 0.7 | 1.8 | 0.6 | 2.0 | 1.2 |
| Same scan, largest difference between trainings | 2.4 | **10.2** | 2.5 | 3.3 | 6.7 |

| Change vs k = 1, in points (scans where better) | k = 3 | k = 5 | k = 7 | k = 9 |
|---|---|---|---|---|
| Training 1 vs training 1 of k = 1 (the main result, Section 6.1) | −2.3 (7/10) | −0.4 (5/10) | −1.7 (9/10) | −2.0 (8/10) |
| Training 2 vs training 2 of k = 1 | +1.0 (5/10) | −0.5 (5/10) | −0.1 (5/10) | −1.1 (7/10) |
| **Average of both trainings vs average of both k = 1** | −0.6 (7/10) | −0.4 (4/10) | −0.9 (8/10) | **−1.6 (8/10)** |
| Independent noise (Section 6.5), training 1 | −2.0 (7/10) | −0.8 (6/10) | −2.4 (9/10) | −3.2 (7/10) |
| Last epoch (15) instead of best epoch, training 1 | +0.6 (4/10) | −0.2 (8/10) | −1.8 (6/10) | −2.5 (10/10) |
| *Image RMS difference, average of both trainings vs k = 1* | +0.6 (3/10) | −0.3 (7/10) | **−1.1 (8/10)** | −0.7 (7/10) |

The independent-noise and last-epoch rows exist for training 1 only. The last row is
the image (Section 6.6), not the sinogram shape. There, k = 7 is slightly ahead of k = 9,
the reverse of the sinogram order. Both are better than k = 1 in both trainings.

**Training luck is not always small.** For k = 1, 5 and 9 the two trainings agree
within about half a point on average. For k = 7 they differ by 1.2 points, and for k = 3 by
2.8 points, which is larger than any difference between window sizes. k = 3's second
training lost 10 points on one scan (run_00138). So a single training can easily
move a network by 1–3 points, and the first round of this study, with one training per
k, partly measured luck.

**What survives.** Only **k = 9** is better than k = 1 in both trainings and in every
check: about 1.6 points on average (8 of 10 scans), which is about 2 standard errors from
zero. **k = 7** is better on average too (0.9 points, 8 of 10 scans), but its second
training is barely different from k = 1, so its gain is not certain. **k = 3's** apparent
lead came from a lucky training: its second training is *worse* than k = 1. **k = 5** is no
better than k = 1 in either training. Averaged over both trainings, the shape error goes
20.6, 20.0, 20.2, 19.7, 19.1 % for k = 1, 3, 5, 7, 9 (Figure 12, left), which looks like a
weak, steady gain with k, much weaker than the first round suggested.

**Why the luck is so large here.** The epoch to keep is chosen by the lowest validation
loss, and that loss jumps by up to a factor of 2 between epochs (Figure 1). The two
trainings of k = 9 reached almost the same best validation loss (0.0439 and 0.0438), and
so did those of k = 7 (0.0473 and 0.0478), yet their test scores differ. The validation
loss is not a precise guide to the shape error, so picking the "best" epoch adds noise.
A decaying learning rate (so that training settles) and a physical validation score
(Section 10.3) would both reduce this.

**The level problem is not luck.** In Figure 12 (right), almost every point sits on the
dashed line: both trainings get each scan's total wrong by nearly the same factor
(correlation 0.90 for k = 3, 0.99–1.00 for the others). On the weakest scan, the second
trainings predict 2.8, 2.6, 2.5, 2.3 and 2.0 times too much scatter for k = 1, 3, 5, 7
and 9 (the first: 2.7, 1.7, 2.5, 2.0 and 1.9). The level error is a property of the
method, not of one training. Note also that k = 7's first training had the best average
level (scale c = 1.01, Section 6.1); its second training has c = 0.89, like the others.
That part of k = 7's advantage was luck as well.

**The last epoch is worse for every k** (by 1–4 points, training 1), which confirms that
15 epochs with a constant learning rate do not settle (Figure 1).

---

## 7. What is going wrong, and why

Section 6 found three faults that matter more than the choice of k:

1. the predicted **amount** of scatter is pulled towards a typical value (Figure 4);
2. the predictions are **grainy** (Figure 5);
3. the errors carry straight into the **image** (Figures 9 and 10).

This section looks inside the networks to find out where each fault comes from. Every
fault below is the same for all five k, so none of them is caused by the window. The
diagnostic methods are in Appendix A.7.

Figure F summarises the answer before the evidence: how the prototype trains its network,
and the four places where the faults enter.

![Training and faults](results/figF_training_and_faults.png)

*Figure F. How the prototype trains (grey boxes, left to right; the orange path is the
"answer" it learns from), and where the faults enter (red notes). Sections 7.1–7.4 show
the evidence for each.*

### 7.1 What decides how much scatter a scan has

A photon has to travel through material before it can bounce. The thicker the object,
the more material the photons cross, and the more of them scatter. So the scatter
fraction should be set mainly by **how thick the object is**.

Figure 13 checks this on all 70 scans. The horizontal axis is the mass of the
object per centimetre of its length, which is a simple measure of how thick it is. The
scatter fraction follows it closely: the **correlation is 0.91** (1 would be a perfect
line). For comparison, the total mass alone gives 0.79, and the number of counts only
0.43. A bright scan does not scatter more; a thick one does.

![Scatter fraction and object thickness](results/fig13_scatter_fraction_physics.png)

*Figure 13. Scatter fraction against object thickness, for all 70 scans (grey: training
and validation; black circles: the true value for the 10 test scans; pink: what the k = 7
network predicts for them, with an arrow from truth to prediction).*

So the information is there: the thickness of the object can be read from the data,
because the band of true counts in the sinogram is as wide as the object (Figure B). A
network could in principle learn "thick object, more scatter".

### 7.2 The networks guess close to the average

The pink arrows in Figure 13 all point towards the dotted line, the **average scatter
fraction of the training scans (17.2 %)**. Test scans below it get too much scatter, scans
above it get too little. The slopes in Figure 4 show how much of the real difference
between scans the networks follow: **only 20–40 %**.

This is what a network trained with the mean squared error does when it is unsure.
Section 4.1 noted that the squared error is smallest for the *average* answer. When the
network cannot tell how much scatter a scan has, the safest guess, in the squared-error
sense, is the amount a typical training scan has. Like guessing someone's weight from a
blurry photo: when in doubt, guess close to average.

Why is the network unsure, when the thickness is visible in the data? Three likely
reasons, all built into the prototype's design:

- **Only 50 examples of the level.** The networks trained on 142,500 planes, which sounds
  like a lot. But the scatter fraction is a property of the whole object, and there were
  only 50 different objects. For learning the level, the network had 50 examples, not
  142,500. Learning a rule from 50 examples is hard, so the network hedges.
- **The normalisation hides the brightness.** Each input window is divided by its own
  average brightness (Appendix A.3). This makes training stable, but it also means the
  network never sees how bright the scan is, only its pattern. It has to work out the
  scatter fraction from the pattern alone.
- **Each training batch comes from one scan.** The network uses *batch normalisation*,
  which, during training, subtracts the average of every internal feature over the 16
  planes of a batch. In this prototype all 16 planes come from the same scan. Anything
  the same for the whole scan, such as "this object is thick", is therefore partly
  wiped out during training. This is a hypothesis: testing it needs a retraining with
  mixed batches (Section 10).

### 7.3 Where the extra scatter goes

Is the wrong amount spread everywhere, or in one place? Figure 14 splits each sinogram
into two parts: the bins whose lines **miss the object** (the "tails", where every count
is scatter) and the bins whose lines **pass through it**.

![Where the error is](results/fig14_where_the_error_is.png)

*Figure 14. Left and middle: predicted divided by true scatter, outside and inside the
object, for each test scan (sorted by scatter fraction, given under each scan name).
Right: the total before and after rescaling each prediction to match the measured tails.*

Two things stand out. **Inside the object, the error follows the scan's scatter
fraction almost perfectly**: too much for low-scatter scans, too little for high-scatter
ones (correlation between the inside ratio and the scatter fraction: −0.92 to −0.97,
depending on k, leaving out the weakest scan). **Outside the object the networks are also
off, by up to 40 %, but in no pattern**: that error has nothing to do with the scatter
fraction (correlations between −0.3 and +0.3). The regression towards the average happens
entirely inside the object, where the network has to separate scatter from the true
counts. Figure 15 shows what that looks like in one plane: for a scan with little
scatter the prediction is too high (red) across the object; for scans with a lot it is
too low (blue).

![Prediction minus truth](results/fig15_prediction_follows_trues.png)

*Figure 15. Prediction minus truth for the same plane in three test scans, and the
inside-object ratio for all 10 scans. The error sits inside the object and changes sign
at about the training average.*

This also explains why the **"level fix" did not work**. SSS gets its level right by
matching its estimate to the measured counts in the tails, and the same rescaling was
tried on the networks (Figure 14, right). The rescaling factors came out between 0.94 and
1.13 (median 1.02), the totals barely moved, and on average the level error got slightly
*worse* (for k = 7, from 21 % to 23 %; for k = 9, from 25 % to 30 %). The image bias did
not improve either. The reason is the observation above: the error in the tails says
nothing about the error inside. SSS can use the tails because its shape inside the
object comes from physics, so the tails and the inside are tied together. For the
networks, the inside is exactly what is wrong. In this small scanner the tails also hold
only 1–2 % of all scatter, so any fit to them is weak.

### 7.4 Why the predictions are grainy: the network copies the noise

Figure 16 removes the smooth part of each image and keeps only the fine, pixel-to-pixel
texture, which in counted data is almost all random noise.

![Noise leak](results/fig16_noise_leak.png)

*Figure 16. Left three panels: fine texture of the input, of the k = 7 prediction, and of
the true scatter, in a small patch. Right: how strongly the prediction's fine texture
matches each of them.*

The prediction's fine texture is a **faint copy of the input's noise**: the correlation
is 0.75–0.79 for every k. A perfect estimate of the expected scatter would have no fine
texture at all. Its strength is about 0.17–0.20 of the input's, which is close to the
scatter fraction.

This is not a bug in the network; it is the honest answer to the question it was asked.
In training, the "answer" (the simulated scatter counts) is part of the input (the
measured counts). Suppose a bin measured 10 counts, and about 20 % of counts are scatter.
How many of *these* 10 counts were scatter? The best guess is 20 % of 10 = 2. If the bin
had measured 14 counts by chance, the best guess would be 2.8. So the best answer to
"how much of this measurement is scatter" follows the random ups and downs of the
measurement. The network learned exactly that (Appendix A.7 has the maths).

What we actually want is the *expected* scatter, without the noise. The fix is to train
against an **independent** copy of the scatter (Section 6.5 and `split: True`), where
copying the input's noise cannot help. Section 6.5 showed that the copying costs 1–3
points of shape error. A wider window does not reduce it (Figure 16, right): with more
planes the network could average the noise away, but the training target rewards keeping
it.

### 7.5 From the sinogram to the image

Figure 17 (left) puts every network on every test scan on one plot: the error in the
predicted total scatter (horizontal) against the bias of the resulting image (vertical).

![Level error to image bias](results/fig17_level_to_image.png)

*Figure 17. Left: image bias against the error in total scatter, for every network on
every test scan, with SSS for comparison. Right: one line through the slice of Figure 9.*

They fall on one straight line (correlation −0.95). Every **1 % too much scatter makes
the image about 0.14 % too dark**. A simple estimate explains the size: scatter is
about 17 % of the counts, so subtracting 1 % more scatter removes about 0.2 % of the
counts that are left to form the image, and the image loses roughly that much
(Appendix A.7). SSS sits near the centre of the plot, where both errors are small.

So the image error is almost entirely the level error of Section 7.2. Fixing the level
would fix most of the image bias. Improving the shape (the thing that a wider window
helps with) moves the image much less.

The right panel shows what this looks like in one image. Without correction the whole
object is lifted. The network with k = 7 is closer, but still a little too high here,
because this scan has more scatter than average and the network predicted too little.

### 7.6 The weakest scan

One test scan, run_00043, is an outlier in every figure: the networks give it 1.7 to 2.8
times too much scatter (both trainings), and its image comes out 12–21 % too dark. It is the weakest scan
(0.8 MBq, 31 million counts against a median of about 790 million), and a small object.
The brightness floor in the normalisation affects planes holding only 7 % of its scatter,
so that is not the main reason. Only 5 of the 50 training scans had fewer than 100 million
counts, so the networks saw few examples like it. This study did not find a firm cause;
the lesson is to test weak scans separately and to train on more of them.

---

## 8. Discussion

**Does a wider window help?** Slightly. Averaged over two trainings each, the shape
error falls from 20.6 % at k = 1 to 19.1 % at k = 9, about 1.5 points out of 20. Only
k = 9 is ahead in both trainings and in every sinogram check. The smaller windows are
within training luck of k = 1 on the sinogram, and the first-round result that k = 3 was
as good as k = 9 did not repeat. In the images, k = 7 is slightly better than k = 9 (RMS
difference 6.5 % against 6.9 %, both trainings averaged; k = 1: 7.6 %).

Scatter changes slowly along the scanner, so each extra plane adds a little information
about the same smooth scatter, and the gain grows slowly rather than jumping. Whether it keeps growing beyond k = 9 was not tested. In very oblique planes, a
large window is mostly filled with copies, which explains why large k does a little
worse there.

**Why is the gain so small?** The network already sees a whole plane of 160 × 192 bins,
and scatter is smooth inside it. Within one plane there is already a lot of information
about the local scatter level. Neighbouring planes give more counts from nearly the same
place, which helps against noise, but the remaining errors are mostly not noise. They are
errors in the level (Section 6.3) and in telling scatter apart from the object's true
signal (Figure 5). Neither is a problem that more neighbouring planes can solve.

**What matters more than k?** The overall level. Each network predicts close to the
training average scatter fraction instead of the scan's own (Section 7.2), and this
error is larger than any difference between k. It moves straight into the image, at
about 0.14 % image bias per 1 % scatter error (Section 7.5). The error sits inside the
object, so it cannot be repaired afterwards by matching the tails, as SSS does
(Section 7.3). It has to be fixed in how the network is built and trained (Section 10).

**What the window question taught us.** The window is a knob for the *shape* of the
estimate, and the shape is already the better half of the job. The faults that matter,
the level and the copied noise, come from the training setup: what the network is asked
to predict, what it is allowed to see, and how many different objects it learns from.
Those are the places to look next.

**What to recommend for the prototype.** Use k = 7 or 9. k = 9 is the only window ahead of
k = 1 on the sinogram in both trainings, and k = 7 gives the best images in both
trainings. Both are a safe choice, and they cost little extra: the network has the same
size, and training took about 3 hours instead of 2. Put the real effort into the level problem rather than into
the window.

---

## 9. Limitations

### 9.1 The simulation is an idealised scanner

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

### 9.2 Limits of this study

- **Ten test scans, two trainings per k.** Differences of 1–2 points between k are at
  the edge of what 10 scans can resolve, and two trainings of the same network differed
  by 0.4 to 2.8 points (Section 6.8). With two trainings per k, the spread itself is only
  roughly known; three to five would pin it down. The extra checks (independent noise,
  last epoch, level fix, the noise and tail diagnostics of Section 7) use training 1
  only.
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
- **The SSS check uses one implementation.** All 10 test scans, but only the prototype's
  own SSS implementation (single scatter only, coarse sampling), with a scale fitted
  outside the object. A clinical SSS would differ in details. The networks are trained on
  total scatter (Section 9.1), so SSS is being judged against a target that includes
  multiple scatter it does not model.
- **Bugs and shortcuts found in the prototype and left in place**, because fixing them
  would have meant retraining:
  - the last radial bin of every prediction holds a false value (Appendix A.2);
  - the training input contains the noise of the target (Section 6.5 checks the impact);
  - the brightness floor affects nearly empty planes (Section 6.3).

---

## 10. Lessons for the next version

This study ran on a prototype that is being replaced. Most of what it found is about the
prototype's training setup, not about the window, and it applies to any network that
estimates scatter this way. The lessons are grouped by how much they matter here.

### 10.1 The three changes most likely to help

| What went wrong | Where it comes from | What to do instead |
|---|---|---|
| The amount of scatter is pulled towards the training average (Sections 6.3, 7.2) | The level is a property of the whole scan, and the network learns it from only 50 scans. The normalisation hides the scan's brightness, and single-scan batches with batch normalisation may wipe out scan-wide cues. | Give the network what decides the level: an extra input channel with the **attenuation sinogram** (how much material each line crosses), or a scan-level estimate of the scatter fraction. Mix scans within each batch, or use a normalisation layer that does not depend on the batch. Train on **many more, more varied scans**: for the level, the number of scans counts, not the number of planes. |
| The predictions copy the input's noise (Sections 6.5, 7.4) | The training target is the same noisy scatter that is inside the input (`split: False`), so copying a share of the noise is the best answer to the question asked. | Train against an **independent half** of the counts (`split: True`, the Noise2Noise idea). It costs half the counts per example, but the network then learns the expected scatter. |
| Errors inside the object cannot be repaired afterwards (Section 7.3) | The networks' error in the tails is unrelated to their error inside the object, so tail matching does nothing. | Anchor the estimate with physics: give the network an SSS estimate as an input, or let it predict only a **correction to SSS** (multiple scatter, shape details). SSS got the level within 10 % on every scan here. |

### 10.2 Bugs and pitfalls to avoid

- **Pad after the activation, not before.** The output was padded with zeros *before*
  softplus, which put a constant false value in the last radial bin (1.6–2.0 % of all
  predicted scatter; Appendix A.2). A one-line unit test ("an all-zero input gives zero at
  the edges") would have caught it.
- **Use one normalisation function for training and prediction.** The prototype's
  prediction code used a different brightness floor than training (fixed in this study,
  Appendix A.3).
- **Seed everything.** The prototype did not seed the model's starting weights, so runs
  could not be repeated exactly.
- **Watch the brightness floor on weak scans.** It replaced the real brightness in up to
  65 % of the planes of a weak scan. Those planes hold little scatter here, but a floor
  that depends on the scan, not a fixed number, would be safer.
- **Reconstruction physics.** The prototype's projector leaves out the étendue (solid
  angle) factor, the projection library has a 45° transpose error, and attenuation is
  approximated for merged planes (Section 9.2). The new codebase already documents
  these.

### 10.3 Training

- **Use a learning-rate schedule and train longer.** With a constant rate, the validation
  error jumped by up to a factor of 2 between epochs (Figure 1), and two trainings of the
  same network differed by up to 2.8 points on average and 10 points on one scan
  (Section 6.8). That is as large as the effect being measured.
- **Train each design at least twice.** With one training per k, this study first
  ranked k = 3 best; with two, k = 3 is no better than k = 1. Compare designs on the
  average of several trainings, or report the training-to-training spread with each.
- **Validate with a physical score, not the training loss.** The loss is measured in
  normalised units that change with the setup, so it cannot compare k values or other
  design choices. Use, for example, the aggregated shape error and the total-scatter
  ratio on the validation scans.

### 10.4 Evaluation

The scoring used here is worth keeping:

- never score bin by bin (most bins hold 0 or 1 count); add up blocks first and report
  the noise floor next to every error;
- score the **level separately from the shape** (the total ratio per scan, and a plot like
  Figure 13), because a shape score that rescales first hides the largest error;
- compare designs **scan by scan** (paired), and train each design at least twice;
- check against an **independent half** of the counts, to expose noise copying;
- judge **images without rescaling**, and look at weak scans separately.

### 10.5 Open questions worth a quick test

1. Does mixing scans in each batch (or replacing batch normalisation) by itself reduce the
   level problem? This is one retraining, and it would confirm or rule out the third
   reason in Section 7.2.
2. How much does `split: True` remove the grainy texture, and what does it cost in shape
   error?
3. Does an attenuation-sinogram input channel let the network follow the scatter fraction
   (slope close to 1 in Figure 13)?
4. Is a full 3D network or a longer training any better, once the above are fixed?
5. How does the result carry over to larger phantoms and to a real scanner (Section 9.1)?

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
| Seed | 0 (training 1) and 1 (training 2) for weight initialisation and sample order, the same for every k |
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
measured prompts in the sinogram tails (bins whose lines miss the object). On the 10
test scans the resulting total scatter was 0.953 to 1.094 times the true total (within
5 % on 8 scans). Run time was 2.6 to 4.4 minutes per scan, and 16.7 minutes for the first
scan, which ran while the GPU was shared with other jobs. The SSS estimate was scored
exactly like a network (sinogram and image).

**Statistics.** All k are scored on the same 10 test scans, so differences are reported
**paired** (k versus k = 1, scan by scan), with the number of scans where k wins. Every k
was trained twice (seeds 0 and 1). The standard error of a paired mean is the SD of the
10 paired differences divided by √10. A gain counts as solid only if it appears in both
trainings and is larger than the difference between the two trainings of the same k.

### A.6 Changes from the prototype's defaults

- `predict.py` uses the training scale floor (Section A.3).
- The model's weights are seeded; the prototype's training loop did not seed them.
- Merged sinograms are cached once per scan, which makes data loading about 50 times
  faster. The values are identical.
- The trial1 split and settings were reused (MSE, `split: False`, base 32, learning rate
  10⁻³, batch 16).

### A.7 Diagnostics (Section 7)

**Object thickness.** For each of the 70 scans, the object mass is Σ ρ·V over non-air
voxels of the phantom, and its length is the number of 1 mm slices containing any
non-air voxel. "Mass per cm" is their ratio. The scatter fraction is S/(S+T) from the
simulator's scatter and trues sinograms.

**Tails.** A merged bin is a tail bin when the attenuation line integral along its line of
response (the prototype's projector applied to the 511 keV μ map, summed over the two
mirror planes) is below 10⁻³. These are the same bins that SSS uses for its scale fit.
Inside/outside ratios are Σ_bins prediction / Σ_bins truth over each set, with the
last radial bin (padding bug) set to zero.

**Level fix.** For each network and test scan, c = Σ_tail P·Y / Σ_tail P², where P is the
prediction and Y the measured prompts, over tail bins without the last radial bin.
c·P is then scored and reconstructed exactly like P.

**Noise copying.** For the 55 direct planes (d = 0) away from the scanner ends, each
image x is split into a smooth part (Gaussian blur, σ = 2 bins in angle and radius) and a
fine part h(x) = x − blur(x). The figures report the correlation of h(prediction) with
h(prompts), h(true scatter) and h(trues), and the gain
g = Σ h(pred)·h(prompts) / Σ h(prompts)².

**Why the best answer copies noise.** Let a bin's prompts be P = T + S, with T and S
independent Poisson counts of means t and s. Given the measured total P = n, the scatter
part follows a binomial distribution: S | P = n ~ Binomial(n, s/(s+t)). So

> E[S | P] = P · s / (s + t)

The minimum-MSE answer to "how much of this measurement is scatter" is the local scatter
fraction times the *measured* counts, noise included, which gives a fine-texture gain
equal to the local scatter fraction. The measured gains (0.17–0.20 on average) match the
scan scatter fractions (11–25 %). With an independent target S_B (thinning with p = ½), S_B is
independent of the input P_A = T_A + S_A, so E[S_B | P_A] = E[s | P_A] / 2: the expected
scatter, with no copied noise.

**Why the level shrinks towards the average.** The MSE-optimal output is the conditional
mean E[Y | X]. Suppose the input carries only a noisy cue z = f + e about a scan's scatter
fraction f (variance σ_f² across scans, cue noise σ_e²). Then E[f | z] = f̄ + β (z − f̄),
with β = σ_f² / (σ_f² + σ_e²) < 1. The predicted fraction moves only a share β of the true
difference from the training mean f̄. The measured slopes (0.2–0.4) say the networks act as
if the cue's noise variance were 1.5 to 4 times the real variance of scatter fractions
(σ_e² / σ_f² = 1/β − 1). With
only 50 training scans, the mapping from cue to level is itself poorly determined.

**Batch normalisation with single-scan batches.** In training mode, BatchNorm normalises
every channel by its mean and variance over the batch and the image (16 × H × W values).
When all 16 planes come from one scan, a feature that is constant over the scan (for
example, a feature that grows with object thickness) has its scan-wide offset subtracted
and its scale divided out, so during training it carries no information about which scan
it is. At test time BatchNorm uses running averages over many scans instead, which the
network was not trained against. Mixing scans in a batch, or using GroupNorm, would avoid
this. This mechanism was not tested here.

**From sinogram level to image bias.** For a first-order estimate, the reconstructed
activity scales with the counts left after subtracting the scatter estimate,
Σ(P − Ŝ). If Ŝ = (1 + δ)·S, the change is −δ·S / (P − S) = −δ · SF / (1 − SF), about
−0.2·δ for SF ≈ 17 %. The fitted slope over all networks and test scans is −0.14
(correlation −0.95). It is a little smaller than this estimate, because part of the
change falls outside the object mask and MLEM's response is not exactly linear.
