# What each metric measures

The ten metrics of `calcMetricGlobal` follow Taha and Hanbury (2015)[^taha] and the
C++ tool that accompanies the paper, EvaluateSegmentation[^evalseg]. The paper sorts
segmentation metrics into families; this page keeps that order. All formulas are given as
the package computes them.

## The four counts

Take one label. Each voxel is either inside or outside the reference mask (the gold
standard) and inside or outside the predicted mask. That gives four counts:

| | in the prediction | not in the prediction |
|---|---|---|
| in the reference | ``TP`` (true positives) | ``FN`` (false negatives) |
| not in the reference | ``FP`` (false positives) | ``TN`` (true negatives) |

``n = TP + FP + FN + TN`` is the number of voxels. Nine of the ten metrics are functions
of these counts alone and do not depend on where the voxels are. The Mahalanobis distance
is the exception.

## Overlap

**Dice coefficient** (`dice`). The size of the intersection relative to the mean size of
the two masks. 1 for identical masks, 0 for disjoint ones.

```math
DICE = \frac{2\,TP}{2\,TP + FP + FN}
```

**Jaccard coefficient** (`jaccard`). The intersection over the union. It ranks any set of
predictions in the same order as the Dice coefficient, since ``JAC = DICE / (2 - DICE)``.

```math
JAC = \frac{TP}{TP + FP + FN}
```

Neither coefficient uses ``TN``, so adding empty background around the masks does not
change them.

**Global consistency error** (`gce`). An error measure from Martin et al. (2001)[^martin],
defined to tolerate one segmentation being a refinement of the other. The local refinement
error of a voxel is the fraction of its region in one segmentation that lies outside its
region in the other. GCE averages that error over all voxels in each direction and takes
the smaller of the two averages. 0 for identical masks, larger is worse. The package uses the closed form of EvaluateSegmentation:

```math
GCE = \frac{1}{n}\min\left\{
\frac{FN\,(FN + 2\,TP)}{TP + FN} + \frac{FP\,(FP + 2\,TN)}{TN + FP},\;
\frac{FP\,(FP + 2\,TP)}{TP + FP} + \frac{FN\,(FN + 2\,TN)}{TN + FN}
\right\}
```

Summing the local refinement error of Martin et al. over the four cells of the table gives
``2\,TP\,FN/(TP + FN) + 2\,FP\,TN/(TN + FP)`` for the first argument of the minimum. The
closed form above has the additional terms ``FN^2/(TP + FN)`` and ``FP^2/(TN + FP)``, so
the value differs from a GCE computed from that definition whenever ``FN`` or ``FP`` is not
0. The package reproduces EvaluateSegmentation here.

## Volume

**Volume similarity** (`vol`). Compares the two volumes and nothing else. 1 when the masks
have the same number of voxels, wherever they are; 0 when one mask is empty.

```math
VS = 1 - \frac{|FN - FP|}{2\,TP + FP + FN}
```

Two disjoint masks of equal size score 1, so read it together with an overlap metric.

## Pair counting

**Adjusted Rand index** (`randInd`). Each mask splits the voxels into two groups. The Rand
index counts the pairs of voxels on which the two splits agree: grouped together in both,
or separated in both. The adjusted index of Hubert and Arabie (1985)[^hubert] subtracts
the agreement expected by chance. With

```math
\begin{aligned}
a &= \tfrac{1}{2}\left[TP(TP-1) + FP(FP-1) + TN(TN-1) + FN(FN-1)\right]\\
b &= \tfrac{1}{2}\left[(TP+FN)^2 + (TN+FP)^2 - (TP^2 + TN^2 + FP^2 + FN^2)\right]\\
c &= \tfrac{1}{2}\left[(TP+FP)^2 + (TN+FN)^2 - (TP^2 + TN^2 + FP^2 + FN^2)\right]\\
d &= \tfrac{n(n-1)}{2} - (a + b + c)
\end{aligned}
```

the index is

```math
ARI = \frac{a - \dfrac{(a+c)(a+b)}{a+b+c+d}}{\dfrac{(a+c)+(a+b)}{2} - \dfrac{(a+c)(a+b)}{a+b+c+d}}
```

1 for identical masks, about 0 for masks that agree as often as chance, negative below
that. When both masks are empty or both fill the volume the formula is 0 divided by 0 and
the package returns 0. The index compares partitions, so a mask and its complement score 1.

## Probabilistic

**Cohen kappa** (`kc`). The fraction of voxels on which the masks agree, corrected for the
agreement two unrelated masks of the same sizes would reach.

```math
f_a = TP + TN,\qquad
f_c = \frac{(TN+FN)(TN+FP) + (FP+TP)(FN+TP)}{n},\qquad
KAP = \frac{f_a - f_c}{n - f_c}
```

1 for identical masks, 0 at chance level, negative below it. The minimum of -1 needs two
complementary masks that each fill half of the volume. Unlike Dice it uses
``TN``. As the background grows with the other three counts fixed, it tends to the Dice
coefficient.

**Interclass correlation** (`ic`). Treats the two masks as two raters giving each voxel a
0 or a 1 and compares the variance between voxels with the variance between the raters.
With ``g_i`` and ``s_i`` the value (0 or 1) of the reference and of the prediction at voxel
``i``, ``m_i`` their mean and ``\mu`` the mean of both masks,

```math
MS_w = \frac{1}{n}\sum_i \left[(g_i - m_i)^2 + (s_i - m_i)^2\right],\qquad
MS_b = \frac{2}{n-1}\sum_i (m_i - \mu)^2,\qquad
ICC = \frac{MS_b - MS_w}{MS_b + MS_w}
```

1 for identical masks and -1 for complementary ones. For binary masks the sums depend only
on the four counts, and the package computes them from the counts.

## Information theoretic

Let ``H(G)`` and ``H(S)`` be the entropies in bits of the reference and of the prediction,
each a binary variable with the probability of 1 equal to the fraction of the volume the
mask fills, and ``H(G,S)`` the joint entropy of the four cells ``TP/n``, ``FP/n``,
``FN/n``, ``TN/n``. A term with probability 0 contributes 0.

**Mutual information** (`mi`). How much knowing one mask tells about the other.

```math
MI = H(G) + H(S) - H(G,S)
```

It is 0 when the masks are independent or when one of them is constant, and it is bounded
by the smaller of the two entropies, so its scale depends on the size of the structure.

**Variation of information** (`vi`). The information lost and gained when going from one
mask to the other. A distance: 0 for identical masks, larger is worse.

```math
VOI = H(G) + H(S) - 2\,MI
```

Both are blind to which group is called foreground: a mask and its complement have
``VOI = 0``.

## Spatial distance

**Mahalanobis distance** (`md`). The distance between the centroids of the two masks,
measured in units of their pooled spread. With ``\mu_G``, ``\mu_S`` the mean voxel
coordinates and ``S_G``, ``S_S`` the scatter matrices ``\sum (p - \mu)(p - \mu)^T`` of
the two masks, of ``n_G`` and ``n_S`` voxels,

```math
\Sigma = \frac{S_G + S_S}{n_G + n_S},\qquad
MHD = \sqrt{(\mu_G - \mu_S)^T\,\Sigma^{-1}\,(\mu_G - \mu_S)}
```

0 when the centroids coincide, and it keeps growing with the separation after the overlap
metrics have reached 0. It describes each mask by a centroid and an ellipsoid, so two
different shapes with the same centroid score 0. It is undefined (`NaN`) when a mask is
empty or when all voxels of both masks lie in one plane, since ``\Sigma`` is then singular.

**Hausdorff distance** (`hd`). The largest distance from a voxel of one mask to the nearest
voxel of the other mask, taken in both directions. `calcMetricGlobal` does not compute it.
An implementation for CUDA.jl is in the package extension.

## Losses

`MedEval3D.Losses` holds soft versions of the overlap metrics and two further losses,
computed on probabilities ``p`` and targets ``t``. ``\epsilon`` is the `epsilon` keyword,
1e-5 by default; the cross entropy clamps ``p`` to ``[\epsilon, 1 - \epsilon]``.

```math
L_{dice} = 1 - \frac{2\sum p\,t + \epsilon}{\sum p + \sum t + \epsilon},\qquad
L_{jaccard} = 1 - \frac{\sum p\,t + \epsilon}{\sum (p + t - p\,t) + \epsilon}
```

```math
L_{ce} = -\frac{1}{n}\sum \left[t \log p + (1 - t)\log(1 - p)\right]
```

The Hausdorff distance transform loss of Karimi and Salcudean (2020)[^karimi] multiplies
the squared error by the distance to the border of each mask, so errors far from the
border cost more:

```math
L_{hd} = \frac{1}{n}\sum (p - t)^2\left(d_p^{\alpha} + d_t^{\alpha}\right)
```

``d_p`` and ``d_t`` are the Euclidean distance transforms of the prediction and target
masks (thresholded at 0.5), each the sum of the distance to the border from inside and
from outside. The transform is the linear-time algorithm of Felzenszwalb and Huttenlocher
(2012)[^felz]. The loss follows `monai.losses.HausdorffDTLoss`.

## Undefined values

The formulas above divide 0 by 0 for some pairs of masks. The package returns `NaN` there,
with one exception: the adjusted Rand index returns 0.

| Masks | `NaN` | Other values |
|---|---|---|
| both empty | `dice`, `jaccard`, `vol`, `gce`, `kc`, `ic`, `md` | `randInd` 0, `mi` 0, `vi` 0 |
| one empty | `gce`, `md` | `dice`, `jaccard`, `vol`, `kc`, `randInd`, `mi` 0; `ic` between -1 and 0; `vi` the entropy of the other mask |
| both fill the volume | `gce`, `kc`, `ic` | `dice`, `jaccard`, `vol` 1; `randInd`, `mi`, `vi`, `md` 0 |
| a single voxel each | `md` | the count-based metrics are defined |

[Handle empty masks](../howto/empty_masks.md) shows how to deal with these cases in a
dataset.

[^taha]: Taha, A.A., Hanbury, A. Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. BMC Medical Imaging 15, 29 (2015). [doi:10.1186/s12880-015-0068-x](https://doi.org/10.1186/s12880-015-0068-x)
[^evalseg]: [github.com/Visceral-Project/EvaluateSegmentation](https://github.com/Visceral-Project/EvaluateSegmentation)
[^martin]: Martin, D., Fowlkes, C., Tal, D., Malik, J. A database of human segmented natural images and its application to evaluating segmentation algorithms and measuring ecological statistics. Proc. 8th IEEE International Conference on Computer Vision (ICCV), vol. 2, 416-423 (2001).
[^hubert]: Hubert, L., Arabie, P. Comparing partitions. Journal of Classification 2, 193-218 (1985).
[^karimi]: Karimi, D., Salcudean, S.E. Reducing the Hausdorff distance in medical image segmentation with convolutional neural networks. IEEE Transactions on Medical Imaging 39(2), 499-513 (2020).
[^felz]: Felzenszwalb, P.F., Huttenlocher, D.P. Distance transforms of sampled functions. Theory of Computing 8, 415-428 (2012).
