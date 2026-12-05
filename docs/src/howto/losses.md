# Use the loss functions

`MedEval3D.Losses` has four segmentation losses. They take two `Float32` arrays of the same
size, the prediction and the target, in the layout `(C, H, W, N)` for 2D images or
`(C, D, H, W, N)` for volumes: channels first, batch last. Each loss returns one number, except `hausdorffdt_loss` with
`reduction=:none`.

```@example losses
using MedEval3D.Losses

# one channel, a 2 x 2 image, a batch of one
target = reshape(Float32[1, 0, 1, 0], 1, 2, 2, 1)
probabilities = reshape(Float32[0.9, 0.2, 0.6, 0.1], 1, 2, 2, 1)

round(dice_loss(probabilities, target; sigmoid=false); digits=4)
```

The intersection is `0.9 + 0.6 = 1.5`, the sums are 1.8 and 2, and the loss is
`1 - 2 * 1.5 / 3.8 = 0.2105`.

## Logits or probabilities

`cross_entropy_loss` is the binary cross entropy, averaged over all elements.
`dice_loss`, `jaccard_loss` and `cross_entropy_loss` apply the logistic function to the
first argument by default (`sigmoid=true`), so pass raw network outputs. Pass
`sigmoid=false` when the values are probabilities already. The input array is not modified
in either case.

```@example losses
logits = log.(probabilities ./ (1 .- probabilities))     # the logits of the same probabilities

round.((dice_loss(logits, target), jaccard_loss(logits, target), cross_entropy_loss(logits, target)); digits=4)
```

`hausdorffdt_loss` has the opposite default, `sigmoid=false`.

## Hausdorff distance transform loss

`hausdorffdt_loss` weights the squared error of each element by its distance to the border
of the predicted mask and of the target mask (both thresholded at 0.5), raised to the power
`α`.

```@example losses
# one row of five pixels: the prediction has one pixel too many
target = reshape(Float32[1, 1, 0, 0, 0], 1, 5, 1, 1)
prediction = reshape(Float32[1, 1, 1, 0, 0], 1, 5, 1, 1)

hausdorffdt_loss(prediction, target; α=2.0)
```

Only the third pixel differs. Its distance field is 1 in both masks, so the loss is
`1 * (1 + 1) / 5 = 0.4`.

Keywords of `hausdorffdt_loss`:

- `α=2.0` (default) is the exponent of the distance.
- `reduction=:mean` (default), `:sum` or `:none`. With `:none` the result is an array with
  one value per batch item and channel, of size `(N, C, 1, 1)` for 2D inputs and
  `(N, C, 1, 1, 1)` for 3D inputs. The batch comes first there because the function works
  in the layout `(N, C, spatial...)` of the Python library MONAI, whose `HausdorffDTLoss` it
  follows, and does not permute the result back.
- `include_background=false` (default) drops the first channel when there is more than one.
- `batch=false` (default). `true` also averages over the batch before the reduction, which
  leaves one value per channel.

```@example losses
target = zeros(Float32, 2, 6, 6, 3)            # 2 channels, 6 x 6 images, batch of 3
target[1, :, :, :] .= 1; target[1, 2:4, 2:5, :] .= 0; target[2, 2:4, 2:5, :] .= 1
prediction = zeros(Float32, 2, 6, 6, 3)
prediction[1, :, :, :] .= 1; prediction[1, 3:5, 2:5, :] .= 0; prediction[2, 3:5, 2:5, :] .= 1

perItem = hausdorffdt_loss(prediction, target; reduction=:none)
size(perItem), round.(vec(perItem); digits=4)
```

The distance transforms run on the CPU for every backend; the rest of each loss runs where
the arrays live.

The package defines no gradient rule (`rrule`) for the losses and its tests do not
differentiate them. Test the gradients with your automatic-differentiation package before
you train with them.
