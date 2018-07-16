### Refs:


- [Deep Variational Inference Without Pixel-Wise Reconstruction](https://arxiv.org/pdf/1611.05209.pdf) [2016]

- [DENSITY ESTIMATION USING REAL NVP](https://openreview.net/pdf?id=HkpbnH9lx) [2017]

- [Glow: Generative Flow
with Invertible 1×1 Convolutions](https://arxiv.org/pdf/1807.03039.pdf) [2018]

### Notes

A latent variable `z` of the **same dimensions** as the original input `x` gets transformed to give that final input through a bijective function `f()`. In particular, there is no approximate inference via **an encoder**. Rather, we use directly the inverse transformation `f^{-1}` to go from x to z.  

> X could be of dimensions 28*28 = 784 for MNIST or 558 genes for the Cortex Dataset for instance - Z would be of the same dimension.

We don't posit any predefined distribution on x. x in [0,1] could simply follow a uniform, but it could be more complex, and it might be the result of multiple flows, for which we don't . However we might hypothesize the distribution of the latent variable `z` inducing `x`, for instance `z ~ N(0,I)`, the diagonal Gaussian Normal.

Therefore, the variable `z` undergoes a series of transformations, and from the **change of variable formula**, we optimize the log probability `z = f(x) = z ~ N(0,I)`, adding the Jacobian of each transformations.

In particular at the end, we would rather model the `logit(x)` in R (real numbers) instead of `x` in [0,1]. So we perform `y = logit(x) = tf.log(x) - tf.log(1-x)`. Here `f = logit`: 

> log(|det(Jacobian)|) = log(Prod(1/x + 1/(1-x))) = log(Prod(1/(x*(1-x))) = Sum(-log(x)-log(1-x))

Which explains the formula from the [implementation](https://github.com/taesung89/real-nvp/blob/5ec7a22bbae529e44d60bd6664a7753ae6772dfa/real_nvp/nn.py#L52):

```python
jac = tf.reduce_sum(-tf.log(y) - tf.log(1-y), [1,2,3])
```

`z` and `x` appear jointly as arguments in the forward layer of the functions in the whole process. This is because the successive transformations in `f` are not applied every time to the full dimension D (for computation efficiency). More precisely, if `f = fn o ... o f2 o f1`, f1 gets applied to the whole data `f1(x)` (which in the paper consists in 3 transformations, the first 2 with "chessboard" patterns, the last one on the channel dimension after squeezing). We keep half the channel and we already consider them a "z output" (gaussian modelling). The rest undergo further transformations.

``` python
class FactorOutLayer(Layer):
  def __init__(self, scale, name='FactorOut'):
    self.scale = scale
    self.name = name
  
  def forward_and_jacobian(self, x, sum_log_det_jacobians, z):

    xs = int_shape(x)
    split = xs[3]//2

    # The factoring out is done on the channel direction.
    # Haven't experimented with other ways of factoring out.
    new_z = x[:,:,:,:split]
    x = x[:,:,:,split:]

    if z is not None:
      z = tf.concat(3, [z, new_z])
    else:
      z = new_z

```

What is strange is that they say t() and s() translation and scale correspond to new naming (formerly m() and l()). And indeed when looking at the publication dates, m() and l() is from 2016 whereas t() and s() is form 2017. However, VAPNEV(2016) already references RealNVP (2016 ? 2017 ? Before ?)... All in all what they advocate is that:

> The model is also competitive with real NVP, which uses a much bigger architecture (8 residual blocks in coupling layers as opposed to 2 here).

This comes from the fact that the coupling layer are **conditional** coupling layers. But two things:

- First do they take into account the additional parameters coming from autoencoder ? Indeed RealNVP doesn't use that at all.

- Is bits per dim a relevant metric ? If so are the computational gain worth the loss in performance ? (because they admit VAPNEV does worse, while RealNVP already did pretty bad, much worse than IAF, and much much worse than PixelRNN)...

### Bits per dim

In this [implementation](https://github.com/taesung89/real-nvp/blob/5ec7a22bbae529e44d60bd6664a7753ae6772dfa/real_nvp/nn.py#L245):  `256 = 16 * 16` is nb pixels in their images ? Wait NO ! 256 is the [0,255] interval for pixel values. 

```python
  log_prob_x = log_density_x - K*tf.log(256.0)
```

In the Glow [implementation](https://github.com/openai/glow/blob/1f1352977cb1b21c7c0aa83b08efb24dfc216663/model.py#L84):

```python
    def encoder(z, objective):

        for i in range(hps.n_levels):
            z, objective = revnet2d(str(i), z, objective, hps)
            if i < hps.n_levels-1:
                z, objective = split2d("pool"+str(i), z, objective=objective)

        return z, objective
```

And then there is:

```python
z = Z.unsqueeze2d(z, 2)  # 8x8x12 -> 16x16x3
```

A last takeaway for the day. bits per dim. This notion concerns comparing datasets with different number of pixels, or different number of genes. It is not relevant in biology however, since we usually downsample by taking the highest more variable genes.

In [Glow: Generative Flow
with Invertible 1×1 Convolutions](https://arxiv.org/pdf/1807.03039.pdf), they have better bits per dimension results than RealNVP, and VAPNEV ! There is still though the concern that there is no encoder, that the size of `Z` subspace is ~ the same as `X` = number of genes. 

It seems they no longer model the logit of x, but they do still so pre/post-processing with "dequantization"-like method that might only apply to images. It might be important to do the same with our gene expression data, though not sure how to proceed. Also maybe conditional coupling layer might be possible with the piping of the batch_index information in the successive layers, but no sure about the outcome. 

Finally we still have no ZINB modelling at all, or could we ?
