# The CFS-PML Boundary

A finite domain needs boundaries that absorb waves without reflections. Absorbing boundary conditions {footcite:p}`givoli_non-reflecting_1991` and classical absorbing layers face fundamental limits for flexural waves {footcite:p}`morvaridi_perfectly_2016` and need thick layers for dispersive waves {footcite:p}`lancioni_numerical_2012`. Rolland therefore uses a **complex frequency-shifted perfectly matched layer (CFS-PML)** {footcite:p}`berenger_perfectly_1994,kuzuoglu_frequency_1996` directly in the time domain. Earlier PMLs for beams on a foundation only treated vertical Euler-Bernoulli bending {footcite:p}`farzanian_pml_2014,rasulzadeh_alternative_2021`.

## Formulation

In the two boundary domains of the length $l_\mathrm{bound}$ (see the figure in {doc}`../create_track`), the spatial derivatives are stretched by

$$ \lambda(x) = 1 + \frac{\sigma(x)}{\mathrm{i}\omega + \alpha}, \qquad
   \sigma(x) = a \left(\frac{x_\mathrm{l} - x}{l_\mathrm{bound}}\right)^m \ (x < x_\mathrm{l}), \quad
   \sigma = 0 \ (\text{interior}), \quad
   \sigma(x) = a \left(\frac{x - x_\mathrm{r}}{l_\mathrm{bound}}\right)^m \ (x > x_\mathrm{r}). $$

The shift $\alpha$ also absorbs low-frequency and evanescent components. The frequency dependence would require convolutions in the time domain; they are avoided with auxiliary differential equations {footcite:p}`gedney_auxiliary_2010,fang_new_2022` for each degree of freedom,

$$ \frac{\partial \boldsymbol{\psi}}{\partial t} = \frac{\partial \mathbf{U}}{\partial x} - (\sigma + \alpha)\boldsymbol{\psi}, \qquad
   \frac{\partial \boldsymbol{\theta}}{\partial t} = \frac{\partial^2 \mathbf{U}}{\partial x^2} - \frac{\partial \sigma}{\partial x}\boldsymbol{\psi} - \sigma\frac{\partial \boldsymbol{\psi}}{\partial x} - (\sigma + \alpha)\boldsymbol{\theta}. $$

These are the 14 additional equations (27 in total). At the outer ends, the displacements are zero (Dirichlet condition). In {py:class}`~rolland.boundary.CFSPML`, $l_\mathrm{bound}$, $a$, $m$ and $\alpha$ are `l_bound`, `a`, `m` and `alpha` (defaults in {doc}`../create_track`); Table D.6 of {footcite:t}`mantel2026timedomain` lists the values of the validation.

## Required length

Accuracy and stability depend mainly on the **physical length** of the layer, not on the exact profile {footcite:p}`mantel2026timedomain`. For the lateral point mobility (all wave types), a layer of at least 4.5 m ($\Delta x = 0.025\,\mathrm{m}$) to 9 m ($\Delta x = 0.1\,\mathrm{m}$) is needed without frequency shift, whereas a large shift reduces this to 2.5 m for $\Delta x = 0.025\,\mathrm{m}$. The default of 10 m with $\alpha = 10^4\,\mathrm{s^{-1}}$ is conservative; shorter layers should be checked against a longer one.

The figure compares the point mobility of a two-layer continuous track with and without PML (without: $a = 0$) for an excitation at the start of the boundary domain (and, as a reference, at the track center with PML). Without PML, reflections cause oscillations; with PML, the result does not depend on the position.

![Effect of the boundary domain on the vertical (above) and lateral (below) point mobility.](../../images/guide_pml_effect.png)

```{footbibliography}
```
