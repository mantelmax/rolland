# Rail, Support and Damping Model

The complete derivation is given in {footcite:t}`mantel2026timedomain`. The mechanical formulation is adopted from {footcite:t}`kostovasilis_semi-analytical_2017,kostovasilis_analytical_2017`, with viscous damping and without the warping terms in the bending equations (they have an insignificant influence on the response, but may cause instabilities).

## System of equations

$$
(\mathbf{K}_\mathrm{fnd} + \mathbf{K}_0)\,\mathbf{U} + \mathbf{K}_1 \frac{\partial \mathbf{U}}{\partial x} + \mathbf{K}_2 \frac{\partial^2 \mathbf{U}}{\partial x^2} + (\mathbf{D}_\mathrm{fnd} + \mathbf{D}) \frac{\partial \mathbf{U}}{\partial t} + \mathbf{M} \frac{\partial^2 \mathbf{U}}{\partial t^2} = \mathbf{F}
$$

$\mathbf{K}_{0,1,2}$, $\mathbf{D}$ and $\mathbf{M}$ describe the rail (and the sleeper mass), $\mathbf{K}_\mathrm{fnd}$ and $\mathbf{D}_\mathrm{fnd}$ the foundation (pad and ballast). The displacement vector contains the rail $[u_x, u_z, u_y, \varphi_x, \varphi_z, \varphi_y, u_\mathrm{w}]^\mathrm{T}$ (four Timoshenko beam equations, torsion, longitudinal wave and warping) and the rigid sleeper (three translations and three rotations, zero in a one-layer track).

All matrices refer to the rail centroid. Transformation matrices transfer the support (at the rail foot, $z_\mathrm{f}$, $y_\mathrm{f}$), the sleeper ($z_\mathrm{st}$, $z_\mathrm{sb}$) and the excitation (at the rail head, $z_\mathrm{e}$, $y_\mathrm{e}$) to the centroid. The shear center is eccentric to the centroid ($e_z$, $e_y$), so an eccentric force couples vertical and lateral bending with torsion {footcite:p}`wu2004a`.

## Pad, ballast and equivalent sleeper

The rotational stiffnesses follow from the translational ones and the geometry {footcite:p}`thompson_developments_1998`, e.g. for a pad of the width $l_\mathrm{p}$ and a sleeper of the length $l_\mathrm{s}$ and the width $w_\mathrm{s}$:

$$
s_{\mathrm{pr}x} = s_{\mathrm{pr}y} = \tfrac{l_\mathrm{p}^2}{12} s_{\mathrm{p}z},\quad
s_{\mathrm{pr}z} = \tfrac{l_\mathrm{p}^2}{12}(s_{\mathrm{p}x} + s_{\mathrm{p}y}),\quad
s_{\mathrm{br}x} = \tfrac{l_\mathrm{s}^2}{12} s_{\mathrm{b}z},\quad
s_{\mathrm{br}y} = \tfrac{w_\mathrm{s}^2}{12} s_{\mathrm{b}z},\quad
s_{\mathrm{br}z} = \tfrac{l_\mathrm{s}^2}{12} s_{\mathrm{b}x} + \tfrac{w_\mathrm{s}^2}{12} s_{\mathrm{b}y}.
$$

The pad also opposes the axial distortion of the rail foot due to warping (warping stiffness from the pad width, the shear-center offset and the warping factor `k_w`).

In a single-rail model, a vertical rail displacement would bend the (originally symmetric) sleeper. The sleeper centroid is therefore moved to the rail axis {footcite:p}`kostovasilis_analytical_2017`: a diagonal matrix $\mathbf{E}$ scales the sleeper mass, stiffness and damping with factors $f_z$, $f_x$ that depend on `y_sc` and the sleeper dimensions. This halves the effective vertical sleeper mass and ballast stiffness for standard gauge.

## Damping

Hysteretic damping with a loss factor $\eta$ is a frequency-domain concept. In the time domain, Rolland uses **viscous** damping with the coefficient {footcite:p}`thompson_railway_2008`

$$ d = \frac{\eta\, s}{\omega_\mathrm{d}}, $$

which equals the hysteretic damping *at the reference frequency* $\omega_\mathrm{d}$ of the respective degree of freedom. Below $\omega_\mathrm{d}$ the viscous damping is lower, above it higher (resonance peaks are slightly suppressed and anti-resonances smoothed). $\omega_\mathrm{d}$ is the dominant cut-on frequency of the degree of freedom, i.e. the natural frequency for an infinite wavelength; the track class stores them in `track.cof`:

* longitudinal and vertical coefficients use the cut-on frequencies of the longitudinal and the vertical bending wave,
* lateral bending and torsion are strongly coupled and each coefficient damps both waves. To avoid over-damping the torsion, its coefficient uses the cut-on of the lateral wave and vice versa,
* ballast coefficients use the ballast stiffness and the resonances of the corresponding degrees of freedom.

Scaling all reference frequencies by $\pm 20\,\%$ changes the height of the peaks, but not the qualitative behavior {footcite:p}`mantel2026timedomain`. Differences to hysteretic reference models are shown in {doc}`../advanced/validation`. Instead of loss factors, viscous coefficients can be given directly (`dp_*`, `db_*`); the rail always uses `dr` of the profile. Its loss factor `etar` is only used by the hysteretic reference models.

```{footbibliography}
```
