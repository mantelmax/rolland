# Discretization and Stability

The equations are solved with an explicit finite-difference scheme on a regular grid ($x_i = i\,\Delta x$, $t^n = n\,\Delta t$) {footcite:p}`mantel2026timedomain,leveque_finite_2007`. The update equations are generated and compiled by Devito {footcite:p}`louboutin_devito_2019,luporini_architecture_2020`. The track starts at rest.

## Stencils

* **Space:** sixth-order centered stencils for the first and second derivative of the displacements, e.g.
  $$ \left.\frac{\partial \mathbf{U}}{\partial x}\right|_i \approx \frac{\mathbf{U}_{i+3} - 9\mathbf{U}_{i+2} + 45\mathbf{U}_{i+1} - 45\mathbf{U}_{i-1} + 9\mathbf{U}_{i-2} - \mathbf{U}_{i-3}}{60\,\Delta x}. $$
  Lower orders give larger errors, higher orders no significant improvement. A second-order stencil suffices for the derivative of the PML variables.
* **Time:** second-order stencils. The equations are solved one after another (from the longitudinal wave to the sleeper rotation about $y$), so new values of earlier degrees of freedom are available in the same step.

## Support distribution on the nodes

Support positions rarely coincide with grid nodes. Each support is therefore distributed over several nodes: the shape function is 1 over the pad width $l_\mathrm{p}$ and decays quadratically to 0 over one grid step on both sides. It is normalized so that the integral equals that of a support at a single node, and multiplies the foundation matrices at each node. This avoids abrupt stiffness jumps and keeps irregular spacings accurate ({doc}`../advanced/varying_tracks`).

## Stability

The Courant number of the longitudinal wave, $C = \sqrt{E/\rho}\,\Delta t/\Delta x$, has to stay below a limit $C_\mathrm{max} \le 1$ {footcite:p}`courant_partiellen_1928`. Because of the coupled degrees of freedom, the local support and the PML variables, the limit was determined by scanning $\Delta x$ and $\Delta t$ for a 60E1 rail {footcite:p}`mantel2026timedomain`: it decreases with the spatial step, down to $C_\mathrm{max} \approx 0.42$ (vertical) and $0.38$ (lateral) for the largest step of the scan, and approaches 1 for small steps. The error of stable simulations is small and mainly governed by the spatial step. The defaults $\Delta x = 0.05\,\mathrm{m}$, $\Delta t = 0.5\cdot10^{-5}\,\mathrm{s}$ ($C \approx 0.52$) follow from this scan; the limit varies only marginally for other standard profiles. Rolland does not check stability.

## Performance

The validation simulations took about 7 s (one layer) and 16 s (two layers) on an Intel Core i5-1340P. The semi-analytical model of {footcite:t}`kostovasilis_semi-analytical_2017` needs about 12 s for 1200 frequencies, a waveguide finite element model just over an hour {footcite:p}`nilsson_waveguide_2009`; for discrete supports, frequency-domain models become considerably more expensive {footcite:p}`heckl1995`.

```{footbibliography}
```
