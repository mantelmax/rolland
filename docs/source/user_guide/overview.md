# Overview

Rolland computes the **structure-borne sound generation and propagation in a railway track in the time domain** {footcite:p}`mantel2026timedomain`. A time-domain formulation is needed when the excitation moves along the track, when the track properties vary along the rail {footcite:p}`mantel2024`, or for non-linear wheel-rail effects {footcite:p}`nordborg_wheelrail_2002`, which cannot be treated by superposition of frequency responses.

The rail is described by Timoshenko beam theory for vertical and lateral bending, extended by longitudinal waves, torsion and warping. It is supported at its foot and can be excited eccentrically. The mechanical formulation is adopted from {footcite:t}`kostovasilis_semi-analytical_2017`; the numerical strategy, an explicit finite-difference scheme with absorbing boundary layers for the infinite track, is described in {footcite:t}`mantel2026timedomain` and is implemented with Devito {footcite:p}`louboutin_devito_2019,luporini_architecture_2020`. The model is explained in {doc}`background/rail_model`.

## Workflow

Every simulation follows the same steps. Each step is an independent object that is created first and then passed on. The chapters of this guide follow this order and state the default values and options of each step.

```{image} ../images/guide_pipeline_light.png
:alt: Workflow of a Rolland simulation with the status of each part.
:class: light-mode-image
:width: 100%
```

```{image} ../images/guide_pipeline_dark.png
:alt: Workflow of a Rolland simulation with the status of each part.
:class: dark-mode-image
:width: 100%
```

The diagram shows the objects of a simulation and how they are passed on; the numbers refer to the chapters of this guide. The *components* (rail, pad, sleeper, ballast) are assembled to a *track*, which is embedded in a *domain* with absorbing boundaries. Together with an *excitation*, the domain is passed to the *simulation* ({py:class}`~rolland.deflection.Deflection`), whose result is *evaluated* (mobility, track decay rate) or used for the *radiation* calculation. The line style marks the status of each part: solid is stable, dotted experimental (radiation) and dashed planned (a wheel model is not yet coupled to the solver).

## Scope and limits

* **One rail, rigid sleepers.** One rail of the track is simulated; the second rail is accounted for by the equivalent sleeper model. Sleepers are rigid, slabs are rigid.
* **Linear, viscous.** The track is linear. Hysteretic loss factors are converted to viscous damping ({doc}`background/rail_model`).
* **Excitation.** A vertical or lateral force on the rail head: a stationary Gaussian impulse or a moving random force. A wheel, a vehicle or a contact model are not part of the model yet.
* **Frequency range.** The results in this guide are shown up to 5 to 6 kHz; the comparison with reference models ({doc}`advanced/validation`) covers up to 6 kHz. The lower limit and the frequency resolution are given by $\Delta f = \frac{1}{T}$. The upper limit is $f_\mathrm{max} = \frac{1}{2\,\Delta t\,\cdot\,\text{skip}}$. The accuracy, however, is governed by the spatial step $\Delta x$.
* **No checks.** Stability and the quality of the boundary domain are not checked, see {doc}`run_simulation`.
* **Track decay rate** needs a periodic support and an excitation at mid-span ({doc}`evaluate_results`).
* **Radiation** is experimental ({doc}`advanced/radiation`).

## Conventions

* $x$ runs along the track, $y$ is lateral and $z$ points **downward**; all quantities are in SI units. The rail outline, the eccentricities `z_e`, `y_e`, `z_f`, `y_f` and the deflections use these axes (see {doc}`create_track`). The only exception is the receiver position of the radiation model, where $z$ is a height pointing upward.
* Positions along the track are measured from the left end of the computational domain **including the boundary domain**. The results refer to the interior domain.
* Components hold **total values** for discrete supports (N/m) and **values per meter** for continuous supports (N/m²).
* Damping is given either as loss factors `eta*` or as viscous coefficients `d*` (one of the two).
* Frequency-response quantities: receptance $[\mathrm{m/N}]$, mobility $[\mathrm{m/(s\,N)}]$, accelerance $[\mathrm{m/(s^2\,N)}]$. 1/3-octave bands are the standardized bands of IEC 61260-1 ({doc}`evaluate_results`).

```{footbibliography}
```
