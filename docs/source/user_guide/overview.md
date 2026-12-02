# 0. Overview

Rolland computes the **structure-borne sound generation and propagation in a railway track in the time domain** {footcite:p}`mantel2026timedomain`. A time-domain formulation is needed when the excitation moves along the track, when the track properties vary along the rail {footcite:p}`mantel2024`, or for non-linear wheel-rail effects {footcite:p}`nordborg_wheelrail_2002`, which cannot be treated by superposition of frequency responses.

The rail is described by Timoshenko beam theory for vertical and lateral bending, extended by longitudinal waves, torsion and warping. It is supported at its foot and can be excited eccentrically. The mechanical formulation is adopted from {footcite:t}`kostovasilis_semi-analytical_2017`; the numerical strategy, an explicit finite-difference scheme with absorbing boundary layers for the infinite track, is described in {footcite:t}`mantel2026timedomain` and is implemented with Devito {footcite:p}`louboutin_devito_2019,luporini_architecture_2020`. The model is explained in {doc}`background/rail_model`.

## 0.1 Workflow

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

The diagram shows the objects of a simulation and how they are passed on; the numbers refer to the chapters of this guide. The *components* (rail, pad, sleeper, ballast) are assembled to a *track*, which is embedded in a *domain* with absorbing boundaries. Together with an *excitation*, the domain is passed to the *simulation* (`Deflection`), whose result is *evaluated* (mobility, track decay rate) or used for the *radiation* calculation. Colors mark the status of each part: stable, experimental or planned (a wheel model is not yet coupled to the solver).

```{footbibliography}
```
