Changelog
=========

Unreleased
----------

**New Features**

* **Sound radiation (experimental)**: New module :mod:`rolland.radiation` with :class:`~rolland.radiation.SimplifiedMonopoleRadiation`. The radiated sound pressure is computed from a full ``Deflection`` wavefield using a monopole model on a GMSH surface mesh of the rail, with optional ground reflection (image source method). Results are available as amplitude spectrum, spectral density and time signal, optionally A-weighted (IEC 61672-1, default), and can be exported as calibrated WAV file (0 dBFS = 20 Pa). Adds ``gmsh``, ``librosa`` and ``soundfile`` as dependencies.
* New example: :doc:`Sound Radiation of a Vertically Excited Rail </examples/radiation/vertical_impulse_radiation>`.

**Changes**

* **Documentation of the sleeper inertia**: ``Is_x``, ``Is_y`` and ``Is_z`` of :class:`~rolland.components.Sleeper` and :class:`~rolland.components.Slab` are second moments of volume, i.e. the mass moment of inertia divided by the density (unit m\ :sup:`5` for the sleeper and m\ :sup:`4` for the slab per meter of track). Docstrings and example comments gave wrong units; the calculation is unchanged.
* **Standardized fractional-octave bands**: ``TrackDecayRate`` (``octave_fraction``) and ``TrackResponse.to_octave_bands`` / ``show(octave_fraction=...)`` now use the base-ten bands of IEC 61260-1 with the exact centre frequencies 1000 Hz * 10^(k/10) (new function :func:`~rolland.postprocessing.fractional_octave_bands`). Before, the bands started at the lowest frequency line, so their position depended on the simulation time. TDR and band spectra therefore change slightly.

**Bug Fixes**

* **RandomForce amplitude**: The injection factors of the moving force were summed over all grid nodes, so the response was about ``-n_x`` times (about 1190 times, with reversed sign) that of a ``GaussianImpulse`` with the same force. The factors are now evaluated at the injection node and the signs agree with ``GaussianImpulse``. Absolute levels of moving-force results (e.g. the moving receptance) therefore decrease by about 61 dB; the spectral shape is unchanged.
* **Radiation coordinates**: The ``z`` coordinate of ``measurement_point`` is now consistently the height above the rail centroid (positive upwards). The rail is placed upright and the optional ground lies ``ground_distance`` below the rail foot. Before, the rail outline (``z`` downward) was used upside down and the ground was placed relative to the rail head. Results without ground change only marginally for distant receivers.

**Documentation**

* **User guide restructured**: New :doc:`overview </user_guide/overview>`, a separate chapter for running the simulation, advanced topics (spatially varying tracks, moving excitation, validation against reference models, sound radiation) and background pages (rail model and damping, CFS-PML, discretization). Each step of the workflow states the default values and the available options.
* The user guide now states the scope and limits of the model and the conventions (overview), and documents that track classes write derived values into components, that a ``DomSetup`` keeps its wavefield and where random numbers come from.
* References of the user guide are now given per page; many sources of :cite:t:`mantel2026timedomain` were added to the literature list.

v26.11
------

**Breaking Changes**

* The ``UIC60`` rail profile instance has been removed. Use ``rail_60E1`` or ``load_rail('rail_60E1')`` from :mod:`rolland.database.rail.db_rail` instead.

**New Features**

* **File-based rail profile database**: Rail profiles are now stored as TOML/CSV/NPY files and loaded via ``load_rail()`` / ``available_rails()``. Seven profiles are bundled: 49E1, 49E5, 54E1, 54E3, 54E4, 60E1, 60E2.
* **Spatially resolved warping function**: ``Rail.chi`` is now an array of shape ``(n, 3)`` with a new ``Rail.chi_at(y, z)`` interpolation method. All track classes evaluate the warping at the rail foot position ``(y_f, z_f)``.
* **TDR for analytical methods**: :class:`~rolland.postprocessing.TrackDecayRate` now supports analytical/semi-analytical results (Kosto, EBB, TSB) in addition to Rolland and Stampka simulations.
* **User guide notebooks**: Three new Jupyter notebooks (create track, excite track, evaluate results).

**Bug Fixes**

* Fixed sign of ``e_s`` in pad warping stiffness calculation.
* ``chi_f`` in :class:`~rolland.domainsetup.DomSetup` is now correctly taken from the track instead of being hardcoded to 0.

v26.08
------

The initial release of **Rolland**, providing a highly optimized, Devito-based time-domain simulation framework designed for coupled wave propagation and dynamics in railway tracks. 

This release introduces the foundational mechanics validated in our publication: `Time-domain modeling of coupled wave propagation in discretely supported railway tracks <https://doi.org/10.1016/j.compstruc.2026.108432>`_ :cite:`mantel2026timedomain`.

**Core Features**

* **Time-Domain Solver**: Implements an explicit Finite Difference Method (FDM) capable of efficiently solving 13 differential equations of motion alongside 14 auxiliary differential equations.
* **Track Dynamics**: Full structural representation capturing vertical and lateral bending waves, longitudinal waves, axial torsion, cross-sectional warping, and sleeper movement under eccentric excitation and support conditions.
* **Track Structures**: Built-in support for modeling flexible track configurations, including ballasted and slab tracks with either continuous or discrete supports. Supports spatial variations (periodic and stochastic) of track properties.
* **Infinite Track Boundaries**: First-of-its-kind time-domain implementation of Complex Frequency-Shifted Perfectly Matched Layers (CFS-PML) to reliably eliminate artificial boundary reflections in the waveguide.
* **Dynamic Excitations**: Flexible configuration for both stationary sources (e.g., Gaussian impulses) and moving sources (e.g., moving random forces) along the track.
* **Post-Processing & Validation**: Integrated utilities for calculating point and transfer mobilities, as well as Track Decay Rates (TDR). Includes five built-in analytical frequency-domain reference models for rapid validation: Euler-Bernoulli and Timoshenko beam models on continuous and discrete one- or two-layer supports.
