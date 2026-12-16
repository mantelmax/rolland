"""Visualization of the track setup.

.. autosummary::
    :toctree: visualization

    TrackSchematic
"""

from dataclasses import dataclass, field, fields
from itertools import groupby
from numbers import Real

import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colorbar import Colorbar, make_axes
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.offsetbox import AnnotationBbox, DrawingArea, HPacker, TextArea, VPacker
from matplotlib.patches import Circle, PathPatch, Rectangle
from matplotlib.path import Path
from matplotlib.text import Text
from matplotlib.ticker import EngFormatter, FuncFormatter
from matplotlib.transforms import ScaledTranslation, Transform

from .boundary import CFSPML
from .domainsetup import DomSetup
from .excitation import Excitation, GaussianImpulse, RandomForce
from .postprocessing import TrackDecayRate, TrackResponse
from .track import (
    DiscrBallastedSingleRailTrack,
    DiscrSlabSingleRailTrack,
    SlabSingleRailTrack,
    Track,
)

# Vertical layout of the schematic (arbitrary units, not to scale).
_Z_TOP = 3.1
_Z_TOP_EXCIT = 4.3  # upper limit if an excitation is shown
_Z_LABEL_ROW = 0.35  # additional space at the top for the boundary labels
_Z_BOTTOM = -1.1  # lower limit if spacings are labeled, otherwise just below the ground
_Z_GROUND = -0.25
_Z_BOTTOM_GROUND = _Z_GROUND - 0.15  # lower limit just below the ground
_Z_SPACING = -0.7
_Z_BALLAST = (0.25, 0.75)
_Z_SLEEPER = (1.0, 1.5)
_Z_PAD = (1.75, 2.25)
_Z_RAIL = (2.5, 2.55, 2.8, 2.95)  # bottom of foot, foot/web, web/head, top of head
_Z_NODES = (_Z_RAIL[1] + _Z_RAIL[2]) / 2  # grid nodes in the middle of the rail web
_Z_DAMPING = 1.0  # height of the damping profiles above the rail at the track ends
_Z_DAMPING_GAP = 0.1  # space between the damping profiles and the boundary labels
_DAMPING_SAMPLES = 200  # points per damping profile
_Z_RAMP = 1.0  # height of the ramp profile above the rail at the full force (below the labels at the top)

# New figures keep the scale of the vertical layout: more vertical range makes them taller.
_FIG_SIZE = (12, 4)  # size for the range _Z_BOTTOM_GROUND … _Z_TOP [inch]
_FIG_HEIGHT_PER_Z = 1.0  # additional height per additional unit of vertical range [inch]
_FIG_HEIGHT_SCROLL = 0.5  # additional height for the slider [inch]
_FIG_WIDTH_PANEL = (0.8, 2.2)  # additional width for the button panel without and with element buttons [inch]

# Rail parts as (bottom, top, colors from bottom to top).
_RAIL_PARTS = (
    (_Z_RAIL[0], _Z_RAIL[1], ('#1a1a1a', '#dfbf9f')),
    (_Z_RAIL[1], _Z_RAIL[2], ('#404040', '#dfbf9f', '#1a1a1a')),
    (_Z_RAIL[2], _Z_RAIL[3], ('#dfbf9f', '#dfbf9f', '#1a1a1a')),
)

_MAX_DETAIL_MOUNTS = 40  # mounting lines and spacing dimensions only up to this number of visible positions
_MAX_DETAIL_NODES = 250  # grid nodes only up to this number of visible nodes
_SCROLL_WINDOW = 10.0  # default width of the shown section when scrolling [m]
_SCROLL_STEP = 0.1  # shift per mouse wheel step relative to the section width

_BLOCK_WIDTH = 0.6  # width of the support blocks relative to the smallest mounting distance
_COLORBAR = {'location': 'right', 'shrink': 0.8, 'aspect': 15, 'pad': 0.02}  # placement of the colorbars
_COLORBAR_LABEL_PAD = 4  # distance of a colorbar label from the widest tick labels in points
_MAX_DISTINCT_TICKS = 4  # colorbar ticks at the occurring values if there are at most this many
_PREFIX_MIN = 1e3  # smallest value written with SI prefix

_COLORS = {'pad': 'blue', 'sleeper': '#fb3199', 'ballast': 'gray'}
_ALPHA_RANGE = (0.2, 1.0)  # color intensity for the lowest and highest value of a varying property
_ALPHA_CONST = 0.5  # color intensity of a property without variation

# Support properties of each degree of freedom as (pad, sleeper or slab, ballast).
_DOF_PROPS = {
    'z': ('sp_z', 'ms', 'sb_z'),
    'y': ('sp_y', 'ms', 'sb_y'),
    'x': ('sp_x', 'ms', 'sb_x'),
    'xr': ('sp_xr', 'Is_x', 'sb_xr'),
    'yr': ('sp_yr', 'Is_y', 'sb_yr'),
    'zr': ('sp_zr', 'Is_z', 'sb_zr'),
}
# Button panel right of the plot, placed like a colorbar: the degrees of freedom on top, the
# elements below. Its size is given in rows of buttons.
_PANEL_ROW = 0.025  # height of a row relative to the width of the plot
_PANEL_SHRINK = 0.9  # maximum height relative to the plot
_PANEL_WIDTH = (2, 8.5)  # width without and with element buttons (longer labels)
_PANEL_GAP = 1.5  # space for the title of the element buttons

# Elements that can be shown or hidden with buttons, by name, in the order of the buttons.
_ELEMENT_LABELS = {'nodes': 'Nodes', 'post': 'Measurements', 'damping': 'PML damping', 'ramp': 'Ramp'}

# Units of common properties as (discrete support, continuous support).
_UNITS = {
    **dict.fromkeys(('sp_x', 'sp_y', 'sp_z', 'sb_x', 'sb_y', 'sb_z'), ('N/m', 'N/m²')),
    **dict.fromkeys(('sp_xr', 'sp_yr', 'sp_zr', 'sb_xr', 'sb_yr', 'sb_zr'), ('Nm/rad', 'Nm/rad/m')),
    **dict.fromkeys(('dp_x', 'dp_y', 'dp_z', 'db_x', 'db_y', 'db_z'), ('Ns/m', 'Ns/m²')),
    **dict.fromkeys(('dp_xr', 'db_xr', 'db_yr', 'db_zr'), ('Nms/rad', 'Nms/rad/m')),
    'sp_w': ('Nm/m', 'N/m²'),
    'ms': ('kg', 'kg/m'),
    **dict.fromkeys(('Is_x', 'Is_y', 'Is_z'), ('m⁴', 'm⁴/m')),
    'wdthp': ('m', 'm'),
    'wdths': ('m', 'm'),
    'rhos': ('kg/m³', 'kg/m³'),
    'Bs': ('Nm²', 'Nm²'),
    **dict.fromkeys(('lengs', 'heights', 'equ_wdths', 'z_st', 'z_sb', 'y_sc'), ('m', 'm')),
}
# Units of the boundary values.
_BOUND_UNITS = {'a': '1/s', 'alpha': '1/s', 'l_bound': 'm'}
# Units of the values of a moving excitation.
_EXCIT_UNITS = {'v': 'm/s', 'F_stat_z': 'N', 'F_stat_y': 'N', 'z_e': 'm', 'y_e': 'm'}

# Unit curly brace as (depth, position) control points; the tip points away from the track.
_BRACE_VERTS = (
    (0, 0), (0.4, 0), (0.5, 0.05), (0.5, 0.12), (0.5, 0.38),
    (0.5, 0.45), (0.6, 0.5), (1, 0.5),
    (0.6, 0.5), (0.5, 0.55), (0.5, 0.62), (0.5, 0.88),
    (0.5, 0.95), (0.4, 1), (0, 1),
)
_BRACE_CODES = (
    Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
    Path.CURVE4, Path.CURVE4, Path.CURVE4,
    Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO,
    Path.CURVE4, Path.CURVE4, Path.CURVE4,
)

# Wheel as (relative radius, color) from outside to inside: flange, tread, inner part, hub.
_WHEEL_PARTS = ((1.1, '0.6'), (0.975, '0.4'), (0.8, '0.55'), (0.28, '0.7'))
_WHEEL_SCALE = 20  # points per relative radius; wheel and force symbols keep their size when zooming
_FORCE_LENGTH = 40  # length of the force arrow in points

# Ramp of the force of a moving excitation, drawn like the damping profiles. It mirrors the ramp
# hard-coded in RandomForce.calc_rnd_forcearray (see _ramp_factor).
_RAMP_FRACTION = 0.4  # the force rises linearly over this fraction of the time steps
_RAMP_COLOR = 'tab:blue'

# Measurement positions as arrows onto the rail, one color per postprocessing instance. Further
# instances get shorter arrows on top, so that coinciding arrows remain visible as color segments.
_POST_COLORS = ('tab:red', 'tab:green', 'tab:orange', 'tab:purple', 'tab:brown')
_POST_ARROW_LENGTH = 30  # length of the arrows of the first instance in points (force arrow: 40)
_POST_ARROW_STEP = 8  # shortening per further instance in points, i.e. length of the visible segments
_POST_ARROW_MIN = 6  # minimum length (arrow head only)
_POST_LABEL_GAP = 9  # distance of their common label above the rail label in points

_HOVER_GAP = 12  # distance of the box with the values of a component from the mouse position in points


@dataclass(kw_only=True)
class _Layer:
    """Support layer of the schematic (pads, sleepers, slab or ballast)."""

    label: str
    color: str
    z: tuple[float, float]
    prop: str
    unit: str
    x: np.ndarray
    width: np.ndarray
    components: tuple  # components at the positions, e.g. the pads
    values: np.ndarray

    @property
    def varies(self) -> bool:
        """Whether the shown property differs between the mounting positions."""
        return not np.isclose(self.values.min(), self.values.max())


@dataclass(kw_only=True)
class _Ramp:
    """Ramp of the force of a moving excitation along the path of the wheel."""

    excit: RandomForce
    t: np.ndarray  # time of each time step of the simulation [s]
    x: np.ndarray  # position of the wheel [m]
    factor: np.ndarray  # force relative to the full force

    @property
    def end(self) -> int:
        """Index of the first time step with the full force (end of the ramp)."""
        return int(np.argmax(self.factor == self.factor.max()))


@dataclass
class _ColorbarSlot:
    """Colorbar of a layer that keeps its width when the degree of freedom is switched."""

    cbar: Colorbar  # created once, then updated with the values of each degree of freedom
    label_distance: float = 0.0  # distance of the label from the bar, beyond all tick labels [points]
    placeholder: Text | None = None  # invisible label that keeps the space while the layer is constant

    @property
    def label_pos(self) -> Transform:
        """Position of the label at its fixed distance from the bar; keeps the width of the slot."""
        cax = self.cbar.ax
        return cax.transAxes + ScaledTranslation(self.label_distance / 72, 0, cax.figure.dpi_scale_trans)


@dataclass
class _Elements:
    """Artists of the elements of the schematic by name, e.g. 'nodes' for the grid nodes."""

    static: dict[str, list] = field(default_factory=dict)  # drawn once
    window: dict[str, list] = field(default_factory=dict)  # drawn for the shown section
    hidden: set[str] = field(default_factory=set)

    def set_visible(self, name, visible):
        """Show or hide an element."""
        if visible:
            self.hidden.discard(name)
        else:
            self.hidden.add(name)
        for artist in [*self.static.get(name, []), *self.window.get(name, [])]:
            artist.set_visible(visible)

    def shown(self, name) -> bool:
        """Whether an element is drawn and not hidden."""
        return (name in self.static or name in self.window) and name not in self.hidden

    def replace_window(self, window):
        """Replace the artists of the shown section by those of a new one; hidden stay hidden."""
        for artists in self.window.values():
            for artist in artists:
                artist.remove()
        self.window = window
        for name in self.hidden:
            for artist in window.get(name, []):
                artist.set_visible(False)


@dataclass(kw_only=True)
class TrackSchematic:
    r"""Schematic side view of a track.

    Shows the rail and the support layers of the track (pads, sleepers or slab, ballast).
    Discrete support components are drawn as blocks of equal size at the mounting positions;
    their actual dimensions are not shown. The color intensity of each support layer
    represents the value of a property of a selectable degree of freedom, e.g. the vertical
    pad stiffness, or of any other selected property. Darker colors correspond to higher
    values. If a property varies along the track, a colorbar
    shows its values and a brace marks the varying layers; otherwise, the value is given
    next to the layer. Varying sleeper spacings are dimensioned below the ground. In
    interactive plots, hovering over a block shows all values of its component, e.g. to check
    individually varied components.

    Optionally, the excitation and the boundary domains are shown. A stationary impulse is
    drawn as force arrow (vertical) or force symbol (lateral) at its position. A moving
    excitation is drawn as wheel at its start position, the end of the left boundary domain,
    together with its velocity. With a grid, its force can optionally be drawn above the rail
    along the path of the wheel during the simulation, ramping up to the full force; in
    interactive plots, hovering over this ramp shows its values. The boundary domains (PML) at
    both track ends are shaded.
    Optionally, their damping profiles are drawn above the rail, rising from the inner edge of
    each boundary domain towards the track end; in interactive plots, hovering over a profile
    shows the values of the boundary.

    Likewise, the grid nodes and the measurement positions of postprocessing results can be
    shown. The nodes are drawn at their positions in the simulation as dots on the rail, in
    sections with few nodes only; the rail label gives their number and spacing. If the
    boundary domains are shown, the nodes inside them are drawn hollow. The measurement
    positions of track responses and track decay rates are drawn at the requested positions
    (e.g. at the excitation), from which the evaluated nodes can deviate slightly. They are
    drawn as arrows onto the rail, with one color per postprocessing instance and one common
    label above the rail label. Further instances get shorter arrows on top, so that arrows at
    the same position remain visible as segments of different colors.

    The track position (x-axis) is to scale, the vertical layout is schematic.

    Attributes
    ----------
    track : Track
        Track instance to be shown.
    excit : Excitation, optional
        Excitation instance to be shown (:class:`~rolland.excitation.GaussianImpulse` or
        :class:`~rolland.excitation.RandomForce`).
    bound : CFSPML, optional
        Boundary instance whose boundary domains are shown. Required for a moving excitation.
        Together with ``discr``, it must be the boundary of the grid (``discr.bound``).
    discr : DomSetup, optional
        Domain setup whose grid nodes are shown. Its simulation time gives the path of a moving
        excitation for its ramp (see :meth:`plot`).
    post : TrackResponse or TrackDecayRate or list of them, optional
        Postprocessing instance(s) whose measurement positions are shown.
    dof : {'z', 'y', 'x', 'xr', 'yr', 'zr'}, default='z'
        Degree of freedom whose support properties are represented by the color intensities:
        translation in z (vertical), y (lateral) or x (longitudinal) direction, or rotation
        about the x-, y- or z-axis. A translation shows the pad and ballast stiffnesses and the
        sleeper mass (e.g. ``sp_z``, ``ms``, ``sb_z``), a rotation the rotational stiffnesses
        and the moment of inertia of the sleeper (e.g. ``sp_xr``, ``Is_x``, ``sb_xr``).
    pad_prop : str, optional
        Pad property represented by the color intensity of the pads, instead of the one
        given by ``dof``.
    sleeper_prop : str, optional
        Sleeper (or slab) property represented by the color intensity of the sleepers,
        instead of the one given by ``dof``.
    ballast_prop : str, optional
        Ballast property represented by the color intensity of the ballast, instead of the
        one given by ``dof``.

    Example
    --------
    >>> from rolland.visualization import TrackSchematic

    >>> schematic = TrackSchematic(track=track)  # track: any track instance
    >>> ax = schematic.plot()

    The 10 m section can be moved along the track, the degree of freedom can be switched, the
    available elements (e.g. grid nodes) can be shown or hidden and hovering over a block shows
    the values of its component (interactive backends only). Whole track without slider, buttons
    and hovering:

    >>> ax = schematic.plot(scroll=False)

    Lateral stiffnesses:

    >>> ax = TrackSchematic(track=track, dof='y').plot()

    With excitation and boundary domains:

    >>> from rolland.boundary import CFSPML
    >>> from rolland.excitation import GaussianImpulse

    >>> schematic = TrackSchematic(track=track, excit=GaussianImpulse(x_excit=50.0), bound=CFSPML())
    >>> ax = schematic.plot(scroll=False)

    With the damping profiles of the boundary domains:

    >>> ax = schematic.plot(scroll=False, damping=True)

    With the ramp of a moving excitation over the simulation time of a grid:

    >>> from rolland.domainsetup import DomSetup
    >>> from rolland.excitation import RandomForce

    >>> discr = DomSetup(track=track, bound=CFSPML())
    >>> excit = RandomForce(v=30.0, F_stat_z=50e3, F_stat_y=0.0)
    >>> schematic = TrackSchematic(track=track, excit=excit, bound=discr.bound, discr=discr)
    >>> ax = schematic.plot(x_range=(5, 20), ramp=True)

    With grid nodes and the measurement positions of a track decay rate:

    >>> from rolland.postprocessing import TrackDecayRate

    >>> tdr = TrackDecayRate(result=defl)  # defl: Deflection with store='full'
    >>> schematic = TrackSchematic(track=track, discr=defl.discr, post=tdr)
    >>> ax = schematic.plot(x_range=(45, 55))
    """

    track: Track
    excit: Excitation | None = None
    bound: CFSPML | None = None
    discr: DomSetup | None = None
    post: TrackResponse | TrackDecayRate | list | None = None
    dof: str = 'z'
    pad_prop: str | None = None
    sleeper_prop: str | None = None
    ballast_prop: str | None = None

    def __post_init__(self):
        """Check that everything to be shown is supported and belongs to the track."""
        if self.dof not in _DOF_PROPS:
            msg = f"Unknown degree of freedom '{self.dof}'. Choose from {', '.join(_DOF_PROPS)}."
            raise ValueError(msg)
        if self.excit is not None:
            if not isinstance(self.excit, (GaussianImpulse, RandomForce)):
                msg = f'Showing an excitation of type {type(self.excit).__name__} is not supported.'
                raise TypeError(msg)
            if isinstance(self.excit, RandomForce) and self.bound is None:
                msg = 'A boundary (bound) is required to show the start position of a moving excitation.'
                raise ValueError(msg)
        if self.discr is not None and self.discr.track is not self.track:
            msg = 'The grid (discr) belongs to a different track.'
            raise ValueError(msg)
        if self.discr is not None and self.bound is not None and self.discr.bound is not self.bound:
            msg = 'The boundary (bound) is not the one of the grid (discr): pass bound=discr.bound.'
            raise ValueError(msg)
        for post in self._posts:
            self._check_post(post)

    def _check_post(self, post):
        """Check that the measurement positions of a postprocessing instance can be shown."""
        if not isinstance(post, (TrackResponse, TrackDecayRate)):
            msg = f'Showing measurement positions of type {type(post).__name__} is not supported.'
            raise TypeError(msg)
        track = getattr(post.result, 'track', None)
        if track is not None and track is not self.track:
            msg = 'The postprocessing (post) belongs to a different track.'
            raise ValueError(msg)
        if post.x_eval is None:
            msg = 'The track response has no fixed position (moving excitation or analytical result).'
            raise ValueError(msg)
        if isinstance(post, TrackDecayRate) and np.size(post.x_eval) == 0:
            msg = 'The track decay rate has no measurement positions (no result).'
            raise ValueError(msg)

    def plot(self, ax=None, x_range=None, scroll=True, hover=True, damping=False, ramp=False):
        """Plot the schematic of the track.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Existing axes to plot on. If None, a new figure is created; it is taller if more is
            shown above or below the track (e.g. an excitation).
        x_range : tuple[float, float], optional
            Section of the track to be shown :math:`[m]`. If None, a 10 m section at the start of
            the track is shown, or the whole track if ``scroll`` is False.
        scroll : bool, default=True
            If True, the shown section can be moved along the track with a slider below the
            plot or with the mouse wheel, and buttons right of the plot switch the degree of
            freedom of the shown support properties (unless all of them are given explicitly).
            Further buttons show or hide the grid nodes, the measurement positions, the damping
            profiles and the ramp, as far as they are available.
            Requires an interactive matplotlib backend (e.g. a separate plot window or
            ``%matplotlib widget`` in Jupyter). Static outputs only show the initial state.
        hover : bool, default=True
            If True and ``scroll`` is True, hovering over a support block shows all values of its
            component (e.g. of a pad) next to it; the property represented by the color
            intensity is marked. Likewise, hovering over a damping profile shows the values of
            the boundary, e.g. the maximum damping coefficient and the polynomial exponent, and
            hovering over the ramp shows its range and the values of the moving excitation.
        damping : bool, default=False
            If True, the damping profiles of the boundary domains are drawn above the rail. Their
            height is proportional to the damping coefficient, which rises from zero at the inner
            edge of a boundary domain to its maximum at the track end. Requires ``bound``. With
            the buttons of ``scroll``, it only gives whether the profiles are shown at first.
        ramp : bool, default=False
            If True, the force of a moving excitation is drawn above the rail along the path of
            the wheel, from its start position to its position at the end of the simulation. The
            height is proportional to the force relative to the full force: it ramps up at the
            start to avoid an initial impulse. Requires a moving excitation
            (:class:`~rolland.excitation.RandomForce`) and ``discr``, whose simulation time
            gives the path. With the buttons of ``scroll``, it only gives whether the ramp is
            shown at first.

        Returns
        -------
        matplotlib.axes.Axes
            The axes containing the schematic.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError as e:
            msg = 'matplotlib is required for plotting.'
            raise ImportError(msg) from e
        if damping and self.bound is None:
            msg = 'A boundary (bound) is required to show the damping profiles.'
            raise ValueError(msg)
        if ramp and not isinstance(self.excit, RandomForce):
            msg = 'A moving excitation (excit) is required to show the ramp.'
            raise ValueError(msg)
        if ramp and self.discr is None:
            msg = 'A grid (discr) is required to show the ramp: its simulation time gives the path of the wheel.'
            raise ValueError(msg)
        # With buttons, the elements are drawn whenever available; damping and ramp give whether
        # they are shown at first.
        toggles = self._toggles(damping, ramp) if scroll else {}
        draw_damping = damping or 'damping' in toggles
        ramp_profile = self._ramp() if ramp or 'ramp' in toggles else None

        l_track = self.track.l_track
        if x_range is None:
            x_range = (0.0, min(_SCROLL_WINDOW, l_track)) if scroll else (0.0, l_track)
        # No slider if the whole track is shown anyway, no buttons if nothing shown depends on them
        has_slider = scroll and x_range[1] - x_range[0] < l_track
        has_dof_buttons = scroll and self._dof_dependent

        z_bottom, z_top = self._z_limits(draw_damping)
        if ax is None:
            width = _FIG_SIZE[0] + (_FIG_WIDTH_PANEL[bool(toggles)] if has_dof_buttons or toggles else 0)
            height = _FIG_SIZE[1] + _FIG_HEIGHT_PER_Z * (z_top - z_bottom - (_Z_TOP - _Z_BOTTOM_GROUND))
            fig, ax = plt.subplots(figsize=(width, height + (_FIG_HEIGHT_SCROLL if has_slider else 0)),
                                   layout='constrained')
            # Extra padding: the layout does not account for the frames of the labels.
            fig.get_layout_engine().set(w_pad=0.1)

        # Before the colorbars, which are then placed between the plot and the buttons.
        dof_panel, element_panel = _button_panel(ax, has_dof_buttons, toggles)
        slots = self._reserve_dof_space(ax) if has_dof_buttons else None
        blocks, dof_artists, static = self._draw_static(ax, slots, draw_damping, ramp_profile)
        elements = _Elements(static=static, window=self._draw_window(ax, x_range, ramp_profile))
        if has_slider:
            self._add_scroll(ax, x_range, elements, ramp_profile)
        buttons = self._add_dof_buttons(ax, dof_panel, slots, blocks, dof_artists) if has_dof_buttons else None
        if toggles:
            _add_element_buttons(ax, element_panel, elements, toggles)
        if scroll and hover:
            self._add_hover(ax, elements, buttons, ramp_profile)

        ax.set_xlim(x_range)
        ax.set_ylim(z_bottom, z_top)
        ax.set_yticks([])
        ax.spines[['left', 'right', 'top']].set_visible(False)
        ax.set_xlabel('Track position [m]')
        return ax

    def _draw_static(self, ax, slots=None, damping=False, ramp=None) -> tuple[list, list, dict]:
        """Draw everything that does not depend on the shown section.

        Returns the blocks of the support layers, the other artists that depend on the degree
        of freedom and the artists of the elements by name (see _Elements).
        """
        l_track = self.track.l_track
        is_slab = isinstance(self.track, SlabSingleRailTrack)
        elements = {}

        if self.bound is not None:
            _draw_boundary(ax, l_track, self.bound)
            if damping:
                elements['damping'] = _draw_damping(ax, l_track, self.bound)
        _draw_ground(ax, l_track)
        # The blocks are the same in any degree of freedom, only their colors change.
        blocks = [_draw_blocks(ax, layer) for layer in self._collect_layers(self.dof)]
        dof_artists = self._draw_supports(ax, self.dof, blocks, slots)
        if is_slab:
            _draw_rigid_slab(ax, l_track)
        positions = self._positions
        if positions is not None:
            label = 'Mounting distance' if is_slab else 'Sleeper spacing'
            _draw_spacing_label(ax, positions, label)
        rail_text = 'Rail'
        if self.discr is not None:
            grid = self.discr.grid
            rail_text += f'\n{grid.shape[0]} nodes, Δx = {grid.spacing[0]:.4g} m'
        rail_label = _draw_rail(ax, l_track, rail_text)
        if ramp is not None:  # Below the wheel
            elements['ramp'] = _draw_ramp(ax, ramp)
        if isinstance(self.excit, RandomForce):
            _draw_wheel(ax, self.bound.l_bound, self.excit.v)
        elif isinstance(self.excit, GaussianImpulse):
            _draw_force(ax, self.excit.x_excit, self.excit.force_dir)
        if self._posts:  # After the excitation: shorter arrows on top of longer ones.
            elements['post'] = self._draw_posts(ax, rail_label)
        return blocks, dof_artists, elements

    def _draw_posts(self, ax, rail_label) -> list:
        """Draw the measurement positions of all postprocessing instances with their common label.

        Returns the arrows and the label. An invisible copy of the label keeps its space in the
        layout if they are hidden.
        """
        artists, lines = [], []
        for k, post in enumerate(self._posts):
            color = _POST_COLORS[k % len(_POST_COLORS)]
            length = max(_POST_ARROW_LENGTH - k * _POST_ARROW_STEP, _POST_ARROW_MIN)
            arrows, text = _draw_measurement(ax, post, color, length)
            artists += arrows
            lines.append((color, text))
        _hide(_post_label(ax, lines, rail_label))
        return [*artists, _post_label(ax, lines, rail_label)]

    def _draw_supports(self, ax, dof, blocks, slots=None) -> list:
        """Color and label the blocks of the support layers with the properties of a DOF.

        Returns the labels and braces; the colorbars are drawn into the slots, if given.
        """
        layers = self._collect_layers(dof)
        artists = []
        for layer, layer_blocks in zip(layers, blocks, strict=True):
            layer_blocks.set_facecolor(_tint(layer.color, _alphas(layer.values)))
            artists.append(_label(ax, sum(layer.z) / 2, _layer_text(layer)))
        artists += _draw_braces(ax, layers)
        if slots is None:
            # Each new colorbar is placed between the plot and the previous ones; reversed order
            # puts the colorbars in the order of the layers (top layer next to the plot).
            for layer in reversed(layers):
                if layer.varies:
                    _show_colorbar(_add_colorbar(ax, layer), layer)
        else:
            for layer in layers:
                if layer.label in slots:
                    _fill_slot(slots[layer.label], layer)
        return artists

    def _reserve_dof_space(self, ax) -> dict:
        """Reserve the space that the support layers need in any degree of freedom.

        Adds invisible labels and an invisible brace for all degrees of freedom. Returns a
        colorbar slot for each layer that varies in any of them, by layer name.
        """
        layers_by_dof = [self._collect_layers(dof) for dof in _DOF_PROPS]
        _reserve_label_space(ax, layers_by_dof)
        varying = [[layer for layer in layers if layer.varies] for layers in layers_by_dof]
        if any(varying):
            for artist in _draw_brace(ax, _Z_BALLAST[0], _Z_PAD[1]):
                _hide(artist)

        # Created like the colorbars, in reversed order (top layer next to the plot).
        names = {layer.label for layers in varying for layer in layers}
        slots = {layer.label: _ColorbarSlot(cbar=_add_colorbar(ax, layer, cax=make_axes(ax, **_COLORBAR)[0]))
                 for layer in reversed(layers_by_dof[0]) if layer.label in names}
        # Labels beyond the widest tick labels of all degrees of freedom
        for layers in varying:
            for layer in layers:
                slot = slots[layer.label]
                _show_colorbar(slot.cbar, layer)
                slot.label_distance = max(slot.label_distance, _ticklabel_extent(slot.cbar.ax) + _COLORBAR_LABEL_PAD)
        # A rotated line of text: the placeholder is as wide as the label in any degree of freedom.
        for slot in slots.values():
            cax = slot.cbar.ax
            slot.placeholder = cax.text(1, 0.5, cax.get_ylabel(), transform=slot.label_pos, rotation=90,
                                        rotation_mode='anchor', ha='center', va='top', fontsize='small', color='none')
        return slots

    def _draw_window(self, ax, x_range, ramp=None) -> dict:
        """Draw the elements that depend on the shown section and return their artists by name."""
        elements = {}
        positions = self._positions
        if positions is not None:
            in_range = (positions >= x_range[0]) & (positions <= x_range[1])
            if np.count_nonzero(in_range) <= _MAX_DETAIL_MOUNTS:
                elements['mounts'] = [ax.vlines(positions[in_range], 0, _Z_RAIL[0], colors='k',
                                                linestyles='dashed', linewidth=0.5, alpha=0.4),
                                      *_draw_spacing_dims(ax, positions, x_range)]
        if self.discr is not None:
            # Number of nodes in the left and right boundary domain, marked only if they are shown
            border = self.discr.bound_dom.border[0] if self.bound is not None else (0, 0)
            elements['nodes'] = _draw_nodes(ax, self._nodes, border, x_range)
        if self.bound is not None:
            elements['bound'] = _label_boundary(ax, self.track.l_track, self.bound, x_range)
        if ramp is not None:
            elements['ramp'] = _label_ramp(ax, ramp, x_range)
        return elements

    def _add_scroll(self, ax, x_range, elements, ramp=None):
        """Add a slider and mouse wheel control that move the shown section along the track."""
        from matplotlib.widgets import Slider

        width = x_range[1] - x_range[0]
        slider = Slider(ax.inset_axes((0.0, -0.25, 1.0, 0.05)), 'Section', 0.0, self.track.l_track - width,
                        valinit=x_range[0], initcolor='none')

        def show(start):
            elements.replace_window(self._draw_window(ax, (start, start + width), ramp))
            ax.set_xlim(start, start + width)
            slider.valtext.set_text(f'{start:.1f} … {start + width:.1f} m')
            ax.figure.canvas.draw_idle()

        def on_wheel(event):
            if event.inaxes is not ax:
                return
            step = _SCROLL_STEP * width if event.button == 'up' else -_SCROLL_STEP * width
            start = np.clip(slider.val + step, slider.valmin, slider.valmax)
            if start != slider.val:  # no redraw at the track ends
                slider.set_val(start)

        slider.valtext.set_text(f'{x_range[0]:.1f} … {x_range[1]:.1f} m')
        slider.on_changed(show)
        # The canvas keeps this callback, and with it the slider, alive.
        ax.figure.canvas.mpl_connect('scroll_event', on_wheel)

    def _add_dof_buttons(self, ax, panel, slots, blocks, dof_artists):
        """Add buttons that switch the degree of freedom of the shown support properties."""
        from matplotlib.widgets import RadioButtons

        dofs = list(_DOF_PROPS)
        buttons = RadioButtons(panel, dofs, active=dofs.index(self.dof))
        panel.set_title('DOF', fontsize='small')

        def show(dof):
            for artist in dof_artists:
                artist.remove()
            dof_artists[:] = self._draw_supports(ax, dof, blocks, slots)
            ax.figure.canvas.draw_idle()

        buttons.on_clicked(show)
        # The canvas holds the buttons only weakly; the panel keeps them alive.
        panel.dof_buttons = buttons
        return buttons

    def _add_hover(self, ax, elements, buttons=None, ramp=None):
        """Show the values under the mouse in a box next to it.

        Over a block, the box shows the values of its support component; the buttons of the
        degrees of freedom, if given, select the marked property. Over a damping profile, the box
        shows the values of the boundary, over the ramp its values and those of the moving
        excitation; both only while they are shown (see elements).
        """
        canvas = ax.figure.canvas
        layers = self._collect_layers(self.dof)  # positions and components, the same in any DOF
        discrete = self._positions is not None
        l_track = self.track.l_track
        # Created once and then only updated: adding or removing an artist would redraw the whole
        # figure in interactive mode.
        box = _hover_box(ax)
        hit = None  # shown values, see _hit
        background = None  # figure without the box, onto which only the box is drawn (blitting)

        def show(new_hit, x=None):
            """Show the values of a hit (None: none), drawing only the box onto the background."""
            nonlocal hit
            if new_hit == hit or background is None:
                return
            hit = new_hit
            if hit is not None and hit[0] == 'block':
                dof = buttons.value_selected if buttons is not None else self.dof
                _show_values(box, layers[hit[1]], hit[2], self._props(dof)[hit[1]], discrete, x)
            elif hit is not None and hit[0] == 'ramp':
                _show_ramp(box, ramp, x)
            elif hit is not None:
                _show_boundary(box, self.bound, hit[1], l_track, x)
            box.set_visible(hit is not None)
            canvas.restore_region(background)
            ax.draw_artist(box)
            canvas.blit(ax.figure.bbox)

        def on_move(event):
            if event.inaxes is ax:
                # The damping profiles and the ramp count only while they are shown.
                bound = self.bound if elements.shown('damping') else None
                shown_ramp = ramp if elements.shown('ramp') else None
                show(_hit(layers, l_track, bound, shown_ramp, event.xdata, event.ydata), event.xdata)
            else:
                show(None)

        def on_draw(_):
            nonlocal background
            background = canvas.copy_from_bbox(ax.figure.bbox)
            ax.draw_artist(box)  # nothing if hidden

        def on_xlim_changed(_):
            # The section moves, the box would be at a wrong position; the next full draw follows.
            nonlocal hit
            hit = None
            box.set_visible(False)

        # The canvas and the axes keep these callbacks alive.
        canvas.mpl_connect('motion_notify_event', on_move)
        canvas.mpl_connect('figure_leave_event', lambda _: show(None))
        canvas.mpl_connect('draw_event', on_draw)
        ax.callbacks.connect('xlim_changed', on_xlim_changed)

    @property
    def _positions(self):
        """Sorted mounting positions for discrete support, None for continuous support."""
        if isinstance(self.track, (DiscrSlabSingleRailTrack, DiscrBallastedSingleRailTrack)):
            return np.array(sorted(self.track.mount_prop))
        return None

    def _z_limits(self, damping=False):
        """Lower and upper limit of the vertical layout."""
        positions = self._positions
        spacing_dims = positions is not None and _spacings_vary(np.diff(positions))  # below the ground
        # Space above the rail for the force or measurement arrows and for the boundary labels
        z_top = _Z_TOP if self.excit is None and not self._posts else _Z_TOP_EXCIT
        if self.bound is not None:
            if damping:
                # The damping profiles lie beside the arrows (in the boundary domains), below the
                # labels.
                z_top = max(z_top, _Z_RAIL[-1] + _Z_DAMPING + _Z_DAMPING_GAP)
            z_top += _Z_LABEL_ROW
        return (_Z_BOTTOM if spacing_dims else _Z_BOTTOM_GROUND), z_top

    def _ramp(self) -> _Ramp:
        """Return the ramp of the moving excitation over the simulation time of the grid."""
        t = np.arange(self.discr.nt) * self.discr.dt
        # From the start position of the wheel; at the track end, the wheel stops.
        x = np.minimum(self.bound.l_bound + self.excit.v * t, self.track.l_track)
        return _Ramp(excit=self.excit, t=t, x=x, factor=_ramp_factor(self.discr.nt))

    @property
    def _nodes(self):
        """Positions of the grid nodes, None without grid."""
        if self.discr is None:
            return None
        grid = self.discr.grid
        return grid.origin[0] + np.arange(grid.shape[0]) * grid.spacing[0]

    @property
    def _posts(self) -> list:
        """Postprocessing instances whose measurement positions are shown."""
        if self.post is None:
            return []
        return list(self.post) if isinstance(self.post, (list, tuple)) else [self.post]

    def _props(self, dof) -> tuple[str, str, str]:
        """Shown pad, sleeper and ballast property: the explicit one, else the one of the DOF."""
        explicit = (self.pad_prop, self.sleeper_prop, self.ballast_prop)
        return tuple(default if prop is None else prop for prop, default in zip(explicit, _DOF_PROPS[dof],
                                                                                   strict=True))

    def _toggles(self, damping=False, ramp=False) -> dict[str, bool]:
        """Elements available for buttons by name, with whether they are shown at first."""
        available = {
            'nodes': (self.discr is not None, True),
            'post': (bool(self._posts), True),
            'damping': (self.bound is not None, damping),
            'ramp': (isinstance(self.excit, RandomForce) and self.discr is not None, ramp),
        }
        return {name: shown for name, (is_available, shown) in available.items() if is_available}

    @property
    def _dof_dependent(self) -> bool:
        """Whether a shown support property is given by the degree of freedom."""
        if isinstance(self.track, SlabSingleRailTrack):  # pads only
            return self.pad_prop is None
        return None in (self.pad_prop, self.sleeper_prop, self.ballast_prop)

    def _collect_layers(self, dof) -> list[_Layer]:
        """Collect the support layers of the track from top to bottom."""
        pad_prop, sleeper_prop, ballast_prop = self._props(dof)
        track = self.track
        is_slab = isinstance(track, SlabSingleRailTrack)
        x = self._positions
        discrete = x is not None

        if discrete:
            pads, sleepers, ballasts = zip(*(track.mount_prop[pos] for pos in x), strict=True)
            # Equal blocks that do not touch, even at the smallest mounting distance.
            min_spacing = np.diff(x).min() if x.size > 1 else 1.0
            width = np.full(x.shape, _BLOCK_WIDTH * min_spacing)
            sleeper_label = 'Sleeper'
        else:
            # Continuous support: one block over the whole track length.
            x = np.array([track.l_track / 2])
            pads, sleepers, ballasts = (track.pad,), (track.slab,), (getattr(track, 'ballast', None),)
            width = np.array([track.l_track])
            sleeper_label = 'Slab'

        layers = [
            _Layer(label='Pad', color=_COLORS['pad'], z=_Z_PAD, prop=pad_prop, unit=_unit(pad_prop, discrete),
                   x=x, width=width, components=pads, values=_values(pads, pad_prop)),
        ]
        if not is_slab:
            layers += [
                _Layer(label=sleeper_label, color=_COLORS['sleeper'], z=_Z_SLEEPER, prop=sleeper_prop,
                       unit=_unit(sleeper_prop, discrete), x=x, width=width, components=sleepers,
                       values=_values(sleepers, sleeper_prop)),
                _Layer(label='Ballast', color=_COLORS['ballast'], z=_Z_BALLAST, prop=ballast_prop,
                       unit=_unit(ballast_prop, discrete), x=x, width=width, components=ballasts,
                       values=_values(ballasts, ballast_prop)),
            ]
        return layers


def _values(components, prop) -> np.ndarray:
    """Return the values of a property for all components."""
    try:
        return np.array([getattr(component, prop) for component in components], dtype=float)
    except (AttributeError, TypeError) as e:
        msg = f"'{prop}' is not a numeric attribute of {type(components[0]).__name__}."
        raise ValueError(msg) from e


def _unit(prop, discrete) -> str:
    """Return the unit of a property for discrete or continuous support ('' if unknown)."""
    return _UNITS.get(prop, ('', ''))[0 if discrete else 1]


def _alphas(values) -> np.ndarray:
    """Map values linearly to color intensities (lowest value -> lightest)."""
    vmin, vmax = values.min(), values.max()
    if np.isclose(vmin, vmax):
        return np.full(values.shape, _ALPHA_CONST)
    return _ALPHA_RANGE[0] + (_ALPHA_RANGE[1] - _ALPHA_RANGE[0]) * (values - vmin) / (vmax - vmin)


def _tint(color, alpha) -> np.ndarray:
    """Return the opaque mix of a color with white (alpha=1: pure color), also for many alphas."""
    alpha = np.asarray(alpha)[..., np.newaxis]
    return np.array(to_rgb(color)) * alpha + (1 - alpha)


def _si_exponent(value, unit) -> int:
    """Return the exponent of the SI prefix for a value (no prefix below 1000 and for masses)."""
    if abs(value) < _PREFIX_MIN or unit.startswith('kg'):
        return 0
    return min(3 * int(np.log10(abs(value)) // 3), 30)


def _fmt(value, unit='') -> str:
    """Format a value with SI prefix and unit, e.g. '120 MN/m'."""
    exponent = _si_exponent(value, unit)
    return f'{value / 10**exponent:.4g} {EngFormatter.ENG_PREFIXES[exponent]}{unit}'.strip()


def _label(ax, z, text):
    """Add a boxed label right of the track at height z and return it."""
    return ax.text(1.01, z, text, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize='small',
                   bbox={'boxstyle': 'square,pad=0.3', 'fc': 'white', 'ec': 'black', 'lw': 0.8}, clip_on=False)


def _hide(artist):
    """Make a text, patch or box of texts invisible; it keeps its space in the layout."""
    if isinstance(artist, AnnotationBbox):
        artist.patch.set_color('none')
        for text in artist.offsetbox.findobj(Text):
            _hide(text)
        return
    artist.set_color('none')
    if hasattr(artist, 'set_bbox'):
        artist.set_bbox(None)


def _reserve_label_space(ax, layers_by_dof):
    """Add an invisible label per layer that keeps the space of its labels in any DOF."""
    texts = {}  # label texts of each layer by its height
    for layers in layers_by_dof:
        for layer in layers:
            texts.setdefault(sum(layer.z) / 2, set()).add(_layer_text(layer))
    # All labels of a layer start with its name: the widest one (on a tie the one with the value
    # line) covers the others.
    for z, candidates in texts.items():
        labels = [_label(ax, z, text) for text in candidates]
        widest = max(labels, key=lambda label: tuple(label.get_window_extent().size))
        for label in labels:
            if label is not widest:
                label.remove()
        _hide(widest)


def _post_label(ax, lines, rail_label) -> AnnotationBbox:
    """Add one boxed label for all measurement positions directly above the rail label; return it.

    Each line is given as (color, text) and led by an arrow symbol in this color.
    """
    rows = [HPacker(children=[TextArea('↓', textprops={'color': color, 'fontsize': 'small'}),
                              TextArea(text, textprops={'fontsize': 'small'})], align='baseline', pad=0, sep=3)
            for color, text in lines]
    # Placed in points relative to the rail label, so that both never overlap.
    return ax.add_artist(AnnotationBbox(VPacker(children=rows, align='left', pad=0, sep=2), (0, 1),
                                        xycoords=rail_label, xybox=(0, _POST_LABEL_GAP), boxcoords='offset points',
                                        box_alignment=(0, 0), pad=0.3, fontsize='small',
                                        bboxprops={'fc': 'white', 'ec': 'black', 'lw': 0.8}, annotation_clip=False))


def _numeric_values(component) -> list[tuple[str, float]]:
    """Return the numeric attributes of a component as (name, value) in the order of its fields."""
    values = [(field.name, getattr(component, field.name, None)) for field in fields(component)]
    return [(name, value) for name, value in values if isinstance(value, Real) and not isinstance(value, bool)]


def _hit_block(layers, x, z) -> tuple[int, int] | None:
    """Return the indices of the layer and of the block at (x, z), None if there is no block."""
    for i, layer in enumerate(layers):
        if layer.z[0] <= z <= layer.z[1]:
            # The blocks of a layer do not overlap: only the neighbors of x can contain it.
            k = int(np.searchsorted(layer.x, x))
            for j in (k - 1, k):
                if 0 <= j < layer.x.size and abs(x - layer.x[j]) <= layer.width[j] / 2:
                    return i, j
    return None


def _hit(layers, l_track, bound, ramp, x, z) -> tuple | None:
    """Return what is at (x, z), None if there are no values to show there.

    A block is given as ('block', layer index, block index), the ramp as ('ramp',), a damping
    profile as ('bound', index of the boundary domain). The ramp and the damping profiles count
    only if given; each profile covers its range from the top of the rail up to its maximum
    height. The ramp is drawn on top of the damping profiles.
    """
    block = _hit_block(layers, x, z)
    if block is not None:
        return ('block', *block)
    if ramp is not None and _Z_RAIL[-1] <= z <= _Z_RAIL[-1] + _Z_RAMP and ramp.x[0] <= x <= ramp.x[-1]:
        return ('ramp',)
    if bound is not None and _Z_RAIL[-1] <= z <= _Z_RAIL[-1] + _Z_DAMPING:
        for i, (x0, x1) in enumerate(_boundary_domains(l_track, bound.l_bound)):
            if x0 <= x <= x1:
                return ('bound', i)
    return None


def _hover_box(ax) -> AnnotationBbox:
    """Add an empty, invisible box for the values of a component or boundary and return it.

    The box is drawn on its own onto the figure (blitting) and does not affect the layout.
    """
    rows = [TextArea('', textprops={'fontsize': 'small', 'fontweight': 'bold'}),  # title
            TextArea('', textprops={'fontsize': 'small'})]  # values
    box = AnnotationBbox(VPacker(children=rows, align='left', pad=0, sep=2), (0, 0), boxcoords='offset points',
                         box_alignment=(0, 0.5), pad=0.3, fontsize='small',
                         bboxprops={'fc': 'white', 'ec': 'black', 'lw': 0.8}, annotation_clip=False)
    box.set_animated(True)
    box.set_in_layout(False)
    box.set_visible(False)
    return ax.add_artist(box)


def _show_values(box, layer, index, prop, discrete, x):
    """Fill the box with the values of the component of a block and place it next to position x.

    The shown property is marked.
    """
    title, values = box.offsetbox.get_children()
    title.set_text(f'{layer.label} {index + 1} of {layer.x.size}, x = {layer.x[index]:.4g} m' if discrete
                   else layer.label)
    values.set_text('\n'.join(f'{name} = {_fmt(value, _unit(name, discrete))}' + (' ◀' if name == prop else '')
                              for name, value in _numeric_values(layer.components[index])))
    _place_box(box, x, sum(layer.z) / 2)


def _show_boundary(box, bound, index, l_track, x):
    """Fill the box with the values of the boundary and place it next to position x.

    The index selects the boundary domain (left, right) given in the title.
    """
    x0, x1 = _boundary_domains(l_track, bound.l_bound)[index]
    title, values = box.offsetbox.get_children()
    title.set_text(f'PML {("left", "right")[index]}, {x0:.4g} … {x1:.4g} m')
    values.set_text('\n'.join(f'{name} = {_sci(value)} {_BOUND_UNITS.get(name, "")}'.rstrip()
                              for name, value in _numeric_values(bound)))
    _place_box(box, x, _Z_RAIL[-1] + _Z_DAMPING / 2)


def _show_ramp(box, ramp, x):
    """Fill the box with the values of the ramp and of the moving excitation; place it next to x."""
    end = ramp.end
    title, values = box.offsetbox.get_children()
    title.set_text(f'Ramp, {ramp.x[0]:.4g} … {ramp.x[end]:.4g} m ({ramp.t[end]:.4g} s)')
    lines = [f'end of simulation: x = {ramp.x[-1]:.4g} m ({ramp.t[-1]:.4g} s)']
    lines += [f'{name} = {_fmt(value, _EXCIT_UNITS.get(name, ""))}' for name, value in _numeric_values(ramp.excit)]
    values.set_text('\n'.join(lines))
    _place_box(box, x, _Z_RAIL[-1] + _Z_RAMP / 2)


def _place_box(box, x, z):
    """Place the filled box next to the point (x, z).

    In the right half of the plot, the box is left of x. It is shifted down or up where it would
    extend beyond the figure (top-aligned if it is taller).
    """
    box.xy = (x, z)
    box.xybox = (_HOVER_GAP, 0)
    ax = box.axes
    extent = box.get_window_extent()  # in pixels
    # The box is aligned at its left edge: shifted by its width to be left of x
    dx = -_HOVER_GAP - extent.width * 72 / ax.figure.dpi if x > sum(ax.get_xlim()) / 2 else _HOVER_GAP
    dy = np.clip(0, -extent.y0, ax.figure.bbox.height - extent.y1) * 72 / ax.figure.dpi
    box.xybox = (dx, dy)


def _boundary_domains(l_track, l_bound):
    """Return the boundary domains at both track ends as (start, end)."""
    return ((0.0, l_bound), (l_track - l_bound, l_track))


def _draw_boundary(ax, l_track, bound):
    """Shade the boundary domains at both track ends."""
    l_bound = bound.l_bound
    for x0, x1 in _boundary_domains(l_track, l_bound):
        ax.axvspan(x0, x1, facecolor='gray', alpha=0.15, edgecolor='none', zorder=0)
    for inner in (l_bound, l_track - l_bound):
        ax.axvline(inner, color='gray', linestyle='-.', linewidth=0.8, zorder=0)


def _draw_damping(ax, l_track, bound) -> list:
    """Draw the damping profiles above the rail, rising towards the track ends; return them.

    The height is proportional to the damping coefficient sigma = a (d / l_bound)^m, with the
    distance d from the inner edge of the boundary domain; it reaches _Z_DAMPING at the track end.
    """
    depth = np.linspace(0, bound.l_bound, _DAMPING_SAMPLES)
    z = _Z_RAIL[-1] + _Z_DAMPING * (depth / bound.l_bound) ** bound.m
    artists = []
    for x in (bound.l_bound - depth, l_track - bound.l_bound + depth):
        artists.append(ax.fill_between(x, _Z_RAIL[-1], z, facecolor='gray', alpha=0.3, edgecolor='none'))
        artists += ax.plot(x, z, color='gray', linewidth=1.2)
    return artists


def _label_boundary(ax, l_track, bound, x_range) -> list:
    """Label the visible parts of the boundary domains and return the labels."""
    text = f'PML ({bound.l_bound:g} m)'
    labels = []
    for x0, x1 in _boundary_domains(l_track, bound.l_bound):
        lo, hi = max(x0, x_range[0]), min(x1, x_range[1])
        if lo < hi:
            # Inside the axes (top edge), so that an axes title does not overlap.
            labels.append(ax.text((lo + hi) / 2, 0.98, text, transform=ax.get_xaxis_transform(), ha='center',
                                  va='top', fontsize='small'))
    return labels


def _sci(value) -> str:
    """Format a value, from 1000 on in scientific notation (mathtext), e.g. '7' or '2.5·10^5'."""
    if abs(value) < _PREFIX_MIN:
        return f'{value:.4g}'
    mantissa, exponent = f'{value:.3e}'.split('e')
    mantissa, exponent = mantissa.rstrip('0').rstrip('.'), int(exponent)
    power = f'10^{{{exponent}}}'
    return f'${power}$' if mantissa == '1' else f'${mantissa} \\cdot {power}$'


def _draw_ground(ax, l_track):
    """Draw the hatched ground below the track."""
    ax.add_patch(Rectangle((0, _Z_GROUND), l_track, -_Z_GROUND, facecolor='none', edgecolor='k', hatch='////',
                           linewidth=0))
    ax.hlines(0, 0, l_track, colors='k', linewidth=1.5)


def _draw_blocks(ax, layer) -> PolyCollection:
    """Draw the blocks of a support layer without colors and return them."""
    x0, x1 = layer.x - layer.width / 2, layer.x + layer.width / 2
    z0, z1 = (np.full(layer.x.shape, z) for z in layer.z)
    # Corners of all blocks at once, shape (blocks, 4, 2)
    corners = np.stack([np.column_stack((x0, x1, x1, x0)), np.column_stack((z0, z0, z1, z1))], axis=-1)
    return ax.add_collection(PolyCollection(corners, edgecolors='none'))


def _layer_text(layer) -> str:
    """Return the label text of a layer: the name, and the value if it is constant."""
    return layer.label if layer.varies else f'{layer.label}\n{layer.prop} = {_fmt(layer.values[0], layer.unit)}'


def _draw_rigid_slab(ax, l_track):
    """Draw the rigid slab of a slab track."""
    ax.add_patch(Rectangle((0, 0), l_track, _Z_SLEEPER[1], facecolor='lightgray', edgecolor='k', hatch='..',
                           linewidth=0.8))
    _label(ax, _Z_SLEEPER[1] / 2, 'Slab (rigid)')


def _draw_rail(ax, l_track, label):
    """Draw the rail (foot, web and head) over the whole track length and return its label."""
    gradient = np.linspace(0, 1, 64)[:, np.newaxis]
    for z_bottom, z_top, colors in _RAIL_PARTS:
        cmap = LinearSegmentedColormap.from_list('rail', colors)
        ax.imshow(gradient, cmap=cmap, alpha=0.7, origin='lower', extent=(0, l_track, z_bottom, z_top),
                  aspect='auto', interpolation='bilinear')
    ax.hlines(_Z_RAIL, 0, l_track, colors='k', linewidth=0.6)
    return _label(ax, (_Z_RAIL[0] + _Z_RAIL[-1]) / 2, label)


def _draw_nodes(ax, nodes, border, x_range) -> list:
    """Draw the visible grid nodes on the rail if they are few enough; return the artists.

    The first and last nodes as given by border (left, right) lie in the boundary domains
    and are drawn hollow.
    """
    visible = (nodes >= x_range[0]) & (nodes <= x_range[1])
    if np.count_nonzero(visible) > _MAX_DETAIL_NODES:
        return []
    in_bound = np.zeros(nodes.shape, dtype=bool)
    in_bound[:border[0]] = True
    in_bound[nodes.size - border[1]:] = True

    artists = []
    for shown, face in ((visible & ~in_bound, 'k'), (visible & in_bound, 'white')):
        if shown.any():
            artists += ax.plot(nodes[shown], np.full(np.count_nonzero(shown), _Z_NODES), linestyle='none',
                               marker='o', markersize=2.5, markerfacecolor=face, markeredgecolor='k',
                               markeredgewidth=0.5)
    return artists


def _requested_positions(post) -> np.ndarray:
    """Return the requested measurement positions of a postprocessing instance.

    The evaluated grid nodes (x_eval) can lie slightly apart from them, as the node spacing of a
    simulation differs slightly from dx.
    """
    if isinstance(post, TrackDecayRate) and post.x_tdr.size:
        return post.x_excit + post.x_tdr  # The positions assumed by the TDR
    result = post.result
    if isinstance(post, TrackResponse) and getattr(result, 'store', None) == 'full':
        # The given grid index at a multiple of dx, by default the excitation position
        x = post.position_index * result.discr.dx if post.position_index is not None else result.excit.x_excit
        return np.array([x])
    return np.atleast_1d(post.x_eval)  # The same as requested (observation points, excitation position)


def _draw_measurement(ax, post, color, length) -> tuple[list, str]:
    """Draw the measurement positions of a postprocessing instance as arrows onto the rail.

    Returns the arrows and their description for the label.
    """
    x = _requested_positions(post)
    arrows = [ax.annotate('', xy=(x_pos, _Z_RAIL[-1]), xytext=(0, length), textcoords='offset points',
                          arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1.5, 'shrinkA': 0, 'shrinkB': 0})
              for x_pos in x]
    if isinstance(post, TrackDecayRate):
        return arrows, f'TDR: {x.size} positions, {x.min():.4g} … {x.max():.4g} m'
    return arrows, f'Track response: x = {x[0]:.4g} m'


def _draw_wheel(ax, x, v):
    """Draw the wheel resting on the rail at position x and its velocity."""
    r_flange = _WHEEL_PARTS[0][0] * _WHEEL_SCALE
    r_tread = _WHEEL_PARTS[1][0] * _WHEEL_SCALE
    area = DrawingArea(2 * r_flange, 2 * r_flange, clip=False)
    for radius, color in _WHEEL_PARTS:
        area.add_artist(Circle((r_flange, r_flange), radius * _WHEEL_SCALE, facecolor=color, edgecolor='k',
                               linewidth=0.5))
    # The tread (not the flange) rests on the rail head.
    alignment = (0.5, (r_flange - r_tread) / (2 * r_flange))
    wheel = AnnotationBbox(area, (x, _Z_RAIL[-1]), box_alignment=alignment, frameon=False, pad=0)
    # The wheel lies within the axes; outside the shown section it must not affect the layout.
    wheel.set_in_layout(False)
    ax.add_artist(wheel)
    ax.annotate(f'v = {v:g} m/s', xy=(x, _Z_RAIL[-1]), xytext=(r_flange + 6, r_tread), textcoords='offset points',
                ha='left', va='center', fontsize='small',
                bbox={'boxstyle': 'rarrow,pad=0.4', 'fc': '0.85', 'ec': 'none'})


def _ramp_factor(nt) -> np.ndarray:
    """Return the force of a moving excitation relative to the full force per time step.

    Mirrors the ramp hard-coded in RandomForce.calc_rnd_forcearray; to be replaced by the ramp of
    the excitation once it can be configured.
    """
    ramp_len = int(_RAMP_FRACTION * nt)
    return np.concatenate([np.linspace(1 / ramp_len, 1.0, ramp_len), np.ones(nt - ramp_len)])


def _draw_ramp(ax, ramp) -> list:
    """Draw the ramp as profile above the rail along the path of the wheel and return it.

    The height is proportional to the force relative to the full force; it reaches _Z_RAMP at the
    full force.
    """
    z = _Z_RAIL[-1] + _Z_RAMP * ramp.factor
    return [ax.fill_between(ramp.x, _Z_RAIL[-1], z, facecolor=_RAMP_COLOR, alpha=0.2, edgecolor='none'),
            *ax.plot(ramp.x, z, color=_RAMP_COLOR, linewidth=1.2)]


def _label_ramp(ax, ramp, x_range) -> list:
    """Label the visible part of the ramp above its profile and return the label."""
    lo, hi = max(ramp.x[0], x_range[0]), min(ramp.x[ramp.end], x_range[1])
    if lo >= hi:
        return []
    return [ax.annotate('Ramp', xy=((lo + hi) / 2, _Z_RAIL[-1] + _Z_RAMP), xytext=(0, 2), textcoords='offset points',
                        ha='center', va='bottom', fontsize='small', color=_RAMP_COLOR)]


def _draw_force(ax, x, direction):
    """Draw a vertical force arrow or a lateral force symbol on the rail head at position x."""
    if direction == 'lateral':
        # Lateral force acts perpendicular to the drawing plane, on the side of the rail head; the
        # label is on the left, where there are no TDR measurement positions.
        ax.annotate(r'$\odot$', xy=(x, (_Z_RAIL[2] + _Z_RAIL[3]) / 2), ha='center', va='center',
                    fontsize='large')
        ax.annotate('$F_y$', xy=(x, _Z_RAIL[-1]), xytext=(-6, 3), textcoords='offset points', ha='right',
                    va='bottom')
    else:
        ax.annotate('$F_z$', xy=(x, _Z_RAIL[-1]), xytext=(0, _FORCE_LENGTH), textcoords='offset points',
                    ha='center', va='bottom',
                    arrowprops={'arrowstyle': '-|>', 'color': 'k', 'lw': 1.5, 'shrinkA': 0, 'shrinkB': 0})


def _spacings_vary(spacings) -> bool:
    """Whether the spacings between the mounting positions differ."""
    return spacings.size > 0 and not np.isclose(spacings.min(), spacings.max())


def _draw_spacing_label(ax, positions, label):
    """Label the spacing range if the spacings vary."""
    spacings = np.diff(positions)
    if _spacings_vary(spacings):
        _label(ax, _Z_SPACING, f'{label}\n{spacings.min():.3g} … {spacings.max():.3g} m')


def _draw_spacing_dims(ax, positions, x_range) -> list:
    """Dimension the shortest and the longest visible spacing if they vary; return the artists."""
    spacings = np.diff(positions)
    artists = []
    if not _spacings_vary(spacings):
        return artists

    visible = np.flatnonzero((positions[:-1] >= x_range[0]) & (positions[1:] <= x_range[1]))
    for target in (spacings.min(), spacings.max()):
        hits = visible[np.isclose(spacings[visible], target)]
        if hits.size == 0:
            continue
        x0, x1 = positions[hits[0]], positions[hits[0] + 1]
        artists += [
            ax.vlines([x0, x1], _Z_SPACING - 0.15, _Z_GROUND, colors='k', linestyles='dotted', linewidth=0.8),
            ax.annotate('', xy=(x1, _Z_SPACING), xytext=(x0, _Z_SPACING),
                        arrowprops={'arrowstyle': '<->', 'shrinkA': 0, 'shrinkB': 0, 'lw': 0.8}),
            ax.text((x0 + x1) / 2, _Z_SPACING - 0.05, f'{target:.3g} m', ha='center', va='top', fontsize='small'),
        ]
    return artists


def _draw_braces(ax, layers) -> list:
    """Mark adjacent varying layers with a brace and return the artists."""
    artists = []
    for varies, group in groupby(layers, key=lambda layer: layer.varies):
        if varies:
            members = list(group)
            artists += _draw_brace(ax, min(m.z[0] for m in members), max(m.z[1] for m in members))
    return artists


def _draw_brace(ax, z_bottom, z_top) -> list:
    """Draw a curly brace with the label 'Variation' left of the track; return both."""
    x_open, depth = -0.01, 0.02  # in axes coordinates
    verts = [(x_open - d * depth, z_bottom + s * (z_top - z_bottom)) for d, s in _BRACE_VERTS]
    brace = ax.add_patch(PathPatch(Path(verts, _BRACE_CODES), transform=ax.get_yaxis_transform(), fill=False, lw=1,
                                   clip_on=False))
    return [brace, ax.text(x_open - 1.2 * depth, (z_bottom + z_top) / 2, 'Variation',
                           transform=ax.get_yaxis_transform(), ha='right', va='center')]


def _button_panel(ax, dofs, elements) -> tuple:
    """Add a panel right of the plot for the buttons of the degrees of freedom and of the elements.

    Returns an empty area for each kind of buttons, None if they are not needed; the degrees of
    freedom are on top.
    """
    # Rows of each area: one per button and one for the margins (see RadioButtons, CheckButtons)
    dof_rows = len(_DOF_PROPS) + 1 if dofs else 0
    element_rows = len(elements) + 1 if elements else 0
    rows = dof_rows + element_rows + (_PANEL_GAP if dofs and elements else 0)
    if rows == 0:
        return None, None
    width = _PANEL_WIDTH[bool(elements)]
    # Placed like a colorbar, so that the layout reserves space for it.
    panel, _ = make_axes(ax, location='right', fraction=_PANEL_ROW * width, shrink=_PANEL_SHRINK, aspect=rows / width)
    panel.set_axis_off()
    return (panel.inset_axes((0, 1 - dof_rows / rows, 1, dof_rows / rows)) if dofs else None,
            panel.inset_axes((0, 0, 1, element_rows / rows)) if elements else None)


def _add_element_buttons(ax, panel, elements, shown):
    """Add buttons that show or hide the elements; shown gives whether they are shown at first."""
    from matplotlib.widgets import CheckButtons

    for name, visible in shown.items():
        elements.set_visible(name, visible)
    names = list(shown)
    buttons = CheckButtons(panel, [_ELEMENT_LABELS[name] for name in names], actives=list(shown.values()))
    panel.set_title('Show', fontsize='small')

    def show(_):
        for name, visible in zip(names, buttons.get_status(), strict=True):
            elements.set_visible(name, visible)
        ax.figure.canvas.draw_idle()

    buttons.on_clicked(show)
    # The canvas holds the buttons only weakly; the panel keeps them alive.
    panel.element_buttons = buttons


def _fill_slot(slot, layer):
    """Show the colorbar of a layer in its slot if the layer varies, else keep only the space."""
    cax = slot.cbar.ax
    if layer.varies:
        _show_colorbar(slot.cbar, layer)
        cax.yaxis.set_label_coords(1, 0.5, transform=slot.label_pos)
        cax.set_axis_on()
    else:
        cax.set_axis_off()  # The placeholder keeps the space of the label.
    slot.cbar.solids.set_visible(layer.varies)
    slot.placeholder.set_visible(not layer.varies)


def _ticklabel_extent(cax) -> float:
    """Return the distance from the bar to the end of its tick labels in points."""
    right = cax.get_window_extent().x1
    ends = [label.get_window_extent().x1 for label in cax.yaxis.get_ticklabels() if label.get_text()]
    return (max(ends, default=right) - right) * 72 / cax.figure.dpi


def _add_colorbar(ax, layer, cax=None) -> Colorbar:
    """Add and return an empty vertical colorbar in the colors of a layer.

    The colorbar is placed right of the plot or drawn into the given axes.
    """
    # Same colors as the blocks of the layer.
    cmap = LinearSegmentedColormap.from_list('layer', [_tint(layer.color, alpha) for alpha in _ALPHA_RANGE])
    mappable = ScalarMappable(cmap=cmap)
    return ax.figure.colorbar(mappable, cax=cax) if cax is not None else ax.figure.colorbar(mappable, ax=ax,
                                                                                             **_COLORBAR)


def _show_colorbar(cbar, layer):
    """Show the values of a varying layer in its colorbar."""
    vmin, vmax = layer.values.min(), layer.values.max()
    # A new norm redraws the colorbar and resets its ticks and their format.
    cbar.mappable.set_norm(Normalize(vmin, vmax))

    distinct = np.unique(layer.values)
    if distinct.size <= _MAX_DISTINCT_TICKS:
        cbar.set_ticks(distinct)
    exponent = _si_exponent(max(abs(vmin), abs(vmax)), layer.unit)
    cbar.formatter = FuncFormatter(lambda value, _: f'{value / 10**exponent:.4g}')
    unit = EngFormatter.ENG_PREFIXES[exponent] + layer.unit
    cbar.set_label(f'{layer.label}: {layer.prop}' + (f' [{unit}]' if unit else ''), fontsize='small')
    cbar.ax.tick_params(labelsize='small')
