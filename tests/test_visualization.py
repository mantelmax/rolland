"""Tests for visualization module."""

import gc
from itertools import combinations
from types import SimpleNamespace

import matplotlib as mpl
import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from matplotlib.collections import PolyCollection
from matplotlib.colorbar import Colorbar
from matplotlib.colors import same_color
from matplotlib.offsetbox import AnnotationBbox, VPacker

import rolland
from rolland import visualization
from rolland.arrangement import PeriodicArrangement
from rolland.boundary import CFSPML
from rolland.components import Ballast, ContPad, DiscrPad, Slab, Sleeper
from rolland.database.rail.db_rail import rail_60E1
from rolland.domainsetup import DomSetup
from rolland.excitation import GaussianImpulse, RandomForce
from rolland.postprocessing import TrackDecayRate, TrackResponse
from rolland.track import (
    ArrangedBallastedSingleRailTrack,
    ArrangedSlabSingleRailTrack,
    ContBallastedSingleRailTrack,
    ContSlabSingleRailTrack,
    SimplePeriodicBallastedSingleRailTrack,
)
from rolland.visualization import TrackSchematic

mpl.use('Agg')

L_BOUND = 2.0  # Boundary domain length [m]
SPACINGS = (0.65, 0.5)  # Alternating mounting distances of the arranged tracks [m]
PAD_STIFFNESSES = (120e6, 700e6)  # Alternating vertical pad stiffnesses [N/m]
SLEEPER_MASSES = (150.0, 600.0)  # Alternating sleeper masses [kg]


# --- Fixtures ---------------------------------------------------------------------


def make_pad(sp_z):
    """Discrete pad with the given vertical stiffness."""
    return DiscrPad(sp_z=sp_z, sp_y=40e6, sp_x=40e6, etap_z=0.2, etap_y=0.2, etap_x=0.2, etap_r=0.2, wdthp=0.15)


def make_sleeper(ms):
    """Sleeper with the given mass."""
    return Sleeper(ms=ms, Is_x=0.059, Is_y=0.00089, Is_z=0.059, rhos=2648, lengs=2.5, wdths=0.245, heights=0.185,
                   z_st=-0.0925, z_sb=0.0925)


BALLAST = Ballast(sb_z=120e6, sb_y=120e6, sb_x=120e6, etab_z=1.0, etab_y=2.0, etab_x=2.0, etab_r=2.0)
CONT_PAD = ContPad(sp_z=200e6, sp_y=66.7e6, sp_x=66.7e6, etap_z=0.2, etap_y=0.2, etap_x=0.2, etap_r=0.2, wdthp=0.15)
SLAB = Slab(ms=500.0, Is_x=0.1, Is_y=0.0015, Is_z=0.1, rhos=2648, lengs=2.5, equ_wdths=0.245, heights=0.185,
            z_st=-0.0925, z_sb=0.0925)


@pytest.fixture(scope='module')
def varied_ballasted():
    """Ballasted track with alternating pads, sleepers and spacings (60 mounting positions)."""
    return ArrangedBallastedSingleRailTrack(
        rail=rail_60E1,
        pad=PeriodicArrangement(item=[make_pad(s) for s in PAD_STIFFNESSES]),
        sleeper=PeriodicArrangement(item=[make_sleeper(m) for m in SLEEPER_MASSES]),
        ballast=PeriodicArrangement(item=BALLAST),
        distance=PeriodicArrangement(item=list(SPACINGS)),
        num_mount=60,
        z_f=0.081,
        y_f=0.0,
    )


@pytest.fixture(scope='module')
def uniform_ballasted():
    """Ballasted track without variation."""
    return SimplePeriodicBallastedSingleRailTrack(
        rail=rail_60E1, pad=make_pad(120e6), sleeper=make_sleeper(300.0), ballast=BALLAST, distance=0.6,
        num_mount=20, z_f=0.081, y_f=0.0,
    )


@pytest.fixture(scope='module')
def varied_slab():
    """Slab track with alternating pads and mounting distances."""
    return ArrangedSlabSingleRailTrack(
        rail=rail_60E1,
        pad=PeriodicArrangement(item=[make_pad(s) for s in PAD_STIFFNESSES]),
        distance=PeriodicArrangement(item=list(SPACINGS)),
        num_mount=20,
        z_f=0.081,
        y_f=0.0,
    )


@pytest.fixture(scope='module')
def cont_ballasted():
    """Continuously supported ballasted track."""
    return ContBallastedSingleRailTrack(rail=rail_60E1, pad=CONT_PAD, slab=SLAB, ballast=BALLAST, l_track=20.0,
                                        z_f=0.081, y_f=0.0)


@pytest.fixture(scope='module')
def cont_slab():
    """Continuously supported slab track."""
    return ContSlabSingleRailTrack(rail=rail_60E1, pad=CONT_PAD, l_track=20.0, z_f=0.081, y_f=0.0)


@pytest.fixture(scope='module')
def discr(uniform_ballasted):
    """Grid of the ballasted track without variation (228 nodes)."""
    return DomSetup(track=uniform_ballasted, bound=CFSPML(l_bound=L_BOUND))


@pytest.fixture(autouse=True)
def close_figures():
    """Close all figures after each test."""
    yield
    import matplotlib.pyplot as plt

    plt.close('all')


def labels(ax):
    """Return the boxed labels right of the track."""
    return [t.get_text() for t in ax.texts if t.get_bbox_patch() is not None]


def names(ax):
    """Return the component names (first line of the boxed labels)."""
    return {label.split('\n')[0] for label in labels(ax)}


def texts(ax):
    """Return all texts of the axes."""
    return [t.get_text() for t in ax.texts]


def colorbar_axes(ax):
    """Return the shown colorbar axes of the figure."""
    return [a for a in ax.figure.axes if a.get_ylabel() and a.axison]


def scroll(ax, button, times=1):
    """Simulate mouse wheel steps over the center of the axes."""
    x, y = ax.transAxes.transform((0.5, 0.5))
    for _ in range(times):
        ax.figure.canvas.callbacks.process('scroll_event', MouseEvent('scroll_event', ax.figure.canvas, x, y,
                                                                      button=button))


def button_area(ax, title):
    """Return the area of the buttons with the given title in the panel, None without them."""
    areas = [child for a in ax.figure.axes for child in a.child_axes]
    return next((a for a in areas if a.get_title() == title), None)


def dof_panel(ax):
    """Return the area with the buttons of the degrees of freedom, None without buttons."""
    return button_area(ax, 'DOF')


def click(ax, title, text):
    """Simulate a click on the label of a button in the area with the given title."""
    ax.figure.canvas.draw()  # Positions of the labels
    label = next(t for t in button_area(ax, title).texts if t.get_text() == text)
    bbox = label.get_window_extent()
    event = MouseEvent('button_press_event', ax.figure.canvas, (bbox.x0 + bbox.x1) / 2, (bbox.y0 + bbox.y1) / 2,
                       button=1)
    ax.figure.canvas.callbacks.process('button_press_event', event)


def click_dof(ax, dof):
    """Simulate a click on the button label of a degree of freedom."""
    click(ax, 'DOF', dof)


def click_element(ax, label):
    """Simulate a click on the button label of an element."""
    click(ax, 'Show', label)


def element_buttons(ax):
    """Return whether the element buttons are checked by label, None without them."""
    area = button_area(ax, 'Show')
    if area is None:
        return None
    buttons = area.element_buttons
    return dict(zip([label.get_text() for label in buttons.labels], buttons.get_status(), strict=True))


def marker_lines(ax, marker):
    """Return the lines drawn with the given marker."""
    return [line for line in ax.lines if line.get_marker() == marker]


def arrows(ax, color):
    """Return the arrows of the given color in drawing order."""
    return [t for t in ax.texts
            if getattr(t, 'arrow_patch', None) is not None and same_color(t.arrow_patch.get_edgecolor(), color)]


def post_label(ax):
    """Return the label of the measurement positions and its lines as (arrow symbol, text)."""
    (label,) = [box for box in ax.artists if isinstance(box, AnnotationBbox) and isinstance(box.offsetbox, VPacker)
                and not box.get_animated()  # not the hover box
                and box.patch.get_edgecolor()[3] > 0]  # not the invisible placeholder
    lines = [tuple(area.get_children()[0] for area in row.get_children()) for row in label.offsetbox.get_children()]
    return label, lines


def rail_label(ax):
    """Return the label of the rail."""
    return next(t for t in ax.texts if t.get_text().startswith('Rail'))


def profile_lines(ax, color):
    """Return the solid lines of the given color, e.g. of the damping profiles (gray)."""
    return [line for line in ax.lines if same_color(line.get_color(), color) and line.get_linestyle() == '-']


def damping_profiles(ax):
    """Return the damping profiles as (x, z) from left to right."""
    return sorted((line.get_data() for line in profile_lines(ax, 'gray')), key=lambda data: data[0].min())


def with_positions(post_cls, x_eval):
    """Postprocessing instance without result, with the given measurement positions."""
    post = post_cls()
    post.x_eval = x_eval
    return post


# --- Package import ---------------------------------------------------------------


def test_import_from_package():
    """TrackSchematic is available from the package namespace."""
    assert rolland.TrackSchematic is TrackSchematic


# --- Input validation -------------------------------------------------------------


def test_moving_excitation_requires_bound(uniform_ballasted):
    """A moving excitation cannot be shown without boundary (unknown start position)."""
    with pytest.raises(ValueError, match='bound'):
        TrackSchematic(track=uniform_ballasted, excit=RandomForce(v=30.0, F_stat_z=5e4, F_stat_y=0.0))


def test_unsupported_excitation_type(uniform_ballasted):
    """Unsupported excitation types raise an error."""
    with pytest.raises(TypeError, match='not supported'):
        TrackSchematic(track=uniform_ballasted, excit=object())


def test_invalid_property(uniform_ballasted):
    """Unknown component properties raise an error."""
    with pytest.raises(ValueError, match='sp_q'):
        TrackSchematic(track=uniform_ballasted, pad_prop='sp_q').plot()


def test_invalid_dof(uniform_ballasted):
    """Unknown degrees of freedom raise an error."""
    with pytest.raises(ValueError, match='degree of freedom'):
        TrackSchematic(track=uniform_ballasted, dof='w')


# --- Track layers -----------------------------------------------------------------


@pytest.mark.parametrize(('track_fixture', 'expected'), [
    ('uniform_ballasted', {'Rail', 'Pad', 'Sleeper', 'Ballast'}),
    ('varied_slab', {'Rail', 'Pad', 'Slab (rigid)', 'Mounting distance'}),
    ('cont_ballasted', {'Rail', 'Pad', 'Slab', 'Ballast'}),
    ('cont_slab', {'Rail', 'Pad', 'Slab (rigid)'}),
])
def test_component_names(request, track_fixture, expected):
    """Each track type shows its components."""
    ax = TrackSchematic(track=request.getfixturevalue(track_fixture)).plot()
    assert names(ax) == expected


def test_equal_blocks(varied_ballasted):
    """All support blocks have the same width and do not touch at the smallest spacing."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    widths = [path.get_extents().width for coll in ax.collections if isinstance(coll, PolyCollection)
              for path in coll.get_paths()]
    assert len(widths) == 3 * len(varied_ballasted.mount_prop)
    np.testing.assert_allclose(widths, widths[0])
    assert widths[0] < min(SPACINGS)


def test_higher_value_is_darker(varied_ballasted):
    """Blocks with a higher value are drawn darker."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    pads = next(coll for coll in ax.collections if isinstance(coll, PolyCollection))  # Top layer first
    first, second = pads.get_facecolors()[:2, :3].sum(axis=1)
    assert PAD_STIFFNESSES[0] < PAD_STIFFNESSES[1]
    assert second < first


def test_constant_values_with_units(uniform_ballasted, cont_ballasted):
    """Constant values are given next to the layer, with units of discrete or continuous support."""
    discrete = labels(TrackSchematic(track=uniform_ballasted).plot())
    assert 'Pad\nsp_z = 120 MN/m' in discrete
    assert 'Sleeper\nms = 300 kg' in discrete
    assert 'Ballast\nsb_z = 120 MN/m' in discrete

    continuous = labels(TrackSchematic(track=cont_ballasted, pad_prop='sp_y').plot())
    assert 'Pad\nsp_y = 66.7 MN/m²' in continuous
    assert 'Slab\nms = 500 kg/m' in continuous


@pytest.mark.parametrize(('dof', 'expected'), [
    ('z', ['Pad\nsp_z = 120 MN/m', 'Sleeper\nms = 300 kg', 'Ballast\nsb_z = 120 MN/m']),
    ('y', ['Pad\nsp_y = 40 MN/m', 'Sleeper\nms = 300 kg', 'Ballast\nsb_y = 120 MN/m']),
    ('xr', ['Pad\nsp_xr = 225 kNm/rad', 'Sleeper\nIs_x = 0.059 m⁴', 'Ballast\nsb_xr = 62.5 MNm/rad']),
])
def test_properties_of_dof(uniform_ballasted, dof, expected):
    """The degree of freedom selects the shown properties of all layers."""
    assert set(expected) <= set(labels(TrackSchematic(track=uniform_ballasted, dof=dof).plot()))


def test_explicit_property_instead_of_dof(uniform_ballasted):
    """An explicitly given property is shown instead of the one of the degree of freedom."""
    ax_labels = labels(TrackSchematic(track=uniform_ballasted, dof='y', ballast_prop='sb_z').plot())
    assert 'Pad\nsp_y = 40 MN/m' in ax_labels
    assert 'Ballast\nsb_z = 120 MN/m' in ax_labels


@pytest.mark.parametrize('track_fixture', ['varied_ballasted', 'varied_slab', 'cont_ballasted', 'cont_slab'])
@pytest.mark.parametrize('dof', ['z', 'y', 'x', 'xr', 'yr', 'zr'])
def test_all_dofs_for_all_track_types(request, track_fixture, dof):
    """The properties of all degrees of freedom are available for each track type."""
    ax = TrackSchematic(track=request.getfixturevalue(track_fixture), dof=dof).plot(scroll=False)
    shown = ' '.join(labels(ax) + [cax.get_ylabel() for cax in colorbar_axes(ax)])
    assert f'sp_{dof}' in shown
    if 'Ballast' in names(ax):
        assert f'sb_{dof}' in shown


# --- Variation --------------------------------------------------------------------


def test_colorbars_for_varying_layers(varied_ballasted):
    """Varying layers get a colorbar (in layer order) with ticks at the occurring values."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    ax.figure.canvas.draw()
    cbars = {cax.get_ylabel(): cax for cax in colorbar_axes(ax)}

    assert set(cbars) == {'Pad: sp_z [MN/m]', 'Sleeper: ms [kg]'}  # Ballast is constant
    pad, sleeper = cbars['Pad: sp_z [MN/m]'], cbars['Sleeper: ms [kg]']
    np.testing.assert_allclose(pad.get_yticks(), PAD_STIFFNESSES)
    assert [t.get_text() for t in pad.get_yticklabels()] == ['120', '700']
    np.testing.assert_allclose(sleeper.get_yticks(), SLEEPER_MASSES)
    assert pad.get_position().x0 < sleeper.get_position().x0


def test_varying_layers_show_name_only(varied_ballasted):
    """Varying layers are labeled with their name only, constant layers with their value."""
    ax_labels = labels(TrackSchematic(track=varied_ballasted).plot())
    assert 'Pad' in ax_labels
    assert 'Sleeper' in ax_labels
    assert 'Ballast\nsb_z = 120 MN/m' in ax_labels


def test_no_variation_marks_without_variation(uniform_ballasted):
    """Without variation there is neither a brace nor a colorbar."""
    ax = TrackSchematic(track=uniform_ballasted).plot()
    assert 'Variation' not in texts(ax)
    assert colorbar_axes(ax) == []


def test_variation_brace(varied_ballasted):
    """Varying layers are marked with a brace."""
    assert 'Variation' in texts(TrackSchematic(track=varied_ballasted).plot())


def test_spacing_dimensions_in_section(varied_ballasted):
    """Spacings are dimensioned in a section and summarized in the label in any case."""
    label = f'Sleeper spacing\n{min(SPACINGS):g} … {max(SPACINGS):g} m'
    dims = {f'{s:g} m' for s in SPACINGS}

    section = TrackSchematic(track=varied_ballasted).plot(x_range=(0.0, 5.0))
    assert label in labels(section)
    assert dims <= set(texts(section))

    overview = TrackSchematic(track=varied_ballasted).plot(scroll=False)  # More than 40 mounting positions
    assert label in labels(overview)
    assert not dims & set(texts(overview))


# --- Boundary and excitation ------------------------------------------------------


def test_boundary_labels_in_visible_domains(uniform_ballasted):
    """Each visible boundary domain is labeled once."""
    bound = CFSPML(l_bound=L_BOUND)
    whole = TrackSchematic(track=uniform_ballasted, bound=bound).plot(scroll=False)
    assert texts(whole).count(f'PML ({L_BOUND:g} m)') == 2

    left = TrackSchematic(track=uniform_ballasted, bound=bound).plot(x_range=(1.0, 5.0))
    assert texts(left).count(f'PML ({L_BOUND:g} m)') == 1


def test_damping_profiles(uniform_ballasted):
    """The damping profiles rise from the rail at the inner edges to the track ends.

    Their height is proportional to the damping coefficient a (d / l_bound)^m at the distance d
    from the inner edge.
    """
    bound = CFSPML(l_bound=L_BOUND, m=3.0)
    ax = TrackSchematic(track=uniform_ballasted, bound=bound).plot(scroll=False, damping=True)
    l_track = uniform_ballasted.l_track
    domains = ((0.0, L_BOUND), (l_track - L_BOUND, l_track))
    inner_edges = (L_BOUND, l_track - L_BOUND)
    for (x, z), (x0, x1), inner in zip(damping_profiles(ax), domains, inner_edges, strict=True):
        assert (x.min(), x.max()) == pytest.approx((x0, x1))  # Over the whole boundary domain
        height = z - 2.95  # Above the top of the rail head
        np.testing.assert_allclose(height / height.max(), (np.abs(x - inner) / L_BOUND) ** bound.m, atol=1e-12)


def test_no_damping_profiles_by_default(uniform_ballasted):
    """The damping profiles are only drawn on request."""
    ax = TrackSchematic(track=uniform_ballasted, bound=CFSPML(l_bound=L_BOUND)).plot(scroll=False)
    assert damping_profiles(ax) == []


def test_damping_profiles_require_boundary(uniform_ballasted):
    """The damping profiles cannot be drawn without boundary."""
    with pytest.raises(ValueError, match='bound'):
        TrackSchematic(track=uniform_ballasted).plot(damping=True)


@pytest.mark.parametrize(('a', 'expected'), [(1e5, '$10^{5}$'), (2.5e5, r'$2.5 \cdot 10^{5}$')])
def test_damping_values_on_hover(uniform_ballasted, a, expected):
    """Hovering over a damping profile shows the values of the boundary."""
    l_track = uniform_ballasted.l_track
    bound = CFSPML(l_bound=L_BOUND, a=a)
    ax = TrackSchematic(track=uniform_ballasted, bound=bound).plot(x_range=(0.0, l_track), damping=True)
    ax.figure.canvas.draw()  # Background onto which the box is drawn
    values = [f'a = {expected} 1/s', 'alpha = $10^{4}$ 1/s','m = 7', f'l_bound = {L_BOUND:g} m']
    z = 2.95 + 0.25  # Above the top of the rail head, within the height of the profiles

    hover(ax, L_BOUND / 2, z)
    assert hover_lines(ax) == [f'PML left, 0 … {L_BOUND:g} m', *values]
    hover(ax, l_track - L_BOUND / 2, z)
    assert hover_lines(ax) == [f'PML right, {l_track - L_BOUND:.4g} … {l_track:.4g} m', *values]
    hover(ax, l_track / 2, z)  # Between the boundary domains
    assert hover_lines(ax) is None


def test_no_damping_values_without_profiles(uniform_ballasted):
    """Without damping profiles, hovering above the rail in a boundary domain shows nothing."""
    ax = TrackSchematic(track=uniform_ballasted, bound=CFSPML(l_bound=L_BOUND)).plot(
        x_range=(0.0, uniform_ballasted.l_track))
    ax.figure.canvas.draw()
    hover(ax, L_BOUND / 2, 2.95 + 0.25)
    assert hover_lines(ax) is None


@pytest.mark.parametrize(('excit', 'taller'), [(None, True), (GaussianImpulse(x_excit=5.0), False)])
def test_damping_profiles_below_labels(uniform_ballasted, excit, taller):
    """The boundary labels (length only) stay above the damping profiles in the figure.

    The figure is taller instead, unless the force arrow needs this space anyway.
    """
    bound = CFSPML(l_bound=L_BOUND)
    plain = TrackSchematic(track=uniform_ballasted, excit=excit, bound=bound).plot(scroll=False)
    ax = TrackSchematic(track=uniform_ballasted, excit=excit, bound=bound).plot(scroll=False, damping=True)
    ax.figure.canvas.draw()
    top = ax.transData.transform((0, max(z.max() for _, z in damping_profiles(ax))))[1]
    labels = [t for t in ax.texts if t.get_text().startswith('PML')]
    assert [label.get_text() for label in labels] == [f'PML ({L_BOUND:g} m)'] * 2  # Without damping values
    for label in labels:
        extent = label.get_window_extent()
        assert extent.y0 > top
        assert extent.y1 <= ax.figure.bbox.y1
    assert (ax.figure.get_figheight() > plain.figure.get_figheight()) == taller


@pytest.mark.parametrize(('force_dir', 'expected'), [('vertical', '$F_z$'), ('lateral', '$F_y$')])
def test_stationary_excitation(uniform_ballasted, force_dir, expected):
    """A stationary impulse is drawn at its position on the rail."""
    excit = GaussianImpulse(x_excit=5.0, force_dir=force_dir)
    ax = TrackSchematic(track=uniform_ballasted, excit=excit).plot()
    force = next(t for t in ax.texts if t.get_text() == expected)
    assert force.xy[0] == excit.x_excit


def test_lateral_force_in_rail_head(uniform_ballasted):
    """The symbol of a lateral force is drawn in the rail head, where the force acts."""
    ax = TrackSchematic(track=uniform_ballasted, excit=GaussianImpulse(x_excit=5.0, force_dir='lateral')).plot()
    symbol = next(t for t in ax.texts if t.get_text() == r'$\odot$')
    assert symbol.xy[0] == 5.0
    assert 2.8 < symbol.xy[1] < 2.95  # Between the bottom and the top of the rail head


def test_moving_excitation(uniform_ballasted):
    """A moving excitation is drawn as wheel at the end of the left boundary domain."""
    excit = RandomForce(v=30.0, F_stat_z=5e4, F_stat_y=0.0)
    ax = TrackSchematic(track=uniform_ballasted, excit=excit, bound=CFSPML(l_bound=L_BOUND)).plot()
    wheels = [a for a in ax.artists if isinstance(a, AnnotationBbox) and not a.get_animated()]  # not the hover box
    assert len(wheels) == 1
    assert wheels[0].xy[0] == L_BOUND
    assert 'v = 30 m/s' in texts(ax)


# --- Grid nodes and measurement positions -----------------------------------------


def test_grid_nodes(uniform_ballasted, discr):
    """The nodes are drawn at their actual positions; the rail label gives number and spacing."""
    ax = TrackSchematic(track=uniform_ballasted, discr=discr).plot(x_range=(0.0, 4.0))
    spacing = discr.grid.spacing[0]
    (nodes,) = marker_lines(ax, 'o')
    np.testing.assert_allclose(nodes.get_xdata(), np.arange(int(4.0 / spacing) + 1) * spacing)
    assert f'Rail\n{discr.nx} nodes, Δx = {spacing:.4g} m' in labels(ax)


def test_grid_nodes_only_in_sections_with_few_nodes(uniform_ballasted, discr, monkeypatch):
    """Sections with many nodes show them in the rail label only."""
    monkeypatch.setattr(visualization, '_MAX_DETAIL_NODES', 100)
    section = TrackSchematic(track=uniform_ballasted, discr=discr).plot(x_range=(0.0, 4.0))  # 80 nodes
    assert len(marker_lines(section, 'o')) == 1

    overview = TrackSchematic(track=uniform_ballasted, discr=discr).plot(scroll=False)
    assert marker_lines(overview, 'o') == []
    assert any(label.startswith(f'Rail\n{discr.nx} nodes') for label in labels(overview))


def test_nodes_in_boundary_domains_hollow(uniform_ballasted, discr):
    """If the boundary domains are shown, the nodes inside them are drawn hollow."""
    assert len(marker_lines(TrackSchematic(track=uniform_ballasted, discr=discr).plot(scroll=False), 'o')) == 1

    ax = TrackSchematic(track=uniform_ballasted, discr=discr, bound=discr.bound).plot(scroll=False)
    inner, bound_nodes = marker_lines(ax, 'o')
    x = bound_nodes.get_xdata()
    assert same_color(bound_nodes.get_markerfacecolor(), 'white')
    assert x.size == sum(discr.bound_dom.border[0])
    assert np.all((x < L_BOUND) | (x > uniform_ballasted.l_track - L_BOUND))
    assert inner.get_xdata().size == discr.nx - x.size


def test_scroll_moves_nodes(uniform_ballasted, discr):
    """The nodes follow the shown section when scrolling."""
    ax = TrackSchematic(track=uniform_ballasted, discr=discr).plot(x_range=(0.0, 4.0), scroll=True)
    scroll(ax, 'up', times=5)  # Section 2 m ... 6 m
    (nodes,) = marker_lines(ax, 'o')
    assert nodes.get_xdata().min() >= 2.0
    assert nodes.get_xdata().max() <= 6.0


def test_measurement_positions(uniform_ballasted):
    """Measurement positions are arrows onto the rail, one color per postprocessing instance.

    A common label lists them in list order, each line led by an arrow symbol in the color of
    the arrows.
    """
    response = with_positions(TrackResponse, 5.03)
    tdr = with_positions(TrackDecayRate, np.array([5.03, 5.53, 6.28]))
    ax = TrackSchematic(track=uniform_ballasted, post=[response, tdr]).plot()

    assert [arrow.xy for arrow in arrows(ax, 'tab:red')] == [(5.03, 2.95)]  # Top of the rail head
    np.testing.assert_allclose([arrow.xy[0] for arrow in arrows(ax, 'tab:green')], tdr.x_eval)

    _, lines = post_label(ax)
    assert [(symbol.get_text(), text.get_text()) for symbol, text in lines] == [
        ('↓', 'Track response: x = 5.03 m'), ('↓', 'TDR: 3 positions, 5.03 … 6.28 m')]
    (response_symbol, response_text), (tdr_symbol, tdr_text) = lines
    assert same_color(response_symbol.get_color(), 'tab:red')
    assert same_color(tdr_symbol.get_color(), 'tab:green')
    assert same_color(response_text.get_color(), 'black')
    assert same_color(tdr_text.get_color(), 'black')


def test_measurement_positions_requested_not_grid_nodes(uniform_ballasted):
    """Measurement positions are shown where they were requested, not at the evaluated grid nodes.

    The nodes of a simulation lie slightly apart from multiples of dx (here by 0.05 %).
    """
    result = SimpleNamespace(track=uniform_ballasted, store='full', discr=SimpleNamespace(dx=0.05),
                             excit=SimpleNamespace(x_excit=5.0))
    at_excitation = with_positions(TrackResponse, 5.0025)  # By default at the excitation
    at_excitation.result = result
    at_index = with_positions(TrackResponse, 6.003)  # Grid index 120
    at_index.result, at_index.position_index = result, 120
    tdr = with_positions(TrackDecayRate, np.array([5.0025, 5.30265]))
    tdr.x_excit, tdr.x_tdr = 5.0, np.array([0.0, 0.3])  # Relative to the excitation
    ax = TrackSchematic(track=uniform_ballasted, post=[at_excitation, at_index, tdr]).plot()

    np.testing.assert_allclose([arrow.xy[0] for arrow in arrows(ax, 'tab:red')], [5.0])
    np.testing.assert_allclose([arrow.xy[0] for arrow in arrows(ax, 'tab:green')], [6.0])
    np.testing.assert_allclose([arrow.xy[0] for arrow in arrows(ax, 'tab:orange')], [5.0, 5.3])
    _, lines = post_label(ax)
    assert [text.get_text() for _, text in lines] == [
        'Track response: x = 5 m', 'Track response: x = 6 m', 'TDR: 2 positions, 5 … 5.3 m']


def test_coinciding_arrows(uniform_ballasted):
    """Coinciding arrows are drawn with decreasing length, each on top of the previous one."""
    posts = [with_positions(TrackResponse, 5.0), with_positions(TrackDecayRate, np.array([5.0, 6.0]))]
    ax = TrackSchematic(track=uniform_ballasted, excit=GaussianImpulse(x_excit=5.0), post=posts).plot()

    force = next(t for t in ax.texts if t.get_text() == '$F_z$')
    stack = [force, arrows(ax, 'tab:red')[0], arrows(ax, 'tab:green')[0]]
    lengths = [arrow.xyann[1] for arrow in stack]
    drawing_order = [ax.texts.index(arrow) for arrow in stack]
    assert lengths == sorted(lengths, reverse=True)
    assert drawing_order == sorted(drawing_order)


def test_single_postprocessing_instance(uniform_ballasted):
    """A single postprocessing instance can be given without list."""
    ax = TrackSchematic(track=uniform_ballasted, post=with_positions(TrackDecayRate, np.array([5.0, 6.0]))).plot()
    assert len(arrows(ax, 'tab:red')) == 2


def test_labels_do_not_overlap(uniform_ballasted):
    """The label of the measurement positions is added above the other labels without overlap."""
    posts = [with_positions(TrackResponse, 5.0), with_positions(TrackDecayRate, np.array([5.0, 6.0]))]
    ax = TrackSchematic(track=uniform_ballasted, excit=GaussianImpulse(x_excit=5.0), post=posts).plot()
    ax.figure.canvas.draw()
    boxes = [t.get_bbox_patch().get_window_extent() for t in ax.texts if t.get_bbox_patch() is not None]
    boxes.append(post_label(ax)[0].patch.get_window_extent())
    assert len(boxes) == 5  # Rail, pad, sleeper, ballast and measurement positions
    for first, second in combinations(boxes, 2):
        assert not first.overlaps(second)
    assert all(box.y1 <= ax.figure.bbox.y1 for box in boxes)


def test_measurement_label_above_rail_label_in_flat_axes(uniform_ballasted):
    """The label of the measurement positions stays above the rail label even in flat axes."""
    import matplotlib.pyplot as plt

    posts = [with_positions(TrackResponse, 5.0), with_positions(TrackDecayRate, np.array([5.0, 6.0])),
             with_positions(TrackResponse, 6.0)]
    _, ax = plt.subplots(figsize=(10, 2.5), layout='constrained')
    TrackSchematic(track=uniform_ballasted, post=posts).plot(ax=ax)
    ax.figure.canvas.draw()
    rail = rail_label(ax).get_bbox_patch().get_window_extent()
    measurement = post_label(ax)[0].patch.get_window_extent()
    assert measurement.y0 > rail.y1


def test_figure_height_follows_vertical_range(uniform_ballasted, varied_ballasted):
    """New figures are taller if more is shown above or below the track, at the same scale."""
    def scale(ax):
        """Return the vertical scale of the schematic in inches per unit."""
        ax.figure.canvas.draw()
        return ax.get_window_extent().height / ax.figure.dpi / np.ptp(ax.get_ylim())

    plain = TrackSchematic(track=uniform_ballasted).plot(scroll=False)
    excited = TrackSchematic(track=uniform_ballasted, excit=GaussianImpulse(x_excit=5.0),
                             bound=CFSPML(l_bound=L_BOUND)).plot(scroll=False)
    spacings = TrackSchematic(track=varied_ballasted).plot(scroll=False)  # Spacing dimensions below the ground
    assert plain.figure.get_figheight() == pytest.approx(4.0)
    assert excited.figure.get_figheight() > plain.figure.get_figheight()
    assert spacings.figure.get_figheight() > plain.figure.get_figheight()
    assert scale(excited) == pytest.approx(scale(plain), rel=0.05)


@pytest.mark.parametrize(('post', 'error', 'match'), [
    (object(), TypeError, 'not supported'),
    (TrackResponse(), ValueError, 'fixed position'),  # Analytical result or moving excitation
    (TrackDecayRate(), ValueError, 'no result'),
])
def test_invalid_postprocessing(uniform_ballasted, post, error, match):
    """Postprocessing instances without fixed measurement positions cannot be shown."""
    with pytest.raises(error, match=match):
        TrackSchematic(track=uniform_ballasted, post=post)


def test_grid_and_postprocessing_of_other_track(uniform_ballasted, varied_slab, discr):
    """The grid and the postprocessing must belong to the shown track."""
    with pytest.raises(ValueError, match='discr'):
        TrackSchematic(track=varied_slab, discr=discr)

    response = with_positions(TrackResponse, 5.0)
    response.result = SimpleNamespace(track=uniform_ballasted)
    with pytest.raises(ValueError, match='post'):
        TrackSchematic(track=varied_slab, post=response)


def test_boundary_of_other_grid(uniform_ballasted, discr):
    """Together with the grid, the boundary must be the one of the grid, not just an equal one."""
    assert TrackSchematic(track=uniform_ballasted, bound=discr.bound, discr=discr).bound is discr.bound
    with pytest.raises(ValueError, match='discr.bound'):
        TrackSchematic(track=uniform_ballasted, bound=CFSPML(l_bound=L_BOUND), discr=discr)


# --- Ramp of a moving excitation --------------------------------------------------


def ramp_schematic(track, discr):
    """Schematic of a moving excitation (30 m/s, 50 kN) over the simulation time of the grid."""
    excit = RandomForce(v=30.0, F_stat_z=5e4, F_stat_y=0.0)
    return TrackSchematic(track=track, excit=excit, bound=discr.bound, discr=discr)


def ramp_profile(ax):
    """Return the ramp profile as (x, z)."""
    (line,) = profile_lines(ax, 'tab:blue')
    return line.get_data()


def test_ramp_follows_simulation(uniform_ballasted, discr, monkeypatch):
    """The ramp profile shows the force of the simulation along the path of the wheel.

    Without noise, the simulated force is the static force times the ramp.
    """
    schematic = ramp_schematic(uniform_ballasted, discr)
    ax = schematic.plot(ramp=True)
    monkeypatch.setattr(np.random, 'normal', lambda **kwargs: np.zeros(kwargs['size']))
    force_z = schematic.excit.calc_rnd_forcearray(discr.nt)[0]

    x, z = ramp_profile(ax)
    height = z - 2.95  # Above the top of the rail head
    np.testing.assert_allclose(x, L_BOUND + 30.0 * np.arange(discr.nt) * discr.dt)  # From the start position
    np.testing.assert_allclose(height / height.max(), force_z / 5e4)


def test_ramp_label_in_visible_section(uniform_ballasted, discr):
    """The ramp is labeled where it is visible, also after scrolling."""
    assert texts(ramp_schematic(uniform_ballasted, discr).plot(ramp=True)).count('Ramp') == 1

    ax = ramp_schematic(uniform_ballasted, discr).plot(x_range=(5.0, 10.0), ramp=True)  # Ramp at 2 ... 3.2 m
    assert 'Ramp' not in texts(ax)
    scroll(ax, 'down', times=10)  # Section 0 m ... 5 m
    assert texts(ax).count('Ramp') == 1


def test_ramp_values_on_hover(uniform_ballasted, discr):
    """Hovering over the ramp shows its range, the end of the simulation and the excitation."""
    ax = ramp_schematic(uniform_ballasted, discr).plot(ramp=True)
    ax.figure.canvas.draw()  # Background onto which the box is drawn
    z = 2.95 + 0.25  # Above the top of the rail head, within the height of the profile

    hover(ax, 4.0, z)  # Full force, before the end of the simulation at 5 m
    assert hover_lines(ax) == ['Ramp, 2 … 3.2 m (0.04 s)', 'end of simulation: x = 5 m (0.1 s)', 'z_e = 0 m',
                               'y_e = 0 m', 'v = 30 m/s', 'F_stat_z = 50 kN', 'F_stat_y = 0 N']
    hover(ax, 6.0, z)  # Beyond the end of the simulation
    assert hover_lines(ax) is None


@pytest.mark.parametrize(('options', 'match'), [
    ({'excit': GaussianImpulse(x_excit=5.0)}, 'moving excitation'),
    ({'excit': RandomForce(v=30.0, F_stat_z=5e4, F_stat_y=0.0), 'bound': CFSPML(l_bound=L_BOUND)}, 'discr'),
])
def test_ramp_requires_moving_excitation_and_grid(uniform_ballasted, options, match):
    """The ramp requires a moving excitation and the simulation time of a grid."""
    with pytest.raises(ValueError, match=match):
        TrackSchematic(track=uniform_ballasted, **options).plot(ramp=True)


# --- Scrolling --------------------------------------------------------------------


def test_scroll_moves_section(varied_ballasted):
    """The mouse wheel moves the section by 10 % of its width and stops at the track ends."""
    ax = TrackSchematic(track=varied_ballasted).plot(x_range=(0.0, 10.0), scroll=True)
    gc.collect()  # The slider must stay alive without a reference held by the user

    scroll(ax, 'down')
    assert ax.get_xlim() == pytest.approx((0.0, 10.0))
    scroll(ax, 'up', times=3)
    assert ax.get_xlim() == pytest.approx((3.0, 13.0))

    l_track = varied_ballasted.l_track
    ax = TrackSchematic(track=varied_ballasted).plot(x_range=(l_track - 11.5, l_track - 1.5), scroll=True)
    scroll(ax, 'up', times=3)
    assert ax.get_xlim() == pytest.approx((l_track - 10.0, l_track))


def test_slider_only_for_part_of_the_track(uniform_ballasted):
    """A slider and extra figure height are added only if the section is shorter than the track."""
    section = TrackSchematic(track=uniform_ballasted).plot()  # 10 m of 11.4 m
    assert len(section.child_axes) == 1
    assert section.figure.get_figheight() == pytest.approx(4.5)

    whole = TrackSchematic(track=uniform_ballasted).plot(x_range=(0.0, uniform_ballasted.l_track))
    assert whole.child_axes == []
    assert whole.figure.get_figheight() == pytest.approx(4.0)


def test_scroll_updates_section_elements(varied_ballasted):
    """Section-dependent elements are redrawn instead of accumulating."""
    ax = TrackSchematic(track=varied_ballasted, bound=CFSPML(l_bound=L_BOUND)).plot(x_range=(0.0, 5.0),
                                                                                    scroll=True)
    n_children = len(ax.get_children())
    assert texts(ax).count(f'PML ({L_BOUND:g} m)') == 1

    scroll(ax, 'up', times=6)  # Left boundary domain out of view
    assert len(ax.get_children()) == n_children - 1
    assert f'PML ({L_BOUND:g} m)' not in texts(ax)


def test_scroll_default_section(varied_ballasted):
    """Without x_range, scrolling starts with a 10 m section."""
    ax = TrackSchematic(track=varied_ballasted).plot(scroll=True)
    assert ax.get_xlim() == pytest.approx((0.0, 10.0))
    assert len(ax.child_axes) == 1  # Slider


def test_no_slider_for_whole_track(varied_ballasted):
    """No slider is added if the section covers the whole track."""
    ax = TrackSchematic(track=varied_ballasted).plot(x_range=(0.0, varied_ballasted.l_track), scroll=True)
    assert ax.child_axes == []


# --- Buttons of the degrees of freedom --------------------------------------------


def test_dof_buttons_with_scroll(uniform_ballasted):
    """Buttons (with extra figure width) are added together with scrolling."""
    with_buttons = TrackSchematic(track=uniform_ballasted).plot()
    assert dof_panel(with_buttons) is not None
    assert with_buttons.figure.get_figwidth() == pytest.approx(12.8)

    without = TrackSchematic(track=uniform_ballasted).plot(scroll=False)
    assert dof_panel(without) is None
    assert without.figure.get_figwidth() == pytest.approx(12.0)


@pytest.mark.parametrize(('track_fixture', 'props'), [
    ('uniform_ballasted', {'pad_prop': 'sp_z', 'sleeper_prop': 'ms', 'ballast_prop': 'sb_z'}),
    ('varied_slab', {'pad_prop': 'sp_z'}),  # Pads only
])
def test_no_dof_buttons_for_explicit_properties(request, track_fixture, props):
    """No buttons if all shown properties are given explicitly."""
    ax = TrackSchematic(track=request.getfixturevalue(track_fixture), **props).plot()
    assert dof_panel(ax) is None


def test_dof_buttons_switch_properties(varied_ballasted):
    """The buttons replace the labels and colorbars of the layers instead of accumulating them."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    gc.collect()  # The buttons must stay alive without a reference held by the user
    n_children = len(ax.get_children())
    assert {cax.get_ylabel() for cax in colorbar_axes(ax)} == {'Pad: sp_z [MN/m]', 'Sleeper: ms [kg]'}

    click_dof(ax, 'y')  # Equal lateral stiffness of all pads
    assert 'Pad\nsp_y = 40 MN/m' in labels(ax)
    assert [cax.get_ylabel() for cax in colorbar_axes(ax)] == ['Sleeper: ms [kg]']

    click_dof(ax, 'z')
    assert len(ax.get_children()) == n_children
    assert len(colorbar_axes(ax)) == 2


def test_dof_buttons_recolor_blocks(varied_ballasted):
    """Switching recolors the existing blocks: equal lateral pad stiffnesses give equal colors."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    pads = next(coll for coll in ax.collections if isinstance(coll, PolyCollection))  # Top layer first
    varied = pads.get_facecolors().copy()

    click_dof(ax, 'y')
    assert np.ptp(pads.get_facecolors(), axis=0).max() == 0
    click_dof(ax, 'z')
    np.testing.assert_allclose(pads.get_facecolors(), varied)
    assert sum(isinstance(coll, PolyCollection) for coll in ax.collections) == 3


def test_dof_buttons_reuse_colorbars(varied_ballasted):
    """Switching updates the colorbars instead of keeping replaced ones alive."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    gc.collect()
    n_colorbars = sum(isinstance(obj, Colorbar) for obj in gc.get_objects())

    for dof in ('y', 'z', 'y', 'z'):
        click_dof(ax, dof)
    gc.collect()
    assert sum(isinstance(obj, Colorbar) for obj in gc.get_objects()) == n_colorbars


def test_plot_keeps_width_when_switching(varied_ballasted):
    """The plot area and the colorbars keep their positions when switching the degree of freedom."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    positions = {}
    for dof in ('z', 'y', 'xr', 'z'):  # Two colorbars, sleeper colorbar only, pad colorbar only
        click_dof(ax, dof)
        ax.figure.canvas.draw()
        positions.setdefault('plot', []).append(ax.get_position().bounds)
        for cax in colorbar_axes(ax):
            positions.setdefault(cax.get_ylabel().split(':')[0], []).append(cax.get_position().x0)
    for name in ('plot', 'Pad', 'Sleeper'):
        assert np.ptp(positions[name], axis=0).max() < 1e-3


def test_dof_buttons_right_of_colorbars(varied_ballasted):
    """The buttons stay right of the colorbars, also after switching."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    for dof in ('z', 'xr'):
        click_dof(ax, dof)
        ax.figure.canvas.draw()
        assert all(cax.get_position().x1 < dof_panel(ax).get_position().x0 for cax in colorbar_axes(ax))


# --- Buttons of the elements ------------------------------------------------------


def test_element_buttons_for_available_elements(uniform_ballasted, discr):
    """Only available elements get buttons; damping and ramp are shown at first only on request."""
    assert element_buttons(TrackSchematic(track=uniform_ballasted).plot()) is None
    assert element_buttons(TrackSchematic(track=uniform_ballasted, discr=discr).plot(scroll=False)) is None

    ax = TrackSchematic(track=uniform_ballasted, discr=discr, post=with_positions(TrackResponse, 5.0)).plot()
    assert element_buttons(ax) == {'Nodes': True, 'Measurements': True}
    ax = ramp_schematic(uniform_ballasted, discr).plot(damping=True)
    assert element_buttons(ax) == {'Nodes': True, 'PML damping': True, 'Ramp': False}


def test_element_buttons_below_dof_buttons(uniform_ballasted, discr):
    """The element buttons are below those of the degrees of freedom, with extra figure width."""
    ax = TrackSchematic(track=uniform_ballasted, discr=discr).plot()
    ax.figure.canvas.draw()
    dofs, elements = dof_panel(ax).get_position(), button_area(ax, 'Show').get_position()
    assert elements.y1 < dofs.y0
    assert elements.x0 == pytest.approx(dofs.x0)
    assert ax.figure.get_figwidth() == pytest.approx(14.2)


def test_element_buttons_hide_and_show(uniform_ballasted, discr):
    """The buttons hide and show the nodes and the measurement positions with their label."""
    post = with_positions(TrackDecayRate, np.array([5.0, 6.0]))
    ax = TrackSchematic(track=uniform_ballasted, discr=discr, post=post).plot(x_range=(0.0, 8.0))
    (nodes,) = marker_lines(ax, 'o')
    measurements = [*arrows(ax, 'tab:red'), post_label(ax)[0]]

    click_element(ax, 'Nodes')
    assert not nodes.get_visible()
    assert all(artist.get_visible() for artist in measurements)
    click_element(ax, 'Measurements')
    assert not any(artist.get_visible() for artist in measurements)
    click_element(ax, 'Nodes')
    assert nodes.get_visible()
    assert element_buttons(ax) == {'Nodes': True, 'Measurements': False}


def test_damping_and_ramp_drawn_hidden(uniform_ballasted, discr):
    """With buttons, the damping profiles and the ramp are drawn hidden unless requested."""
    ax = ramp_schematic(uniform_ballasted, discr).plot()
    ramp = [*profile_lines(ax, 'tab:blue'), next(t for t in ax.texts if t.get_text() == 'Ramp')]
    assert len(profile_lines(ax, 'gray')) == 2
    assert not any(artist.get_visible() for artist in profile_lines(ax, 'gray') + ramp)

    click_element(ax, 'PML damping')
    click_element(ax, 'Ramp')
    assert all(artist.get_visible() for artist in profile_lines(ax, 'gray') + ramp)


def test_hidden_elements_stay_hidden_when_scrolling(uniform_ballasted, discr):
    """Elements redrawn for a new section keep their visibility."""
    ax = TrackSchematic(track=uniform_ballasted, discr=discr).plot(x_range=(0.0, 4.0))
    click_element(ax, 'Nodes')
    scroll(ax, 'up', times=5)  # New nodes for the section 2 m ... 6 m
    (nodes,) = marker_lines(ax, 'o')
    assert not nodes.get_visible()
    click_element(ax, 'Nodes')
    assert nodes.get_visible()


def test_hiding_keeps_layout(uniform_ballasted):
    """Hiding the measurement positions keeps the space of their label (the widest one)."""
    post = with_positions(TrackDecayRate, np.array([5.0123, 10.4567]))  # Long label
    ax = TrackSchematic(track=uniform_ballasted, post=post).plot()
    for _ in range(2):  # The layout settles over the first draws
        ax.figure.canvas.draw()
    position = ax.get_position().bounds

    click_element(ax, 'Measurements')
    ax.figure.canvas.draw()
    assert not post_label(ax)[0].get_visible()
    assert ax.get_position().bounds == pytest.approx(position, abs=1e-3)


# --- Hovering ---------------------------------------------------------------------


def block_center(ax, layer, block):
    """Return the center (x, z) of a block, with the layers counted from the top."""
    blocks = [coll for coll in ax.collections if isinstance(coll, PolyCollection)][layer]
    extents = blocks.get_paths()[block].get_extents()
    return (extents.x0 + extents.x1) / 2, (extents.y0 + extents.y1) / 2


def hover(ax, x, z):
    """Simulate a mouse movement to the data position (x, z)."""
    px, py = ax.transData.transform((x, z))
    ax.figure.canvas.callbacks.process('motion_notify_event', MouseEvent('motion_notify_event', ax.figure.canvas,
                                                                         px, py))


def hover_box(ax):
    """Return the box for the values of a component (animated, as drawn on its own), else None."""
    return next((a for a in ax.artists if isinstance(a, AnnotationBbox) and a.get_animated()), None)


def hover_lines(ax):
    """Return the title and the value lines of the shown box, None if it is hidden."""
    box = hover_box(ax)
    if not box.get_visible():
        return None
    title, values = box.offsetbox.get_children()
    return [title.get_text(), *values.get_text().split('\n')]


def test_hover_shows_values_of_component(varied_ballasted):
    """Hovering over a block shows all numeric values of its component, the shown one marked."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    ax.figure.canvas.draw()  # Background onto which the box is drawn
    hover(ax, *block_center(ax, 0, 0))
    lines = hover_lines(ax)
    assert lines[0] == f'Pad 1 of 60, x = {min(varied_ballasted.mount_prop):.4g} m'
    assert 'sp_z = 120 MN/m ◀' in lines
    assert 'sp_y = 40 MN/m' in lines

    hover(ax, *block_center(ax, 0, 1))  # Neighboring pad with the other stiffness
    assert 'sp_z = 700 MN/m ◀' in hover_lines(ax)

    hover(ax, *block_center(ax, 1, 1))
    lines = hover_lines(ax)
    assert lines[0].startswith('Sleeper 2 of 60')
    assert 'ms = 600 kg ◀' in lines
    assert not any(line.startswith(('Bs ', 'equi_sm ')) for line in lines)  # None and bool are left out


def test_hover_box_hidden_outside_blocks(varied_ballasted):
    """The box disappears between the blocks of a layer and between the layers."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    ax.figure.canvas.draw()
    (x_first, z_pad), (x_second, _) = block_center(ax, 0, 0), block_center(ax, 0, 1)
    z_sleeper = block_center(ax, 1, 0)[1]

    hover(ax, x_first, z_pad)
    assert hover_lines(ax) is not None
    hover(ax, (x_first + x_second) / 2, z_pad)
    assert hover_lines(ax) is None
    hover(ax, x_first, (z_pad + z_sleeper) / 2)
    assert hover_lines(ax) is None


def test_hover_continuous_support(cont_ballasted):
    """For continuous support, the box shows the values of the component per meter."""
    ax = TrackSchematic(track=cont_ballasted).plot()
    ax.figure.canvas.draw()
    hover(ax, 5.0, block_center(ax, 0, 0)[1])  # One block over the whole track
    lines = hover_lines(ax)
    assert lines[0] == 'Pad'
    assert 'sp_z = 200 MN/m² ◀' in lines


def test_hover_marks_property_of_selected_dof(varied_ballasted):
    """After switching the degree of freedom, the box marks its property."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    click_dof(ax, 'y')
    hover(ax, *block_center(ax, 0, 0))
    lines = hover_lines(ax)
    assert 'sp_y = 40 MN/m ◀' in lines
    assert 'sp_z = 120 MN/m' in lines


def test_hover_box_hidden_when_scrolling(varied_ballasted):
    """Moving the section hides the box until the mouse moves again."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    ax.figure.canvas.draw()

    hover(ax, *block_center(ax, 0, 0))
    scroll(ax, 'up')
    assert hover_lines(ax) is None
    hover(ax, *block_center(ax, 0, 3))
    assert hover_lines(ax)[0].startswith('Pad 4 of 60')


def test_hover_only_over_shown_elements(uniform_ballasted, discr):
    """Hovering shows the values of the damping profiles and the ramp only while they are shown."""
    ax = ramp_schematic(uniform_ballasted, discr).plot()  # Both hidden at first
    ax.figure.canvas.draw()
    z = 2.95 + 0.25  # Above the top of the rail head, within the height of the profiles
    x_damping, x_ramp = L_BOUND / 2, 4.0  # Left boundary domain, ramp at full force

    for x in (x_damping, x_ramp):
        hover(ax, x, z)
        assert hover_lines(ax) is None

    click_element(ax, 'PML damping')
    click_element(ax, 'Ramp')
    hover(ax, x_damping, z)
    assert hover_lines(ax)[0] == f'PML left, 0 … {L_BOUND:g} m'
    hover(ax, x_ramp, z)
    assert hover_lines(ax)[0].startswith('Ramp')

    click_element(ax, 'PML damping')
    click_element(ax, 'Ramp')
    for x in (x_damping, x_ramp):
        hover(ax, x, z)
        assert hover_lines(ax) is None


@pytest.mark.parametrize('options', [{'scroll': False}, {'hover': False}])
def test_no_hover_box(varied_ballasted, options):
    """No box without scrolling or if hovering is switched off."""
    ax = TrackSchematic(track=varied_ballasted).plot(**options)
    ax.figure.canvas.draw()
    hover(ax, *block_center(ax, 0, 0))
    assert hover_box(ax) is None


def test_hover_does_not_redraw_or_change_layout(varied_ballasted):
    """Hovering draws only the box: the figure is not redrawn and the plot keeps its position."""
    ax = TrackSchematic(track=varied_ballasted).plot()
    ax.figure.canvas.draw()

    hover(ax, *block_center(ax, 0, 0))  # Tall box up to the top of the figure
    assert not ax.figure.stale
    position = ax.get_position().bounds  # Still from the layout without the box
    ax.figure.canvas.draw()
    assert ax.get_position().bounds == pytest.approx(position, abs=1e-3)  # The layout settles slightly
