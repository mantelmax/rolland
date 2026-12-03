"""Generate the static figures used in the Rolland user guide.

Run from the repository root with the project environment::

    .venv/bin/python docs/make_guide_figures.py [pipeline] [pml] [radiation]

Without arguments all figures are created. The figures are written to
``docs/source/images``. Figures that are computed with Rolland itself (PML effect) use the
default parameters of the user guide, so they stay reproducible. All other result plots of the
user guide are created directly in the notebooks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl

mpl.use('Agg')
# Font stack of the documentation theme (Tailwind default sans-serif stack)
mpl.rcParams['font.family'] = 'sans-serif'
mpl.rcParams['font.sans-serif'] = ['Segoe UI', 'Roboto', 'Helvetica Neue', 'Arial', 'Liberation Sans', 'DejaVu Sans']
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

IMG_DIR = Path(__file__).resolve().parent / 'source' / 'images'


# ---------------------------------------------------------------------------------------------
# Pipeline diagram
# ---------------------------------------------------------------------------------------------
THEMES = {  # monochrome: categories are distinguished by line style only
    'dark': {'text': '#ffffff', 'sub': '#ffffff', 'edge': '#ffffff', 'face': 'none', 'line': '#ffffff'},
    'light': {'text': '#181628', 'sub': '#181628', 'edge': '#181628', 'face': 'none', 'line': '#181628'},
}
STATUS = {'stable': '-', 'experimental': (0, (1, 2)), 'planned': (0, (5, 3))}  # line styles

# name, classes, column, row, status, chapter
BOXES = {
    'comp': ('Components', 'Rail · DiscrPad / ContPad\nSleeper / Slab · Ballast', 0, 0, 'stable', '1'),
    'track': ('Track', 'Cont… · SimplePeriodic…\nArranged…SingleRailTrack', 1, 0, 'stable', '1'),
    'domain': ('Domain', 'DomSetup\nCFSPML', 2, 0, 'stable', '3'),
    'sim': ('Simulation', 'Deflection', 3, 0, 'stable', '3'),
    'eval': ('Evaluation', 'TrackResponse\nTrackDecayRate', 4, 0, 'stable', '4'),
    'wheel': ('Wheel', 'Wheel · VehicleResponse', 1, 1, 'planned', ''),
    'exc': ('Excitation', 'GaussianImpulse\nRandomForce', 2, 1, 'stable', '2'),
    'rad': ('Radiation', 'SimplifiedMonopole-\nRadiation', 4, 1, 'experimental', '5.4'),
}
ARROWS = [
    ('comp', 'track'),
    ('track', 'domain'),
    ('domain', 'sim'),
    ('sim', 'eval'),
    ('wheel', 'exc'),
    ('exc', 'sim'),
    ('sim', 'rad'),
]
W, H, GX, GY = 4.7, 1.7, 5.3, 2.5
SHIFT = 0.75  # components - domain are placed higher than the other boxes


def _tint(base: str, accent: str, alpha: float):
    """Blend an accent color into the base color."""
    b = np.array(mpl.colors.to_rgb(base))
    a = np.array(mpl.colors.to_rgb(accent))
    return tuple((1 - alpha) * b + alpha * a)


def make_pipeline(theme: str) -> None:
    """Draw the workflow diagram for one color theme."""
    c = THEMES[theme]
    fig, ax = plt.subplots(figsize=(15.5, 6.6))
    ax.set_xlim(-W / 2 - 0.1, 4 * GX + W / 2 + 0.1)
    ax.set_ylim(-GY - 2.0, 1.3 + SHIFT + 0.3)
    ax.axis('off')

    def pos(k):
        col, row = BOXES[k][2], BOXES[k][3]
        return col * GX, -row * GY + (SHIFT if row == 0 and col <= 2 else 0.0)

    for key, (name, cls, _, _, status, chap) in BOXES.items():
        x, y = pos(key)
        ls = STATUS[status]
        ax.add_patch(
            FancyBboxPatch(
                (x - W / 2, y - H / 2),
                W,
                H,
                boxstyle='round,pad=0,rounding_size=0.12',
                lw=1.4,
                ec=c['edge'],
                fc=c['face'],
                ls=ls,
                zorder=2,
            ),
        )
        x0 = x - W / 2 + 0.3
        ax.text(x0, y + 0.36, name, ha='left', va='center', fontsize=17.5, fontweight='bold', color=c['text'], zorder=4)
        ax.text(x0, y - 0.3, cls, ha='left', va='center', fontsize=10.5, linespacing=1.3, color=c['sub'], zorder=4)
        if chap:
            ax.text(
                x + W / 2 - 0.05,
                y + H / 2 + 0.2,
                f'Section {chap}',
                ha='right',
                va='center',
                fontsize=12.5,
                color=c['text'],
                fontweight='bold',
                zorder=4,
            )

    def edge(k, side):
        x, y = pos(k)
        return {'r': (x + W / 2, y), 'l': (x - W / 2, y), 'b': (x, y - H / 2), 't': (x, y + H / 2)}[side]

    def arrow(p0, p1, rad=0.0, dashed=False):
        ax.add_patch(
            FancyArrowPatch(
                p0,
                p1,
                arrowstyle='-|>',
                mutation_scale=12,
                lw=1.3,
                color=c['line'],
                zorder=1,
                ls=(0, (4, 3)) if dashed else '-',
                connectionstyle=f'arc3,rad={rad}',
            ),
        )

    arrow(edge('comp', 'r'), edge('track', 'l'))
    arrow(edge('track', 'r'), edge('domain', 'l'))
    arrow(edge('domain', 'r'), edge('sim', 'l'))
    arrow(edge('sim', 'r'), edge('eval', 'l'))
    arrow(edge('wheel', 'r'), edge('exc', 'l'), dashed=True)
    x0, y0 = pos('exc')
    arrow((x0 + W / 2, y0), (pos('sim')[0] - 0.5, pos('sim')[1] - H / 2), rad=0.25)
    sx, sy = pos('sim')
    ex, ey = pos('rad')
    ax.plot([sx + 0.5, sx + 0.5], [sy - H / 2, ey], color=c['line'], lw=1.3, zorder=1)
    arrow((sx + 0.5, ey), (ex - W / 2, ey))
    ax.text(sx + 0.62, ey + 0.1, "store='full'", fontsize=11.5, color=c['sub'], va='bottom')

    lx = -W / 2
    gap = 0.9  # equal gap between legend entries
    renderer = fig.canvas.get_renderer()
    for status in STATUS:
        ax.add_patch(
            FancyBboxPatch(
                (lx, -GY - 1.9),
                0.5,
                0.36,
                boxstyle='round,pad=0,rounding_size=0.05',
                lw=1.0,
                ec=c['edge'],
                fc=c['face'],
                ls=STATUS[status],
            ),
        )
        label = ax.text(lx + 0.65, -GY - 1.72, status, va='center', fontsize=13, color=c['sub'])
        bbox = label.get_window_extent(renderer).transformed(ax.transData.inverted())
        lx = bbox.x1 + gap

    fig.savefig(IMG_DIR / f'guide_pipeline_{theme}.png', dpi=200, transparent=True, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Effect of the PML boundary (counterpart of Fig. 8 of Mantel & Sarradj, 2026)
# ---------------------------------------------------------------------------------------------
def make_pml_effect() -> None:
    """Compare point mobilities with and without PML for mid-track and boundary excitation."""
    from rolland import (
        CFSPML,
        Ballast,
        ContBallastedSingleRailTrack,
        ContPad,
        Deflection,
        DomSetup,
        GaussianImpulse,
        Slab,
        TrackResponse,
    )
    from rolland.database.rail.db_rail import rail_60E1

    bay_len = 0.6
    pad = ContPad(
        sp_z=120e6 / bay_len,
        sp_y=40e6 / bay_len,
        sp_x=40e6 / bay_len,
        etap_z=0.2,
        etap_y=0.2,
        etap_x=0.2,
        etap_r=0.2,
        wdthp=0.15,
    )
    # Two-layer superstructure: continuous slab (sleepers per metre) on a continuous ballast
    length, width, height, rho = 2.5, 0.245, 0.185, 2648  # concrete sleeper
    mass = rho * length * width * height
    slab = Slab(
        ms=mass / bay_len,
        rhos=rho,
        Is_x=(length**2 + height**2) * mass / 12 / rho / bay_len,
        Is_y=(height**2 + width**2) * mass / 12 / rho / bay_len,
        Is_z=(length**2 + width**2) * mass / 12 / rho / bay_len,
        lengs=length,
        equ_wdths=width,
        heights=height,
        z_st=-height / 2,
        z_sb=height / 2,
    )
    ballast = Ballast(
        sb_z=120e6 / bay_len,
        sb_y=120e6 / bay_len,
        sb_x=120e6 / bay_len,
        etab_z=1,
        etab_y=2,
        etab_x=2,
        etab_r=2,
    )
    track = ContBallastedSingleRailTrack(
        rail=rail_60E1,
        pad=pad,
        slab=slab,
        ballast=ballast,
        l_track=60,
        z_f=0.081,
        y_f=0.0,
    )

    cases = {
        'PML, excitation at track center': (CFSPML(), 30.0),
        'PML, excitation at start of boundary domain': (CFSPML(), 10.0),
        'no PML (a = 0), excitation at start of boundary domain': (CFSPML(a=0.0), 10.0),
    }
    styles = {
        'PML, excitation at track center': {'color': 'k', 'lw': 2.0},
        'PML, excitation at start of boundary domain': {'color': 'tab:red', 'lw': 1.4, 'ls': '--'},
        'no PML (a = 0), excitation at start of boundary domain': {'color': 'tab:blue', 'lw': 0.7},
    }

    fig, axes = plt.subplots(2, 1, figsize=(9, 8), sharex=True)
    for label, (bound, x_exc) in cases.items():
        discr = DomSetup(track=track, bound=bound, req_simt=0.5)
        for ax, direction in zip(axes, ('vertical', 'lateral'), strict=True):
            kwargs = {'force_dir': 'lateral', 'z_e': -71e-3} if direction == 'lateral' else {}
            defl = Deflection(discr=discr, excit=GaussianImpulse(x_excit=x_exc, **kwargs), store='excit')
            TrackResponse(result=defl).show(ax=ax, label=label, **styles[label])
            pos = 'Pos. 1' if direction == 'vertical' else 'Pos. 2'
            ax.set_title(f'{direction.capitalize()} point mobility ({pos})')
    axes[0].set_xlabel('')
    for ax in axes:
        ax.set_xlim(100, 5000)
    axes[0].legend(fontsize=8.5, loc='lower right')
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'guide_pml_effect.png', dpi=150, facecolor='white')
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Sketch of the radiation model
# ---------------------------------------------------------------------------------------------
def make_radiation_sketch() -> None:
    """Sketch of the monopole model: rail surface sources, receiver, ground and image source."""
    from rolland.database.rail.db_rail import rail_60E1

    # rail outline in the Rolland convention: origin at the rail centroid, y to the left, z downward
    geo = np.asarray(rail_60E1.rl_geo, dtype=float)
    y_rail, z_rail = geo[:, 0], geo[:, 1]
    height = -z_rail  # height above the rail centroid, z upward (used in the right panel)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={'width_ratios': [1, 2.2]})

    # left: rail outline with surface elements and outward normals
    ax1.fill(y_rail, z_rail, color='#c8ccd8', ec='k', lw=1.2, zorder=2)
    idx = np.arange(0, len(y_rail), 40)
    # outward normal = tangent (from neighbouring outline points) rotated by 90 degrees
    step = 3
    ty = np.roll(y_rail, -step) - np.roll(y_rail, step)
    tz = np.roll(z_rail, -step) - np.roll(z_rail, step)
    area = 0.5 * np.sum(y_rail * np.roll(z_rail, -1) - np.roll(y_rail, -1) * z_rail)  # > 0: counter-clockwise
    sign = 1.0 if area > 0 else -1.0
    ny, nz = sign * tz[idx], -sign * ty[idx]
    norm = np.hypot(ny, nz)
    ax1.scatter(y_rail[idx], z_rail[idx], s=14, color='tab:blue', zorder=3)
    ax1.quiver(
        y_rail[idx],
        z_rail[idx],
        ny / norm,
        nz / norm,
        angles='xy',
        scale_units='xy',
        scale=90,
        color='tab:blue',
        width=0.004,
        zorder=3,  # arrows in data units
    )
    ax1.plot(0, 0, 'x', color='k', ms=9, mew=1.5, zorder=4)
    ax1.annotate('centroid', (0, 0), xytext=(-0.012, 0.012), fontsize=8.5, zorder=4)
    ax1.set_aspect('equal')
    ax1.invert_xaxis()  # y points to the left
    ax1.invert_yaxis()  # z points downward
    ax1.set_title('Rail surface mesh (cross-section)')
    ax1.set_xlabel('y [m]')
    ax1.set_ylabel('z [m]')

    # right: propagation paths
    ground_distance = 0.1  # distance between the lowest rail point and the ground (ground_distance)
    z_ground = float(height.min()) - ground_distance  # the ground lies below the rail foot
    recv = np.array([7.5, 1.2])
    src = np.array([0.0, float(height.mean())])
    img = np.array([0.0, 2 * z_ground - src[1]])
    ax2.axhline(z_ground, color='saddlebrown', lw=3, label='reflecting ground (optional)')
    ax2.fill_between([-1.0, 9], z_ground - 0.3, z_ground, color='#b89a7a', alpha=0.5, zorder=0)
    ax2.plot(*src, 'o', color='tab:blue', ms=7, label='rail (sources of all surface elements)')
    ax2.plot(*recv, 's', color='tab:red', ms=9, label='receiver (measurement_point)')
    ax2.plot(*img, 'o', mfc='none', mec='tab:blue', ms=7, label='image source')
    ax2.plot([src[0], recv[0]], [src[1], recv[1]], color='tab:blue', lw=1.3, label='direct path')
    ax2.plot([img[0], recv[0]], [img[1], recv[1]], color='tab:blue', lw=1.3, ls=':', label='reflected path')
    ax2.set_xlim(-1.0, 9)
    ax2.set_ylim(-0.6, 1.6)
    ax2.set_xlabel('lateral distance [m]')
    ax2.set_ylabel('height above rail centroid [m]')
    ax2.set_title('Propagation to the receiver')
    ax2.legend(loc='upper left', fontsize=8.5)
    fig.tight_layout()
    fig.savefig(IMG_DIR / 'guide_radiation_setup.png', dpi=150, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    todo = set(sys.argv[1:]) or {'pipeline', 'pml', 'radiation'}
    if 'pipeline' in todo:
        for th in THEMES:
            make_pipeline(th)
    if 'pml' in todo:
        make_pml_effect()
    if 'radiation' in todo:
        make_radiation_sketch()
