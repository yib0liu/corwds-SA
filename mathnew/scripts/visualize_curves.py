"""Render saved trajectories without running an optimizer.

python -m mathnew.scripts.visualize_curves RESULT_DIRECTORY [RESULT_DIRECTORY ...]
A directory may contain one run or a collection of runs.
"""
import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
from scipy.interpolate import BSpline
from mathnew.scripts.result_layout import artifact_path

def knots(n, k):
    return np.r_[np.zeros(k), np.arange(1, n-k+1)/(n-k+1), np.ones(k)]


def diagnostics(controls, cfg, targets, *, allow_invalid=False):
    times = np.linspace(0., cfg['t1'], 2001)
    temporal = BSpline(knots(cfg['n_d'], cfg['k_d']), np.eye(cfg['n_d']), cfg['k_d']-1)
    T = temporal(times/cfg['t1']); Tt = temporal(times/cfg['t1'], nu=1)/cfg['t1']
    spatial = BSpline(knots(cfg['n_g'], cfg['k_g']), np.eye(cfg['n_g']), cfg['k_g']-1)
    positions, speeds, ranges, derivatives, invalid = [], [], [], [], []
    for agent, row in enumerate(controls):
        cg, cd = row[:2*cfg['n_g']].reshape(-1, 2), row[2*cfg['n_g']:]
        s, st = T@cd, Tt@cd
        # Diagnostic evaluation never clips or extrapolates an invalid map.
        valid = np.isfinite(s) & (s >= 0) & (s <= 1)
        if not valid.all() and not allow_invalid:
            raise ValueError(f'Dense time map outside [0,1]: {s.min()}, {s.max()}')
        invalid.extend(dict(agent=agent, time=float(times[q]), g=float(s[q]))
                       for q in np.flatnonzero(~valid))
        p = np.full((len(times), 2), np.nan)
        v = np.full(len(times), np.nan)
        p[valid] = spatial(s[valid])@cg
        v[valid] = np.linalg.norm((spatial(s[valid], nu=1)@cg)*st[valid, None], axis=1)
        positions.append(p); speeds.append(v)
        ranges.extend((s.min(), s.max())); derivatives.append(st.min())
    positions, speeds = np.array(positions), np.array(speeds)
    return dict(max_speed=float(np.nanmax(speeds)), min_speed=float(np.nanmin(speeds)),
                agents_over_limit=int(np.sum(np.any(speeds > cfg['v_max'], axis=1))),
                min_g=float(min(ranges)), max_g=float(max(ranges)), min_g_dot=float(min(derivatives)),
                max_target_error=float(np.nanmax(np.linalg.norm(positions[:, -1]-targets, axis=1))),
                invalid_time_samples=invalid), positions, speeds


class GroupCircles:
    """Display JSON groups only during their physical-time windows."""

    def __init__(self, ax, groups, palette, t1):
        self.groups = groups
        self.t1 = t1
        self.circles, self.labels = [], []
        for color in palette:
            circle = Circle((0., 0.), 0., fill=False, edgecolor=color,
                            linewidth=1.8, visible=False, zorder=4)
            ax.add_patch(circle)
            label = ax.text(0., 0., '', color=color, fontsize=8, ha='center',
                            va='bottom', visible=False, zorder=5,
                            bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=1.5))
            self.circles.append(circle)
            self.labels.append(label)

    @property
    def artists(self):
        return self.circles + self.labels

    def update(self, positions, time):
        for i, (group, circle, label) in enumerate(zip(self.groups, self.circles, self.labels)):
            members = group['agents'] if isinstance(group, dict) else group
            start, end = group['time_window'] if isinstance(group, dict) else (0., self.t1)
            points = positions[members]
            visible = start <= time <= end and np.isfinite(points).all()
            circle.set_visible(visible)
            label.set_visible(visible)
            if not visible:
                continue
            center = points.mean(axis=0)
            radius = np.linalg.norm(points-center, axis=1).max() + .25
            circle.center = center
            circle.set_radius(radius)
            label.set_position((center[0], center[1]+radius+.1))
            label.set_text(f'G{i+1}: {members} | {start:g}–{end:g} s')


def animate(output, size, initial, finals, cfg, targets, scene=None, fps=10, groups=None):
    from matplotlib.colors import to_rgba
    colors=np.tile(to_rgba('#0072b2'),(size,1))
    if groups:
        palette=plt.cm.viridis(np.linspace(.05,.9,len(groups)))
        for i,group in enumerate(groups):colors[group['agents'] if isinstance(group,dict) else group]=palette[i]
    def dot_colors(speeds,time):
        result=colors.copy()
        if groups and isinstance(groups[0],dict):
            result[:]=to_rgba('#0072b2')
            for i,group in enumerate(groups):
                if group['time_window'][0]<=time<=group['time_window'][1]:
                    result[group['agents']]=palette[i]
        result[speeds>cfg['v_max']]=to_rgba('#d62728');return result
    data = {'Initial': diagnostics(initial, cfg, targets)}
    for name, controls in finals.items():
        data[name] = diagnostics(controls, cfg, targets, allow_invalid=True)
    (artifact_path(output, 'visualization_diagnostics.json')).write_text(json.dumps(dict(
        scope='2001 display time samples; distinct from optimization nodes',
        invalid_policy='No clipping or extrapolation; invalid positions are omitted.',
        states={name:values[0] for name,values in data.items()}), indent=2)+'\n')
    names = ('Initial', *finals)
    fig, axes = plt.subplots(1, len(names), figsize=(6*len(names), 6), constrained_layout=True, squeeze=False)
    axes = axes.ravel()
    spatial = BSpline(knots(cfg['n_g'], cfg['k_g']), np.eye(cfg['n_g']), cfg['k_g']-1)
    spatial_basis = spatial(np.linspace(0., 1., 501))
    all_controls = {'Initial': initial, **finals}
    dots, group_circles = [], []
    for ax, name in zip(axes, names):
        summary, positions, speeds = data[name]
        if scene is not None:
            ax.contourf(scene['grid_axis'], scene['grid_axis'], scene['sdf'],
                        levels=[scene['sdf'].min()-1, 0], colors=['.8'])
        for row in all_controls[name]:
            curve = spatial_basis @ row[:2*cfg['n_g']].reshape(-1, 2)
            ax.plot(curve[:, 0], curve[:, 1], color='.55', lw=.6, ls='--', alpha=.5)
        for i,p in enumerate(positions):
            ax.plot(p[:, 0], p[:, 1], color=colors[i], lw=1, alpha=.65)
        ax.scatter(targets[:, 0], targets[:, 1], marker='x', c='black', s=18, label='Target')
        dots.append(ax.scatter(positions[:, 0, 0], positions[:, 0, 1], s=35 if size == 1 else 12,
                               c=dot_colors(speeds[:,0],0.)))
        ax.set(title=name, xlabel='x (m)', ylabel='y (m)', aspect='equal')
        if summary['invalid_time_samples']:
            bad = summary['invalid_time_samples']
            agents = len({point['agent'] for point in bad})
            ax.set_title(f'{name}\nOmitted out-of-range samples: {len(bad)} | affected agents: {agents}',
                         fontsize=11)
        ax.grid(alpha=.15)
        if groups:
            group_circles.append(GroupCircles(ax, groups, palette, cfg['t1']))
    all_positions = np.concatenate([d[1].reshape(-1, 2) for d in data.values()])
    lo = np.minimum(np.nanmin(all_positions, axis=0), targets.min(axis=0))-.5
    hi = np.maximum(np.nanmax(all_positions, axis=0), targets.max(axis=0))+.5
    if scene is not None:
        lo = scene['extent'][[0, 2]]
        hi = scene['extent'][[1, 3]]
    for ax in axes:
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    axes[0].legend(handles=[
        Line2D([], [], color='.55', ls='--', label='Full spatial curve'),
        Line2D([], [], color='#0072b2', label='Travel during this time horizon'),
        Line2D([], [], color='black', marker='x', ls='', label='Target')], fontsize=8)
    if groups:
        labels=[f'Group {i+1}: {g["time_window"][0]:g}–{g["time_window"][1]:g} s'
                if isinstance(g,dict) else f'Group {i+1}' for i,g in enumerate(groups)]
        axes[-1].legend(handles=[Line2D([],[],color=palette[i],label=label) for i,label in enumerate(labels)],fontsize=7,ncol=2)
    title = fig.suptitle(f'{size} agents | physical time | red: speed > {cfg["v_max"]} m/s')
    # Geometry and labels stay fixed throughout the physical-time animation.
    fig.set_dpi(120)
    overlays = [artist for group in group_circles for artist in group.artists]
    for artist in dots+overlays+[title]:
        artist.set_animated(True)
    fig.canvas.draw()
    fig.set_layout_engine('none')
    background = fig.canvas.copy_from_bbox(fig.bbox)
    frames = np.linspace(0, 2000, max(2, round(cfg['t1']*fps))).astype(int)
    def update(frame):
        q = frames[frame]
        for dot, (_, positions, speeds) in zip(dots, data.values()):
            dot.set_offsets(positions[:, q])
            dot.set_color(dot_colors(speeds[:,q],cfg['t1']*q/2000))
        for group, (_, positions, _) in zip(group_circles, data.values()):
            group.update(positions[:,q], cfg['t1']*q/2000)
        title.set_text(f'{size} agent(s) | physical time {cfg["t1"]*q/2000:.2f} s | red: speed > {cfg["v_max"]} m/s')
    width, height = fig.canvas.get_width_height()
    video = artifact_path(output, f'motion_{size}.mp4')
    command = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba',
               '-s', f'{width}x{height}', '-framerate', str(fps), '-i', '-', '-an',
               '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-threads', '1',
               '-movflags', '+faststart', str(video)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in range(len(frames)):
            fig.canvas.restore_region(background)
            update(frame)
            for dot in dots:
                dot.axes.draw_artist(dot)
            for artist in overlays:
                if artist.get_visible():
                    artist.axes.draw_artist(artist)
            fig.draw_artist(title)
            encoder.stdin.write(fig.canvas.buffer_rgba())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise subprocess.CalledProcessError(encoder.returncode, command)
    for artist in dots+overlays:
        artist.set_visible(False)
    title.set_animated(False)
    title.set_text(f'{size} agents | full spatial curves and travel over {cfg["t1"]:g} s')
    fig.savefig(artifact_path(output, f'paths_{size}.png'), dpi=140, bbox_inches='tight')
    plt.close(fig)
    # Two encoding passes keep only the palette, rather than every GIF frame, in memory.
    with TemporaryDirectory(prefix='crowds-animation-') as directory:
        palette = Path(directory)/'palette.png'
        scale = f'scale={width*3//4}:{height*3//4}:flags=lanczos'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-filter_threads', '1',
                        '-i', str(video), '-vf', f'{scale},palettegen=stats_mode=diff',
                        '-frames:v', '1', '-update', '1', str(palette)], check=True)
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-filter_complex_threads', '1',
                        '-i', str(video), '-i', str(palette), '-filter_complex',
                        f'[0:v]{scale}[scaled];[scaled][1:v]paletteuse=dither=bayer',
                        '-loop', '0', str(artifact_path(output, f'motion_{size}.gif'))], check=True)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for name, (_, _, speeds) in data.items():
        maximum = np.ma.masked_invalid(speeds).max(axis=0).filled(np.nan)
        ax.plot(np.linspace(0, cfg['t1'], 2001), maximum, label=name)
    ax.axhline(cfg['v_max'], c='black', ls='--', label='Speed limit')
    ax.set(xlabel='Time (s)', ylabel='Maximum speed across agents (m/s)')
    ax.legend(); ax.grid(alpha=.2)
    fig.savefig(artifact_path(output, f'speed_{size}.png'), dpi=140); plt.close(fig)


def plot_initialization(output, initial, targets, labels, cfg, scene):
    """Separate geometry, physical motion, and speed diagnostics."""
    summary, _, speeds = diagnostics(initial, cfg, targets)
    spatial = BSpline(knots(cfg['n_g'], cfg['k_g']), np.eye(cfg['n_g']), cfg['k_g']-1)
    N = spatial(np.linspace(0., 1., 501))
    fig, ax = plt.subplots(figsize=(9, 9), constrained_layout=True)
    ax.contourf(scene['grid_axis'], scene['grid_axis'], scene['sdf'],
                levels=[scene['sdf'].min()-1, 0], colors=['.8'])
    ax.contour(scene['grid_axis'], scene['grid_axis'], scene['sdf'], levels=[0], colors='black', linewidths=.7)
    for i, row in enumerate(initial):
        p = N @ row[:2*cfg['n_g']].reshape(-1, 2)
        color = plt.cm.turbo(i/max(1, len(initial)-1))
        ax.plot(p[:, 0], p[:, 1], color=color, lw=.9, alpha=.65)
        ax.scatter(*p[0], s=13, color=color)
        ax.scatter(*targets[i], marker='x', s=22, color=color)
    ax.set(xlim=scene['extent'][:2], ylim=scene['extent'][2:], aspect='equal',
           xlabel='x (m)', ylabel='y (m)',
           title=f'INITIAL ONLY: {len(initial)} full spatial curves | horizon {cfg["t1"]:g} s\n'
                 f'{summary["agents_over_limit"]} agents exceed {cfg["v_max"]:g} m/s')
    ax.legend(handles=[Line2D([], [], color='black', label='Full curve: s = 0 to 1'),
                       Line2D([], [], color='black', marker='o', ls='', label='Spatial start'),
                       Line2D([], [], color='black', marker='x', ls='', label='Target')])
    fig.savefig(artifact_path(output, 'initialization.png'), dpi=150); plt.close(fig)
    names = list(dict.fromkeys(labels))
    columns = min(5, len(names))
    rows = (len(names)+columns-1)//columns
    fig, axes = plt.subplots(rows, columns, figsize=(max(7, 3.4*columns), 3*rows), constrained_layout=True, squeeze=False)
    times = np.linspace(0., cfg['t1'], speeds.shape[1])
    for ax, name in zip(axes.ravel(), names):
        for i in np.flatnonzero(np.array(labels) == name):
            ax.plot(times, speeds[i], alpha=.6, lw=.8)
        ax.axhline(cfg['v_max'], color='black', ls='--', lw=.8)
        ax.set(title=name, xlabel='t (s)', ylabel='Speed (m/s)')
        ax.grid(alpha=.2)
    for ax in axes.ravel()[len(names):]: ax.set_visible(False)
    fig.suptitle(f'INITIAL speed profiles | physical duration {cfg["t1"]:g} s | dashed line = speed limit')
    fig.savefig(artifact_path(output, 'initial_speeds.png'), dpi=150); plt.close(fig)


def render_saved(directory):
    meta = json.loads((directory/'initialization.json').read_text())
    cfg = {**meta['settings'], 'k_d': 4}
    scene = np.load(meta['scene'])
    saved = np.load(directory/'initialization.npz')
    plot_initialization(directory, saved['initial'], saved['targets'], saved['regimes'].tolist(), cfg, scene)
    finals = {}
    if (directory/'curves.npz').exists():
        result = json.loads((directory/'results.json').read_text())
        curves = np.load(directory/'curves.npz')
        finals[f"Optimized: {result['status']}"] = curves['final']
    animate(directory, len(saved['initial']), saved['initial'], finals, cfg, saved['targets'], scene,
            groups=meta.get('attraction_groups'))
    print(f'Wrote plots and animations: {directory}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    args = parser.parse_args()
    for directory in args.directories:
        runs = [directory] if (directory/'initialization.npz').exists() else sorted(p.parent for p in directory.rglob('initialization.npz'))
        for run in runs:
            render_saved(run)
