import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.spatial.distance import pdist
import os
import json
from data_io import load_trajectory, find_trajectory_csv
# --- 数据处理函数 ---

def get_density_variance(df, area_size=(30, 30), bins=10):
    variances = []
    frames = sorted(df['frame'].unique())
    for f in frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=bins, 
                                     range=[[0, area_size[0]], [0, area_size[1]]])
        variances.append(np.var(counts))
    return np.array(variances)

def get_gr_evolution(df, area_size=(30, 30), r_max=5, sample_step=100):
    rho = df['id'].nunique() / (area_size[0] * area_size[1])
    # 稍微细化步长以获得更平滑的图表
    r_bins = np.arange(0, r_max, 0.2) 
    r_centers = (r_bins[:-1] + r_bins[1:]) / 2
    dr = r_bins[1] - r_bins[0]
    
    gr_history = []
    frames = sorted(df['frame'].unique())[::sample_step]
    
    for f in frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        if len(pos) < 2:
            gr_history.append(np.zeros_like(r_centers))
            continue
        dists = pdist(pos)
        counts, _ = np.histogram(dists, bins=r_bins)
        # 标准 g(r) 归一化公式
        gr = (counts * 2) / (len(pos) * rho * 2 * np.pi * r_centers * dr)
        gr_history.append(gr)
    return frames, r_centers, np.array(gr_history).T

# --- Plotly 绘图逻辑 ---

def _pad_stack(seqs, fill=np.nan):
    L = max(len(s) for s in seqs)
    out = np.full((len(seqs), L), fill, dtype=np.float64)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = s
    return out


def _as_groups(scenarios):
    if isinstance(scenarios, dict):
        return dict(scenarios)
    return {"Ours": list(scenarios)}


def run(scenarios, *, out_dir="imgs", show=False):
    """Log dirs as a flat list (one condition) or ``dict[label, list[dir]]``.

    Writes ``gr_evolution_compare.html`` (one subplot per label when multiple)
    and ``density_variance_compare.html`` (all variance curves on one figure).
    Legacy single-list outputs also supported names when only one group."""
    os.makedirs(out_dir, exist_ok=True)
    groups = _as_groups(scenarios)

    raw: dict[str, dict] = {}
    for label, dirs in groups.items():
        gr_list, var_list = [], []
        for d in dirs:
            try:
                df_exp = load_trajectory(find_trajectory_csv(d))
            except FileNotFoundError as ex:
                print(f"[skip] {ex}")
                continue
            gr_list.append(get_gr_evolution(df_exp))
            var_list.append(get_density_variance(df_exp))

        if not gr_list:
            print(f"[densityvar2] [{label}] no usable trajectory.csv")
            continue
        raw[label] = {"gr_list": gr_list, "var_list": var_list}

    if not raw:
        raise SystemExit("no scenarios with usable trajectory.csv")

    # Truncate every per-scenario series to the GLOBAL shortest length so
    # all condition curves / heatmaps share the same x-axis.
    T_gr = min(
        min(g.shape[1] for _, _, g in r["gr_list"]) for r in raw.values()
    )
    T_var = min(
        min(len(v) for v in r["var_list"]) for r in raw.values()
    )
    print(f"[densityvar2] truncating to T_gr={T_gr}, T_var={T_var}")

    per_group: list[tuple[str, np.ndarray, np.ndarray, list, np.ndarray]] = []
    # (label, gr_mean, r_centers, shared_frames, var_mean)
    for label, r in raw.items():
        gr_stack = np.stack([g[:, :T_gr] for _, _, g in r["gr_list"]], axis=0)
        gr_mean = gr_stack.mean(axis=0)
        shared_frames = r["gr_list"][0][0][:T_gr]
        r_centers = r["gr_list"][0][1]
        var_stack = np.stack([v[:T_var] for v in r["var_list"]], axis=0)
        var_mean = var_stack.mean(axis=0)
        per_group.append((label, gr_mean, r_centers, shared_frames, var_mean))

    # Shared vmax across all group-averaged g(r) heatmaps
    all_vals = []
    for _, gr_mean, r_centers, _, _ in per_group:
        valid_r_idx = r_centers > 1.0
        if any(valid_r_idx):
            all_vals.append(gr_mean[valid_r_idx, :].ravel())
    if all_vals:
        global_vmax = float(np.percentile(np.concatenate(all_vals), 99.5))
    else:
        global_vmax = float(
            np.percentile(per_group[0][1], 99.5)
        )
    print(f"Auto-calculated VMAX (mean g(r), r > 1): {global_vmax:.2f}")
    global_vmax = max(global_vmax, 15.0)

    n_g = len(per_group)
    # Extra vertical room so subplot titles / axis labels do not overlap (esp. SVG export).
    _vs = 0.06 if n_g <= 1 else min(0.22, 0.10 + 0.05 * (n_g - 1))
    fig_gr = make_subplots(
        rows=n_g,
        cols=1,
        subplot_titles=[
            f"{lab} (mean of {len(groups[lab])} scenarios)"
            for lab, _, _, _, _ in per_group
        ],
        vertical_spacing=_vs,
    )
    for i, (label, gr_mean, r_centers, shared_frames, _) in enumerate(
        per_group, start=1
    ):
        fig_gr.add_trace(
            go.Heatmap(
                z=gr_mean,
                x=shared_frames,
                y=r_centers,
                colorscale="Viridis",
                zmin=0,
                zmax=global_vmax,
                showscale=(i == n_g),
                **(
                    {
                        "colorbar": dict(
                            title="g(r)",
                            len=0.55,
                            thickness=18,
                            yanchor="middle",
                            y=0.5,
                            x=1.02,
                            outlinewidth=0,
                        )
                    }
                    if i == n_g
                    else {}
                ),
                hovertemplate="Frame: %{x}<br>r: %{y}<br>g(r): %{z:.2f}<extra></extra>",
            ),
            row=i,
            col=1,
        )
        fig_gr.update_yaxes(title_text="Dist r", row=i, col=1)
        fig_gr.update_xaxes(title_text="Frames", row=i, col=1)

    # Subplot titles from make_subplots live in annotations; shrink slightly for export.
    fig_gr.update_annotations(font=dict(size=11))

    _h = int(140 * n_g + 140) if n_g > 1 else 420
    _w = 960
    fig_gr.update_layout(
        height=_h,
        width=_w,
        margin=dict(l=72, r=110, t=100, b=56),
        template="plotly_dark",
        title=dict(
            text="g(r) evolution (scenario-averaged per condition)",
            x=0.5,
            xanchor="center",
            y=0.995,
            yanchor="top",
            font=dict(size=15),
        ),
    )
    gr_html = (
        "gr_evolution_compare.html"
        if n_g > 1
        else "gr_evolution_ours_avg.html"
    )
    fig_gr.write_html(os.path.join(out_dir, gr_html))
    if show:
        fig_gr.show()

    fig_gr.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="black"),
        margin=dict(l=72, r=110, t=100, b=56),
    )
    try:
        gr_svg = os.path.join(out_dir, "gr.svg")
        fig_gr.write_image(gr_svg)
        print(f"Transparent SVG saved to {gr_svg}")
    except Exception as ex:
        print(f"[warn] write_image failed (need 'kaleido'): {ex!r}")

    fig_var = go.Figure()
    for label, _, _, _, var_mean in per_group:
        smooth = pd.Series(var_mean).rolling(window=50).mean()
        n_scen = len(groups[label])
        fig_var.add_trace(
            go.Scatter(
                y=smooth,
                mode="lines",
                name=f"{label} (mean of {n_scen})",
                hovertemplate="Frame: %{x}<br>Var: %{y:.2f}<extra></extra>",
            )
        )
    fig_var.update_layout(
        title="Spatial Clumping (Density Variance) — scenario-averaged per condition",
        xaxis_title="Frame Index",
        yaxis_title="Variance",
        template="plotly_dark",
        hovermode="x unified",
    )
    var_html = (
        "density_variance_compare.html"
        if n_g > 1
        else "density_variance_ours_avg.html"
    )
    fig_var.write_html(os.path.join(out_dir, var_html))
    if show:
        fig_var.show()


# --- 执行入口 ---

if __name__ == "__main__":
    LOG_ROOT = "/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/logs"
    SCENARIOS = [
        f"{LOG_ROOT}/run_t2_20260512_224428",
        f"{LOG_ROOT}/run_t2_20260512_182243",
        # 在这里再加你跑过的其它场景目录...
    ]

    # with open("expnames.json", "r") as f:
    #     SCENARIOS = json.load(f)["Ours"]

    run(SCENARIOS, show=False)