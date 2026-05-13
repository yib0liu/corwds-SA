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


def run(scenarios, *, out_dir="imgs", show=False):
    """``scenarios`` is a list of world/run_t2.py log dirs (all = Ours).
    Computes g(r) and density variance per scenario, then plots the mean
    across scenarios. Outputs go to ``out_dir/{gr_evolution,density_variance}_ours_avg.html``."""
    os.makedirs(out_dir, exist_ok=True)

    gr_list, var_list = [], []
    for d in scenarios:
        try:
            df_exp = load_trajectory(find_trajectory_csv(d))
        except FileNotFoundError as ex:
            print(f"[skip] {ex}")
            continue
        gr_list.append(get_gr_evolution(df_exp))
        var_list.append(get_density_variance(df_exp))

    if not gr_list:
        raise SystemExit("no scenarios with usable trajectory.csv")

    # average g(r) along time-sample axis (align to shortest scenario)
    T_min = min(g.shape[1] for _, _, g in gr_list)
    gr_stack = np.stack([g[:, :T_min] for _, _, g in gr_list], axis=0)
    gr_mean = gr_stack.mean(axis=0)
    shared_frames = gr_list[0][0][:T_min]
    r_centers = gr_list[0][1]

    # vmax: 99.5 pct ignoring r<1 noise
    valid_r_idx = r_centers > 1.0
    if any(valid_r_idx):
        global_vmax = float(np.percentile(gr_mean[valid_r_idx, :], 99.5))
    else:
        global_vmax = float(np.percentile(gr_mean, 99.5))
    print(f"Auto-calculated VMAX (mean g(r), r > 1): {global_vmax:.2f}")
    global_vmax = max(global_vmax, 15.0)

    # 1. g(r) heatmap of the scenario-averaged matrix
    fig_gr = make_subplots(rows=1, cols=1,
                           subplot_titles=[f"Ours (mean of {len(gr_list)} scenarios)"])
    fig_gr.add_trace(
        go.Heatmap(
            z=gr_mean, x=shared_frames, y=r_centers,
            colorscale="Viridis",
            zmin=0, zmax=global_vmax,
            colorbar=dict(title="g(r)", x=1.02, len=0.8),
            hovertemplate="Frame: %{x}<br>r: %{y}<br>g(r): %{z:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig_gr.update_yaxes(title_text="Dist r", row=1, col=1)
    fig_gr.update_layout(height=400, template="plotly_dark")
    fig_gr.update_xaxes(title_text="Frames", row=1, col=1)

    fig_gr.write_html(os.path.join(out_dir, "gr_evolution_ours_avg.html"))
    if show:
        fig_gr.show()

    fig_gr.update_layout(paper_bgcolor="white", plot_bgcolor="white",
                         font=dict(color="black"))
    try:
        gr_svg = os.path.join(out_dir, "gr.svg")
        fig_gr.write_image(gr_svg)
        print(f"Transparent SVG saved to {gr_svg}")
    except Exception as ex:
        print(f"[warn] write_image failed (need 'kaleido'): {ex!r}")

    # 2. mean density variance over scenarios
    var_mean = np.nanmean(_pad_stack(var_list), axis=0)
    smooth = pd.Series(var_mean).rolling(window=50).mean()
    fig_var = go.Figure()
    fig_var.add_trace(go.Scatter(
        y=smooth, mode="lines",
        name=f"Ours (mean of {len(var_list)})",
        hovertemplate="Frame: %{x}<br>Var: %{y:.2f}<extra></extra>",
    ))
    fig_var.update_layout(
        title="Spatial Clumping (Density Variance) - Ours, scenario-averaged",
        xaxis_title="Frame Index",
        yaxis_title="Variance",
        template="plotly_dark",
        hovermode="x unified",
    )
    fig_var.write_html(os.path.join(out_dir, "density_variance_ours_avg.html"))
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