import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy.spatial.distance import pdist
import os
import json
# --- 数据处理函数 ---

def get_density_variance(df, area_size=(20, 20), bins=10):
    variances = []
    frames = sorted(df['frame'].unique())
    for f in frames:
        pos = df[df['frame'] == f][['x', 'y']].values
        counts, _, _ = np.histogram2d(pos[:, 0], pos[:, 1], bins=bins, 
                                     range=[[0, area_size[0]], [0, area_size[1]]])
        variances.append(np.var(counts))
    return np.array(variances)

def get_gr_evolution(df, area_size=(20, 20), r_max=5, sample_step=100):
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

def run_analysis_and_plot(paths, trial_idx=0):
    os.makedirs("imgs", exist_ok=True)
    num_exps = len(paths)
    data_cache = {}
    global_vmax = 0

    # 1. 第一遍遍历：预计算所有数据并自动寻找全局 vmax (避开 r < 1)
    for exp_name, fps in paths.items():
        df_exp = pd.read_csv(fps[trial_idx] + "/pos.csv")
        frames, r_centers, gr_matrix = get_gr_evolution(df_exp)
        variances = get_density_variance(df_exp)
        
        data_cache[exp_name] = {
            "frames": frames, 
            "r_centers": r_centers, 
            "gr_matrix": gr_matrix, 
            "variances": variances
        }
        
        # 自动计算 vmax：排除 r < 1 的几何噪点，取 99.5 分位数
        valid_r_idx = r_centers > 1.0
        if any(valid_r_idx):
            current_max = np.percentile(gr_matrix[valid_r_idx, :], 99.5)
        else:
            current_max = np.percentile(gr_matrix, 99.5)
        
        global_vmax = max(global_vmax, current_max)

    print(f"Auto-calculated Global VMAX (for r > 1): {global_vmax:.2f}")

    global_vmax = 15

    # 2. 绘制 g(r) 热力图
    fig_gr = make_subplots(
        rows=num_exps, cols=1, 
        shared_xaxes=True,
        vertical_spacing=0.03,
        subplot_titles=[f"Exp: {name}" for name in paths.keys()]
    )

    for idx, (exp_name, data) in enumerate(data_cache.items()):
        fig_gr.add_trace(
            go.Heatmap(
                z=data["gr_matrix"],
                x=data["frames"],
                y=data["r_centers"],
                colorscale='Viridis',
                zmin=0, zmax=global_vmax,
                colorbar=dict(title="g(r)", x=1.02, len=0.8) if idx == 0 else None,
                showscale=(idx == 0),
                hovertemplate="Frame: %{x}<br>r: %{y}<br>g(r): %{z:.2f}<extra></extra>"
            ),
            row=idx + 1, col=1
        )
        fig_gr.update_yaxes(title_text="Dist r", row=idx+1, col=1)

    fig_gr.update_layout(
        height=250 * num_exps + 150,
        # title_text=f"Spatial Structure Evolution g(r) (Trial {trial_idx}) - Auto VMAX: {global_vmax:.2f}",
        template="plotly_dark"
    )
    fig_gr.update_xaxes(title_text="Frames", row=num_exps, col=1)
    
    fig_gr.write_html(f"imgs/gr_evolution_trial_{trial_idx}.html")
    fig_gr.show()

    # 强制修改背景透明度
    fig_gr.update_layout(
        # paper_bgcolor='rgba(0,0,0,0)',
        # plot_bgcolor='rgba(0,0,0,0)',
        # 1. 设置背景为白色
        paper_bgcolor='white',
        plot_bgcolor='white',
        # font=dict(color="black", size=12),
        font=dict(color="black") 
    )
    
    # 导出为静态矢量图
    fig_gr.write_image(f"imgs/gr.svg")
    print(f"Transparent SVG saved to imgs/gr.svg")

    # 3. 绘制 Density Variance 对比图
    fig_var = go.Figure()
    for exp_name, data in data_cache.items():
        smooth_var = pd.Series(data["variances"]).rolling(window=50).mean()
        fig_var.add_trace(go.Scatter(
            y=smooth_var,
            mode='lines',
            name=exp_name,
            hovertemplate=f"<b>{exp_name}</b><br>Frame: %{{x}}<br>Var: %{{y:.2f}}<extra></extra>"
        ))
    
    fig_var.update_layout(
        title="Spatial Clumping (Density Variance) Comparison",
        xaxis_title="Frame Index",
        yaxis_title="Variance",
        template="plotly_dark",
        hovermode="x unified"
    )
    
    fig_var.write_html(f"imgs/density_variance_trial_{trial_idx}_rand6.html")
    fig_var.show()



# --- 执行入口 ---

if __name__ == "__main__":
    paths = {
        "ours": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-1334"],
        "no decision llm": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152320"],
        "no grouping llm": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152323"],
        "no dialog llm": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-152326"],
        "no all": ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-150055"],
        "no cone vision" : ["/home/liuyibo/myrepo/unity/LAMB/ReplayLog/0119-163802"]
    }

    with open("expnames.json", "r") as f:
        paths=json.load(f)

    run_analysis_and_plot(paths, trial_idx=0)