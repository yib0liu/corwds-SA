import os
import sys
import json
import argparse
import subprocess
from pathlib import Path
from datetime import datetime
from typing import Any
import shutil
import numpy as np
import pandas as pd
from random import random
import torch
import matplotlib.pyplot as plt

CURRENT_DIR = Path(__file__).resolve().parent
PARENT_DIR = CURRENT_DIR.parent
TRAJOPT_DIR = PARENT_DIR / "trajopt"

for p in [str(CURRENT_DIR), str(TRAJOPT_DIR)]:
	if p not in sys.path:
		sys.path.insert(0, p)

import utils
import opt_multi
import viz
from utils import plot_loss_curves
from sdf_utils import build_vertex_sdf
from world_config import WorldConfig
import llm
from grouping import temporal_spatial_clusters
from initprob import prepare_multi, warm_start, unpack, get_seg_idx
from post_run import run_motion_matching


def dialog_start_t_local(
	group: list[int],
	pos_tnk: np.ndarray,
	window: float,
	v_meet: float = 1.5,
) -> tuple[float, float, float]:
	"""Pick local dialog start time within ``[0, window)``.

	Uses max pairwise distance among ``group`` at ``pos_tnk[0]``; travel-time
	lower bound ``t_meet = max_dist / v_meet``. Then sample
	``start_t ~ Uniform(t_meet + eps, window - eps)`` when there is room;
	otherwise fall back to ``Uniform(0, window)``.
	"""
	w = float(window)
	v = float(v_meet)
	n_ag = int(pos_tnk.shape[1])
	ids = [int(i) for i in group if 0 <= int(i) < n_ag]
	if len(ids) < 2:
		max_dist = 0.0
	else:
		slice0 = pos_tnk[0, ids, :]
		xy = slice0.detach().cpu().numpy().astype(np.float64, copy=False)
		d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
		max_dist = float(d.max())
	t_meet = max_dist / v if v > 1e-12 else 0.0
	eps = 1e-6
	if w <= eps:
		return 0.0, max_dist, t_meet
	if t_meet + eps >= w:
		start_t = float(random() * w)
	else:
		t_lo = t_meet + eps
		start_t = float(t_lo + random() * (w - t_lo))
	return start_t, max_dist, t_meet


class Tee:
	def __init__(self, *streams):
		self.streams = streams

	def write(self, data):
		for s in self.streams:
			s.write(data)
			s.flush()

	def flush(self):
		for s in self.streams:
			s.flush()


class WorldState:
	def __init__(self, num,num_npc=0):
		'''
		dialog: all dialog groups at the same time
		dialog_history: for one agent, dialogs in time series
			[
				[(id3, "text1"), (id1, "text2"), (id3, "text3"), ...],
				[(id2, "text1"), (id4, "text2"), (id5, "text3"), ...],
				...
			]
		attract:# [([agent1,agent2,agent3], [t0,t1])]
		'''
		##### state for each iter!
		# llm need
		self.num = num
		self.num_npc = num_npc
		self.num_tot=num+num_npc
		self.environment = ""
		self.anchors = []

		self.personality = [""] * self.num_tot

		# state, llm need
		self.goal = ["" for _ in range(self.num_tot)] # ["anchor name" for all agents]
		self.dialog = ["" for _ in range(self.num_tot)] 
		self.diahist = [[] for _ in range(self.num_tot)] 
		self.reach = [False for _ in range(self.num)]  + [True for _ in range(self.num_npc)]

	def to_json(self):
		return json.dumps(vars(self))

	def retrive(self, ids):
		"""Structured world view keyed by agent id (for prompts / logs). Returns a dict."""
		agents = []
		for i in ids:
			status_msg = "Your reached your goal " if self.reach[i] else f"You are walking to your goal {self.goal[i]}"
			dh = json.dumps(self.diahist[i])
			s = (
				f"Your agent id is: {i}\n"
				f"Your description is: {self.personality[i]}\n"
				f"{status_msg}\n"
				f"Your dialog history is: {dh}\n"
			)
			agents.append(s)
		d = {
			"environment": self.environment,
			"anchors": [k for k,v in self.anchors.items()],
			"agents": agents,
		}
		return json.dumps(d)


# --------------------------------- main -----------------------------------

if __name__ == "__main__":
	DEVICE = "cpu"

	# api
	with open("apikey.txt", "r")as f:
		apikey = f.read()
		os.environ["OPENAI_API_KEY"] = apikey

	# config
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--config", "-c",
		default="/home/liuyibo/myrepo/crowds-llm/crowds-SA/world/files/mini/world_config.json"
	)
	parser.add_argument(
		"--debug",
		action="store_true",
		help="print dialog/attract/export diagnostics each iter (find why JSON is empty)",
	)
	args = parser.parse_args()
	dbg = args.debug
	print(f"[run] config -> {args.config}")

	cfg = WorldConfig.from_json(args.config)
	tcfg = cfg.trajopt

	# log setup
	log_root = cfg.log_root
	log_dir = os.path.join(
		log_root,
		f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
	)
	os.makedirs(log_dir, exist_ok=True)
	terminal_log_fp = open(os.path.join(log_dir, "terminal.log"), "a", encoding="utf-8")
	sys.stdout = Tee(sys.__stdout__, terminal_log_fp)
	sys.stderr = Tee(sys.__stderr__, terminal_log_fp)
	print(f"[run] logs -> {log_dir}")
	try:
		cfg.to_json(os.path.join(log_dir, "world_config.json"))
	except Exception as ex:
		print(f"[run] warn: failed to snapshot world config: {ex!r}")

	folder = os.path.dirname(args.config)
	shutil.copy2(args.config, os.path.join(log_dir, "world_config.json"))
	shutil.copy2(os.path.join(folder, "agents.json"), os.path.join(log_dir, "agents.json"))
	shutil.copy2(os.path.join(folder, "map.txt"), os.path.join(log_dir, "map.json"))
	shutil.copy2(os.path.join(folder, "anchors.json"), os.path.join(log_dir, "anchors.json"))
	
	# sim init
	gridnp, gridnp_binary = utils.readfile(cfg.map_path)
	sdf = build_vertex_sdf(gridnp_binary)
	opt_time = cfg.opt_ahead   # long enough to have dialog

	with open(cfg.agents_path, "r") as f:
		agents_raw = json.load(f)
	
	n_agents=10
	world = WorldState(n_agents, 0)
	with open(cfg.anchors_path, "r") as f:
		anchors = json.load(f)

	anchor_keys = list(anchors.keys())
	agents_raw = []
	for i in range(n_agents):
		g = anchor_keys[np.random.randint(len(anchor_keys))]
		a = {
			"start": [
				float(np.random.uniform(8.0, 22.0)),
				float(np.random.uniform(10.0, 20.0)),
			],
			"goal": g,
			"end": np.asarray(anchors[g], dtype=np.float64).tolist(),
			"fixed": False,
			"personality": (
				"Extrovert. You know that the climbing blub is distributing free T-shirt."
				if i % 2 == 0
				else "Extrovert."
			),
		}
		agents_raw.append(a)

	S,E=np.asarray([a["start"] for a in agents_raw],float),np.asarray([a["end"] for a in agents_raw],float); n=len(S); z=np.full(n,np.nan); plt.plot(np.c_[S[:,0],E[:,0],z].ravel(),np.c_[S[:,1],E[:,1],z].ravel(),"-",color="gray",lw=0.9,alpha=0.65); plt.scatter(*S.T); plt.scatter(*E.T,marker="s"); plt.axis("equal"); plt.savefig(os.path.join(log_dir,"agents_start_end.png"),dpi=120);plt.close()

	moving = [a for a in agents_raw if not a.get("fixed", False)]
	npc = [a for a in agents_raw if a.get("fixed", False)]
	agents = moving + npc
	n_agents = len(moving)
	n_npc = len(npc)
	static_npc_xy = None
	if n_npc > 0:
		static_npc_xy = np.asarray([a["start"] for a in npc], dtype=np.float64)

	world.anchors = anchors
	with open(cfg.env_path, "r") as f:
		world.environment = f.read()
	for i, a in enumerate(agents):
		world.personality[i] = a["personality"]
		if i < n_agents and "goal" in a:
			world.goal[i] = a["goal"]
			a["end"] = anchors[a["goal"]]

	# sim start
	elapsed = 0.0
	it=0
	last_ts =0.0
	last_parma=None

	starts = np.asarray([agents[i]["start"] for i in range(n_agents)], dtype=np.float64)
	ends = np.asarray(
		[agents[i].get("end", agents[i]["start"]) for i in range(n_agents)],
		dtype=np.float64,
	)
	goal_prev = ["" for _ in range(n_agents)]

	# local time
	attract = []
	# dialogs = []

	# global time
	export_traj = []   # t,n,2 for mm
	export_traj_v = []  # t,n,2 for vis only
	export_opt = []  # iter, t, n, 2 for vis only 
	export_t = []
	export_dialog = []  # [[elapsed, [[1,"xxx"],[2,"xxx"],[1,"xxx"]...]]], [elapsed,[[3,"xxx"],[4,"xxx"],[3,"xxx"]],...]]]
	export_attract = []  # [[elapsed, [[1,2],[3,4]...]]]
	export_geo = []
	export_llm=[]

	multi, param_init, waypoints_list = prepare_multi(
		gridnp, sdf, tcfg, opt_time, starts, ends, p_second=None, attract=attract,
		static_positions=static_npc_xy,
	)

	param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)
	last_param = param_opt

	pos = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.sim_fps) # t,n,2
	pos_v = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.vis_fps) # t,n,2
	geo = multi.eval_pos_geo(param_opt, 0, 1.0, cfg.sim_fps*20)

	starts = pos[0]
		
	export_opt.append(pos_v)
	export_t.append(elapsed)
	export_geo.append(geo)

	viz.viz_one_step(
		multi=multi,
		param_init=param_init,
		param_opt=np.asarray(param_opt, dtype=np.float64),
		waypoints_list=waypoints_list,
		sdf=sdf,
		anchors=anchors,
		opt_time=float(opt_time),
		save_path=os.path.join(log_dir, f"viz_multi_opt_init.png"),
		show=cfg.showplt
	)
	plot_loss_curves(
		multi,
		show=cfg.showplt,
		save_path=os.path.join(log_dir, f"loss_iter_init.png"),
		grad_save_path=os.path.join(log_dir, f"loss_grad_iter_init.png"),
	)

	while elapsed < cfg.sim_time:
	# while it < 1:
		print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====\n")

		# if elapsed > 4.0 and elapsed <6.0:
		# 	attract = [[[0,1],[0.0,5.0]]]
		# 	export_attract.append([[0,1],[elapsed+0.0, elapsed+5.0]]) 

		# find t
		clusters = temporal_spatial_clusters(
			pos,
			cfg.social_thres + 2 * cfg.agent_r,
			cfg.t_thres,
			cfg.window,
			cfg.sim_fps,
			debug=False,
		)
		if dbg: print(f"[debug] CLUSTERING: \nclusters: {clusters!r}\n")
		
		if cfg.enable_llm is False:
			clusters=[]

		# trigger dialog
		groups = []
		tmp = []

		for cluster in clusters:
			output,inputraw = llm.llm_grouping(world.retrive(cluster), cluster, debug=dbg)
			groups.extend(output)
			export_llm.append({"type":"grouping", "in": inputraw, "out": json.dumps(output)})
		if dbg: print(f"[debug] LLM GROUPING: \ngroups: {groups!r}\n")

		time_step = 0.0  

		# add constraints           
		for group in groups:
			# call llm
			parsed, inputraw = llm.llm_dialog(world.retrive(group), group, debug=dbg)
			export_llm.append({"type":"dialog", "in": inputraw, "out": json.dumps(parsed)})
			dialog_raw = parsed["dialog"]
			attract_raw = parsed["attract"]
			goal_raw = parsed["goal"]

			if dialog_raw == []:
				continue
			
			# handle dialog
			duration = [len(text.split(" "))*cfg.per_word for agent, text in dialog_raw]
			# start_t = random() * float(cfg.window)
			start_t, _max_pair_d, t_meet_lb = dialog_start_t_local(
				group, pos, cfg.window
			)
			end_t = start_t + sum(duration)
			if dbg:
				print(
					f"[debug] UPDATING ONE GROUP: \ngroup={group!r} "
					f"dialog_lines={len(dialog_raw)} "
					f"max_pair_dist={_max_pair_d:.4f} t_meet_lb={t_meet_lb:.4f} "
					f"start_t={start_t:.4f} end_t={end_t:.4f} sum(duration)={sum(duration):.4f}s "
					f"goal_raw={goal_raw!r}"
					f"attract_raw={attract_raw!r}"
				)
			attract.append([group, [start_t, end_t]])
			export_attract.append([group, [elapsed+start_t, elapsed+end_t]])
			if dbg:
				print(
					f"[debug] append queues: "
					f"attract+={[group, [start_t, end_t]]!r} "
					f"export_attract+={[group, [elapsed + start_t, elapsed + end_t]]!r} "
				)
			export_dialog.append([elapsed+start_t, dialog_raw])
			for a in group:
				world.dialog[a] = dialog_raw
				world.diahist[a].insert(0, dialog_raw)

			# # apply goal and attract
			# for i, anchor_name in goal_raw:
			# 	ends[i] = world.anchors[anchor_name]
			# 	world.goal[i] = anchor_name

			if end_t > time_step:
				time_step = end_t

			for g in attract_raw:
				if end_t < cfg.sim_time-elapsed:
					attract.append([g, [end_t, cfg.sim_time - elapsed]])
					# export_attract.append([g, [end_t, cfg.sim_time - elapsed]])
					tmp.append((end_t, g))
				if dbg:
					print(
						f"[debug] append queues: "
						f"attract+={[g, [end_t, cfg.sim_time - elapsed]]!r} "
						# f"export_attract+={[group, [elapsed + start_t, elapsed + end_t]]!r} "
					)

		# next trigger window    
		if time_step == 0.0:
			time_step = cfg.window           
		
		time_step = min(time_step, cfg.sim_time - elapsed)		

		if cfg.warm_start:
			multi, param_init = warm_start(
				multi, gridnp, starts, ends, max(opt_time,time_step), tcfg, attract, sdf, world.goal, goal_prev, last_ts, last_param
			)
		else:
			p_second = []
			for i in range(len(multi.probs)):
				c=unpack(multi,i,last_param)
				t_phys = torch.as_tensor(float(last_ts), dtype=torch.float64).view(1)
				four = multi.probs[i].traj.split(c, t_phys[0])
				cpnew = torch.stack([p.reshape(2) for p in four], dim=0)
				p_second.append(cpnew[1])

			multi, param_init, waypoints_list = prepare_multi(
				gridnp, sdf, tcfg, max(opt_time,time_step), starts, ends, p_second=p_second, attract=attract,
				static_positions=static_npc_xy,
			)
		param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)
	
		# apply goal and attract
		for i, anchor_name in goal_raw:
			ends[i] = world.anchors[anchor_name]
			world.goal[i] = anchor_name

		# reach goal
		for i in range(n_agents):
			prob = multi.probs[i]
			c = unpack(multi, i, param_opt)
			t = torch.tensor([float(time_step)], dtype=torch.float64, device=prob.device)
			with torch.no_grad():
				prob.traj.bezier.build_LUT_hp(c)
			s=prob.traj.reparameterize(t)
			frac = prob.traj.bezier.s2frac(s)
			if frac < 1.0 - 1e-4:
				world.reach[i] = False
			else:
				world.reach[i] = True
		
		pos = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.sim_fps) # t,n,2
		pos_v = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.vis_fps) # t,n,2
		geo = multi.eval_pos_geo(param_opt, 0, 1.0, cfg.sim_fps*20)

		# export t->t+1
		tsf = int(time_step*cfg.sim_fps)
		tsfv = int(time_step*cfg.vis_fps)

		export_traj.append(pos[:tsf])  # t, n, 2
		export_traj_v.append(pos_v[:tsfv])  # t, n, 2
		export_opt.append(pos_v)
		export_t.append(elapsed)
		export_geo.append(geo)
		
		for end_t,g in tmp:
			export_attract.append([g,[elapsed+end_t,elapsed+time_step]])

		# for t+1
		elapsed += time_step

		starts = pos[tsf]
		goal_prev = world.goal

		# dialogs = []
		attract = []

		last_ts = time_step
		last_param = param_opt

		viz.viz_one_step(
			multi=multi,
			param_init=param_init,
			param_opt=np.asarray(param_opt, dtype=np.float64),
			waypoints_list=waypoints_list,
			sdf=sdf,
			anchors=anchors,
			opt_time=float(max(opt_time,time_step)),
			title=f"iter {it}",
			save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
			show=cfg.showplt
		)
		plot_loss_curves(
			multi,
			show=cfg.showplt,
			save_path=os.path.join(log_dir, f"loss_iter_{it:03d}.png"),
			grad_save_path=os.path.join(log_dir, f"loss_grad_iter_{it:03d}.png"),
		)

		with open(os.path.join(log_dir, f"llm_{it}.json"), "w") as f:
			json.dump(export_llm, f,indent=4)

		it+=1

	if it > 0:
		export_traj = np.concatenate(export_traj, axis=0)
		
		t_steps, n_ag, _ = export_traj.shape
		# wide table: frame index + x0,y0,x1,y1,... for pandas CSV
		data = {"frame": np.arange(t_steps, dtype=np.int64)}
		for a in range(n_ag):
			data[f"x{a}"] = export_traj[:, a, 0]
			data[f"y{a}"] = export_traj[:, a, 1]
		pd.DataFrame(data).to_csv(
			os.path.join(log_dir, "trajectory.csv"), index=False,
		)

		export_traj_v = np.concatenate(export_traj_v, axis=0)
		
		for i,one in enumerate(export_geo):
			t_steps, n_ag, _ = one.shape
			# wide table: frame index + x0,y0,x1,y1,... for pandas CSV
			data = {"frame": np.arange(t_steps, dtype=np.int64)}
			for a in range(n_ag):
				data[f"x{a}"] = one[:, a, 0]
				data[f"y{a}"] = one[:, a, 1]
			pd.DataFrame(data).to_csv(
				os.path.join(log_dir, f"geo_{i}.csv"), index=False,
			)

		t_steps, n_ag, _ = export_traj_v.shape
		# wide table: frame index + x0,y0,x1,y1,... for pandas CSV
		data = {"frame": np.arange(t_steps, dtype=np.int64)}
		for a in range(n_ag):
			data[f"x{a}"] = export_traj_v[:, a, 0]
			data[f"y{a}"] = export_traj_v[:, a, 1]
		pd.DataFrame(data).to_csv(
			os.path.join(log_dir, "trajectory_v.csv"), index=False,
		)


		for i,one in enumerate(export_opt):
			t_steps, n_ag, _ = one.shape
			# wide table: frame index + x0,y0,x1,y1,... for pandas CSV
			data = {"frame": np.arange(t_steps, dtype=np.int64)}
			for a in range(n_ag):
				data[f"x{a}"] = one[:, a, 0]
				data[f"y{a}"] = one[:, a, 1]
			pd.DataFrame(data).to_csv(
				os.path.join(log_dir, f"opt_{i}.csv"), index=False,
			)

		with open(os.path.join(log_dir, "elapsed.json"), "w") as f:
			json.dump(export_t, f)

		with open(os.path.join(log_dir, "dialog.json"), "w") as f:
			json.dump(export_dialog, f)

		with open(os.path.join(log_dir, "attarct.json"), "w") as f:
			json.dump(export_attract, f)

		if dbg:
			print(export_dialog)        
			print(export_attract)        
		viz.anim(export_traj_v, export_opt, export_t,export_dialog, export_attract,sdf,anchors,os.path.join(log_dir, f"anim.mp4"),cfg)

	if it > 0:
		run_motion_matching(log_dir, cfg.sim_fps)