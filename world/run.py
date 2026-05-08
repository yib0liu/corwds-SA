import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from random import random
import torch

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


class WorldState:
	def __init__(self, num):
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
		# fixed, llm need
		self.num = num
		self.environment = ""
		self.anchors = []

		self.personality = [""] * num

		# state, llm need
		self.goal = ["" for _ in range(num)] # ["anchor name" for all agents]
		self.dialog = ["" for _ in range(num)] 
		self.reach = [False for _ in range(num)] 

		self.fixed =  [False for _ in range(num)] 

	def to_json(self):
		return json.dumps(vars(self))

	def retrive(self, ids):
		"""Structured world view keyed by agent id (for prompts / logs). Returns a dict."""
		agents = []
		for i in ids:
			status_msg = "Your reached your goal " if self.reach[i] else f"You are walking to your goal {self.goal[i]}"
			s = (
				f"Your agent id is: {i}\n"
				f"Your description is: {self.personality[i]}\n"
				f"{status_msg}\n"
				f"You just had the dialog: {self.dialog[i]}\n"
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
	print(f"[run] logs -> {log_dir}")
	try:
		cfg.to_json(os.path.join(log_dir, "world_config.json"))
	except Exception as ex:
		print(f"[run] warn: failed to snapshot world config: {ex!r}")

	# sim init
	gridnp, gridnp_binary = utils.readfile(cfg.map_path)
	sdf = build_vertex_sdf(gridnp_binary)
	opt_time = cfg.opt_ahead   # long enough to have dialog

	with open(cfg.agents_path, "r") as f:
		agents = json.load(f)
	n_agents = len(agents)
	world = WorldState(n_agents)
	with open(cfg.anchors_path, "r") as f:
		anchors = json.load(f)
	world.anchors = anchors
	with open(cfg.env_path, "r") as f:
		world.environment = f.read()
	for i,a in enumerate(agents):
		world.personality[i] = a["personality"]
		if "goal" in a.keys():
			world.goal[i] = a["goal"]
			a["end"] = anchors[a["goal"]]
		if a["fixed"] == True:
			world.fixed[i] = True

	# sim start
	elapsed = 0.0
	it=0
	last_ts =0.0

	starts = np.array([a["start"] for a in agents])
	ends = np.array([a["end"] for a in agents])
	goal_prev = ["" for _ in range(n_agents)]

	# local time
	attract = []
	dialogs = []

	# global time
	export_traj = []   # t,n,2 for mm
	export_traj_v = []  # t,n,2 for vis only
	export_opt = []  # iter, t, n, 2 for vis only 
	export_t = []
	export_dialog = []  # [[elapsed, [[1,"xxx"],[2,"xxx"],[1,"xxx"]...]]], [elapsed,[[3,"xxx"],[4,"xxx"],[3,"xxx"]],...]]]
	export_attract = []  # [[elapsed, [[1,2],[3,4]...]]]

	multi, param_init, waypoints_list = prepare_multi(
		gridnp, sdf, tcfg, opt_time, starts, ends, cpnews=None, attract=attract, fixed=world.fixed
	)

	param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)
	# param_opt = param_init.copy()

	pos = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.sim_fps) # t,n,2
	pos_v = multi.eval_pos(param_opt, 0, cfg.sim_time - elapsed, cfg.vis_fps) # t,n,2

	starts = pos[0]

	cpnews=[]
	for i in range(n_agents):
		if world.fixed[i]:
			pt = torch.as_tensor(starts[i], dtype=torch.float64).reshape(1, 2)
			cpnews.append(torch.cat([pt, pt, pt, pt], dim=0))
			continue
		c = unpack(multi, i, param_opt)
		prob = multi.probs[i]
		t_phys = torch.as_tensor(float(0.0), dtype=torch.float64, device=prob.device).view(1)
		four = prob.traj.split(c, t_phys[0])
		cpnew = torch.stack([p.reshape(2) for p in four], dim=0)
		cpnews.append(cpnew)
	seg_idx_list = []
	for i in range(n_agents):
		if world.fixed[i]:
			seg_idx_list.append(0)
		else:
			seg_idx_list.append(get_seg_idx(0.0, param_opt, multi, i))
		
	export_opt.append(pos_v)
	export_t.append(elapsed)

	viz.viz_one_step(
		multi=multi,
		param_init=param_init,
		param_opt=np.asarray(param_opt, dtype=np.float64),
		waypoints_list=waypoints_list,
		sdf=sdf,
		anchors=anchors,
		opt_time=float(opt_time),
		save_path=os.path.join(log_dir, f"viz_multi_opt_init.png"),
		show=True
	)
	plot_loss_curves(
		multi,
		show=True,
		save_path=os.path.join(log_dir, f"loss_iter_{it:03d}.png"),
		grad_save_path=os.path.join(log_dir, f"loss_grad_iter_{it:03d}.png"),
	)

	while elapsed < cfg.sim_time:
	# while it < 1:
		print(f"\n===== iter {it}  elapsed={elapsed:.2f}s =====\n")

		# if elapsed > 4.0 and elapsed <11.0:
		# 	attract = [[[0,1],[0.0,3.0]]]
		# 	export_attract.append([[0,1],[elapsed, elapsed+3.0]]) 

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
			groups.extend(llm.llm_grouping(world.retrive(cluster), cluster, debug=dbg))
		if dbg: print(f"[debug] LLM GROUPING: \ngroups: {groups!r}\n")

		time_step = 0.0  

		# add constraints           
		for group in groups:
			# call llm
			parsed = llm.llm_dialog(world.retrive(group), group, debug=dbg)
			# involved=parsed["involved"]
			dialog_raw = parsed["dialog"]
			attract_raw = parsed["attract"]
			goal_raw = parsed["goal"]

			if dialog_raw == []:
				continue
			
			# handle dialog
			duration = [len(text.split(" "))*cfg.per_word for agent, text in dialog_raw]
			start_t = random() * float(cfg.window)
			end_t = start_t + sum(duration)
			if dbg:
				print(
					f"[debug] UPDATING ONE GROUP: \ngroup={group!r} "
					f"dialog_lines={len(dialog_raw)} "
					f"start_t={start_t:.4f} end_t={end_t:.4f} sum(duration)={sum(duration):.4f}s "
					f"goal_raw={goal_raw!r}"
					f"attract_raw={attract_raw!r}"
				)
			attract.append([group, [start_t, end_t]])
			export_attract.append([group, [elapsed+start_t, elapsed+end_t]])
			dialogs.append(dialog_raw)
			export_dialog.append([elapsed+start_t, dialog_raw])
			for a in group:
				world.dialog[a] = dialog_raw

			# apply goal and attract
			for i, anchor_name in goal_raw:
				ends[i] = world.anchors[anchor_name]
				world.goal[i] = anchor_name

			for g in attract_raw:
				if end_t < cfg.sim_time-elapsed:
					attract.append([g, [end_t, cfg.sim_time - elapsed]])
					tmp.append((end_t, g))

			if dbg:
				print(
					f"[debug] append queues: "
					f"attract+={[group, [start_t, end_t]]!r} "
					f"export_attract+={[group, [elapsed + start_t, elapsed + end_t]]!r} "
				)

			if end_t > time_step:
				time_step = end_t

		# next trigger window    
		if time_step == 0.0:
			time_step = cfg.window           
		
		time_step = min(time_step, cfg.sim_time - elapsed)		

		if cfg.warm_start:
			multi, param_init = warm_start(
				multi, gridnp, seg_idx_list, cpnews, ends, opt_time, tcfg, attract, sdf, world.fixed, world.goal, goal_prev
			)
			waypoints_list = [
				(
					np.asarray([starts[i]], dtype=np.float64)
					if world.fixed[i]
					else np.asarray([starts[i], ends[i]], dtype=np.float64)
				)
				for i in range(n_agents)
			]
		else:
			multi, param_init, waypoints_list = prepare_multi(
				gridnp, sdf, tcfg, opt_time, starts, ends, cpnews, attract=attract, fixed=world.fixed
			)
		param_opt = opt_multi.optimize_multi(multi, param_init, tcfg)
					
		# reach goal
		for i in range(n_agents):
			prob = multi.probs[i]
			if getattr(prob, "fixed", False):
				world.reach[i] = True
				continue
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

		# export t->t+1
		tsf = int(time_step*cfg.sim_fps)
		tsfv = int(time_step*cfg.vis_fps)

		export_traj.append(pos[:tsf])  # t, n, 2
		export_traj_v.append(pos_v[:tsfv])  # t, n, 2
		export_opt.append(pos_v)
		export_t.append(elapsed)
		
		for end_t,g in tmp:
			export_attract.append([g,[elapsed+end_t,elapsed+time_step]])

		# for t+1
		elapsed += time_step

		starts = pos[tsf]
		goal_prev = world.goal

		dialogs = []
		attract = []

		cpnews=[]
		for i in range(n_agents):
			if world.fixed[i]:
				pt = torch.as_tensor(starts[i], dtype=torch.float64, device=multi.probs[i].device).reshape(1, 2)
				cpnews.append(torch.cat([pt, pt, pt, pt], dim=0))
				continue
			c = unpack(multi, i, param_opt)
			prob = multi.probs[i]
			t_phys = torch.as_tensor(float(time_step), dtype=torch.float64, device=prob.device).view(1)
			four = prob.traj.split(c, t_phys[0])
			cpnew = torch.stack([p.reshape(2) for p in four], dim=0)
			cpnews.append(cpnew)

		seg_idx_list = []
		for i in range(n_agents):
			if world.fixed[i]:
				seg_idx_list.append(0)
			else:
				seg_idx_list.append(get_seg_idx(time_step, param_opt, multi, i))

		viz.viz_one_step(
			multi=multi,
			param_init=param_init,
			param_opt=np.asarray(param_opt, dtype=np.float64),
			waypoints_list=waypoints_list,
			sdf=sdf,
			anchors=anchors,
			opt_time=float(opt_time),
			title=f"iter {it}",
			save_path=os.path.join(log_dir, f"viz_multi_opt_iter_{it:03d}.png"),
			show=True
		)
		plot_loss_curves(
			multi,
			show=True,
			save_path=os.path.join(log_dir, f"loss_iter_{it:03d}.png"),
			grad_save_path=os.path.join(log_dir, f"loss_grad_iter_{it:03d}.png"),
		)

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
