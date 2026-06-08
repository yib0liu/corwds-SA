```
cd world
python vis_world.py                                  # 默认 club 配置
python vis_world.py -c path/to/other_config.json     # 其它场景
python vis_world.py --save out.png --no-show         # 保存到 PNG，不弹窗
```


python world/run_t2.py \
  -c world/files/club1/world_config.json \
  --random-agents 6 \
  --p-tshirt 0.5 --p-extrovert 1.0 \
  --random-seed 42

python run_t2.py   -c /home/liuyibo/myrepo/crowds-llm/crowds-SA/world/files/club3/world_config.json  --random-agents 6   --p-tshirt 0.5 --p-extrovert 1.0   --random-seed 42

packages:

torch
numpy
pandas
scipy
matplotlib
ninja
pip install git+ssh://git@github.com/polyfem/polysolve-python.git