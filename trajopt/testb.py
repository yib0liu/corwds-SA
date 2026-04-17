import torch
from bezier import BezierCubic, BezierUnpacker, BezierFull

import matplotlib.pyplot as plt

# control_points = torch.tensor([
#         [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 5.0]],
#         [[5.0, 5.0], [7.0, 6.0], [8.0, 4.0], [10.0, 5.0]],
#         [[10.0, 5.0], [12.0, 6.0], [14.0, 8.0], [15.0, 10.0]]
#     ], dtype=torch.float32)

control_points= torch.tensor([
        [[0.0, 0.0], [0.5, 2.0], [-0.5, 2.0], [0.0, 1.0]],
        [[0.0, 1.0], [0.5, 0.0], [15.0, 8.0], [20.0, 10.0]],
        [[20.0, 10.0], [25.0, 12.0], [15.0, 18.0], [10.0, 15.0]]
    ], dtype=torch.float32)

print(control_points.shape)  # (3, 4, 2)
bf = BezierFull(control_points,device="cpu")
bf.build_LUT_hp()
x=bf.evaluate_hp(torch.linspace(0, 1, 20)[:-1])

bezier = BezierCubic()
t_samples = torch.linspace(0, 1, 100).view(-1, 1)
bezier_samples = bezier.evaluate(control_points, t_samples).reshape(-1,2)

plt.figure(figsize=(10, 5))
plt.plot(bezier_samples[:, 0], bezier_samples[:, 1], 'r--', alpha=0.5)
cp=control_points.reshape(-1, 2)
plt.scatter(cp[:, 0], cp[:, 1], s=20, c="r", marker='.')
plt.scatter(x[:,0], x[:,1], s=30, c="g", marker='o')

plt.show()