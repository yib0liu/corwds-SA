# 30 x 30 m circle-softmin scene

The nominal extent is [0,30] x [0,30] m. Every circle has diameter 1 m; centers are spaced 0.5 m apart. Perimeter circles fill the boundary strips, and a central rectangular block provides an internal obstacle. The effective wall is F <= 0, using beta=30 / m. Its zero contour defines the actual boundary.

`scene.npz` stores the centers, common radius, beta and plotted field. This preview contains no agent initialization or optimization run.

![Circle coverage and SDF](sdf.png)
