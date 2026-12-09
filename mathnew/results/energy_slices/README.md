# Energy slices

All plotted derivatives come from the C++ energy APIs. Inputs use two endpoint samples and seven controls. The last control is (x,0); the first control and target are (0,0). Other controls do not contribute with two samples.

Columns: energy, derivative with respect to the last control x coordinate, and its second derivative. At x=0 the exact norm has value zero but no classical gradient or Hessian; holes/gaps mark undefined derivatives. These are control derivatives, not time derivatives or velocity. epsilon=0.1 illustrates the transition and is not an optimization default.

![Energy and derivatives](energy_derivatives.png)

The longitudinal second derivative of |x| is zero for x != 0. The separate transverse plot shows H_yy=1/length, which explains the large Hessian near collapsed chords. The smooth Hessian stays finite for fixed positive epsilon.

![Transverse Hessian](transverse_curvature.png)

Run from crowds-SA: `python mathnew/tests/plot_energy_slices.py`.
