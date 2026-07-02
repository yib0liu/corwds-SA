# devlog

## `_bk` (`bspline.py`)

小工具：从 B-spline 基函数输出里取出第 `i` 个分量，供 `spline_trajectory.py` 里组装 Jacobian 使用。

### 背景

空间曲线 `γ(s) = Σ_i N_i(s) P_i`。对控制点求导时

\[
\frac{\partial \gamma}{\partial P_i} = N_i(s)
\]

所以在 `dgamma_dcg` / `dgamma_s_dcg` / `dgamma_ss_dcg` 里要填 Jacobian：`J[d, i*2+d] = N_i(s)`（`d` 是 x/y 分量）。

### `N0` 的形状不固定

`bspline_basis_ders_batch` 返回的基函数张量形状取决于参数 `s`：

| `s` 的形状 | 基函数张量形状 | 第 `i` 个基函数 |
|-----------|--------------|----------------|
| 标量 | `(n,)` | `N0[i]` |
| 内部被压成 0-d 标量 | `()` | 已是标量，不能再 `[i]` |
| 有 batch 维 | `(..., n)` | `N0[..., i]` |

### 实现

```python
def _bk(b: Tensor, k: int) -> Tensor:
    """Index the k-th basis entry; 0-d b is already scalar."""
    return b if b.ndim == 0 else b[..., k]
```

- `b.ndim == 0`：已是标量，直接返回（避免对 0-d tensor 索引出错）
- 否则：取最后一维的第 `k` 个元素，即 `N_k(s)`

### 调用处

仅在 `spline_trajectory.py` 的 `SpatialCurve.dgamma_dcg` 等三个方法中：

```python
J[d, i * 2 + d] = _bk(N0, i)
```

作用：把「第 i 个基函数在当前 s 的值」写入 Jacobian 对应位置，并兼容标量与 batch 两种 `s` 输入。
