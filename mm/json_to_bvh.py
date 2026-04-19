import json
import argparse
import numpy as np
from scipy.spatial.transform import Rotation

# Reflect Z to convert Unity (LHS, Y-up, Z-fwd) -> mm_tpose's RHS convention.
MIRROR = np.diag([1.0, 1.0, -1.0])

# End-site offsets copied from mm_tpose.bvh.
END_SITES = {
    "Head":       (0.000000,  18.005054, -0.001447),
    "RightWrist": (-18.667986, 0.000000,  0.000000),
    "LeftWrist":  (18.667986,  0.000000,  0.000000),
    "RightToe":   (0.000000,  -1.556332,  6.612435),
    "LeftToe":    (0.000000,  -1.556332,  6.612435),
}


def quat_to_euler_yxz(q_xyzw):
    """Unity LHS quaternion (xyzw) -> BVH Euler (Yrot, Xrot, Zrot) in degrees."""
    r = Rotation.from_quat(q_xyzw)
    R_rhs = MIRROR @ r.as_matrix() @ MIRROR
    ey, ex, ez = Rotation.from_matrix(R_rhs).as_euler("YXZ", degrees=True)
    return ey, ex, ez


def pos_to_bvh(xyz, scale):
    x, y, z = xyz
    # `+ 0.0` collapses signed zeros so the BVH text matches mm_tpose.bvh.
    return x * scale + 0.0, y * scale + 0.0, -z * scale + 0.0


def build_hierarchy(bone_names, parent_indices, rest_offsets, scale):
    children = [[] for _ in range(len(bone_names))]
    root_idx = -1
    for i, p in enumerate(parent_indices):
        if p == -1:
            root_idx = i
        else:
            children[p].append(i)

    lines = ["HIERARCHY"]

    def write_bone(idx, depth):
        pad = "\t" * depth
        name = bone_names[idx]
        ox, oy, oz = pos_to_bvh(rest_offsets[idx], scale)

        if parent_indices[idx] == -1:
            lines.append(f"{pad}ROOT {name}")
        else:
            lines.append(f"{pad}JOINT {name}")
        lines.append(f"{pad}{{")
        lines.append(f"{pad}\tOFFSET {ox:.6f} {oy:.6f} {oz:.6f} ")

        if parent_indices[idx] == -1:
            lines.append(
                f"{pad}\tCHANNELS 6 Xposition Yposition Zposition Yrotation Xrotation Zrotation"
            )
        else:
            lines.append(f"{pad}\tCHANNELS 3 Yrotation Xrotation Zrotation")

        if children[idx]:
            for child in sorted(children[idx]):
                write_bone(child, depth + 1)
        else:
            ex, ey, ez = END_SITES.get(name, (0.0, 0.0, 0.0))
            lines.append(f"{pad}\tEnd Site")
            lines.append(f"{pad}\t{{")
            lines.append(f"{pad}\t\tOFFSET {ex:.6f} {ey:.6f} {ez:.6f} ")
            lines.append(f"{pad}\t}}")

        lines.append(f"{pad}}}")

    write_bone(root_idx, 0)
    return lines, root_idx


def parse_args():
    parser = argparse.ArgumentParser(description="Convert motion JSON to BVH")
    parser.add_argument(
        "-i",
        "--input",
        default="mm_blender_motion.motion.json",
        help="Path to the input motion JSON file",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="mm_blender_motion.bvh",
        help="Path to the output BVH file",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading {args.input} ...")
    with open(args.input) as f:
        data = json.load(f)

    bone_names = data["bone_names"]
    parent_indices = data["parent_indices"]
    rest_offsets = data["rest_offsets"]
    fps = data["fps"]
    frame_count = data["frame_count"]
    scale = 1.0 / data["bvh_scale"]                    # 0.01 -> x100  (m -> cm)

    bone_world_pos = data["bone_world_positions"]
    bone_local_rot = data["bone_local_rotations_xyzw"]
    bone_world_rot = data["bone_world_rotations_xyzw"]

    hierarchy_lines, root_idx = build_hierarchy(
        bone_names, parent_indices, rest_offsets, scale
    )

    motion_lines = ["MOTION", f"Frames: {frame_count}", f"Frame Time: {1.0/fps:.6f}"]

    print(f"Converting {frame_count} frames ...")
    for fi in range(frame_count):
        ch = []

        # Root: world position + world rotation (YXZ Euler)
        wp = bone_world_pos[fi][root_idx]
        px, py, pz = pos_to_bvh(wp, scale)
        ch.extend([px, py, pz])

        # All bones: rotation. Root uses world rotation (the simulation-root
        # bone is omitted from the BVH, so its yaw must be folded into the BVH
        # root). Children use their local-to-parent rotation.
        for bi in range(len(bone_names)):
            quat = bone_world_rot[fi][bi] if bi == root_idx else bone_local_rot[fi][bi]
            ey, ex, ez = quat_to_euler_yxz(quat)
            ch.extend([ey, ex, ez])

        motion_lines.append(" ".join(f"{v:.6f}" for v in ch) + " ")

    with open(args.output, "w") as f:
        f.write("\n".join(hierarchy_lines + motion_lines))

    print(f"Saved: {args.output}")
    print(f"  Bones : {len(bone_names)}")
    print(f"  Frames: {frame_count}  @  {fps} fps")
    print(f"  Hierarchy matches mm_tpose.bvh (YXZ rotation, Z-mirrored positions)")


if __name__ == "__main__":
    main()
