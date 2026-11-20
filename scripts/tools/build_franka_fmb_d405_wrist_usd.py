# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Build ``franka_panda_alphanist_fmb_d405.usda``: the Newton Franka with the FMB D405 wrist mount.

Inputs: the FMB "Franka D405 Wrist Mount" STEP exported as STL (mm, STEP frame) and Intel's
``realsense2_description/meshes/d405.stl``.

Usage: python build_franka_fmb_d405_wrist_usd.py MOUNT_STL D405_STL OUT_USDA [--margin 0.02] [--faces 4000]
"""

import argparse
import json

import numpy as np
import trimesh

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt

# --- Mount in its STEP frame (mm) ---
AXIS_XZ = np.array([-17.55, -104.5])  # flange axis position in STEP x/z
FLANGE_FACE_Y = 1.6  # plate face against the flange; the Hand side is -y
PLATE_MM = 1.6  # plate thickness between flange and Hand
ARM_DIR_XZ = np.array([72.2, -73.9]) / np.hypot(72.2, -73.9)  # axis to camera seat, STEP x/z

# --- Weighed masses (kg) ---
HAND_MASS, HAND_COM, HAND_I = 0.73, np.array([-0.01, 0.0, 0.03]), np.diag([0.001, 0.0025, 0.0017])
D405_MASS, D405_SIZE = 0.059, np.array([0.042, 0.042, 0.023])
MOUNT_PLASTIC_MASS = 0.176 - 2 * D405_MASS

LINK7_PATH = "/panda/Geometry/" + "/".join(f"panda_link{i}" for i in range(8))
HAND_PATH = f"{LINK7_PATH}/panda_hand"
HAND_JOINT_PATH = f"{LINK7_PATH}/PhysicsFixedJoint"
FLANGE_TO_HAND = 0.107  # m, stock


def step_to_link8() -> np.ndarray:
    """Rows: panda_link8 (flange) axes in STEP coordinates. Camera arms lie along link8 +y."""
    z_s = np.array([0.0, -1.0, 0.0])
    y_s = np.array([ARM_DIR_XZ[0], 0.0, ARM_DIR_XZ[1]])
    return np.stack([np.cross(y_s, z_s), y_s, z_s])


def link8_to_hand(p: np.ndarray) -> np.ndarray:
    """Points from the flange frame to the panda_hand frame (Hand offset by the plate, rotated -45 deg)."""
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # hand = link8 rotated -45 deg: v_hand = Rz(+45) v_link8
    return (rz @ (p - [0.0, 0.0, PLATE_MM / 1000.0]).T).T


def rot_link8_to_hand() -> np.ndarray:
    c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_seats(mesh_l8: trimesh.Trimesh):
    """Fit each camera to its pocket: back on the pocket floor, centred between both 42 mm wall pairs."""
    fc, fn, fa = mesh_l8.triangles_center, mesh_l8.face_normals, mesh_l8.area_faces
    r = np.hypot(fc[:, 0], fc[:, 1])
    seats = []
    for side in (+1, -1):
        sel = (r > 0.085) & (np.sign(fc[:, 1]) == side)
        obb = trimesh.PointCloud(fc[sel]).bounding_box_oriented
        T, ext = np.asarray(obb.primitive.transform), np.asarray(obb.primitive.extents)
        c0 = T[:3, 3]

        def planes(ax):
            para = sel & (np.abs(fn @ ax) > 0.97)
            acc = {}
            for o, s, a in zip(np.round((fc[para] - c0) @ ax * 1000.0), np.sign(fn[para] @ ax), fa[para]):
                acc[(o, s)] = acc.get((o, s), 0.0) + a
            return acc

        k = int(np.argmin(ext))
        fwd = T[:3, k] if T[:3, k] @ (np.array([0.0, 0.0, 0.15]) - c0) > 0 else -T[:3, k]
        floor = max(((o, a) for (o, s), a in planes(fwd).items() if s > 0), key=lambda t: t[1])[0]
        center = c0 + fwd * (floor / 1000.0 + D405_SIZE[2] / 2)
        axes = []
        for i in [j for j in range(3) if j != k]:
            ax = T[:3, i]
            acc = planes(ax)
            lo = [(o, a) for (o, s), a in acc.items() if s > 0]
            hi = [(o, a) for (o, s), a in acc.items() if s < 0]
            pair = max(
                ((lw, hw) for lw in lo for hw in hi if 38 <= hw[0] - lw[0] <= 46), key=lambda p: min(p[0][1], p[1][1])
            )
            center = center + ax * ((pair[0][0] + pair[1][0]) / 2000.0)
            axes.append(ax)
        x = axes[0]
        seats.append((np.stack([x, np.cross(fwd, x), fwd], axis=1), center))  # R columns x, y, viewing dir
    return seats


def box_inertia(m, size):
    a, b, c = size
    return m / 12.0 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def combine(parts):
    """parts: (mass, com, inertia about own com) in one frame -> total mass, com, inertia about com."""
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    inertia = np.zeros((3, 3))
    for mi, ci, ii in parts:
        d = ci - com
        inertia += ii + mi * (d @ d * np.eye(3) - np.outer(d, d))
    return m, com, inertia


def principal(inertia):
    w, v = np.linalg.eigh(inertia)
    if np.linalg.det(v) < 0:
        v[:, 0] *= -1
    q = Gf.Matrix3d(*v.T.flatten().tolist()).ExtractRotation().GetQuat()  # rows of v.T are the principal axes
    return w, Gf.Quatf(q.GetReal(), *q.GetImaginary())


def add_mesh(stage, path, verts, faces, color):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(verts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.astype(np.int32).flatten().tolist()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*verts.min(0)), Gf.Vec3f(*verts.max(0))]))
    return mesh


def set_pose(prim, R, t, scale=None):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*t))
    q = Gf.Matrix3d(*R.T.flatten().tolist()).ExtractRotation().GetQuat()
    xf.AddOrientOp().Set(Gf.Quatf(q.GetReal(), *q.GetImaginary()))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*scale))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mount_stl")
    ap.add_argument("d405_stl")
    ap.add_argument("out_usda")
    ap.add_argument("--margin", type=float, default=0.02, help="collision box inflation per side (m)")
    ap.add_argument("--faces", type=int, default=4000, help="render faces for the mount mesh")
    a = ap.parse_args()

    src = trimesh.load(a.mount_stl)
    c_step = np.array([AXIS_XZ[0], FLANGE_FACE_Y, AXIS_XZ[1]])
    v_l8 = (step_to_link8() @ (np.asarray(src.vertices) - c_step).T).T / 1000.0
    mount_l8 = trimesh.Trimesh(v_l8, np.asarray(src.faces), process=False)
    seats_l8 = camera_seats(mount_l8)

    r_h = rot_link8_to_hand()
    mount_h = trimesh.Trimesh(link8_to_hand(v_l8), np.asarray(src.faces), process=False)
    seats_h = [(r_h @ R, link8_to_hand(c[None])[0]) for R, c in seats_l8]

    # --- mass properties in the panda_hand frame ---
    mp = mount_h.copy()
    mp.density = MOUNT_PLASTIC_MASS / mp.volume
    parts = [(HAND_MASS, HAND_COM, HAND_I), (MOUNT_PLASTIC_MASS, mp.center_mass, mp.moment_inertia)]
    for R, c in seats_h:
        parts.append((D405_MASS, c, R @ box_inertia(D405_MASS, D405_SIZE) @ R.T))
    m_tot, com_tot, i_tot = combine(parts)
    diag, axes_q = principal(i_tot)
    payload = combine(parts[1:])

    # --- collision boxes: arm + camera seat beyond the Hand footprint, inflated ---
    r = np.hypot(v_l8[:, 0], v_l8[:, 1])
    boxes = []
    for side in (+1, -1):
        obb = trimesh.PointCloud(mount_h.vertices[(r > 0.045) & (np.sign(v_l8[:, 1]) == side)]).bounding_box_oriented
        T, ext = np.asarray(obb.primitive.transform), np.asarray(obb.primitive.extents)
        boxes.append((T[:3, :3], T[:3, 3], ext + 2 * a.margin))

    # --- author the layer ---
    stage = Usd.Stage.CreateNew(a.out_usda)
    stage.SetMetadata("metersPerUnit", 1.0)
    stage.SetMetadata("kilogramsPerUnit", 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = stage.DefinePrim("/panda", "Xform")
    root.GetReferences().AddReference("./franka_panda_alphanist.usda")
    stage.SetDefaultPrim(root)

    joint = stage.OverridePrim(HAND_JOINT_PATH)
    joint.CreateAttribute("physics:localPos0", Sdf.ValueTypeNames.Point3f).Set(
        Gf.Vec3f(0.0, 0.0, FLANGE_TO_HAND + PLATE_MM / 1000.0)
    )
    hand = stage.OverridePrim(HAND_PATH)
    hand.CreateAttribute("xformOp:translate", Sdf.ValueTypeNames.Double3).Set(
        Gf.Vec3d(0.0, 0.0, FLANGE_TO_HAND + PLATE_MM / 1000.0)
    )
    mass_api = UsdPhysics.MassAPI.Apply(hand)
    mass_api.CreateMassAttr(float(m_tot))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com_tot.tolist()))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diag.tolist()))
    mass_api.CreatePrincipalAxesAttr(axes_q)

    wrist = stage.DefinePrim(f"{HAND_PATH}/fmb_d405_wrist", "Xform")
    wrist.SetCustomDataByKey("source", "FMB 'Franka D405 Wrist Mount.step' + Intel realsense2_description d405.stl")
    vis = mount_h.simplify_quadric_decimation(face_count=a.faces) if a.faces < len(mount_h.faces) else mount_h
    add_mesh(
        stage, f"{wrist.GetPath()}/mount_visual", np.asarray(vis.vertices), np.asarray(vis.faces), (0.08, 0.08, 0.08)
    )
    cam = trimesh.load(a.d405_stl)
    cam.apply_scale(0.001)  # mesh origin: front glass between the IR axes; +z out of the glass
    for i, (R, c) in enumerate(seats_h):
        prim = stage.DefinePrim(f"{wrist.GetPath()}/d405_{i}", "Xform")
        set_pose(prim, R, c + R[:, 2] * D405_SIZE[2] / 2)  # place the glass, not the body centre
        add_mesh(stage, f"{prim.GetPath()}/visual", np.asarray(cam.vertices), np.asarray(cam.faces), (0.2, 0.2, 0.22))
    material = Sdf.Path("/panda/Physics/PhysicsMaterial")
    for i, (R, c, ext) in enumerate(boxes):
        cube = UsdGeom.Cube.Define(stage, f"{wrist.GetPath()}/collision_{i}")
        cube.CreateSizeAttr(1.0)
        cube.CreatePurposeAttr(UsdGeom.Tokens.guide)  # physics only, not rendered
        set_pose(cube.GetPrim(), R, c, scale=ext)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        prim = cube.GetPrim()
        prim.AddAppliedSchema("NewtonCollisionAPI")
        prim.CreateAttribute("newton:contactGap", Sdf.ValueTypeNames.Float).Set(0.0)
        UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(0.0)  # mass is set on the Hand body above
        prim.CreateRelationship("material:binding:physics").SetTargets([material])
    stage.GetRootLayer().Save()

    report = {
        "hand_plus_wrist": {
            "mass_kg": m_tot,
            "com_m": com_tot.tolist(),
            "diag_inertia": diag.tolist(),
            "principal_axes_wxyz": [axes_q.GetReal(), *axes_q.GetImaginary()],
        },
        "wrist_payload_hand_frame": {
            "mass_kg": payload[0],
            "com_m": payload[1].tolist(),
            "inertia_about_com": payload[2].tolist(),
        },
        "cameras_hand_frame": [
            {"glass_m": (c + R[:, 2] * D405_SIZE[2] / 2).tolist(), "view_dir": R[:, 2].tolist()} for R, c in seats_h
        ],
        "collision_boxes": [{"center_m": c.tolist(), "extents_m": e.tolist()} for _, c, e in boxes],
        "render_faces": {"mount": int(len(vis.faces)), "d405_each": int(len(cam.faces))},
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
