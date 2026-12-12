"""Print the structure of a robot USD: variant sets, articulation roots, joints and links.

Run inside the Isaac Lab container:
    isaaclab -p /projects/ur7e-pick-place/scripts/inspect_robot_usd.py [ur7e|ur5e|ur10e|<usd path>] [variant]

``ur7e`` (default) inspects the asset the task spawns: it must show exactly one articulation root.
"""

import sys

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "ur7e"
variant = sys.argv[2] if len(sys.argv) > 2 else None
if name == "ur7e":  # the asset the task actually spawns
    from ur7e_pick_place.assets.ur7e import UR7E_USD_PATH as path
else:
    path = name if "/" in name else f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/{name}/{name}.usd"
print(f"\n##### {path}  (Gripper variant: {variant})")

stage = Usd.Stage.Open(path)
root = stage.GetDefaultPrim()
print("default prim:", root.GetPath())
vsets = root.GetVariantSets()
for vs_name in vsets.GetNames():
    vs = vsets.GetVariantSet(vs_name)
    print(f"variant set '{vs_name}': {vs.GetVariantNames()}  (selected: {vs.GetVariantSelection()!r})")
if variant:
    vsets.GetVariantSet("Gripper").SetVariantSelection(variant)

roots, joints, bodies = [], [], []
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        roots.append(str(prim.GetPath()))
    if prim.IsA(UsdPhysics.Joint):
        kind = prim.GetTypeName()
        j = UsdPhysics.Joint(prim)
        excluded = j.GetExcludeFromArticulationAttr().Get()
        joints.append(f"{prim.GetName():40s} {kind:24s} {'(excluded)' if excluded else ''}")
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        bodies.append(prim.GetName())
print(f"\narticulation roots ({len(roots)}):")
for r in roots:
    print("  ", r)
print(f"\njoints ({len(joints)}):")
for j in joints:
    print("  ", j)
print(f"\nrigid bodies ({len(bodies)}): {bodies}")

# collision shapes per rigid body (a body with none passes through everything)
print("\ncollision shapes per rigid body:")
for prim in stage.Traverse():
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        continue
    n_on, n_off = 0, 0
    for d in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if d != prim and d.HasAPI(UsdPhysics.RigidBodyAPI):
            continue
        if d.HasAPI(UsdPhysics.CollisionAPI):
            enabled = UsdPhysics.CollisionAPI(d).GetCollisionEnabledAttr().Get()
            if enabled is False:
                n_off += 1
            else:
                n_on += 1
    print(f"  {str(prim.GetPath()):70s} enabled {n_on:3d}  disabled {n_off:3d}")
# where the finger geometry really is, in the last arm link's frame (sets the TCP offset)
cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
xf_cache = UsdGeom.XformCache()
wrist = next((p for p in stage.Traverse() if p.GetName() == "wrist_3_link"), None)
if wrist is not None:
    to_wrist = xf_cache.GetLocalToWorldTransform(wrist).GetInverse()
    print("\nfinger geometry in wrist_3_link frame (bbox centre / min / max, metres):")
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (
            "inner_finger" in prim.GetName() or prim.GetPath().pathString.endswith("Robotiq_2F_85/base_link")
        ):
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            lo, hi = to_wrist.Transform(box.GetMin()), to_wrist.Transform(box.GetMax())
            c = (lo + hi) / 2
            fmt = lambda v: "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"  # noqa: E731
            print(f"  {prim.GetName():22s} centre {fmt(c)}  min {fmt(lo)}  max {fmt(hi)}")
app.close()
