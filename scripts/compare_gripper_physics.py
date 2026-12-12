"""Compare the physics setup of the Robotiq gripper between two robot USDs (debugging aid).

Prints, for the gripper's finger body and its collision shapes, the applied API schemas and authored
physics attributes, plus any collision groups and filtered pairs in the stage. Run in the container:
    isaaclab -p /projects/ur7e-pick-place/scripts/compare_gripper_physics.py
"""

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR  # noqa: E402
from pxr import Usd, UsdPhysics  # noqa: E402

from ur7e_pick_place.assets.ur7e import UR7E_USD_PATH  # noqa: E402

UR10E = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur10e/ur10e.usd"


def dump(path: str, variant: str | None) -> None:
    print(f"\n######## {path}")
    stage = Usd.Stage.Open(path)
    if variant:
        stage.GetDefaultPrim().GetVariantSets().GetVariantSet("Gripper").SetVariantSelection(variant)
    rng = Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies())
    for prim in rng:
        api = [str(a) for a in prim.GetAppliedSchemas()]
        if prim.IsA(UsdPhysics.CollisionGroup) or "PhysicsFilteredPairsAPI" in api:
            print(f"  [filter/group] {prim.GetPath()} {prim.GetTypeName()} {api}")
            for rel in prim.GetRelationships():
                print(f"      {rel.GetName()}: {[str(t) for t in rel.GetTargets()][:6]}")
        if prim.IsA(UsdPhysics.Joint) and (prim.GetTypeName() == "PhysicsFixedJoint"):
            j = UsdPhysics.Joint(prim)
            print(f"  [joint] {prim.GetPath()}  body0={[str(t) for t in j.GetBody0Rel().GetTargets()]}")
            print(f"          body1={[str(t) for t in j.GetBody1Rel().GetTargets()]}  apis={api}")
            for attr in prim.GetAttributes():
                if attr.HasAuthoredValue() and attr.GetName().startswith(
                    (
                        "physics:jointEnabled",
                        "physics:exclude",
                        "physics:collisionEnabled",
                        "physics:localPos0",
                        "physics:localPos1",
                    )
                ):
                    print(f"          {attr.GetName()} = {attr.Get()}")
        if "left_inner_finger" not in str(prim.GetPath()) or "knuckle" in str(prim.GetPath()):
            continue
        if not (prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)):
            continue
        print(f"  {prim.GetPath()}  type={prim.GetTypeName()}  instance_proxy={prim.IsInstanceProxy()}")
        print(f"      apis: {api}")
        for attr in prim.GetAttributes():
            n = attr.GetName()
            if n.startswith(("physics", "physx")) and attr.HasAuthoredValue():
                print(f"      {n} = {attr.Get()}")
        for rel in prim.GetRelationships():
            if rel.GetName().startswith(("physics", "physx", "material")):
                print(f"      rel {rel.GetName()} -> {[str(t) for t in rel.GetTargets()]}")


dump(UR7E_USD_PATH, None)
dump(UR10E, "Robotiq_2f_85")
app.close()
