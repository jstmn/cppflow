"""Independent check of the trajectories saved by run_benchmark.py. CPU only.

Uses no function of cppflow, jrl or klampt: the kinematics are read from the URDF here, collisions are computed
with python-fcl on the URDF's collision geometry, and the targets are rebuilt from the problem's YAML and CSV files.
"""
import itertools
import json
import os
import sys
import xml.etree.ElementTree as ET  # nosec - only reads the URDF of the authors' package

import fcl
import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

SRC = os.environ.get("SRC_DIR", "/opt/src")
OUT = os.environ.get("OUT_DIR", "/out")
# "collision" (judged) or "visual": the paper and the authors' own check (Klampt) use the <visual> meshes of the URDF
MESHES = os.environ.get("MESHES", "collision")
URDFS = os.path.join(SRC, "jrl/jrl/urdfs")
FETCH_ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "upperarm_roll_joint", "elbow_flex_joint",
             "forearm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
ROBOTS = {
    "panda": ("panda/panda_arm_hand_formatted.urdf", "panda_link0", "panda_hand",
              [f"panda_joint{i}" for i in range(1, 8)]),
    "fetch": ("fetch/fetch_formatted.urdf", "base_link", "gripper_link", ["torso_lift_joint"] + FETCH_ARM),
    "fetch_arm": ("fetch/fetch_formatted.urdf", "base_link", "gripper_link", FETCH_ARM),
}


def floats(text, default):
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def origin(element):
    transform = np.eye(4)
    node = element.find("origin")
    if node is not None:
        transform[:3, 3] = floats(node.get("xyz"), [0, 0, 0])
        transform[:3, :3] = Rotation.from_euler("xyz", floats(node.get("rpy"), [0, 0, 0])).as_matrix()
    return transform


class Model:
    def __init__(self, robot):
        urdf, self.base, self.tip, self.active = ROBOTS[robot]
        self.path = os.path.join(URDFS, urdf)
        root = ET.parse(self.path).getroot()  # nosec - file of the authors' package
        self.joints = {}
        for joint in root.findall("joint"):
            if joint.find("parent") is None:
                continue
            limit = joint.find("limit")
            axis = joint.find("axis")
            self.joints[joint.find("child").get("link")] = {
                "name": joint.get("name"), "type": joint.get("type"), "parent": joint.find("parent").get("link"),
                "origin": origin(joint), "axis": floats(axis.get("xyz") if axis is not None else None, [1, 0, 0]),
                "limit": (float(limit.get("lower", 0)), float(limit.get("upper", 0))) if limit is not None else None,
            }
        by_name = {j["name"]: j for j in self.joints.values()}
        self.types = [by_name[name]["type"] for name in self.active]
        self.limits = [by_name[name]["limit"] for name in self.active]
        self.geometry = {}
        for link in root.findall("link"):
            shapes = [s for s in (self.shape(c) for c in link.findall(MESHES)) if s is not None]
            if shapes:
                self.geometry[link.get("name")] = shapes

    def shape(self, collision):
        geometry = collision.find("geometry")
        mesh, box = geometry.find("mesh"), geometry.find("box")
        cylinder, sphere = geometry.find("cylinder"), geometry.find("sphere")
        if mesh is not None:
            name = mesh.get("filename").replace("package://", "").replace("file://", "")
            here = os.path.dirname(self.path)
            options = [os.path.join(here, name), os.path.join(URDFS, name),
                       os.path.join(SRC, "jrl/jrl", name)]
            found = [o for o in options if os.path.isfile(o)]
            if not found:
                raise FileNotFoundError(f"collision mesh {name}")
            loaded = trimesh.load(found[0], force="mesh")
            vertices = np.asarray(loaded.vertices) * floats(mesh.get("scale"), [1, 1, 1])
            bvh = fcl.BVHModel()
            bvh.beginModel(len(vertices), len(loaded.faces))
            bvh.addSubModel(vertices, np.asarray(loaded.faces))
            bvh.endModel()
            return bvh, origin(collision)
        if box is not None:
            return fcl.Box(*floats(box.get("size"), None)), origin(collision)
        if cylinder is not None:
            return fcl.Cylinder(float(cylinder.get("radius")), float(cylinder.get("length"))), origin(collision)
        if sphere is not None:
            return fcl.Sphere(float(sphere.get("radius"))), origin(collision)
        return None

    def link_poses(self, q, links):
        """World transform of every wanted link for a batch of configurations, (n, 4, 4) each."""
        value = {name: q[:, i] for i, name in enumerate(self.active)}
        poses = {self.base: np.tile(np.eye(4), (len(q), 1, 1))}

        def solve(link):
            if link in poses:
                return poses[link]
            if link not in self.joints:
                return None
            joint = self.joints[link]
            parent = solve(joint["parent"])
            if parent is None:
                return None
            motion = np.tile(np.eye(4), (len(q), 1, 1))
            if joint["name"] in value:
                axis = joint["axis"] / np.linalg.norm(joint["axis"])
                step = value[joint["name"]][:, None] * axis
                if joint["type"] == "prismatic":
                    motion[:, :3, 3] = step
                else:
                    motion[:, :3, :3] = Rotation.from_rotvec(step).as_matrix()
            poses[link] = parent @ joint["origin"] @ motion
            return poses[link]

        return {link: solve(link) for link in links}


class Checker:
    def __init__(self, name):
        with open(os.path.join(SRC, "cppflow/cppflow/problems", name + ".yaml"), encoding="utf-8") as handle:
            spec = yaml.safe_load(handle)
        self.model = Model(spec["robot"])
        rows = np.loadtxt(os.path.join(SRC, "cppflow/cppflow/paths", spec["path_name"] + ".csv"),
                          delimiter=",", skiprows=1)[:, 1:]
        offset = np.array(spec["path_xyz_offset"], dtype=float)
        if spec["path_offset_frame"] != "world":
            frame = spec["path_offset_frame"]
            offset += self.model.link_poses(np.zeros((1, len(self.model.active))), [frame])[frame][0, :3, 3]
        self.position = rows[:, :3] + offset
        self.rotation = Rotation.from_quat(rows[:, [4, 5, 6, 3]]) * Rotation.from_matrix(np.array(spec["path_R_offset"]))
        self.boxes = []
        for obstacle in spec.get("obstacles") or []:
            o = {k: v for part in obstacle for k, v in part.items()}
            centre = np.array([o["x"], o["y"], o["z"]]) + spec["obstacle_xyz_offset"]
            self.boxes.append(fcl.CollisionObject(fcl.Box(o["size_x"], o["size_y"], o["size_z"]),
                                                  fcl.Transform(np.eye(3), centre)))
        self.objects = {link: [(fcl.CollisionObject(g), t) for g, t in shapes]
                        for link, shapes in self.model.geometry.items()
                        if self.model.link_poses(np.zeros((1, len(self.model.active))), [link])[link] is not None}
        self.pairs = self.self_pairs()

    def body(self, link):
        """Name of the moving body a link belongs to (links joined by joints that do not move here)."""
        while link in self.model.joints and self.model.joints[link]["name"] not in self.model.active:
            link = self.model.joints[link]["parent"]
        return link

    def place(self, poses, i):
        for link, shapes in self.objects.items():
            for obj, local in shapes:
                transform = poses[link][i] @ local
                obj.setTransform(fcl.Transform(transform[:3, :3], transform[:3, 3]))

    def hit(self, a, b):
        return any(fcl.collide(x, y, fcl.CollisionRequest(), fcl.CollisionResult()) > 0
                   for (x, _), (y, _) in itertools.product(self.objects[a], self.objects[b]))

    def self_pairs(self):
        """Link pairs to test: not on the same or on adjacent bodies, and not overlapping in nearly all poses."""
        pairs = []
        for a, b in itertools.combinations(self.objects, 2):
            x, y = self.body(a), self.body(b)
            parents = [self.body(self.model.joints[l]["parent"]) if l in self.model.joints else None for l in (x, y)]
            if x != y and parents[0] != y and parents[1] != x:
                pairs.append((a, b))
        rng = np.random.default_rng(0)
        low = [-np.pi if t == "continuous" else l[0] for t, l in zip(self.model.types, self.model.limits)]
        high = [np.pi if t == "continuous" else l[1] for t, l in zip(self.model.types, self.model.limits)]
        q = rng.uniform(low, high, (200, len(low)))
        poses = self.model.link_poses(q, self.objects)
        count = dict.fromkeys(pairs, 0)
        for i in range(len(q)):
            self.place(poses, i)
            for pair in pairs:
                count[pair] += self.hit(*pair)
        self.always = [p for p in pairs if count[p] > 0.95 * len(q)]
        return [p for p in pairs if p not in self.always]

    def evaluate(self, q):
        q = np.asarray(q, dtype=float)
        tip = self.model.link_poses(q, [self.model.tip])[self.model.tip]
        position_mm = 1000 * np.linalg.norm(tip[:, :3, 3] - self.position, axis=1)
        rotation_deg = np.degrees((Rotation.from_matrix(tip[:, :3, :3]).inv() * self.rotation).magnitude())
        step = np.diff(q, axis=0)
        outside, revolute, prismatic, wraps = 0.0, [], [], 0
        for j, (kind, limit) in enumerate(zip(self.model.types, self.model.limits)):
            if kind == "continuous":
                wrapped = (step[:, j] + np.pi) % (2 * np.pi) - np.pi
                wraps += int((np.abs(wrapped - step[:, j]) > 1).sum())
                revolute.append(np.abs(wrapped))
            else:
                outside = max(outside, limit[0] - q[:, j].min(), q[:, j].max() - limit[1])
                (prismatic if kind == "prismatic" else revolute).append(np.abs(step[:, j]))
        poses = self.model.link_poses(q, self.objects)
        env_hits, self_hits, hit_pairs = 0, 0, set()
        for i in range(len(q)):
            self.place(poses, i)
            env = [link for link, shapes in self.objects.items() for obj, _ in shapes for box in self.boxes
                   if fcl.collide(obj, box, fcl.CollisionRequest(), fcl.CollisionResult()) > 0]
            own = [p for p in self.pairs if self.hit(*p)]
            env_hits += bool(env)
            self_hits += bool(own)
            hit_pairs.update(env)
            hit_pairs.update("+".join(p) for p in own)
        out = {
            "max_mm": position_mm.max(), "max_deg": rotation_deg.max(), "outside_limits": outside,
            "step_deg": np.degrees(np.max(revolute)), "step_cm": 100 * np.max(prismatic) if prismatic else 0.0,
            "rad": np.sum(revolute), "m": np.sum(prismatic) if prismatic else 0.0,
            "env_hits": env_hits, "self_hits": self_hits, "wraps": wraps,
        }
        out = {k: float(v) for k, v in out.items()}
        others = (out["max_deg"] < 0.101 and outside < 1e-5 and out["step_deg"] < 7.001 and out["step_cm"] < 2.0001
                  and env_hits == 0 and self_hits == 0)
        out["hits"] = sorted(hit_pairs)
        out["ok"] = bool(others and out["max_mm"] < 0.101)
        out["ok_1mm"] = bool(others and out["max_mm"] < 1.0)
        return out


def main():
    for name in sys.argv[1:]:
        folder = os.path.join(OUT, name)
        checker = Checker(name)
        print(f"[check] {name}: {len(checker.position)} waypoints, {len(checker.boxes)} boxes, "
              f"{len(checker.pairs)} self-collision pairs, always overlapping and skipped: {checker.always}")
        report = {}
        for run in range(100):
            file = os.path.join(folder, f"run{run}.npz")
            if not os.path.isfile(file):
                break
            data = np.load(file)
            t, valid, q = data["t"], data["valid"], data["q"]
            entry = {"first_row_s": float(t[0]) if len(t) else None, "rows": len(t)}
            index = np.flatnonzero(valid)
            entry["first_valid_s"] = float(t[index[0]]) if len(index) else None
            for limit in (2.5, 10.0, 50.0):
                before = index[t[index] <= limit]
                entry[str(limit)] = dict(checker.evaluate(q[before[-1]]), t=float(t[before[-1]])) if len(before) else None
            if len(index):
                entry["first"] = checker.evaluate(q[index[0]])
            entry["end_s"] = float(t[-1]) if len(t) else None
            report[run] = entry
            print(f"[check] {name} run {run}: {json.dumps(entry['50.0'])}")
        ends = [np.load(os.path.join(folder, f"run{r}.npz"))["q"][0] for r in report if report[r]["rows"]]
        apart = [float(np.abs(a - b).max()) for a, b in itertools.combinations(ends, 2)]
        report["min_seed_path_difference_rad"] = min(apart) if apart else None
        with open(os.path.join(folder, "check.json"), "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
