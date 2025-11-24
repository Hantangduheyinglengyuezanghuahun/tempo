import json, yaml, numpy as np, os, sys

orig_calib = "data/panoptic/160906_ian2_1/calibration_160906_ian2.json"  # original Panoptic file (unchanged)
yaml_calib = "camchain-.data2025-10-26-11-36-34.yaml"                    # your YAML
out_calib  = "data/panoptic/160906_ian2/calibration_160906_ian2.json"

def pad_dist(dist):
    d = list(dist or [])
    if len(d) == 4:
        d.append(0.0)
    return d[:5]

def load_yaml(p):
    with open(p, "r") as f:
        return yaml.safe_load(f)

def frob_err(RA, RB, TA, TB, w_t=1.0):
    return np.linalg.norm(RA - RB, "fro") + w_t * np.linalg.norm(TA - TB)

def main():
    with open(orig_calib, "r") as f:
        orig = json.load(f)
    y = load_yaml(yaml_calib)

    cam00 = [c for c in orig["cameras"] if c.get("name") == "00_00"][0]
    cam01o = [c for c in orig["cameras"] if c.get("name") == "00_01"][0]

    # Original world->cam extrinsics in Panoptic world (t in cm)
    R0 = np.array(cam00["R"], float)
    T0 = np.array(cam00["t"], float).reshape(3, 1)
    R1o = np.array(cam01o["R"], float)
    T1o = np.array(cam01o["t"], float).reshape(3, 1)

    # Kalibr relative: T_cn_cnm1 (cam0 -> cam1) in meters
    Trel = np.array(y["cam1"]["T_cn_cnm1"], float)
    Rrel = Trel[:3, :3]
    trel_cm = Trel[:3, 3:4] * 100.0  # meters -> centimeters (Panoptic t unit)

    # Hypothesis A: cam1 = Rrel @ cam0
    R1A = Rrel @ R0
    T1A = Rrel @ T0 + trel_cm

    # Hypothesis B: cam1 = Rrel^{-1} @ cam0
    Rreli = Rrel.T
    trel_inv_cm = -Rreli @ trel_cm
    R1B = Rreli @ R0
    T1B = Rreli @ T0 + trel_inv_cm

    # Pick the hypothesis that best matches original cam01
    eA = frob_err(R1A, R1o, T1A, T1o, w_t=0.01)
    eB = frob_err(R1B, R1o, T1B, T1o, w_t=0.01)
    useA = eA <= eB
    R1, T1 = (R1A, T1A) if useA else (R1B, T1B)

    print(f"[merge] errorA={eA:.6f} errorB={eB:.6f} -> using {'A' if useA else 'B'}")

    # Keep Panoptic K/dist/resolution (they match hdImgs exactly)
    def from_orig_with_RT(orig_cam, R, T):
        return {
            "name": orig_cam.get("name"),
            "type": orig_cam.get("type", "hd"),
            "resolution": orig_cam.get("resolution", [1920, 1080]),
            "panel": orig_cam["panel"],
            "node": orig_cam["node"],
            "K": orig_cam["K"],
            "distCoef": pad_dist(orig_cam.get("distCoef", [])),
            "R": np.array(R).tolist(),
            "t": np.array(T).reshape(3, 1).tolist(),
        }

    merged = dict(calibDataSource=os.path.basename(yaml_calib), cameras=[])
    merged["cameras"].append(from_orig_with_RT(cam00, R0, T0))
    merged["cameras"].append(from_orig_with_RT(cam01o, R1, T1))

    with open(out_calib, "w") as f:
        json.dump(merged, f, indent=2)
    print("Wrote:", out_calib)

if __name__ == "__main__":
    main()