#!/usr/bin/env python3
import os, re, glob, json, argparse

def collect_frame_ids(seq_root, cams):
    ids = set()
    for cam in cams:
        pat = os.path.join(seq_root, 'hdImgs', cam, f'{cam}_*.jpg')
        for f in glob.glob(pat):
            m = re.search(r'_(\d{8})\.jpg$', os.path.basename(f))
            if m: ids.add(int(m.group(1)))
    return sorted(ids)

def write_hdpose_files(seq_root, frame_ids, fps=29.97, empty=True, people=0):
    out_dir = os.path.join(seq_root, 'hdPose3d_stage1_coco19')
    os.makedirs(out_dir, exist_ok=True)
    for i in frame_ids:
        univ = round(i / fps, 3)
        data = {
            "version": 0.7,
            "univTime": univ,
            "fpsType": "hd_29_97",
            "bodies": []
        }
        if not empty and people > 0:
            # Optional dummy person(s) with zero joints
            for pid in range(people):
                data["bodies"].append({
                    "id": pid,
                    "joints19": sum(([0.0, 0.0, 0.0, 0.5] for _ in range(19)), [])
                })
        out = os.path.join(out_dir, f'body3DScene_{i:08d}.json')
        with open(out, 'w') as fh:
            json.dump(data, fh)
    return out_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq-root', default='data/panoptic/160906_ian2', help='sequence root (contains hdImgs/)')
    ap.add_argument('--cams', nargs='+', default=['00_00','00_01'])
    ap.add_argument('--fps', type=float, default=29.97)
    ap.add_argument('--dummy-people', type=int, default=0, help='>0 to write zeroed joints instead of empty bodies')
    args = ap.parse_args()

    frames = collect_frame_ids(args.seq_root, args.cams)
    if not frames:
        raise SystemExit(f'No frames found under {args.seq_root}/hdImgs/{args.cams}/')
    out_dir = write_hdpose_files(args.seq_root, frames, fps=args.fps,
                                 empty=(args.dummy_people==0), people=args.dummy_people)
    print(f'Wrote {len(frames)} files to {out_dir}')

if __name__ == '__main__':
    main()