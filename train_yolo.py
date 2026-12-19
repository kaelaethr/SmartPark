"""
train_yolo.py - train the SmartPark YOLOv8s car detector on your own PC (NVIDIA GPU).

Same training as SmartPark_YOLOv8_Final.ipynb (section 3), without Colab:
  1. downloads our CARPK dataset version from Roboflow (asks for the API key, hidden),
  2. trains YOLOv8s with the same settings,
  3. prints precision, recall, mAP50, mAP50-95 and speed on the test split (val if there is none).

Usage (PowerShell, in the SmartPark folder):
  python train_yolo.py                        # download + train 30 epochs
  python train_yolo.py --epochs 20 --batch 8  # change settings
  python train_yolo.py --data path\\to\\data.yaml   # skip the download, use a dataset you already have
  python train_yolo.py --resume               # continue a run that was cut off

Results go to runs\\smartpark\\<name>\\ (weights\\best.pt, results.csv, plots).
"""
import argparse
import os
from getpass import getpass

# Roboflow dataset version (from app.roboflow.com/<workspace>/<project>)
WORKSPACE = 'shrkiiq1-gmail-com'
PROJECT = 'carpk-317fw-oumdu'
VERSION = 2


def download_dataset():
    from roboflow import Roboflow
    key = os.environ.get('ROBOFLOW_API_KEY') or getpass('Roboflow API key: ')
    rf = Roboflow(api_key=key)
    dataset = rf.workspace(WORKSPACE).project(PROJECT).version(VERSION).download('yolov8')
    return os.path.join(dataset.location, 'data.yaml')


def main():
    ap = argparse.ArgumentParser(description='Train YOLOv8s on our CARPK version.')
    ap.add_argument('--data', help='data.yaml of a dataset already on disk (skips the download)')
    ap.add_argument('--model', default='yolov8s.pt', help='starting weights (transfer learning)')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--imgsz', type=int, default=1024, help='cars are small, so keep this at 1024')
    ap.add_argument('--batch', type=int, default=8, help='8 fits an 8 GB GPU at imgsz 1024; -1 = auto')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--name', default='smartpark_yolov8s_local')
    ap.add_argument('--resume', action='store_true', help='continue the run in runs/smartpark/<name>')
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise SystemExit('No CUDA GPU found by PyTorch. Install the CUDA build of PyTorch first '
                         '(see the README), or train in Colab.')
    print('GPU:', torch.cuda.get_device_name(0))

    # absolute path: with a relative one, newer Ultralytics nests it under runs\detect\
    project = os.path.abspath(os.path.join('runs', 'smartpark'))
    run_dir = os.path.join(project, args.name)
    if args.resume:
        model = YOLO(os.path.join(run_dir, 'weights', 'last.pt'))
        model.train(resume=True)
        run_dir = str(model.trainer.save_dir)
    else:
        data = args.data or download_dataset()
        model = YOLO(args.model)
        model.train(
            data=data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=0,
            workers=args.workers, patience=10, seed=0,
            # the dataset version already has its augmentations; these are YOLO's own on top:
            flipud=0.5, fliplr=0.5, degrees=0, close_mosaic=5,
            project=project, name=args.name, exist_ok=True,
        )
        run_dir = str(model.trainer.save_dir)   # where Ultralytics actually saved the run
        args.data = data

    # final check with the best weights, on the test split if the dataset has one
    best = YOLO(os.path.join(run_dir, 'weights', 'best.pt'))
    data = args.data or best.ckpt.get('train_args', {}).get('data')
    try:
        m = best.val(data=data, split='test', imgsz=args.imgsz, device=0)
        split = 'test'
    except Exception:
        m = best.val(data=data, split='val', imgsz=args.imgsz, device=0)
        split = 'val'
    print(f'\nbest.pt on the {split} split:')
    print(f'  precision {m.box.mp:.3f} | recall {m.box.mr:.3f} | mAP50 {m.box.map50:.3f} | '
          f'mAP50-95 {m.box.map:.3f}')
    print('  speed per image (ms):', {k: round(v, 1) for k, v in m.speed.items()})
    print('Weights:', os.path.join(run_dir, 'weights', 'best.pt'))


if __name__ == '__main__':   # needed on Windows: the data loader workers re-import this file
    main()
