from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

model = Path(__file__).parent.parent / "models" / "pose_landmarker_full.task"

options = vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(model)),
    running_mode=vision.RunningMode.VIDEO,
)

with vision.PoseLandmarker.create_from_options(options):
    print("Model loaded")