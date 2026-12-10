"""Explicit offline V0/V1 development evaluation; no camera or AI API."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from data_collection.Camera.camera_candidate_evaluation import main

if __name__=="__main__":main()
