"""Prepare, synthetic-smoke, or explicitly execute the isolated learning trial."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from data_collection.Camera.camera_closed_loop_benchmark import main
if __name__=="__main__":main()
