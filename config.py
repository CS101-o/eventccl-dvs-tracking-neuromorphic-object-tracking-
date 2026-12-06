"""
Shared settings for the whole pipeline.

Every script imports from here so the sensor size, paths, frame length and
coordinate transform are defined once. Change values here, not inside scripts.
"""
import os

# --- Sensor -----------------------------------------------------------------
# TrackingDataset DVS was recorded with a DAViS240C. Use the FIXED sensor size,
# never max(x)+1 from the data (that varies per sequence and shifts the flip).
SENSOR_W = 240
SENSOR_H = 180

# --- Data paths ---------------------------------------------------------------
HDF5_PATH = os.environ.get("DVS_HDF5", "INI_TrackingDataset_30fps_20160610.hdf5")
RAW_CSV_DIR = os.environ.get("DVS_RAW_CSV", "CSVs")            # CSVs exported by VideoEditorHIL
FIXED_CSV_DIR = os.environ.get("DVS_FIXED_CSV", "CSVs_fixed")  # written by verify_alignment.py
ALIGNMENT_JSON = os.path.join(FIXED_CSV_DIR, "alignment_report.json")
CROPS_DIR = os.environ.get("DVS_CROPS", "snnData_fixed")       # written by make_crops.py
MODELS_DIR = os.environ.get("DVS_MODELS", "models")            # fold models from training.py
FOLDS_JSON = os.path.join(MODELS_DIR, "folds.json")
RESULTS_DIR = os.environ.get("DVS_RESULTS", "Benchmark_Results_v2")

# --- Coordinate frames ------------------------------------------------------
# Established from the 49 HIL CSVs: the HDF5 ground-truth boxes are the raw
# events flipped VERTICALLY (y' = 179 - y). Flipping each box centre puts it a
# median 12.7 px from the human override clicks (n = 796); no flip 46 px,
# 180-degree rotation 53 px, horizontal flip 73 px. The dissertation code
# rotated by 180 degrees, which also mirrored x.
EVENTS_TRANSFORM = os.environ.get("DVS_EVENTS_TF", "flip_y")   # applied to events -> box frame
# VideoEditorHIL drew raw events and stored mouse clicks in raw-event pixels.
OVERRIDE_FRAME = "none"

# --- Timing -------------------------------------------------------------------
FRAME_US = 33333          # one 30 Hz ground-truth frame in microseconds

# --- EventCCL -----------------------------------------------------------------
CCL_DT_US = 10_000        # temporal threshold (10 ms), as in the original code
CCL_MIN_EVENTS = 10       # clusters need MORE than this many events
# "recent" (Algorithm 1 in the dissertation) or "first" (first valid neighbour in
# raster order, as the dissertation code did).
CCL_TIE_BREAK = os.environ.get("DVS_TIE_BREAK", "recent")

# --- Tracker G design options -------------------------------------------------
G_ANCHOR = os.environ.get("DVS_G_ANCHOR", "1") == "1"         # matched detection re-anchors the engine
G_REACQUIRE = os.environ.get("DVS_G_REACQUIRE", "nearest")    # "nearest" or "oldest" (dissertation)

# --- Evaluation ---------------------------------------------------------------
# "gt": initialise every tracker at the first labelled GT centre (OTB OPE).
# "blind": original behaviour (mean of the first 33 ms of events).
INIT_MODE = os.environ.get("DVS_INIT", "gt")
PRECISION_THRESHOLDS = (20, 50)
CLE_SWEEP = list(range(0, 101))                 # 0..100 px
IOU_SWEEP = [i / 20 for i in range(21)]         # 0.00..1.00 step 0.05

# --- CSNN ---------------------------------------------------------------------
N_FOLDS = 5
SEED = 42
# CSNN velocity target: "backward" = label[i] - label[i-1] (matches the crop's events and
# Tracker C's use), "forward" = label[i+1] - label[i] (dissertation).
CSNN_VELOCITY = os.environ.get("DVS_VELOCITY", "backward")
