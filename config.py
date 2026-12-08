"""Settings for the HLS B11 illumination-bias correction (development sites, Fig. 3 and the correction model).

Edit the three entries marked EDIT before the first run; nothing else needs changing.

Folder layout under DATA_DIR (created by the scripts):
  <site>/nowater/<site>_nowater_HLSS30_B11_<yyyymmdd>.tif      step 1 (Google Drive export, copied here)
  <site>/nowater/<site>_nowater_CopernicusGLO30_DEM.tif        step 1
  <site>/nowater/<site>_nowater_scene_metadata.csv             step 1
  <site>/nowater/hillshade/<site>_nowater_hillshade_<date>.tif step 2 (IC = hillshade / 255)
  <site>/nowater/B11_standardized_anomaly/z_anomaly_loo/...    step 3 (z, target left out of its window)
  <site>/nowater/MSWEP, API_illumination_scatter/...           step 4 (API')
"nowater" refers to the Fmask rule of step 1 (water, cloud, cloud shadow, adjacent cloud, cirrus and snow/ice
pixels removed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- EDIT
DATA_DIR = Path(r"D:\IC_B11_data")          # EDIT: downloads and derived products
RESULT_DIR = Path(r"D:\IC_B11_results")     # EDIT: tables, coefficients and figures
GEE_PROJECT = "your-earth-engine-project"   # EDIT: Google Earth Engine cloud project id
MSWEP_DIR = DATA_DIR / "MSWEP_daily"        # MSWEP V3 daily NetCDF files (<yyyy><ddd>.nc), see README

CASE_FOLDER = "nowater"

# ---------------------------------------------------------------- data (step 1)
HLS_COLLECTION = "NASA/HLS/HLSS30/v002"
DEM_COLLECTION = "COPERNICUS/DEM/GLO30_2024_1"
START_DATE, END_DATE = "2015-11-28", "2026-07-26"     # end exclusive
MAX_CLOUD_COVERAGE, MIN_SPATIAL_COVERAGE = 20, 90     # scene filters (%)
MIN_VALID_PIXELS, MIN_VALID_FRACTION = 100, 0.10       # a daily mosaic is kept if both are met
FMASK_CLEAR_BITS = 63                                  # Fmask bits 0-5 must be 0
BUFFER_DISTANCE_M = 5000.0                             # area = bounds of a 5 km buffer around the centre
SCALE_M = 30
NODATA = -9999.0

# ---------------------------------------------------------------- variables (steps 2-4)
WINDOW_BEFORE, WINDOW_AFTER = 15, 14                   # circular day-of-year window, target date left out
MIN_REFERENCE, MIN_SD = 5, 1e-6                        # z needs >= 5 other observations and SD (ddof = 1) >= 1e-6
SCENE_MAX_B11 = 0.4                                    # date screen 1: scene-median B11 above this
HAZE_SHADE_Z, HAZE_MIN_PIXELS = 3.0, 300               # date screen 2: median z of shaded pixels (IC < 0.2) above 3
PREDICTION_INTERVAL = 0.999                            # |z| beyond t(n-1) sqrt(1 + 1/n) of this interval removed
SOLAR_ALTITUDE_TOLERANCE = 1.0                         # deg, check of the scene solar altitude
API_K = 0.95                                           # API_t = K API_(t-1) + P_t
API_UNIT_MM = 10.0                                     # API' enters the model per 10 mm
API_WARMUP_DAYS = 60
MIN_API_REFERENCE = 3

# ---------------------------------------------------------------- correction model (step 6)
CLIP_C = 0.03                                          # clip(dIC, -0.03, 0.03)
# the correction is centred on f_bar, the mean of the illumination part over the fitted pixel-dates (step 6)
N_BOOT = 2000                                          # date-block bootstrap replicates
SEED = 261015
IC_UPPER = np.round(np.arange(0.05, 1.0001, 0.05), 2)  # IC bins: IC = 0, (0, 0.05], (0.05, 0.10], ...
DIC_EDGES = np.array([-np.inf, -0.03, -0.02, -0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015, 0.02, 0.03, np.inf])
MIN_BIN_N = 1000                                       # IC bins (and plotted bins) need >= 1000 pixel-dates
EXAMPLE_SITE, EXAMPLE_PIXEL = "Mudeungsan", 47723      # pixel of Fig. 3 a, b (row-major index in the site grid)


# ---------------------------------------------------------------- sites
@dataclass(frozen=True)
class SiteInfo:
    name: str
    center: tuple[float, float]   # (lon, lat)
    epsg: int

    @property
    def prefix(self) -> str:
        return f"{self.name}_{CASE_FOLDER}"

    @property
    def folder(self) -> Path:
        return DATA_DIR / self.name / CASE_FOLDER


SITES = [   # the three development sites of the paper (Korea, UTM 52N); the model is fitted to these
    SiteInfo("Juwangsan", (129.1600, 36.4000), 32652),
    SiteInfo("Palgongsan", (128.6970, 36.0134), 32652),
    SiteInfo("Mudeungsan", (126.9925, 35.1392), 32652),
]
EXTERNAL = [  # validation sites with the development coefficients applied unchanged (step 8); add new sites here
    SiteInfo("Wolchulsan", (126.7043, 34.7548), 32652),
    SiteInfo("Chilgapsan", (126.85, 36.43), 32652),
    SiteInfo("Gyeryongsan", (127.2056, 36.3427), 32652),
]
EXTREME = [   # extreme-shadow validation sites (New Zealand, Turkiye)
    SiteInfo("ThompsonSound", (167.05, -45.20), 32758),
    SiteInfo("Hopa", (41.55, 41.45), 32637),
    SiteInfo("RichmondRange", (173.35, -41.45), 32759),
]
ALL_SITES = SITES + EXTERNAL + EXTREME


def sites_from_args(args: list[str], default: list[SiteInfo] | None = None) -> list[SiteInfo]:
    names = [a for a in args if not a.startswith("-")]
    return [next(s for s in ALL_SITES if s.name == n) for n in names] if names else (default or SITES)


# ---------------------------------------------------------------- reservoirs (step 9)
# Reservoir shores: scene rules, IC and z as the mountain sites (steps 1-3), but B11 with the water surface kept, so
# that reference land and water can be compared. Folder layout under DATA_DIR/<reservoir>:
#   full_surface/<reservoir>_HLSS30_B11_<yyyymmdd>.tif     step 9a download (Fmask bits 0-4 masked, water kept)
#   full_surface/<reservoir>_scene_metadata.csv            step 9a download (solar angles, as step 1)
#   fmask_water/<reservoir>_fmaskwater_<yyyymmdd>.tif      step 9a download (1 = Fmask water, 0 = not, 255 = no data)
#   water_validation_inputs/gsw_max_extent.tif, dem_utm.tif   step 9a download
#   water_validation_inputs/dem_grid.tif, ic_stack.npz     step 9a hillshade (IC of the analyzed dates)
#   water_validation_inputs/lidar_min.tif, lidar_max.tif   step 9a lidar (minimum / maximum of the 1 m bed terrain
#                                                           in each 30 m pixel; the LiDAR itself is not distributed)
#   <reservoir lower case>_level_combined.csv              daily water level (date, level in m), step 9a levels
RESERVOIR_B11_DIR, RESERVOIR_FMASK_DIR = "full_surface", "fmask_water"
RESERVOIR_START, RESERVOIR_END = "2016-01-01", "2026-01-01"   # water levels (end exclusive); B11 uses START/END_DATE
RESERVOIR_BANK_M = 300.0                                      # Fig. 1d water histogram: within 300 m of the GSW body
RESERVOIR_DOMAIN_M = 100.0                                    # evaluation domain: within 100 m of the GSW body
RESERVOIRS = {   # name: (AOI [min lon, min lat, max lon, max lat] = largest GSW body + 300 m, K-water dam name)
    "Juam": ([127.112, 34.858, 127.272, 35.068], "주암댐"),
    "Seomjin": ([127.015, 35.535, 127.210, 35.662], "섬진강댐"),
    "Andong": ([128.77, 36.546, 128.915, 36.771], "안동댐"),
    "Imha": ([128.868, 36.48, 129.041, 36.614], "임하댐"),
    "Chungju": ([127.986, 36.899, 128.519, 37.106], "충주댐"),
    "Namgang": ([127.938, 35.132, 128.048, 35.322], "남강댐"),
    "Daecheong": ([127.462, 36.245, 127.702, 36.523], "대청댐"),
    "Soyang": ([127.806, 37.872, 128.202, 38.097], "소양강댐"),
    "Hapcheon": ([127.936, 35.518, 128.071, 35.686], "합천댐"),
    "Yongdam": ([127.434, 35.814, 127.552, 35.972], "용담댐"),
}
RESERVOIR_EPSG = 32652


def result_dir(*parts: str) -> Path:
    p = RESULT_DIR.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
