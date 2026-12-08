# Illumination-induced bias in HLS B11 anomalies: correction and its validation

This code accompanies the paper "Terrain Shadow Leaves an Illumination-Induced Wet Bias in HLS B11 Anomalies" (K. Jeong,
S. Kim and A. Sharma, IEEE Transactions on Geoscience and Remote Sensing, submitted). It:

- downloads the input data,
- computes the illumination condition IC, its departure ΔIC, the standardized B11 anomaly z and the antecedent
  precipitation index anomaly API′,
- fits the correction model to the three development sites in Korea (Juwangsan, Palgongsan, Mudeungsan) and draws
  Fig. 3,
- validates the correction at held-out sites (Table II): each development site with the model of the other two, and
  the external and extreme-shadow sites with the model of all three,
- evaluates it on the shores of ten Korean reservoirs (Tables III and IV, Tables S7, S11 and S16, Fig. 1d).

Sites are defined in `config.py`, so the same code runs for any site added there.

The fitted model is

    z = b0 + b1·IC + b2·IC² + b3·API′/10 mm + b4·clip(ΔIC, −0.03, 0.03) + b5·1[IC = 0]

The corrected anomaly removes only the illumination part, centred to zero mean over the development data:

    z_c = z − D,   D = f(IC, ΔIC) − f̄,   f = b1·IC + b2·IC² + b4·clip(ΔIC, −0.03, 0.03) + b5·1[IC = 0]

where f̄ is the mean of f over the fitted pixel-dates (saved with the coefficients).

## Steps

| Script | What it does | Environment |
|---|---|---|
| `step1_download_HLS_DEM.py` | Exports daily HLS S30 v2.0 B11 (Fmask bits 0–5 clear), the Copernicus GLO-30 DEM and scene solar angles from Google Earth Engine to Google Drive | `earthengine-api` |
| `step2_IC_hillshade.py` | IC = ArcGIS Hillshade with shadows / 255 for each date | ArcGIS Pro (arcpy, Spatial Analyst) |
| `step3_z_anomaly.py` | z = (B11 − μ)/σ, with μ and σ from the other observations of the same pixel in a day-of-year window (−15 to +14 days) across all years (≥ 5); dates with scene-median B11 > 0.4 or with a median z > 3 over shaded pixels removed; \|z\| beyond the 99.9 % prediction interval removed | Python |
| `step4_MSWEP_API.py` | API′ from MSWEP daily precipitation (K = 0.95, 60-day warm-up, same 30-day window) | Python + netCDF4 |
| `step5_IC_bins.py` | IC-bin mean z with 95 % acquisition-date block-bootstrap CI, (IC, z) histogram and the example pixel of Fig. 3 (`EXAMPLE_PIXEL` in `config.py`) | Python |
| `step6_correction_model.py` | Least-squares fit to the pooled sites, LODO MSE, bootstrap CI of the coefficients and f̄; `--apply` writes the corrected z | Python |
| `step7_figure3.py` | Fig. 3 (PNG and PDF) | Python + matplotlib |
| `step8_validation.py` | Table II: IC- and ΔIC-bin flatness, amplitudes, mean z at IC = 0 and API′ slope before and after correction at every held-out site (development sites leave one site out) | Python |
| `step9a_reservoir_inputs.py` | Reservoir inputs with the scene rules of step 1 and the IC of step 2: B11 with the water surface kept (Fmask bits 0–4 masked) and the Fmask water flag of the same mosaic, scene metadata, GSW extent and DEM (`download`); IC stack of the dates passing the solar-angle check (`hillshade`); K-water daily levels (`levels`); LiDAR minimum / maximum per 30 m pixel (`lidar`) | `earthengine-api`, ArcGIS Pro |
| `step9b_reservoir_evaluation.py` | z as step 3 (Fmask non-water observations as reference); T = CSI maximum of uncorrected z on the 100 m domain; Table III (winter false water on never-inundated land), Table IV and Table S7 (CSI, NSE, area error), false-water rates and cost for all dates, the reservoir-tuned threshold, Table S16 (fixed B11 thresholds), the S11 shade zone and its land cover (`landcover`), Fig. 1d water B11 histogram | Python (`landcover`: `earthengine-api`) |

`config.py` holds every setting. Before the first run, set `DATA_DIR`, `RESULT_DIR` and `GEE_PROJECT` there.
Step 2 needs the Python that comes with ArcGIS Pro. The other steps run in any Python 3.10+ environment with the
packages in `requirements.txt`.

## Data

- **HLS S30 v2.0** (NASA LP DAAC): read through Google Earth Engine (`NASA/HLS/HLSS30/v002`). Step 1 starts
  Earth Engine export tasks to the Google Drive folder `<site>_nowater`. When they finish, copy the files to
  `DATA_DIR/<site>/nowater/`.
- **Copernicus GLO-30 DEM** (ESA): read through Google Earth Engine (`COPERNICUS/DEM/GLO30_2024_1`) in step 1.
- **MSWEP V3 daily precipitation** (GloH2O, https://www.gloh2o.org/mswep/): available after registration and not
  redistributed here.
  - Place the daily global NetCDF files, named `<yyyy><ddd>.nc`, in `MSWEP_DIR`. Sub-folders are allowed.
  - Step 4 needs every day from 60 days before the first acquisition date to the day before the last.
- **Reservoir water levels** (K-water MyWater portal, https://www.water.or.kr): downloaded by
  `step9a_reservoir_inputs.py levels`.
- **LiDAR bed terrain of the reservoirs**: the 1 m LiDAR used in the paper was provided by K-water and cannot be
  redistributed; it can be requested from K-water. `step9a_reservoir_inputs.py lidar <reservoir> <raster>` converts
  any bed-terrain raster to the per-pixel minimum and maximum that step 9b reads.

## Run

```
python step1_download_HLS_DEM.py          # then copy the Drive exports to DATA_DIR/<site>/nowater
python step2_IC_hillshade.py              # ArcGIS Pro Python
python step3_z_anomaly.py
python step4_MSWEP_API.py
python step5_IC_bins.py
python step6_correction_model.py
python step7_figure3.py
python step1_download_HLS_DEM.py Wolchulsan Chilgapsan Gyeryongsan ThompsonSound Hopa RichmondRange
python step2_IC_hillshade.py Wolchulsan Chilgapsan Gyeryongsan ThompsonSound Hopa RichmondRange   # ArcGIS Pro Python
python step3_z_anomaly.py Wolchulsan Chilgapsan Gyeryongsan ThompsonSound Hopa RichmondRange
python step4_MSWEP_API.py Wolchulsan Chilgapsan Gyeryongsan ThompsonSound Hopa RichmondRange
python step8_validation.py                # all nine sites
python step9a_reservoir_inputs.py download
python step9a_reservoir_inputs.py hillshade   # ArcGIS Pro Python
python step9a_reservoir_inputs.py levels
python step9a_reservoir_inputs.py lidar Juam <Juam LiDAR raster>      # once per reservoir
python step9b_reservoir_evaluation.py
python step9b_reservoir_evaluation.py landcover                       # Table S11 (Earth Engine)
```

Each of steps 1–4 takes site names as optional arguments. Without arguments, it processes the three development
sites. Steps 5 and 6 (the fit) always use the three development sites. Step 8 processes all nine sites by default, so steps 1–4
must first be run for the six external and extreme-shadow sites, as above. The external and extreme-shadow sites are
listed in `config.py` (`EXTERNAL`, `EXTREME`), the reservoirs in `RESERVOIRS`.

## Reservoirs (steps 9a and 9b)

The reservoir data are processed like the mountain sites, with one difference: the water surface is kept in B11, so
that z exists on reference land and water alike.

- `step9a_reservoir_inputs.py download` applies the scene rules of step 1 to the reservoir AOI (cloud cover ≤ 20 %,
  spatial coverage ≥ 90 %, a date kept with ≥ 100 valid non-water pixels and ≥ 10 % of the AOI, solar angles of the
  granule with the most valid pixels) and saves B11 with Fmask bits 0–4 masked (water kept), the Fmask water flag of
  the same mosaic, the scene metadata, the GSW maximum extent (which sets the grid) and the DEM (AOI + ~3 km).
- `hillshade` builds IC as step 2 (solar-angle check, Hillshade with shadows over the padded DEM, bilinear
  resampling to the B11 grid) and saves the IC of the analyzed dates as `water_validation_inputs/ic_stack.npz`, which
  step 9b reads. Dates failing the angle check are listed there and left out.
- `levels` downloads the daily levels, `lidar` converts a LiDAR bed-terrain raster to the per-pixel minimum and
  maximum.
- `step9b_reservoir_evaluation.py` computes z as step 3 with the Fmask non-water observations as reference
  (scene-median and haze screens, 99.9 % prediction-interval cap on the reference observations), the LiDAR reference
  of each gauged date and the evaluation domain (GSW body + 100 m, above the lowest gauged level). T is the CSI
  maximum of the uncorrected z of each reservoir. Outputs in `RESULT_DIR/step9_reservoirs` are named after the paper
  items: `TableIII_reservoir_false_water.csv`, `TableIV_reservoir_accuracy.csv`, `TableS7_reservoir_accuracy.csv`,
  `TableS16_reservoir_B11_thresholds.csv`, `TableS11_landcover_reservoirs.csv` (sub-command `landcover`),
  `Fig1d_reservoir_water_B11_hist.csv`, and `reservoir_false_water_all.csv` (rates for all dates, pixels with IC = 0
  on ≥ 10 % of the dates, cost in drawdown-zone shaded water missed) and `reservoir_thresholds.csv` (T and the
  reservoir-tuned threshold on IC = 0 pixels, not determined where the domain has ≤ 100 IC = 0 reference-water
  pixel-dates). Per-reservoir intermediates (scene counts, shade zone of Table S11) are in `per_reservoir/`.

## Expected results

With the data used in the paper, the steps give the following values.

- Step 3 removes 1, 0 and 2 dates by the date screens (Juwangsan, Palgongsan, Mudeungsan) and sets 0.41, 0.50 and
  1.02 % of the z values beyond the 99.9 % prediction interval to no data.
- Step 5 gives the bin tables of the paper and the example pixel 47723 of Fig. 3 a, b (198 valid z). Mean z at IC = 0
  is −0.228 at Juwangsan, −0.217 at Palgongsan, −0.160 at Mudeungsan and −0.213 pooled.
- Step 6 gives the coefficients below, from 52,300,926 pixel-dates on 458 acquisition dates (LODO MSE 0.941544).
- Step 7 reproduces the data of Fig. 3 (layout and font sizes differ from the published figure).
- Step 8 gives every entry of Table II of the paper.

| Term | Estimate | 95 % CI (date-block bootstrap) |
|---|---|---|
| intercept | −0.19759 | −0.31877 to −0.06518 |
| IC | 0.69900 | 0.28861 to 1.10178 |
| IC² | −0.59480 | −0.93664 to −0.24775 |
| API′ per 10 mm | −0.06359 | −0.08269 to −0.04493 |
| clip(ΔIC, ±0.03) | 6.23654 | 1.32885 to 11.05575 |
| 1[IC = 0] | 0.05091 | −0.04422 to 0.14505 |

f̄, the mean of the illumination part f over the fitted pixel-dates, is 0.17916, and the correction is D = f − f̄.

Reservoirs. The paper's reservoir results were computed with the coefficients rounded as in the table above (IC 0.699,
IC² −0.5948, clip 6.23654, 1[IC = 0] 0.05091, f̄ 0.17916). With these, step 9b gives Tables III, IV, S7 and S16 of
the paper.

- Winter false water at IC = 0 on never-inundated land, all ten reservoirs pooled: 3.57 % before and 2.52 % after
  correction (5,884 and 4,145 of 164,748 pixel-dates).
- T (CSI maximum of uncorrected z): Hapcheon −1.75, Juam −1.55, Yongdam −2.20, Imha −2.00, Andong −1.85, Seomjin
  −3.20, Soyang −2.10, Chungju −2.35, Daecheong −1.95, Namgang −1.30.
- The reservoir-tuned threshold is determined at Andong, Chungju, Hapcheon, Imha, Juam and Soyang (> 100 IC = 0
  reference-water pixel-dates).

The HLS archive is reprocessed from time to time. Data downloaded later may therefore differ slightly from the
data used in the paper (downloaded in 2026). A DEM exported again from Earth Engine may also come out on a slightly
different grid, which changes whether IC = 0 on a small share of the pixel-dates.

## Applying the correction elsewhere

Steps 1–4 can prepare any other site:

1. Add the site to `SITES` in `config.py` (name, centre longitude and latitude, UTM EPSG code).
2. Run steps 1–4 for that site.
3. Run `python step6_correction_model.py --apply <site>`. This uses the coefficients fitted to the development
   sites and writes the corrected z.

The function `common.correct(z, ic, dic, coef)` applies the correction to arrays.

