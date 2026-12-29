# GDRC Landuse/Landcover Prediction

![GDRC and PWK Unisba](docs/images/logo.png)

A QGIS plugin that predicts future land use/land cover from historical maps with a Markov Chain, Cellular Automata and Machine Learning, compares policy scenarios, and writes a report of the results.

Developed by the Geospatial and Disaster Research Center (GDRC) and the Urban and Regional Planning Study Programme (PWK), Universitas Islam Bandung, Indonesia. *Design by Irland Fardani @2026*

Version **0.10.3** (experimental) · QGIS 3.28 to 4.x · Interface in English and Indonesian · GNU GPL v2 or later · [Panduan bahasa Indonesia](README_id.md)

![Plugin panel](docs/images/panel.png)

![Observed maps and prediction](docs/images/map_sheet.png)

## Features

- **Change analysis**: area per class, cross-tabulation, gains, losses and the Markov transition matrix from two or three land cover maps. Maps are aligned to one grid automatically.
- **Driving factors and constraints**: distance to roads or facilities, slope, population and other factors; protected areas; a matrix that allows or forbids each class change.
- **Potential maps**: multi-criteria evaluation (fuzzy, WLC/AHP) or machine learning (Random Forest, MLP, logistic regression; XGBoost and HistGB when installed).
- **Calibration gate**: Figure of Merit, Quantity and Allocation Disagreement, Kappa family, fuzzy similarity and ROC-AUC, compared with a no-change model, before a simulation can run.
- **Simulation**: stepwise (MOLA) or roulette (FLUS-type) allocation, one map per interval up to the target year, optional Monte Carlo uncertainty.
- **Policy scenarios**: business as usual, moderate, optimistic, pessimistic or your own. The values are assumptions that you enter.
- **Evaluation**: conformity with a spatial plan (RTRW), new built-up land in hazard zones, landscape metrics.
- **Output**: styled GeoTIFF, charts, CSV/XLSX tables, animations (GIF, APNG, WebP) and a Word/Markdown report.

## Installation

From QGIS: **Plugins > Manage and Install Plugins**, tick **Show also experimental plugins** in *Settings*, search for *GDRC Landuse/Landcover Prediction* and install it.

From a ZIP: **Plugins > Manage and Install Plugins > Install from ZIP**.

The plugin opens from the toolbar or from **Raster > GDRC Landuse/Landcover Prediction**.

### Python libraries

The core needs only numpy, GDAL, matplotlib, scipy and Pillow. The QGIS installer for Windows includes them. On Linux, install the packages of your distribution if one is missing. The other libraries are optional:

| Library | Used for | Without it |
| --- | --- | --- |
| python-docx | Word report | Markdown report only |
| openpyxl | Excel tables | CSV tables only |
| earthengine-api | Download from Google Earth Engine | Use your own maps |
| scikit-learn, xgboost | Faster machine learning, HistGB, XGBoost | Built-in Random Forest, MLP and logistic regression |

On Windows, open **About** in the plugin and choose **Install into QGIS Python**, or run this in the OSGeo4W Shell:

```bat
python -m pip install --user python-docx openpyxl
```

### Accounts and data sent over the internet

The plugin works offline with your own maps. Three optional features use the internet, and only when you start them:

- **Google Earth Engine**: needs your own Google Cloud project.
- **OpenStreetMap** (Overpass API): sends the bounding box of the area.
- **AI narrative** (Claude, Gemini or ChatGPT): needs your own API key. It sends aggregate numbers, names of the study area, classes, factors, zones and scenarios, and the instructions you write. Rasters, vectors and coordinates are not sent.

## Quick start

1. **Data**: choose land cover maps of two different years (T1, T2), and an earlier one (T0) if you have it. Check the class legend, choose the output folder, then *Run Change Analysis*.
2. **Factors**: add driving factors, constraints and the conversion matrix (1 = allowed, 0 = forbidden).
3. **Model**: choose the potential map method, then *Run Calibration* and review the result.
4. **Simulation**: set the target year and scenarios, then *Run Simulation*.
5. **Results**: open the maps, charts and tables, or create an animation.
6. **Report**: write the Word/Markdown report.

The full guide opens with the **Help** button (source: [English](gdrc_landuse_sim/help/index_en.html), [Indonesian](gdrc_landuse_sim/help/index_id.html)).

Any two classified rasters of the same area with the same class codes are enough for a first test, for example Esri 10 m Annual Land Cover, Dynamic World or ESA WorldCover.

## Limits

- Predictions are scenarios based on past change, not forecasts of what will happen. Check the calibration result before using them.
- The terms for the spatial plan (RTRW) and the suggested zone rules follow Indonesian planning practice. The rest of the plugin works for any country.

## Development

```text
gdrc_landuse_sim/   the plugin (this folder is what the installable ZIP contains)
  core/             analysis, simulation, validation, report; does not need QGIS
  ui/               panel, tabs and dialogs
  tasks/            background worker (QgsTask)
  help/ resources/  user guide and images
tests/              pytest suite
scripts/            make_zip.py builds dist/gdrc_landuse_sim-<version>.zip
```

```bash
python -m pytest tests -q
python scripts/make_zip.py
```

Report problems and ideas on the [issue tracker](https://github.com/irlandfardani/gdrc_landuse_sim/issues).

## License

GNU General Public License version 2 or later, see [LICENSE](LICENSE). The GDRC and PWK Unisba logos belong to their institutions.
