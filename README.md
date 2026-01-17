# ERA5 Moisture Assimilation Increments - Phase 2 Validation

This repository contains code and documentation for Phase 2 validation ("Prove it is not noise") of ERA5 moisture assimilation increments in the Western United States region.

## Overview

This project implements a scale-aware statistical validation pipeline to determine whether moisture assimilation increments (Δq = q_analysis - q_background) contain structured, persistent patterns that are distinguishable from noise.

## Dataset Information

### Analysis Dataset
- **Location**: `data/era5_q_analysis_wus.nc`
- **Source**: ERA5 reanalysis (pressure levels)
- **Variable**: Specific humidity (q)
- **Time Period**: 2019-2021 (00:00 and 12:00 UTC)
- **Pressure Levels**: 850, 700, 500 hPa
- **Region**: Western US (30°N-50°N, 125°W-100°W)

### Background Dataset
- **Location**: `data/era5_q_background_wus.nc`
- **Source**: ERA5 background forecast (TRUE DA background)
- **Variable**: Specific humidity (q)
- **Note**: Deterministic forecast, NOT ensemble mean

### Increment Dataset
- **Location**: `validation_v2/trial_3_outputs/true_moisture_increments.nc`
- **Computation**: Δq = q_analysis - q_background
- **Contains**: Computed moisture increments at same time/space resolution

## Phase 2 Validation Tests (C1-C4)

The validation pipeline implements four statistical tests:

### C1: Spatial Recurrence Analysis
- **Purpose**: Tests if extreme increments recur at the same geographic locations
- **Method**: Recurrence frequency map R(y,x) = fraction of time steps exceeding threshold
- **Statistic**: Maximum recurrence R_max
- **Null Model**: Shuffled-time surrogates (300 surrogates)

### C2: Connected-Component Geometry Analysis
- **Purpose**: Tests if increments form elongated, filamentary structures
- **Method**: Connected-component analysis of extreme values
- **Statistic**: Mean elongation E_k
- **Null Model**: Spatially-correlated surrogates (300 surrogates)

### C3: Vertical Coupling Analysis
- **Purpose**: Tests correlation of increments across pressure levels
- **Method**: Pearson correlation between adjacent pressure levels
- **Statistic**: Correlation coefficient ρ
- **Null Model**: White noise surrogates (50 surrogates)

### C4: Temporal Persistence Analysis
- **Purpose**: Tests if increments persist over time
- **Method**: Autocorrelation function C(τ) for lags 1-5
- **Statistic**: Lag-1 autocorrelation C(1)
- **Null Model**: Shuffled-time surrogates (50 surrogates)

## Scale-Aware Analysis

The pipeline includes multi-scale filtering:

- **Filter Scales**: 50, 100, 150 km
- **Filter Type**: Spectral low-pass filter (2D FFT)
- **Implementation**: Identical filtering applied to real data and all surrogates
- **Output**: Filtered increment files: `true_moisture_increments_L{L}km.nc`

## Dry Mask

Physical validity mask applied to exclude dry regions:
- **Threshold**: q_background < 0.001 kg/kg
- **Implementation**: Masked values set to NaN
- **Application**: Applied identically to real data and all surrogates

## Directory Structure

```
Research/
├── data/                          # ERA5 NetCDF data files (not in git)
├── docs/                          # Documentation
├── scripts/                       # Download and utility scripts
├── validation_v2/                 # Phase 2 validation pipeline
│   ├── validate_true_increments_scale_aware.py  # Main validation script
│   ├── trial_3_outputs/           # Validation results and figures
│   └── enhanced_validation/       # Enhanced validation scripts
├── reports/                       # Validation reports
└── README.md                      # This file
```

## Key Files

- **Main Validation Script**: `validation_v2/validate_true_increments_scale_aware.py`
- **Latest Report**: `validation_v2/scale_aware_validation_report_detailed.txt`
- **Trial 3 Report**: `validation_v2/trial_3_validation_report.txt`

## Usage

### Running Phase 2 Validation

```bash
cd validation_v2
python validate_true_increments_scale_aware.py
```

This will:
1. Load analysis and background datasets
2. Compute moisture increments Δq
3. Apply dry mask
4. Run C1-C4 tests at native resolution
5. Run C1-C4 tests at filtered resolutions (50, 100, 150 km)
6. Generate visualization figures
7. Save results to `trial_3_outputs/`

### Downloading ERA5 Data

See `docs/README.md` for instructions on downloading ERA5 data from Copernicus CDS.

## Requirements

Install dependencies:
```bash
pip install -r scripts/requirements.txt
```

Key dependencies:
- xarray
- numpy
- matplotlib
- scipy
- cdsapi (for downloading ERA5 data)

## Results

Current Phase 2 test results (native resolution):
- **C1: Spatial Recurrence**: ✅ Significant (p < 0.05)
- **C2: Geometry**: ❌ Not significant
- **C3: Vertical Coupling**: ✅ Significant (p < 0.05)
- **C4: Temporal Persistence**: ✅ Significant (p < 0.05)

**Overall Evidence Score**: 3/4 tests passed (75%) → **STRUCTURE DETECTED**

## Citation

If you use this code or methodology, please cite appropriately and acknowledge ERA5 data from Copernicus Climate Data Store.

## License

This project is for research purposes. ERA5 data is subject to Copernicus CDS license terms.
