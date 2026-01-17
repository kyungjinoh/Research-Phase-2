# PHASE 2 Preprocessing: Raw Moisture Increments

## Purpose

This preprocessing module prepares raw moisture increments (Δq = q_analysis − q_forecast) for PHASE 2 diagnostic analysis. **It is a credibility gate** that ensures we are testing for **INTRINSIC structure**, not artificially created structure.

## Strict Rules

### Allowed Operations (Phase 2 Compliant)

1. **Unit conversion**: Linear scaling (kg/kg → g/kg, multiply by 1000)
   - ✅ Linear, reversible, identical everywhere
   - ✅ Does not modify correlation structure

2. **Masking invalid points**: Remove NaN, below ground, or extreme outliers
   - ✅ Only removes invalid data, does not modify valid values
   - ✅ Applied identically across all space-time points

3. **Fixed region/level selection**: Select fixed indices (e.g., specific pressure levels, time periods)
   - ✅ Only subsetting, no interpolation
   - ✅ Selection is fixed for all analysis

4. **Global constant scaling**: Multiply all values by a fixed constant
   - ✅ Linear, reversible
   - ✅ Does not modify correlation structure

### Forbidden Operations (Would Introduce Structure)

1. **Spatial smoothing**: Gaussian filters, convolution, moving averages
   - ❌ Creates artificial spatial coherence
   - ❌ Reduces high-frequency spatial patterns

2. **Temporal smoothing**: Rolling means, filters, averaging
   - ❌ Creates artificial temporal persistence
   - ❌ Reduces high-frequency temporal variability

3. **Regridding/Interpolation**: Changing spatial grid resolution
   - ❌ Introduces structure through interpolation
   - ❌ Smooths spatial patterns

4. **PCA/EOFs**: Principal component analysis, empirical orthogonal functions
   - ❌ Reorganizes variance structure
   - ❌ Creates artificial patterns

5. **Spectral filtering**: High-pass, low-pass, band-pass filters
   - ❌ Modifies frequency structure
   - ❌ Creates or removes patterns

6. **ML-based transformations**: Neural networks, autoencoders, etc.
   - ❌ Introduces learned structure
   - ❌ Non-reversible

7. **Local normalization/z-scoring**: Normalizing by local statistics
   - ❌ Creates artificial structure
   - ❌ Modifies correlation structure

## File Requirements

### Pre-aligned Grids

**CRITICAL**: Input files MUST be pre-aligned to the same spatial grid. 

- If your `analysis_file` and `forecast_file` have different grid resolutions, **regridding is FORBIDDEN** in Phase 2.
- You must pre-align files outside of Phase 2 preprocessing, or download them from the same grid initially.
- The preprocessing script will **refuse** to regrid and raise an error if grids don't match.

### Example Error

```
ValueError: Grid shape mismatch - files must be pre-aligned to the same grid.
Regridding and interpolation are FORBIDDEN in Phase 2 as they introduce structure.
Please use files that have been pre-aligned outside of Phase 2 preprocessing.
```

## Usage

### Minimal Preprocessing (Recommended)

```python
from preprocess_raw_increments import preprocess_raw_increments

# Minimal preprocessing: only compute increments and mask invalid points
ds = preprocess_raw_increments(
    analysis_file='../data/era5_q_analysis_wus.nc',
    forecast_file='../data/era5_q_background_wus.nc',  # Must be pre-aligned!
    output_file='preprocessed_raw_increments.nc',
    convert_units_flag=False,      # Keep original units (kg/kg)
    mask_invalid_flag=True,        # Mask NaN and extreme outliers
    global_scale=None              # No scaling
)
```

### With Unit Conversion

```python
# Convert kg/kg to g/kg for numerical stability
ds = preprocess_raw_increments(
    analysis_file='../data/era5_q_analysis_wus.nc',
    forecast_file='../data/era5_q_background_wus.nc',
    output_file='preprocessed_raw_increments_gkg.nc',
    convert_units_flag=True,       # Convert to g/kg
    mask_invalid_flag=True,
    global_scale=None
)
```

### With Fixed Region Selection

```python
# Select specific pressure levels (e.g., only 850 and 700 hPa)
ds = preprocess_raw_increments(
    analysis_file='../data/era5_q_analysis_wus.nc',
    forecast_file='../data/era5_q_background_wus.nc',
    output_file='preprocessed_raw_increments_850_700.nc',
    convert_units_flag=False,
    mask_invalid_flag=True,
    level_slice=slice(0, 2)  # Select first 2 levels (850, 700 hPa)
)
```

## Output

The preprocessed file contains:
- **Variable**: `dq` - Raw moisture increments (Δq = q_analysis − q_forecast)
- **Dimensions**: `(valid_time, pressure_level, latitude, longitude)`
- **Units**: As specified (default: kg/kg)
- **Metadata**: Documents all preprocessing steps applied

## Verification

After preprocessing, verify that:
1. ✅ No smoothing or filtering was applied
2. ✅ Values are unchanged except for allowed operations (unit conversion, masking)
3. ✅ Spatial and temporal structure is preserved
4. ✅ Grid alignment matches between analysis and forecast

## Why These Rules Matter

Phase 2 is a **credibility gate**. If structure is found, it must be **intrinsic** to the data, not introduced by preprocessing. 

- **Smoothing would create artificial coherence** → invalid test
- **Temporal averaging would create artificial persistence** → invalid test
- **Regridding would introduce interpolation artifacts** → invalid test

Only by strictly following Phase 2 rules can we trust that detected structure is real.
