# ERA5 Background Download - Important Note

## API Issue

The `reanalysis-era5-complete` dataset may not be fully accessible via the standard CDS API for all product types. The download script has been updated with the correct parameters, but you may need to:

1. **Try the API script first**: `python3 download_era5_background.py`
2. **If it fails**, download manually from the CDS web interface

## Manual Download (If API Fails)

If the API download fails with `MarsNoDataError`, you may need to download manually:

1. Go to: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete
2. Use the web interface to build the request with:
   - **Class**: `ea`
   - **Stream**: `oper`
   - **Type**: `fc` (forecast/background)
   - **Step**: `12`
   - **Date**: `2019-01-01/to/2021-12-31`
   - **Time**: `00:00`, `12:00`
   - **Level**: `500`, `700`, `850` hPa
   - **Param**: `133` (specific humidity)
   - **Area**: `50, -125, 30, -100`
   - **Format**: `NetCDF`

3. Save as: `era5_q_background_wus.nc`

## Critical File Verification

After downloading (either via API or manually), verify the file has:

- ✅ **NO 'number' dimension** (deterministic, not ensemble)
- ✅ **type = 'fc'** (forecast/background)
- ✅ **step = 12**
- ✅ Dimensions: `(time, pressure_level, latitude, longitude)`

If the file has a 'number' dimension, it's the wrong product.

## Once You Have the File

1. Place it in your Research directory as: `era5_q_background_wus.nc`
2. Run the validation pipeline: `python3 validate_true_increments.py`

The validation script will perform strict sanity checks and Phase-2 diagnostics.
