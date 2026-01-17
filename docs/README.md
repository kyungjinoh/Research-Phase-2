# ERA5 Regional Download Workflow

This workflow downloads ERA5 reanalysis data for the Western United States region, focusing on specific humidity at key pressure levels.

## Step 1: Decide the Exact Scope

### Fixed Parameters (DO NOT CHANGE)

1. **Region (bounding box)**: `[50, -125, 30, -100]`
   - North: 50°N
   - South: 30°N
   - West: -125°W
   - East: -100°W

2. **Time Period**: 2019-2021 (3 years)

3. **Vertical Levels**: 850 hPa, 700 hPa, 500 hPa

4. **Time Resolution**: 00:00 and 12:00 UTC only

## Step 2: Set Up Copernicus CDS Access

### 2.1 Create an Account
1. Go to [Copernicus Climate Data Store (CDS)](https://cds.climate.copernicus.eu/)
2. Create a free account

### 2.2 Install CDS API
```bash
pip install cdsapi
```

### 2.3 Set Up API Key
1. Create file `~/.cdsapirc` in your home directory
2. Add your credentials:
   ```
   url: https://cds.climate.copernicus.eu/api/v2
   key: YOUR_UID:YOUR_APIKEY
   ```
   (Replace with your actual UID and API key from CDS website)

3. Test the connection:
   ```bash
   python -c "import cdsapi; cdsapi.Client()"
   ```

## Step 3: Download ERA5 Analysis Data

Run the analysis download script:
```bash
python download_era5_analysis.py
```

This downloads:
- **Dataset**: `reanalysis-era5-pressure-levels`
- **Variable**: `specific_humidity`
- **Product Type**: `reanalysis` (the "truth")
- **Output**: `era5_q_analysis_wus.nc`

## Step 4: Download ERA5 12-Hour Forecast

Run the forecast download script:
```bash
python download_era5_forecast.py
```

This downloads:
- **Dataset**: `reanalysis-era5-pressure-levels`
- **Variable**: `specific_humidity`
- **Product Type**: `forecast`
- **Lead Time**: 12 hours
- **Output**: `era5_q_forecast12h_wus.nc`

### Critical Concept: Time Alignment

The forecast initialized 12 hours earlier is valid at the same time as the analysis:
- Valid time `2020-06-02 00:00` → Forecast initialized `2020-06-01 12:00`
- Valid time `2020-06-02 12:00` → Forecast initialized `2020-06-02 00:00`

You subtract valid-time matched fields, not initialization times.

## Step 5: Sanity Check

Run the validation script:
```bash
python sanity_check.py
```

This checks:
- File consistency
- Mean values (should be similar but not identical)
- Units (should be kg/kg, typical range: 0.001-0.02)

## Expected Output Files

- `era5_q_analysis_wus.nc` - ERA5 analysis (truth)
- `era5_q_forecast12h_wus.nc` - ERA5 12-hour forecast

## Next Steps

After successful download:
1. Time-align analysis and forecast
2. Compute moisture increments (Δq = analysis - forecast)
3. Plot 3-5 snapshots
4. Check persistence and smoothness
