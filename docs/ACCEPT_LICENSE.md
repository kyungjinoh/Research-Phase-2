# Accept ERA5 Dataset License

## Required Step Before Download

Before downloading ERA5 data, you **must** accept the dataset license agreement.

## How to Accept the License

### Option 1: Via Web Interface (Recommended)

1. **Visit the dataset page:**
   https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels

2. **Click on the "Download" tab**

3. **Scroll down to the license section**

4. **Click "Accept" on the license agreement**

### Option 2: Direct Link

Visit this URL directly (requires login):
https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download#manage-licences

## After Accepting

Once you've accepted the license:

1. Wait a few minutes for the system to update
2. Re-run the download scripts:
   ```bash
   python3 download_era5_analysis.py
   python3 download_era5_forecast.py
   ```

## Note

- You only need to accept the license **once** per dataset
- The license acceptance is tied to your CDS account
- Make sure you're logged into the CDS website when accepting
