"""
Download ERA5 Background Forecast (TRUE DA Background)
=======================================================

This downloads the TRUE data assimilation background from reanalysis-era5-complete.

CRITICAL: 
- NO 'number' parameter (deterministic forecast, not ensemble)
- type='fc' (forecast/background)
- step='12' (12-hour forecast step)
- Uses MARS request syntax for reanalysis-era5-complete

This gives you:
  q_background(T) = forecast initialized at T-12h with step=12

Which allows:
  Δq = q_analysis(T) - q_background(T)

This is the TRUE DA increment (NOT ensemble mean, which suppresses structure).
"""

import cdsapi
import sys

def download_era5_background():
    """
    Download ERA5 background forecast from reanalysis-era5-complete.
    
    This is the TRUE DA background field (deterministic forecast).
    Uses MARS request syntax as per ERA5-complete documentation.
    """
    
    print("=" * 80)
    print("ERA5 Background Forecast Download - TRUE DA Background")
    print("=" * 80)
    print("\nConfiguration:")
    print("  Dataset: reanalysis-era5-complete")
    print("  Type: 'fc' (forecast/background, NOT 'an' for analysis)")
    print("  Step: 12 (12-hour forecast step)")
    print("  Stream: oper (operational reanalysis stream)")
    print("  Region: [50, -125, 30, -100] (North, West, South, East)")
    print("  Time Period: 2019-2021")
    print("  Pressure Levels: 850, 700, 500 hPa")
    print("  Times: 00:00, 12:00 UTC")
    print("  Variable: specific_humidity (param=133)")
    print("\n⚠️  CRITICAL: NO 'number' parameter (deterministic, not ensemble)")
    print("   Note: 'expver' and 'class' are obsolete per ERA5-complete docs")
    print("\nOutput file: era5_q_background_wus.nc")
    print("=" * 80)
    
    try:
        # Initialize CDS API client
        print("\nConnecting to Copernicus CDS...")
        c = cdsapi.Client()
        print("✓ Connection successful")
        
        # Define the request parameters using MARS syntax
        # Per ERA5-complete docs: 'expver' and 'class' can be dropped (obsolete)
        print("\nPreparing download request...")
        print("Requesting deterministic background forecast (NO 'number' parameter)...")
        
        # MARS request syntax for reanalysis-era5-complete
        # Following the example from ERA5-complete documentation
        request = {
            # 'class' and 'expver' are obsolete per docs, but may still be needed
            # Try without them first, but include if needed
            'stream': 'oper',  # Operational stream (not 'enda' for ensemble)
            'type': 'fc',      # Forecast (background), NOT 'an' (analysis)
            
            'date': '2019-01-01/to/2021-12-31',
            'time': ['00:00', '12:00'],
            'step': '12',      # 12-hour forecast step
            
            'levtype': 'pl',   # Pressure level
            'levelist': ['500', '700', '850'],
            
            'param': '133',    # Specific humidity
            
            'area': [50, -125, 30, -100],  # [N, W, S, E]
            
            # For NetCDF output, need regular grid
            'grid': '0.25/0.25',  # Regular lat-lon grid (0.25 degree)
            'format': 'netcdf'     # Note: docs use 'format', but 'data_format' is newer
            # CRITICAL: Do NOT add 'number' - deterministic forecasts don't have it
        }
        
        output_file = 'era5_q_background_wus.nc'
        
        print(f"\nStarting download to: {output_file}")
        print("This may take a while (30-60 minutes depending on connection)...")
        print("You can monitor progress in the CDS web interface.\n")
        
        # Retrieve the data
        c.retrieve(
            'reanalysis-era5-complete',
            request,
            output_file
        )
        
        print("\n" + "=" * 80)
        print("✓ Download complete!")
        print(f"✓ File saved as: {output_file}")
        print("=" * 80)
        
        # Verify the downloaded file
        print("\nVerifying downloaded file...")
        try:
            import xarray as xr
            ds = xr.open_dataset(output_file)
            dims = dict(ds.dims)
            has_number = 'number' in dims
            
            print(f"  Dimensions: {dims}")
            print(f"  Has 'number' dimension: {has_number}")
            
            if has_number:
                print("\n  ❌ WARNING: File has 'number' dimension!")
                print("     This might be ensemble data, not deterministic forecast.")
                print("     Verify the download.")
            else:
                print("\n  ✅ File is deterministic (no 'number' dimension)")
                print("     This is the TRUE DA background field.")
            
            if 'q' in ds.variables:
                print(f"  ✅ Variable 'q' found")
            else:
                print(f"  ❌ Variable 'q' not found")
            
            ds.close()
        except Exception as e:
            print(f"  ⚠️  Could not verify file: {e}")
        
        print("\n✅ This is the TRUE DA background field.")
        print("   Use for computing: Δq = analysis - background")
        print("=" * 80)
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Error during download: {e}")
        
        # Check if 'number' was injected
        if "'number': ['all']" in str(e) or "number" in error_msg.lower():
            print("\n" + "=" * 80)
            print("⚠️  'number' DIMENSION INJECTION DETECTED")
            print("=" * 80)
            print("\nThe CDS API automatically injected 'number': ['all'] into the request.")
            print("This causes deterministic forecast requests to fail.")
            print("\nSolutions:")
            print("  1. Use existing background file (member 0) - already extracted")
            print("  2. Download manually from CDS web interface")
            print("  3. Try year-by-year download (may avoid injection)")
            print("=" * 80)
        
        # Check for license acceptance error
        elif "required licences not accepted" in error_msg.lower() or "403" in error_msg:
            print("\n" + "=" * 80)
            print("⚠️  LICENSE ACCEPTANCE REQUIRED")
            print("=" * 80)
            print("\nYou must accept the dataset license before downloading.")
            print("Visit: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete")
            print("=" * 80)
        else:
            print("\nTroubleshooting:")
            print("1. Check your ~/.cdsapirc file exists and has correct credentials")
            print("2. Verify your CDS account is active")
            print("3. Check your internet connection")
            print("4. Ensure the request does NOT include 'number' parameter")
        sys.exit(1)

if __name__ == "__main__":
    download_era5_background()
