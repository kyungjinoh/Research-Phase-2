"""
Download ERA5 Analysis Data for Western US Region

This script downloads ERA5 reanalysis (analysis) data for specific humidity
at pressure levels 850, 700, and 500 hPa for the Western United States region.

Scope:
- Region: [50, -125, 30, -100] (North, West, South, East)
- Time Period: 2019-2021
- Pressure Levels: 850, 700, 500 hPa
- Times: 00:00 and 12:00 UTC
- Variable: specific_humidity
- Product Type: reanalysis (the "truth")
"""

import cdsapi
import sys

def download_era5_analysis():
    """
    Download ERA5 analysis data for Western US region.
    
    This represents the best estimate of atmospheric moisture (the "truth")
    that includes observations and is what the model corrects toward.
    """
    
    print("=" * 60)
    print("ERA5 Analysis Download - Western US Region")
    print("=" * 60)
    print("\nConfiguration:")
    print("  Region: [50, -125, 30, -100] (North, West, South, East)")
    print("  Time Period: 2019-2021")
    print("  Pressure Levels: 850, 700, 500 hPa")
    print("  Times: 00:00, 12:00 UTC")
    print("  Variable: specific_humidity")
    print("  Product Type: reanalysis")
    print("\nOutput file: era5_q_analysis_wus.nc")
    print("=" * 60)
    
    try:
        # Initialize CDS API client
        print("\nConnecting to Copernicus CDS...")
        c = cdsapi.Client()
        print("✓ Connection successful")
        
        # Define the request parameters
        print("\nPreparing download request...")
        request_params = {
            'product_type': 'reanalysis',
            'variable': 'specific_humidity',
            'pressure_level': ['850', '700', '500'],
            'year': ['2019', '2020', '2021'],
            'month': [
                '01', '02', '03', '04', '05', '06',
                '07', '08', '09', '10', '11', '12'
            ],
            'day': [
                '01', '02', '03', '04', '05', '06', '07', '08', '09', '10',
                '11', '12', '13', '14', '15', '16', '17', '18', '19', '20',
                '21', '22', '23', '24', '25', '26', '27', '28', '29', '30', '31'
            ],
            'time': ['00:00', '12:00'],
            'area': [50, -125, 30, -100],  # [North, West, South, East]
            'data_format': 'netcdf'
        }
        
        output_file = 'era5_q_analysis_wus.nc'
        
        print(f"\nStarting download to: {output_file}")
        print("This may take a while (30-60 minutes depending on connection)...")
        print("You can monitor progress in the CDS web interface.\n")
        
        # Retrieve the data
        c.retrieve(
            'reanalysis-era5-pressure-levels',
            request_params,
            output_file
        )
        
        print("\n" + "=" * 60)
        print("✓ Download complete!")
        print(f"✓ File saved as: {output_file}")
        print("=" * 60)
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Error during download: {e}")
        
        # Check for license acceptance error
        if "required licences not accepted" in error_msg.lower() or "403" in error_msg:
            print("\n" + "=" * 60)
            print("⚠️  LICENSE ACCEPTANCE REQUIRED")
            print("=" * 60)
            print("\nYou must accept the dataset license before downloading.")
            print("\nTo fix this:")
            print("1. Visit: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels")
            print("2. Click on the 'Download' tab")
            print("3. Scroll down and click 'Accept' on the license agreement")
            print("4. Or visit directly: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels?tab=download#manage-licences")
            print("\nAfter accepting the license, run this script again.")
            print("=" * 60)
        else:
            print("\nTroubleshooting:")
            print("1. Check your ~/.cdsapirc file exists and has correct credentials")
            print("2. Verify your CDS account is active")
            print("3. Check your internet connection")
            print("4. Ensure you have accepted the dataset license (see above)")
        sys.exit(1)

if __name__ == "__main__":
    download_era5_analysis()
