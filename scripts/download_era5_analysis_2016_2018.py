"""
Download ERA5 Analysis Data for 2016-2018
==========================================

This script downloads ERA5 analysis (reanalysis) data for the older time period.
Same parameters as the original but for 2016-2018.
"""

import cdsapi
import sys

def download_era5_analysis():
    """
    Download ERA5 analysis data for 2016-2018.
    """
    
    print("=" * 80)
    print("ERA5 Analysis Download - 2016-2018")
    print("=" * 80)
    print("\nConfiguration:")
    print("  Dataset: reanalysis-era5-pressure-levels")
    print("  Product type: reanalysis")
    print("  Variable: specific_humidity")
    print("  Pressure levels: 850, 700, 500 hPa")
    print("  Time period: 2016-2018")
    print("  Times: 00:00, 12:00 UTC")
    print("  Region: [50, -125, 30, -100] (North, West, South, East)")
    print("\nOutput file: era5_q_analysis_wus_2016_2018.nc")
    print("=" * 80)
    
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
            'year': ['2016', '2017', '2018'],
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
        
        output_file = 'era5_q_analysis_wus_2016_2018.nc'
        
        print(f"\nStarting download to: {output_file}")
        print("This may take a while (30-60 minutes depending on connection)...")
        print("You can monitor progress in the CDS web interface.\n")
        
        # Retrieve the data
        c.retrieve(
            'reanalysis-era5-pressure-levels',
            request_params,
            output_file
        )
        
        print("\n" + "=" * 80)
        print("✓ Download complete!")
        print(f"✓ File saved as: {output_file}")
        print("=" * 80)
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n✗ Error during download: {e}")
        
        if "required licences not accepted" in error_msg.lower() or "403" in error_msg:
            print("\n" + "=" * 80)
            print("⚠️  LICENSE ACCEPTANCE REQUIRED")
            print("=" * 80)
            print("\nYou must accept the dataset license before downloading.")
            print("Visit: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels")
            print("=" * 80)
        else:
            print("\nTroubleshooting:")
            print("1. Check your ~/.cdsapirc file exists and has correct credentials")
            print("2. Verify your CDS account is active")
            print("3. Check your internet connection")
        sys.exit(1)

if __name__ == "__main__":
    download_era5_analysis()
