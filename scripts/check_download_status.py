#!/usr/bin/env python3
"""
Check the status of ERA5 downloads
"""

import os
import time
from datetime import datetime

def check_download_status():
    """Check if download files exist and their sizes."""
    
    files = {
        'Analysis': 'era5_q_analysis_wus.nc',
        'Forecast': 'era5_q_forecast12h_wus.nc',
        'Ensemble Mean': 'era5_q_ensemble_mean_wus.nc',
        'Ensemble Members': 'era5_q_forecast12h_wus.nc'  # May be same as forecast
    }
    
    print("=" * 60)
    print("ERA5 Download Status Check")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    for name, filename in files.items():
        if os.path.exists(filename):
            size_gb = os.path.getsize(filename) / (1024**3)
            mtime = datetime.fromtimestamp(os.path.getmtime(filename))
            print(f"\n{name}:")
            print(f"  ✓ File exists: {filename}")
            print(f"  Size: {size_gb:.2f} GB")
            print(f"  Last modified: {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
            
            # Check if file is still growing (download in progress)
            time.sleep(1)
            if os.path.exists(filename):
                new_size = os.path.getsize(filename)
                if new_size > size_gb * (1024**3):
                    print(f"  ⚠️  File is still growing (download in progress)")
        else:
            print(f"\n{name}:")
            print(f"  ⏳ File not yet created: {filename}")
            print(f"  (Download may be queued on CDS server)")
    
    print("\n" + "=" * 60)
    print("Note: CDS API requests are queued server-side.")
    print("Downloads may take 30-60 minutes depending on server load.")
    print("Check the CDS web interface for request status:")
    print("https://cds.climate.copernicus.eu/cdsapp#!/yourrequests")
    print("=" * 60)

if __name__ == "__main__":
    check_download_status()
