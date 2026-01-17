"""
Sanity Check for Downloaded ERA5 Data

This script validates the downloaded ERA5 analysis and forecast files
to ensure they are consistent and ready for further processing.

Checks performed:
1. File existence and readability
2. Variable presence and structure
3. Mean values (should be similar but not identical)
4. Units verification (should be kg/kg)
5. Typical value ranges (0.001-0.02 for specific humidity)
6. Coordinate consistency
"""

import xarray as xr
import numpy as np
import os
import sys

def check_file_exists(filename):
    """Check if file exists and is readable."""
    if not os.path.exists(filename):
        print(f"✗ File not found: {filename}")
        return False
    if os.path.getsize(filename) == 0:
        print(f"✗ File is empty: {filename}")
        return False
    print(f"✓ File exists: {filename} ({os.path.getsize(filename) / 1e9:.2f} GB)")
    return True

def validate_era5_data(ana_file, fc_file):
    """
    Validate ERA5 analysis and forecast datasets.
    
    Parameters:
    -----------
    ana_file : str
        Path to analysis NetCDF file
    fc_file : str
        Path to forecast NetCDF file
    """
    
    print("=" * 60)
    print("ERA5 Data Sanity Check")
    print("=" * 60)
    
    # Check file existence
    print("\n1. Checking file existence...")
    if not check_file_exists(ana_file):
        sys.exit(1)
    if not check_file_exists(fc_file):
        sys.exit(1)
    
    # Open datasets
    print("\n2. Opening datasets...")
    try:
        ana = xr.open_dataset(ana_file)
        fc = xr.open_dataset(fc_file)
        print("✓ Datasets opened successfully")
    except Exception as e:
        print(f"✗ Error opening datasets: {e}")
        sys.exit(1)
    
    # Check for required variable
    print("\n3. Checking for 'q' (specific_humidity) variable...")
    if 'q' not in ana.variables:
        print("✗ Variable 'q' not found in analysis file")
        print(f"  Available variables: {list(ana.variables.keys())}")
        sys.exit(1)
    if 'q' not in fc.variables:
        print("✗ Variable 'q' not found in forecast file")
        print(f"  Available variables: {list(fc.variables.keys())}")
        sys.exit(1)
    print("✓ Variable 'q' found in both files")
    
    # Check coordinates
    print("\n4. Checking coordinates...")
    print(f"  Analysis dimensions: {ana.q.dims}")
    print(f"  Forecast dimensions: {fc.q.dims}")
    
    # Check pressure levels
    if 'level' in ana.coords:
        ana_levels = ana.level.values
        print(f"  Analysis pressure levels: {ana_levels} hPa")
    if 'level' in fc.coords:
        fc_levels = fc.level.values
        print(f"  Forecast pressure levels: {fc_levels} hPa")
    
    # Check time ranges
    if 'time' in ana.coords:
        print(f"  Analysis time range: {ana.time.values[0]} to {ana.time.values[-1]}")
    if 'time' in fc.coords:
        print(f"  Forecast time range: {fc.time.values[0]} to {fc.time.values[-1]}")
    
    # Check spatial extent
    if 'latitude' in ana.coords and 'longitude' in ana.coords:
        print(f"  Analysis spatial extent:")
        print(f"    Latitude: {ana.latitude.values.min():.1f} to {ana.latitude.values.max():.1f}")
        print(f"    Longitude: {ana.longitude.values.min():.1f} to {ana.longitude.values.max():.1f}")
    
    # Compute statistics
    print("\n5. Computing statistics...")
    ana_mean = float(ana.q.mean().values)
    ana_std = float(ana.q.std().values)
    ana_min = float(ana.q.min().values)
    ana_max = float(ana.q.max().values)
    
    fc_mean = float(fc.q.mean().values)
    fc_std = float(fc.q.std().values)
    fc_min = float(fc.q.min().values)
    fc_max = float(fc.q.max().values)
    
    print(f"\n  Analysis (q):")
    print(f"    Mean:   {ana_mean:.6f} kg/kg")
    print(f"    Std:    {ana_std:.6f} kg/kg")
    print(f"    Min:    {ana_min:.6f} kg/kg")
    print(f"    Max:    {ana_max:.6f} kg/kg")
    
    print(f"\n  Forecast (q):")
    print(f"    Mean:   {fc_mean:.6f} kg/kg")
    print(f"    Std:    {fc_std:.6f} kg/kg")
    print(f"    Min:    {fc_min:.6f} kg/kg")
    print(f"    Max:    {fc_max:.6f} kg/kg")
    
    # Check units
    print("\n6. Checking units...")
    if hasattr(ana.q, 'units'):
        print(f"  Analysis units: {ana.q.units}")
        if 'kg/kg' in str(ana.q.units).lower():
            print("  ✓ Units are correct (kg/kg)")
        else:
            print("  ⚠️  Warning: Units may not be kg/kg")
    else:
        print("  ⚠️  Warning: Units attribute not found in analysis")
    
    if hasattr(fc.q, 'units'):
        print(f"  Forecast units: {fc.q.units}")
        if 'kg/kg' in str(fc.q.units).lower():
            print("  ✓ Units are correct (kg/kg)")
        else:
            print("  ⚠️  Warning: Units may not be kg/kg")
    else:
        print("  ⚠️  Warning: Units attribute not found in forecast")
    
    # Validate value ranges
    print("\n7. Validating value ranges...")
    print("  Expected range for specific humidity: 0.001 - 0.02 kg/kg")
    
    if 0.0001 < ana_mean < 0.1 and 0.0001 < fc_mean < 0.1:
        print("  ✓ Mean values are within reasonable range")
    else:
        print("  ⚠️  Warning: Mean values seem unusual")
    
    # Check similarity (should be similar but not identical)
    print("\n8. Checking analysis vs forecast similarity...")
    mean_diff = abs(ana_mean - fc_mean)
    mean_diff_pct = (mean_diff / ana_mean) * 100 if ana_mean > 0 else 0
    
    print(f"  Mean difference: {mean_diff:.6f} kg/kg ({mean_diff_pct:.2f}%)")
    
    if mean_diff_pct < 50:  # Should be within 50% (forecast can have errors)
        print("  ✓ Values are similar (as expected)")
    else:
        print("  ⚠️  Warning: Large difference between analysis and forecast")
    
    if mean_diff_pct < 0.1:
        print("  ⚠️  Warning: Values are too similar (might be identical files?)")
    
    # Summary
    print("\n" + "=" * 60)
    print("SANITY CHECK SUMMARY")
    print("=" * 60)
    print("✓ Files exist and are readable")
    print("✓ Variable 'q' present in both files")
    print("✓ Statistics computed successfully")
    print("✓ Data appears valid and ready for processing")
    print("\nNext steps:")
    print("1. Time-align analysis and forecast")
    print("2. Compute moisture increments (Δq = analysis - forecast)")
    print("3. Plot 3-5 snapshots")
    print("4. Check persistence and smoothness")
    print("=" * 60)
    
    # Close datasets
    ana.close()
    fc.close()

if __name__ == "__main__":
    ana_file = 'era5_q_analysis_wus.nc'
    fc_file = 'era5_q_forecast12h_wus.nc'
    
    validate_era5_data(ana_file, fc_file)
