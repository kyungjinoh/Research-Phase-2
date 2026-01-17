"""
Complete Validation Pipeline for 2016-2018
==========================================

This script:
1. Extracts member 0 from ensemble forecast (if needed)
2. Runs the full validation pipeline
3. Runs the enhancement analysis
4. Saves all results to validation_2016_2018_outputs/
"""

import os
import sys
import xarray as xr
import subprocess

# Configuration
ANALYSIS_FILE = '../data/era5_q_analysis_wus_2016_2018.nc'
ENSEMBLE_FILE = '../data/era5_q_forecast12h_wus_2016_2018.nc'
BACKGROUND_FILE = '../data/era5_q_background_wus_2016_2018.nc'
OUTPUT_DIR = '../validation_2016_2018_outputs'

def extract_background():
    """Extract member 0 (deterministic control) from ensemble file."""
    print("=" * 80)
    print("EXTRACTING BACKGROUND FORECAST (MEMBER 0)")
    print("=" * 80)
    
    if not os.path.exists(ENSEMBLE_FILE):
        print(f"❌ Ensemble file not found: {ENSEMBLE_FILE}")
        print("   Please download it first using download_era5_ensemble_2016_2018.py")
        return False
    
    if os.path.exists(BACKGROUND_FILE):
        print(f"✅ Background file already exists: {BACKGROUND_FILE}")
        return True
    
    print(f"   Reading ensemble file: {ENSEMBLE_FILE}")
    try:
        ds = xr.open_dataset(ENSEMBLE_FILE)
        
        if 'number' not in ds.dims:
            print("❌ Error: Ensemble file does not have 'number' dimension")
            ds.close()
            return False
        
        if 0 not in ds['number'].values:
            print("❌ Error: Member 0 not found in ensemble")
            ds.close()
            return False
        
        print("   Extracting member 0 (deterministic control forecast)...")
        ds_det = ds.sel(number=0, drop=True)
        
        if 'number' in ds_det.variables and 'number' not in ds_det.dims:
            ds_det = ds_det.drop_vars('number')
        
        print(f"   Saving to: {BACKGROUND_FILE}")
        ds_det.to_netcdf(BACKGROUND_FILE)
        ds.close()
        
        print(f"✅ Background file created: {BACKGROUND_FILE}")
        return True
        
    except Exception as e:
        print(f"❌ Error extracting background: {e}")
        return False

def run_validation():
    """Run the validation pipeline."""
    print("\n" + "=" * 80)
    print("RUNNING VALIDATION PIPELINE")
    print("=" * 80)
    
    # Get script directory
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    original_dir = os.getcwd()
    
    # Read the validation script
    with open(os.path.join(script_dir, 'validate_true_increments.py'), 'r') as f:
        script_content = f.read()
    
    # Modify file paths
    modified_script = script_content.replace(
        "ANALYSIS_FILE = 'era5_q_analysis_wus.nc'",
        f"ANALYSIS_FILE = '{ANALYSIS_FILE}'"
    ).replace(
        "BACKGROUND_FILE = 'era5_q_background_wus.nc'",
        f"BACKGROUND_FILE = '{BACKGROUND_FILE}'"
    ).replace(
        "OUTPUT_DIR = 'trial_2_outputs'",
        f"OUTPUT_DIR = '{OUTPUT_DIR}'"
    )
    
    # Write temporary script to original directory
    os.chdir(original_dir)
    temp_script = 'validate_true_increments_2016_2018.py'
    with open(temp_script, 'w') as f:
        f.write(modified_script)
    
    # Run the validation
    print(f"\nRunning validation pipeline...")
    print(f"   Analysis: {ANALYSIS_FILE}")
    print(f"   Background: {BACKGROUND_FILE}")
    print(f"   Output: {OUTPUT_DIR}/")
    
    result = subprocess.run(
        ['python3', temp_script],
        capture_output=True,
        text=True
    )
    
    # Save output
    report_file = os.path.join(OUTPUT_DIR, 'validation_report_2016_2018.txt')
    with open(report_file, 'w') as f:
        f.write(result.stdout)
        if result.stderr:
            f.write("\n\nSTDERR:\n")
            f.write(result.stderr)
    
    print(f"\n✅ Validation complete!")
    print(f"   Report saved to: {report_file}")
    
    # Clean up temporary script
    os.remove(temp_script)
    
    return result.returncode == 0

def run_enhancement():
    """Run the enhancement analysis."""
    print("\n" + "=" * 80)
    print("RUNNING ENHANCEMENT ANALYSIS")
    print("=" * 80)
    
    # Read the enhancement script (already in scripts directory)
    with open('enhance_moisture_increments.py', 'r') as f:
        script_content = f.read()
    
    # Modify file paths
    modified_script = script_content.replace(
        "INPUT_FILE = 'trial_2_outputs/true_moisture_increments.nc'",
        f"INPUT_FILE = '{OUTPUT_DIR}/true_moisture_increments.nc'"
    ).replace(
        "OUTPUT_DIR = 'enhanced_increments_outputs'",
        f"OUTPUT_DIR = '{OUTPUT_DIR}/enhanced'"
    ).replace(
        "analysis_file='era5_q_analysis_wus.nc'",
        f"analysis_file='{ANALYSIS_FILE}'"
    )
    
    # Write temporary script to original directory
    os.chdir(original_dir)
    temp_script = 'enhance_moisture_increments_2016_2018.py'
    with open(temp_script, 'w') as f:
        f.write(modified_script)
    
    # Run the enhancement
    print(f"\nRunning enhancement analysis...")
    
    result = subprocess.run(
        ['python3', temp_script],
        capture_output=True,
        text=True
    )
    
    # Save output
    report_file = os.path.join(OUTPUT_DIR, 'enhanced', 'enhancement_report_2016_2018.txt')
    os.makedirs(os.path.dirname(report_file), exist_ok=True)
    with open(report_file, 'w') as f:
        f.write(result.stdout)
        if result.stderr:
            f.write("\n\nSTDERR:\n")
            f.write(result.stderr)
    
    print(f"\n✅ Enhancement analysis complete!")
    print(f"   Report saved to: {report_file}")
    
    # Clean up temporary script
    os.remove(temp_script)
    
    return result.returncode == 0

def main():
    """Main function."""
    print("=" * 80)
    print("COMPLETE VALIDATION PIPELINE FOR 2016-2018")
    print("=" * 80)
    
    # Check files
    if not os.path.exists(ANALYSIS_FILE):
        print(f"❌ Analysis file not found: {ANALYSIS_FILE}")
        sys.exit(1)
    
    # Extract background
    if not extract_background():
        sys.exit(1)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Run validation
    if not run_validation():
        print("\n⚠️  Validation completed with errors. Check the report file.")
        sys.exit(1)
    
    # Run enhancement
    if not run_enhancement():
        print("\n⚠️  Enhancement analysis completed with errors. Check the report file.")
    
    print("\n" + "=" * 80)
    print("COMPLETE VALIDATION PIPELINE FINISHED")
    print("=" * 80)
    print(f"\nAll results saved to: {OUTPUT_DIR}/")
    print(f"  - Validation report: {OUTPUT_DIR}/validation_report_2016_2018.txt")
    print(f"  - Enhancement report: {OUTPUT_DIR}/enhanced/enhancement_report_2016_2018.txt")
    print(f"  - All plots and NetCDF files in: {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()
