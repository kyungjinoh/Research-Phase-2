# Project Organization

## Folder Structure

```
Research/
├── data/                    # ERA5 data files (NetCDF)
│   ├── era5_q_analysis_wus.nc
│   ├── era5_q_analysis_wus_2016_2018.nc
│   ├── era5_q_background_wus.nc
│   └── era5_q_background_wus_2016_2018.nc
│
├── scripts/                 # Python scripts
│   ├── validate_true_increments.py
│   ├── enhance_moisture_increments.py
│   ├── complete_validation_2016_2018.py
│   ├── download_era5_*.py
│   └── requirements.txt
│
├── reports/                 # Validation reports
│   ├── comprehensive_validation_report.txt
│   ├── true_increments_validation_report.txt
│   ├── trial_2_validation_report.txt
│   └── enhanced_increments_validation_report.txt
│
├── docs/                    # Documentation
│   ├── README.md
│   ├── ACCEPT_LICENSE.md
│   └── BACKGROUND_DOWNLOAD_NOTE.md
│
└── *_outputs/               # Analysis outputs (plots, NetCDF)
    ├── true_increments_outputs/
    ├── trial_2_outputs/
    ├── validation_2016_2018_outputs/
    └── enhanced_increments_outputs/
```

## Running Scripts

Scripts are in the `scripts/` folder. Run them from the project root:

```bash
# From Research/ directory
python3 scripts/validate_true_increments.py
python3 scripts/enhance_moisture_increments.py
python3 scripts/complete_validation_2016_2018.py
```

Or change to scripts directory first:

```bash
cd scripts/
python3 validate_true_increments.py
```
