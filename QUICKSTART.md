# Quick Start Guide

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Run the Pipeline

Execute the main pipeline to fetch data and run all tasks:

```bash
python main.py
```

This will:
1. Fetch data from OpenAQ API (or generate synthetic data)
2. Process and cache the data
3. Execute all 4 tasks
4. Generate all visualizations in `outputs/` directory

## Step 3: Launch Dashboard

In a new terminal:

```bash
streamlit run dashboard.py
```

The dashboard will open automatically in your browser.

## Expected Outputs

After running `main.py`, you should see:

```
outputs/
├── task1_clusters.png
├── task1_loadings.png
├── task1_loadings.csv
├── task2_heatmap.png
├── task2_small_multiples.png
├── task3_peak_optimized.png
├── task3_tail_optimized.png
├── task3_comparison.png
├── task3_percentiles.csv
├── task3_justification.txt
├── task4_bivariate_mapping.png
├── task4_small_multiples.png
├── task4_evaluation.txt
└── task4_color_justification.txt
```

## Troubleshooting

### Issue: API Connection Error
- The system will automatically generate synthetic data if the API is unavailable
- Synthetic data follows realistic patterns and is suitable for demonstration

### Issue: Memory Error
- The system uses chunked processing for large datasets
- Processed data is cached in Parquet format for faster subsequent runs

### Issue: Module Not Found
- Ensure you're running from the project root directory
- Check that all dependencies are installed: `pip install -r requirements.txt`

## Running Individual Tasks

You can run each task independently:

```bash
python task1_dimensionality.py
python task2_temporal.py
python task3_distribution.py
python task4_visual_integrity.py
```

## Data Location

- Raw data: `D:/Data Scienece Assignment 2/data/raw_data.parquet`
- Processed data: `D:/Data Scienece Assignment 2/data/processed_data.parquet`
- Outputs: `D:/Data Scienece Assignment 2/outputs/`

