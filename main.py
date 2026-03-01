"""
Main Pipeline Script for Urban Environmental Intelligence Challenge
Executes all four tasks in sequence
"""

import os
import logging
from pathlib import Path

# Import task modules
from data_fetcher import OpenAQDataFetcher
from data_processor import BigDataProcessor
from task1_dimensionality import run_task1
from task2_temporal import run_task2
from task3_distribution import run_task3
from task4_visual_integrity import run_task4

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_directories():
    """Create necessary directories"""
    directories = [
        "D:/Data Scienece Assignment 2/data",
        "D:/Data Scienece Assignment 2/outputs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Directory ensured: {directory}")

def main():
    """Main pipeline execution"""
    logger.info("=" * 80)
    logger.info("URBAN ENVIRONMENTAL INTELLIGENCE CHALLENGE - MAIN PIPELINE")
    logger.info("=" * 80)
    
    # Setup directories
    setup_directories()
    
    # Step 1: Fetch data (if not already fetched)
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: DATA FETCHING")
    logger.info("=" * 80)
    
    data_file = Path("D:/Data Scienece Assignment 2/data/raw_data.parquet")
    if not data_file.exists():
        logger.info("Raw data not found. Fetching from OpenAQ API...")
        fetcher = OpenAQDataFetcher()
        raw_data = fetcher.fetch_all_data(year=2025)
        logger.info(f"Data fetched: {len(raw_data)} records")
    else:
        logger.info("Raw data already exists. Skipping fetch.")
    
    # Step 2: Process data
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: DATA PROCESSING")
    logger.info("=" * 80)
    
    processor = BigDataProcessor()
    df = processor.load_data(use_cache=True)
    logger.info(f"Processed data loaded: {len(df)} records")
    logger.info(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    logger.info(f"Stations: {df['location_id'].nunique()}")
    
    # Step 3: Execute Task 1
    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: TASK 1 - DIMENSIONALITY CHALLENGE")
    logger.info("=" * 80)
    
    try:
        task1_results = run_task1()
        logger.info("Task 1 completed successfully")
    except Exception as e:
        logger.error(f"Task 1 failed: {e}", exc_info=True)
        task1_results = None
    
    # Step 4: Execute Task 2
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: TASK 2 - HIGH-DENSITY TEMPORAL ANALYSIS")
    logger.info("=" * 80)
    
    try:
        task2_results = run_task2()
        logger.info("Task 2 completed successfully")
    except Exception as e:
        logger.error(f"Task 2 failed: {e}", exc_info=True)
        task2_results = None
    
    # Step 5: Execute Task 3
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: TASK 3 - DISTRIBUTION MODELING & TAIL INTEGRITY")
    logger.info("=" * 80)
    
    try:
        task3_results = run_task3()
        logger.info("Task 3 completed successfully")
    except Exception as e:
        logger.error(f"Task 3 failed: {e}", exc_info=True)
        task3_results = None
    
    # Step 6: Execute Task 4
    logger.info("\n" + "=" * 80)
    logger.info("STEP 6: TASK 4 - VISUAL INTEGRITY AUDIT")
    logger.info("=" * 80)
    
    try:
        task4_results = run_task4()
        logger.info("Task 4 completed successfully")
    except Exception as e:
        logger.error(f"Task 4 failed: {e}", exc_info=True)
        task4_results = None
    
    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Task 1 (Dimensionality): {'SUCCESS' if task1_results else 'FAILED'}")
    logger.info(f"Task 2 (Temporal Analysis): {'SUCCESS' if task2_results else 'FAILED'}")
    logger.info(f"Task 3 (Distribution): {'SUCCESS' if task3_results else 'FAILED'}")
    logger.info(f"Task 4 (Visual Integrity): {'SUCCESS' if task4_results else 'FAILED'}")
    logger.info("\nAll outputs saved to: D:/Data Scienece Assignment 2/outputs/")
    logger.info("=" * 80)

if __name__ == "__main__":
    main()

