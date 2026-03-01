"""
Data Processing Module for Big Data Handling
Applies efficient processing techniques for multi-gigabyte datasets
"""

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
import logging
from typing import Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BigDataProcessor:
    """Handles large-scale data processing efficiently"""
    
    def __init__(self, data_dir: str = "D:/Data Scienece Assignment 2/data"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_data(self, use_cache: bool = True) -> pd.DataFrame:
        """Load data efficiently using parquet format"""
        cache_file = self.data_dir / "processed_data.parquet"
        
        if use_cache and cache_file.exists():
            logger.info("Loading cached processed data...")
            return pd.read_parquet(cache_file)
        
        raw_file = self.data_dir / "raw_data.parquet"
        if not raw_file.exists():
            raise FileNotFoundError(f"Raw data not found at {raw_file}. Run data_fetcher.py first.")
        
        logger.info("Processing raw data...")
        
        # Read in chunks for memory efficiency
        parquet_file = pq.ParquetFile(raw_file)
        chunks = []
        
        for batch in parquet_file.iter_batches(batch_size=100000):
            df_chunk = batch.to_pandas()
            chunks.append(df_chunk)
        
        df = pd.concat(chunks, ignore_index=True)
        
        # Process data
        df = self._pivot_data(df)
        df = self._add_derived_features(df)
        
        # Save processed data
        df.to_parquet(cache_file, index=False)
        logger.info(f"Processed data saved to {cache_file}")
        
        return df
    
    def _pivot_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform long format to wide format"""
        logger.info("Pivoting data to wide format...")
        
        # Ensure datetime is datetime type
        df['datetime'] = pd.to_datetime(df['datetime'])
        
        # Pivot: one row per (datetime, location)
        pivoted = df.pivot_table(
            index=['datetime', 'location_id', 'location_name', 'zone'],
            columns='parameter',
            values='value',
            aggfunc='mean'
        ).reset_index()
        
        # Flatten column names
        pivoted.columns.name = None
        
        # Rename columns to standardize
        column_mapping = {
            'pm25': 'PM25',
            'pm10': 'PM10',
            'no2': 'NO2',
            'ozone': 'Ozone',
            'temperature': 'Temperature',
            'humidity': 'Humidity'
        }
        
        for old, new in column_mapping.items():
            if old in pivoted.columns:
                pivoted = pivoted.rename(columns={old: new})
        
        # Fill missing values with forward fill then backward fill
        numeric_cols = ['PM25', 'PM10', 'NO2', 'Ozone', 'Temperature', 'Humidity']
        for col in numeric_cols:
            if col in pivoted.columns:
                pivoted[col] = pivoted.groupby('location_id')[col].ffill()
                pivoted[col] = pivoted.groupby('location_id')[col].bfill()
                pivoted[col] = pivoted[col].fillna(pivoted[col].median())
        
        return pivoted
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived temporal features"""
        logger.info("Adding derived features...")
        
        df['hour'] = df['datetime'].dt.hour
        df['day_of_week'] = df['datetime'].dt.dayofweek
        df['month'] = df['datetime'].dt.month
        df['day_of_year'] = df['datetime'].dt.dayofyear
        
        # Health threshold violations
        df['PM25_violation'] = df['PM25'] > 35
        df['extreme_hazard'] = df['PM25'] > 200
        
        return df
    
    def get_station_data(self, df: pd.DataFrame, station_id: Optional[int] = None) -> pd.DataFrame:
        """Get data for a specific station or all stations"""
        if station_id is not None:
            return df[df['location_id'] == station_id].copy()
        return df.copy()
    
    def get_industrial_zones(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter data for industrial zones"""
        return df[df['zone'] == 'Industrial'].copy()
    
    def get_residential_zones(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter data for residential zones"""
        return df[df['zone'] == 'Residential'].copy()
    
    def aggregate_by_hour(self, df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate data by hour across all stations"""
        return df.groupby('datetime').agg({
            'PM25': 'mean',
            'PM10': 'mean',
            'NO2': 'mean',
            'Ozone': 'mean',
            'Temperature': 'mean',
            'Humidity': 'mean',
            'PM25_violation': 'sum',
            'extreme_hazard': 'sum'
        }).reset_index()
    
    def get_violation_events(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get all PM2.5 violation events"""
        violations = df[df['PM25_violation'] == True].copy()
        return violations.groupby(['datetime', 'location_id']).first().reset_index()

