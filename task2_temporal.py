"""
Task 2: High-Density Temporal Analysis
Identify PM2.5 > 35 violations across 100 sensors
Use high-density visualization to avoid overplotting
Identify periodic signatures (daily vs monthly patterns)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_processor import BigDataProcessor
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TemporalAnalyzer:
    """Handles high-density temporal analysis"""
    
    def __init__(self):
        self.threshold = 35  # PM2.5 health threshold
    
    def prepare_violation_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create a matrix of violations: stations x time"""
        logger.info("Preparing violation matrix...")
        
        # Filter violations
        violations = df[df['PM25'] > self.threshold].copy()
        
        # Create pivot: stations as rows, datetime as columns
        violation_matrix = violations.pivot_table(
            index='location_id',
            columns='datetime',
            values='PM25',
            aggfunc='max',
            fill_value=0
        )
        
        # Convert to binary (violation or not)
        violation_binary = (violation_matrix > self.threshold).astype(int)
        
        return violation_binary
    
    def create_heatmap_visualization(self, df: pd.DataFrame, save_path: str = None):
        """Create heatmap showing violations across all stations"""
        logger.info("Creating heatmap visualization...")
        
        # Prepare data: aggregate by hour and station
        df['datetime_hour'] = df['datetime'].dt.floor('h')
        
        # Create matrix: stations x hours
        violation_data = df.groupby(['location_id', 'datetime_hour']).agg({
            'PM25': 'max',
            'zone': 'first'
        }).reset_index()
        
        violation_data['violation'] = violation_data['PM25'] > self.threshold
        
        # Sample for visualization (every 24 hours to reduce size)
        violation_data['date'] = violation_data['datetime_hour'].dt.date
        violation_data['hour'] = violation_data['datetime_hour'].dt.hour
        
        # Create pivot: station x (date, hour)
        # Use daily aggregation for monthly pattern analysis
        violation_data['month'] = violation_data['datetime_hour'].dt.month
        violation_data['day_of_month'] = violation_data['datetime_hour'].dt.day
        violation_data['hour_of_day'] = violation_data['datetime_hour'].dt.hour
        
        # For monthly pattern: aggregate by month and day
        monthly_pattern = violation_data.groupby(['location_id', 'month', 'day_of_month'])['violation'].sum().reset_index()
        monthly_pattern['month_day'] = monthly_pattern['month'].astype(str) + '-' + monthly_pattern['day_of_month'].astype(str)
        
        # For daily pattern: aggregate by hour
        daily_pattern = violation_data.groupby(['location_id', 'hour_of_day'])['violation'].sum().reset_index()
        
        # Create visualizations
        fig, axes = plt.subplots(2, 1, figsize=(16, 12))
        
        # Monthly pattern heatmap
        monthly_pivot = monthly_pattern.pivot_table(
            index='location_id',
            columns='month_day',
            values='violation',
            aggfunc='sum',
            fill_value=0
        )
        
        # Sample columns (every 5 days) for readability
        sample_cols = monthly_pivot.columns[::5]
        monthly_pivot_sampled = monthly_pivot[sample_cols]
        
        im1 = axes[0].imshow(
            monthly_pivot_sampled.values,
            aspect='auto',
            cmap='YlOrRd',
            interpolation='nearest'
        )
        axes[0].set_title('Monthly Pattern: PM2.5 Violations Across Stations (30-day Seasonal Shifts)',
                         fontsize=14, fontweight='bold', pad=20)
        axes[0].set_xlabel('Time (Days of Year)', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Station ID', fontsize=12, fontweight='bold')
        axes[0].set_yticks(range(0, len(monthly_pivot_sampled), 10))
        axes[0].set_yticklabels(monthly_pivot_sampled.index[::10])
        axes[0].set_xticks(range(0, len(sample_cols), 10))
        axes[0].set_xticklabels(sample_cols[::10], rotation=45, ha='right')
        plt.colorbar(im1, ax=axes[0], label='Number of Violations')
        
        # Daily pattern heatmap
        daily_pivot = daily_pattern.pivot_table(
            index='location_id',
            columns='hour_of_day',
            values='violation',
            aggfunc='sum',
            fill_value=0
        )
        
        im2 = axes[1].imshow(
            daily_pivot.values,
            aspect='auto',
            cmap='YlOrRd',
            interpolation='nearest'
        )
        axes[1].set_title('Daily Pattern: PM2.5 Violations Across Stations (24-hour Traffic Cycles)',
                         fontsize=14, fontweight='bold', pad=20)
        axes[1].set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Station ID', fontsize=12, fontweight='bold')
        axes[1].set_xticks(range(24))
        axes[1].set_xticklabels(range(24))
        axes[1].set_yticks(range(0, len(daily_pivot), 10))
        axes[1].set_yticklabels(daily_pivot.index[::10])
        plt.colorbar(im2, ax=axes[1], label='Number of Violations')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Heatmap saved to {save_path}")
        
        return fig
    
    def create_small_multiples(self, df: pd.DataFrame, save_path: str = None):
        """Create small multiples visualization for temporal patterns"""
        logger.info("Creating small multiples visualization...")
        
        # Aggregate violations by hour
        df['datetime_hour'] = df['datetime'].dt.floor('h')
        hourly_violations = df.groupby(['datetime_hour', 'zone'])['PM25_violation'].sum().reset_index()
        hourly_violations.columns = ['datetime', 'zone', 'violation_count']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 1, figsize=(16, 10))
        
        # Plot 1: Daily pattern (aggregate by hour of day)
        hourly_violations['hour'] = hourly_violations['datetime'].dt.hour
        daily_pattern = hourly_violations.groupby(['hour', 'zone'])['violation_count'].mean().reset_index()
        
        for zone in ['Industrial', 'Residential']:
            zone_data = daily_pattern[daily_pattern['zone'] == zone]
            axes[0].plot(zone_data['hour'], zone_data['violation_count'], 
                        marker='o', label=zone, linewidth=2, markersize=4)
        
        axes[0].set_title('Daily Pattern: Average Violations by Hour of Day (24-hour Traffic Cycles)',
                         fontsize=14, fontweight='bold', pad=20)
        axes[0].set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
        axes[0].set_ylabel('Average Number of Violations', fontsize=12, fontweight='bold')
        axes[0].set_xticks(range(24))
        axes[0].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        axes[0].legend(fontsize=10)
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
        
        # Plot 2: Monthly pattern (aggregate by day of year)
        hourly_violations['day_of_year'] = hourly_violations['datetime'].dt.dayofyear
        monthly_pattern = hourly_violations.groupby(['day_of_year', 'zone'])['violation_count'].mean().reset_index()
        
        for zone in ['Industrial', 'Residential']:
            zone_data = monthly_pattern[monthly_pattern['zone'] == zone]
            axes[1].plot(zone_data['day_of_year'], zone_data['violation_count'], 
                        label=zone, linewidth=2, alpha=0.8)
        
        axes[1].set_title('Monthly Pattern: Average Violations by Day of Year (30-day Seasonal Shifts)',
                         fontsize=14, fontweight='bold', pad=20)
        axes[1].set_xlabel('Day of Year', fontsize=12, fontweight='bold')
        axes[1].set_ylabel('Average Number of Violations', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        axes[1].legend(fontsize=10)
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Small multiples saved to {save_path}")
        
        return fig
    
    def analyze_periodic_signature(self, df: pd.DataFrame) -> dict:
        """Analyze periodic patterns in violations"""
        logger.info("Analyzing periodic signatures...")
        
        violations = df[df['PM25'] > self.threshold].copy()
        
        # Daily pattern analysis
        violations['hour'] = violations['datetime'].dt.hour
        daily_counts = violations.groupby('hour').size()
        daily_peak_hour = daily_counts.idxmax()
        daily_peak_count = daily_counts.max()
        
        # Monthly pattern analysis
        violations['day_of_year'] = violations['datetime'].dt.dayofyear
        monthly_counts = violations.groupby('day_of_year').size()
        monthly_peak_day = monthly_counts.idxmax()
        monthly_peak_count = monthly_counts.max()
        
        # Calculate autocorrelation for daily pattern
        daily_autocorr = daily_counts.autocorr(lag=24) if len(daily_counts) >= 24 else None
        
        # Calculate autocorrelation for monthly pattern
        monthly_autocorr = monthly_counts.autocorr(lag=30) if len(monthly_counts) >= 30 else None
        
        analysis = {
            'daily_peak_hour': daily_peak_hour,
            'daily_peak_count': daily_peak_count,
            'monthly_peak_day': monthly_peak_day,
            'monthly_peak_count': monthly_peak_count,
            'daily_autocorrelation': daily_autocorr,
            'monthly_autocorrelation': monthly_autocorr,
            'pattern_dominant': 'Daily' if daily_peak_count > monthly_peak_count else 'Monthly'
        }
        
        logger.info("\n=== Periodic Signature Analysis ===")
        logger.info(f"Daily Pattern - Peak Hour: {daily_peak_hour}:00 ({daily_peak_count} violations)")
        logger.info(f"Monthly Pattern - Peak Day: Day {monthly_peak_day} ({monthly_peak_count} violations)")
        logger.info(f"Dominant Pattern: {analysis['pattern_dominant']}")
        
        return analysis


def run_task2():
    """Execute Task 2 analysis"""
    logger.info("=" * 60)
    logger.info("TASK 2: HIGH-DENSITY TEMPORAL ANALYSIS")
    logger.info("=" * 60)
    
    # Load data
    processor = BigDataProcessor()
    df = processor.load_data()
    
    # Initialize analyzer
    analyzer = TemporalAnalyzer()
    
    # Analyze periodic signatures
    analysis = analyzer.analyze_periodic_signature(df)
    
    # Create visualizations
    fig1 = analyzer.create_heatmap_visualization(
        df, 
        save_path="D:/Data Scienece Assignment 2/outputs/task2_heatmap.png"
    )
    fig2 = analyzer.create_small_multiples(
        df,
        save_path="D:/Data Scienece Assignment 2/outputs/task2_small_multiples.png"
    )
    
    # Save results
    import os
    os.makedirs("D:/Data Scienece Assignment 2/outputs", exist_ok=True)
    
    logger.info("\n=== Task 2 Summary ===")
    logger.info(f"Dominant Pattern: {analysis['pattern_dominant']}")
    logger.info(f"Daily Peak Hour: {analysis['daily_peak_hour']}:00")
    logger.info(f"Monthly Peak Day: Day {analysis['monthly_peak_day']}")
    
    return analyzer, analysis


if __name__ == "__main__":
    run_task2()

