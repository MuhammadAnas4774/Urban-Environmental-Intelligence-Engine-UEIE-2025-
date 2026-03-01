"""
Task 3: Distribution Modeling & Tail Integrity
Produce two distribution plots for industrial zone:
1. Optimized to reveal peaks
2. Optimized to reveal tails
Determine 99th percentile and justify which plot is more "honest"
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from data_processor import BigDataProcessor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DistributionAnalyzer:
    """Handles distribution analysis for extreme hazard events"""
    
    def __init__(self):
        self.extreme_threshold = 200  # PM2.5 extreme hazard threshold
    
    def get_industrial_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Get PM2.5 data for industrial zones"""
        industrial = df[df['zone'] == 'Industrial'].copy()
        return industrial[['location_id', 'datetime', 'PM25', 'zone']].dropna()
    
    def create_peak_optimized_plot(self, data: pd.DataFrame, save_path: str = None):
        """Create histogram optimized to reveal peaks"""
        logger.info("Creating peak-optimized distribution plot...")
        
        pm25_values = data['PM25'].values
        
        # Use optimal binning for peak detection (Sturges' rule with fine-tuning)
        n_bins = int(np.ceil(np.log2(len(pm25_values)) + 1)) * 2  # Finer bins for peaks
        bin_range = (pm25_values.min(), min(pm25_values.max(), 300))  # Focus on main distribution
        
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Create histogram
        counts, bins, patches = ax.hist(
            pm25_values,
            bins=n_bins,
            range=bin_range,
            edgecolor='black',
            linewidth=0.5,
            alpha=0.7,
            color='steelblue'
        )
        
        # Color extreme values differently
        for i, (count, bin_edge) in enumerate(zip(counts, bins[:-1])):
            if bin_edge >= self.extreme_threshold:
                patches[i].set_facecolor('darkred')
                patches[i].set_alpha(0.8)
        
        # Add threshold line
        ax.axvline(self.extreme_threshold, color='red', linestyle='--', 
                  linewidth=2, label=f'Extreme Hazard Threshold ({self.extreme_threshold} µg/m³)')
        
        # Add mean and median lines
        mean_val = pm25_values.mean()
        median_val = np.median(pm25_values)
        ax.axvline(mean_val, color='green', linestyle='-', linewidth=1.5, 
                  label=f'Mean ({mean_val:.1f} µg/m³)')
        ax.axvline(median_val, color='orange', linestyle='-', linewidth=1.5, 
                  label=f'Median ({median_val:.1f} µg/m³)')
        
        ax.set_xlabel('PM2.5 Concentration (µg/m³)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Distribution Plot: Optimized for Peak Detection\n(Reveals Modal Values and Central Tendency)',
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=10, frameon=True, fancybox=False)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Peak-optimized plot saved to {save_path}")
        
        return fig
    
    def create_tail_optimized_plot(self, data: pd.DataFrame, save_path: str = None):
        """Create plot optimized to reveal tails (log scale or quantile-based)"""
        logger.info("Creating tail-optimized distribution plot...")
        
        pm25_values = data['PM25'].values
        
        # Use log scale for y-axis to reveal tail behavior
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Create histogram with more bins focused on tail
        # Use quantile-based binning to ensure tail visibility
        n_bins = 100  # More bins for tail resolution
        bin_range = (pm25_values.min(), pm25_values.max())
        
        counts, bins, patches = ax.hist(
            pm25_values,
            bins=n_bins,
            range=bin_range,
            edgecolor='black',
            linewidth=0.3,
            alpha=0.7,
            color='steelblue'
        )
        
        # Color extreme values
        for i, (count, bin_edge) in enumerate(zip(counts, bins[:-1])):
            if bin_edge >= self.extreme_threshold:
                patches[i].set_facecolor('darkred')
                patches[i].set_alpha(0.9)
        
        # Set log scale on y-axis to reveal tail
        ax.set_yscale('log')
        
        # Add threshold line
        ax.axvline(self.extreme_threshold, color='red', linestyle='--', 
                  linewidth=2, label=f'Extreme Hazard Threshold ({self.extreme_threshold} µg/m³)')
        
        # Add 99th percentile line
        p99 = np.percentile(pm25_values, 99)
        ax.axvline(p99, color='purple', linestyle='--', linewidth=2, 
                  label=f'99th Percentile ({p99:.1f} µg/m³)')
        
        # Add mean and median
        mean_val = pm25_values.mean()
        median_val = np.median(pm25_values)
        ax.axvline(mean_val, color='green', linestyle='-', linewidth=1.5, 
                  label=f'Mean ({mean_val:.1f} µg/m³)', alpha=0.7)
        ax.axvline(median_val, color='orange', linestyle='-', linewidth=1.5, 
                  label=f'Median ({median_val:.1f} µg/m³)', alpha=0.7)
        
        ax.set_xlabel('PM2.5 Concentration (µg/m³)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Frequency (Log Scale)', fontsize=12, fontweight='bold')
        ax.set_title('Distribution Plot: Optimized for Tail Detection\n(Log Scale Reveals Rare Extreme Events)',
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(fontsize=10, frameon=True, fancybox=False)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Tail-optimized plot saved to {save_path}")
        
        return fig
    
    def create_comparison_plot(self, data: pd.DataFrame, save_path: str = None):
        """Create side-by-side comparison of both plots"""
        logger.info("Creating comparison plot...")
        
        pm25_values = data['PM25'].values
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Peak-optimized (left)
        n_bins_peak = int(np.ceil(np.log2(len(pm25_values)) + 1)) * 2
        bin_range_peak = (pm25_values.min(), min(pm25_values.max(), 300))
        
        counts1, bins1, patches1 = axes[0].hist(
            pm25_values,
            bins=n_bins_peak,
            range=bin_range_peak,
            edgecolor='black',
            linewidth=0.5,
            alpha=0.7,
            color='steelblue'
        )
        
        for i, (count, bin_edge) in enumerate(zip(counts1, bins1[:-1])):
            if bin_edge >= self.extreme_threshold:
                patches1[i].set_facecolor('darkred')
        
        p99 = np.percentile(pm25_values, 99)
        axes[0].axvline(self.extreme_threshold, color='red', linestyle='--', linewidth=2)
        axes[0].axvline(p99, color='purple', linestyle='--', linewidth=2, 
                       label=f'99th Percentile ({p99:.1f})')
        axes[0].set_xlabel('PM2.5 (µg/m³)', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[0].set_title('Peak-Optimized\n(Reveals Central Distribution)', 
                         fontsize=12, fontweight='bold')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
        
        # Tail-optimized (right)
        n_bins_tail = 100
        bin_range_tail = (pm25_values.min(), pm25_values.max())
        
        counts2, bins2, patches2 = axes[1].hist(
            pm25_values,
            bins=n_bins_tail,
            range=bin_range_tail,
            edgecolor='black',
            linewidth=0.3,
            alpha=0.7,
            color='steelblue'
        )
        
        for i, (count, bin_edge) in enumerate(zip(counts2, bins2[:-1])):
            if bin_edge >= self.extreme_threshold:
                patches2[i].set_facecolor('darkred')
        
        axes[1].set_yscale('log')
        axes[1].axvline(self.extreme_threshold, color='red', linestyle='--', linewidth=2)
        axes[1].axvline(p99, color='purple', linestyle='--', linewidth=2, 
                       label=f'99th Percentile ({p99:.1f})')
        axes[1].set_xlabel('PM2.5 (µg/m³)', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Frequency (Log Scale)', fontsize=11, fontweight='bold')
        axes[1].set_title('Tail-Optimized\n(Reveals Extreme Events)', 
                         fontsize=12, fontweight='bold')
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        
        plt.suptitle('Distribution Comparison: Peak vs Tail Optimization', 
                     fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Comparison plot saved to {save_path}")
        
        return fig
    
    def calculate_percentiles(self, data: pd.DataFrame) -> dict:
        """Calculate percentiles including 99th"""
        pm25_values = data['PM25'].values
        
        percentiles = {
            'p50': np.percentile(pm25_values, 50),
            'p75': np.percentile(pm25_values, 75),
            'p90': np.percentile(pm25_values, 90),
            'p95': np.percentile(pm25_values, 95),
            'p99': np.percentile(pm25_values, 99),
            'p99.9': np.percentile(pm25_values, 99.9),
            'max': pm25_values.max(),
            'mean': pm25_values.mean(),
            'std': pm25_values.std(),
            'extreme_count': np.sum(pm25_values > self.extreme_threshold),
            'extreme_percentage': np.sum(pm25_values > self.extreme_threshold) / len(pm25_values) * 100
        }
        
        logger.info("\n=== Percentile Analysis ===")
        logger.info(f"50th Percentile (Median): {percentiles['p50']:.2f} µg/m³")
        logger.info(f"75th Percentile: {percentiles['p75']:.2f} µg/m³")
        logger.info(f"90th Percentile: {percentiles['p90']:.2f} µg/m³")
        logger.info(f"95th Percentile: {percentiles['p95']:.2f} µg/m³")
        logger.info(f"99th Percentile: {percentiles['p99']:.2f} µg/m³")
        logger.info(f"99.9th Percentile: {percentiles['p99.9']:.2f} µg/m³")
        logger.info(f"Maximum: {percentiles['max']:.2f} µg/m³")
        logger.info(f"Extreme Hazard Events (>200): {percentiles['extreme_count']} ({percentiles['extreme_percentage']:.3f}%)")
        
        return percentiles
    
    def justify_honesty(self, percentiles: dict) -> str:
        """Provide technical justification for which plot is more honest"""
        justification = """
        TECHNICAL JUSTIFICATION: Which Plot is More "Honest"?
        
        The Tail-Optimized Plot (Log Scale) is more honest for rare extreme events because:
        
        1. VISUAL ACCURACY: The log scale prevents visual compression of rare events.
           In linear scale, extreme values (>200 µg/m³) appear as tiny bars that are
           easily overlooked, creating a false sense of safety.
        
        2. PROPORTIONAL REPRESENTATION: Log scale maintains proportional visibility
           across all frequency ranges. A value occurring 1000x less frequently is
           visually represented as proportionally smaller, not invisible.
        
        3. TAIL INTEGRITY: The long tail of the distribution is preserved and visible.
           Traditional histograms with linear scales can hide the "long tail" entirely
           if bin sizes are chosen to optimize for central tendency.
        
        4. RISK COMMUNICATION: For extreme hazard events (PM2.5 > 200 µg/m³), even
           rare occurrences are critical. The tail-optimized plot ensures these events
           are not hidden, which is essential for public health decision-making.
        
        5. STATISTICAL HONESTY: The 99th percentile ({:.2f} µg/m³) is clearly visible
           in the tail-optimized plot, while it may be obscured or appear as an outlier
           in the peak-optimized plot.
        
        CONCLUSION: For rare extreme events, the tail-optimized plot provides a more
        honest representation because it does not hide critical information through
        visual compression.
        """.format(percentiles['p99'])
        
        logger.info(justification)
        return justification


def run_task3():
    """Execute Task 3 analysis"""
    logger.info("=" * 60)
    logger.info("TASK 3: DISTRIBUTION MODELING & TAIL INTEGRITY")
    logger.info("=" * 60)
    
    # Load data
    processor = BigDataProcessor()
    df = processor.load_data()
    
    # Initialize analyzer
    analyzer = DistributionAnalyzer()
    
    # Get industrial zone data
    industrial_data = analyzer.get_industrial_data(df)
    logger.info(f"Industrial zone data points: {len(industrial_data)}")
    
    # Calculate percentiles
    percentiles = analyzer.calculate_percentiles(industrial_data)
    
    # Create visualizations
    fig1 = analyzer.create_peak_optimized_plot(
        industrial_data,
        save_path="D:/Data Scienece Assignment 2/outputs/task3_peak_optimized.png"
    )
    fig2 = analyzer.create_tail_optimized_plot(
        industrial_data,
        save_path="D:/Data Scienece Assignment 2/outputs/task3_tail_optimized.png"
    )
    fig3 = analyzer.create_comparison_plot(
        industrial_data,
        save_path="D:/Data Scienece Assignment 2/outputs/task3_comparison.png"
    )
    
    # Justify honesty
    justification = analyzer.justify_honesty(percentiles)
    
    # Save results
    import os
    os.makedirs("D:/Data Scienece Assignment 2/outputs", exist_ok=True)
    
    pd.Series(percentiles).to_csv("D:/Data Scienece Assignment 2/outputs/task3_percentiles.csv")
    
    with open("D:/Data Scienece Assignment 2/outputs/task3_justification.txt", "w", encoding='utf-8') as f:
        f.write(justification)
    
    logger.info("\n=== Task 3 Summary ===")
    logger.info(f"99th Percentile: {percentiles['p99']:.2f} µg/m³")
    logger.info(f"Extreme Hazard Events: {percentiles['extreme_count']} ({percentiles['extreme_percentage']:.3f}%)")
    
    return analyzer, percentiles, justification


if __name__ == "__main__":
    run_task3()

