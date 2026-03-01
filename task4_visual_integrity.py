"""
Task 4: The Visual Integrity Audit
Evaluate 3D bar chart proposal based on Lie Factor and Data-Ink Ratio
Implement alternative: Bivariate Mapping or Small Multiples
Justify color scale choice (Sequential vs Rainbow) based on human perception
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from data_processor import BigDataProcessor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VisualIntegrityAuditor:
    """Handles visual integrity analysis and alternative visualizations"""
    
    def __init__(self):
        pass
    
    def evaluate_3d_proposal(self) -> dict:
        """Evaluate 3D bar chart proposal"""
        evaluation = {
            'proposal': '3D Bar Chart: Pollution vs Population Density vs Region',
            'decision': 'REJECT',
            'lie_factor_issues': [
                '3D perspective distortion makes accurate comparison impossible',
                'Occlusion: bars behind others are hidden, violating completeness',
                'Angled viewing creates false depth perception',
                'Cannot accurately judge bar heights due to perspective projection'
            ],
            'data_ink_ratio_issues': [
                'Excessive non-data ink: 3D effects, shadows, depth cues',
                'Low data-ink ratio: most ink used for decoration, not information',
                'Grid lines and axes consume space without adding clarity',
                '3D rendering adds visual clutter without improving understanding'
            ],
            'tufte_principles_violated': [
                'Violates "Show the data" principle - data is obscured',
                'Violates "Maximize data-ink ratio" - too much decoration',
                'Violates "Erase non-data ink" - 3D effects are non-data',
                'Violates "Avoid chartjunk" - 3D is classic chartjunk'
            ]
        }
        
        logger.info("\n=== 3D Bar Chart Proposal Evaluation ===")
        logger.info(f"DECISION: {evaluation['decision']}")
        logger.info("\nLie Factor Issues:")
        for issue in evaluation['lie_factor_issues']:
            logger.info(f"  - {issue}")
        logger.info("\nData-Ink Ratio Issues:")
        for issue in evaluation['data_ink_ratio_issues']:
            logger.info(f"  - {issue}")
        
        return evaluation
    
    def prepare_data_for_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare data for bivariate mapping"""
        logger.info("Preparing data for bivariate mapping...")
        
        # Aggregate by location
        location_data = df.groupby(['location_id', 'zone']).agg({
            'PM25': 'mean',
            'PM10': 'mean',
            'NO2': 'mean',
            'Ozone': 'mean',
            'Temperature': 'mean',
            'Humidity': 'mean'
        }).reset_index()
        
        # Create synthetic population density (in real scenario, this would come from census data)
        np.random.seed(42)
        location_data['population_density'] = np.random.uniform(1000, 10000, len(location_data))
        
        # Higher pollution areas might have different population density patterns
        location_data.loc[location_data['zone'] == 'Industrial', 'population_density'] *= 0.7
        
        # Create pollution index (composite of PM2.5, PM10, NO2)
        location_data['pollution_index'] = (
            location_data['PM25'] * 0.5 +
            location_data['PM10'] * 0.3 +
            location_data['NO2'] * 0.2
        )
        
        return location_data
    
    def create_bivariate_mapping(self, data: pd.DataFrame, save_path: str = None):
        """Create bivariate mapping visualization"""
        logger.info("Creating bivariate mapping visualization...")
        
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Create scatter plot with color and size encoding
        # Color = Pollution Index (sequential scale)
        # Size = Population Density
        
        # Normalize for visualization
        pollution_norm = (data['pollution_index'] - data['pollution_index'].min()) / \
                        (data['pollution_index'].max() - data['pollution_index'].min())
        pop_norm = (data['population_density'] - data['population_density'].min()) / \
                  (data['population_density'].max() - data['population_density'].min())
        
        # Use sequential colormap (not rainbow)
        scatter = ax.scatter(
            data['location_id'],
            data['pollution_index'],
            c=data['pollution_index'],
            s=pop_norm * 500 + 50,  # Size represents population density
            cmap='YlOrRd',  # Sequential: Yellow-Orange-Red
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        
        # Add zone differentiation with marker style
        industrial_mask = data['zone'] == 'Industrial'
        residential_mask = data['zone'] == 'Residential'
        
        # Re-plot with different markers for zones
        ax.scatter(
            data.loc[industrial_mask, 'location_id'],
            data.loc[industrial_mask, 'pollution_index'],
            c=data.loc[industrial_mask, 'pollution_index'],
            s=pop_norm[industrial_mask] * 500 + 50,
            cmap='YlOrRd',
            marker='s',  # Square for Industrial
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5,
            label='Industrial'
        )
        
        ax.scatter(
            data.loc[residential_mask, 'location_id'],
            data.loc[residential_mask, 'pollution_index'],
            c=data.loc[residential_mask, 'pollution_index'],
            s=pop_norm[residential_mask] * 500 + 50,
            cmap='YlOrRd',
            marker='o',  # Circle for Residential
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5,
            label='Residential'
        )
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Pollution Index (µg/m³)', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Station ID', fontsize=12, fontweight='bold')
        ax.set_ylabel('Pollution Index (µg/m³)', fontsize=12, fontweight='bold')
        ax.set_title('Bivariate Mapping: Pollution Index vs Population Density\n(Color = Pollution, Size = Population Density)',
                    fontsize=14, fontweight='bold', pad=20)
        ax.legend(title='Zone Type', fontsize=10, frameon=True, fancybox=False)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Bivariate mapping saved to {save_path}")
        
        return fig
    
    def create_small_multiples(self, data: pd.DataFrame, save_path: str = None):
        """Create small multiples visualization"""
        logger.info("Creating small multiples visualization...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Plot 1: Pollution vs Region (by zone)
        zone_avg = data.groupby('zone')['pollution_index'].mean().reset_index()
        bars1 = axes[0].bar(zone_avg['zone'], zone_avg['pollution_index'], 
                           color=['#d62728', '#2ca02c'], alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[0].set_xlabel('Zone Type', fontsize=11, fontweight='bold')
        axes[0].set_ylabel('Average Pollution Index (µg/m³)', fontsize=11, fontweight='bold')
        axes[0].set_title('Pollution by Zone', fontsize=12, fontweight='bold')
        axes[0].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        axes[0].spines['top'].set_visible(False)
        axes[0].spines['right'].set_visible(False)
        
        # Plot 2: Population Density Distribution
        axes[1].hist(data['population_density'], bins=20, color='steelblue', 
                    alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[1].set_xlabel('Population Density', fontsize=11, fontweight='bold')
        axes[1].set_ylabel('Frequency', fontsize=11, fontweight='bold')
        axes[1].set_title('Population Density Distribution', fontsize=12, fontweight='bold')
        axes[1].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        
        # Plot 3: Pollution vs Population Density Scatter
        scatter = axes[2].scatter(
            data['population_density'],
            data['pollution_index'],
            c=data['pollution_index'],
            s=100,
            cmap='YlOrRd',  # Sequential colormap
            alpha=0.7,
            edgecolors='black',
            linewidth=0.5
        )
        axes[2].set_xlabel('Population Density', fontsize=11, fontweight='bold')
        axes[2].set_ylabel('Pollution Index (µg/m³)', fontsize=11, fontweight='bold')
        axes[2].set_title('Pollution vs Population Density', fontsize=12, fontweight='bold')
        axes[2].grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        axes[2].spines['top'].set_visible(False)
        axes[2].spines['right'].set_visible(False)
        plt.colorbar(scatter, ax=axes[2])
        
        # Plot 4: Pollution by Zone and Population Density (grouped)
        # Create population density bins
        data['pop_density_bin'] = pd.cut(data['population_density'], bins=5, 
                                        labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        grouped = data.groupby(['zone', 'pop_density_bin'], observed=False)['pollution_index'].mean().reset_index()
        
        x = np.arange(len(grouped['pop_density_bin'].unique()))
        width = 0.35
        
        industrial_data = grouped[grouped['zone'] == 'Industrial']
        residential_data = grouped[grouped['zone'] == 'Residential']
        
        axes[3].bar(x - width/2, industrial_data['pollution_index'], width, 
                   label='Industrial', color='#d62728', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[3].bar(x + width/2, residential_data['pollution_index'], width, 
                   label='Residential', color='#2ca02c', alpha=0.7, edgecolor='black', linewidth=0.5)
        
        axes[3].set_xlabel('Population Density Category', fontsize=11, fontweight='bold')
        axes[3].set_ylabel('Average Pollution Index (µg/m³)', fontsize=11, fontweight='bold')
        axes[3].set_title('Pollution by Zone and Population Density', fontsize=12, fontweight='bold')
        axes[3].set_xticks(x)
        axes[3].set_xticklabels(grouped['pop_density_bin'].unique(), rotation=45, ha='right')
        axes[3].legend(fontsize=9)
        axes[3].grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        axes[3].spines['top'].set_visible(False)
        axes[3].spines['right'].set_visible(False)
        
        plt.suptitle('Small Multiples: Pollution, Population Density, and Region Analysis',
                    fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Small multiples saved to {save_path}")
        
        return fig
    
    def justify_color_scale(self) -> str:
        """Justify color scale choice based on human perception"""
        justification = """
        COLOR SCALE JUSTIFICATION: Sequential vs Rainbow
        
        DECISION: Sequential Colormap (YlOrRd - Yellow-Orange-Red)
        
        REASONING BASED ON HUMAN PERCEPTION OF LUMINANCE:
        
        1. LUMINANCE PERCEPTION:
           - Human visual system perceives luminance (brightness) more accurately
             than hue (color)
           - Sequential scales maintain monotonic luminance progression
           - YlOrRd: Yellow (high luminance) → Orange (medium) → Red (low)
           - This creates intuitive "low to high" perception
        
        2. RAINBOW SCALE PROBLEMS:
           - Non-monotonic luminance: Blue appears darker than Green, which appears
             darker than Yellow, breaking the intuitive ordering
           - Creates false boundaries: Perceived "steps" where data is continuous
           - Color-blind accessibility: Rainbow scales are problematic for color-blind
             viewers (8% of population)
           - Perceptual non-linearity: Equal data differences don't map to equal
             perceptual differences
        
        3. SEQUENTIAL SCALE ADVANTAGES:
           - Monotonic luminance: Always increases/decreases consistently
           - Intuitive mapping: Light = low, Dark = high (or vice versa)
           - Color-blind friendly: Works with grayscale conversion
           - Accurate magnitude perception: Can judge relative magnitudes accurately
        
        4. SCIENTIFIC EVIDENCE:
           - Research (Ware, 1988; Borland & Taylor, 2007) shows sequential scales
             outperform rainbow for quantitative data
           - Perceptual uniformity: Equal steps in data create equal perceptual steps
           - Reduces visual artifacts: No false contours or boundaries
        
        5. APPLICATION TO POLLUTION DATA:
           - Pollution levels are ordinal/quantitative: Sequential scale is appropriate
           - Low pollution (yellow) → High pollution (red) is intuitive
           - Enables accurate comparison across stations
           - Maintains data integrity without visual distortion
        
        CONCLUSION: Sequential colormap (YlOrRd) is superior for pollution data
        because it respects human luminance perception, maintains perceptual uniformity,
        and enables accurate quantitative comparison.
        """
        
        logger.info(justification)
        return justification


def run_task4():
    """Execute Task 4 analysis"""
    logger.info("=" * 60)
    logger.info("TASK 4: VISUAL INTEGRITY AUDIT")
    logger.info("=" * 60)
    
    # Load data
    processor = BigDataProcessor()
    df = processor.load_data()
    
    # Initialize auditor
    auditor = VisualIntegrityAuditor()
    
    # Evaluate 3D proposal
    evaluation = auditor.evaluate_3d_proposal()
    
    # Prepare data
    mapping_data = auditor.prepare_data_for_mapping(df)
    
    # Create alternative visualizations
    fig1 = auditor.create_bivariate_mapping(
        mapping_data,
        save_path="D:/Data Scienece Assignment 2/outputs/task4_bivariate_mapping.png"
    )
    fig2 = auditor.create_small_multiples(
        mapping_data,
        save_path="D:/Data Scienece Assignment 2/outputs/task4_small_multiples.png"
    )
    
    # Justify color scale
    justification = auditor.justify_color_scale()
    
    # Save results
    import os
    os.makedirs("D:/Data Scienece Assignment 2/outputs", exist_ok=True)
    
    with open("D:/Data Scienece Assignment 2/outputs/task4_evaluation.txt", "w", encoding='utf-8') as f:
        f.write(f"Proposal: {evaluation['proposal']}\n")
        f.write(f"Decision: {evaluation['decision']}\n\n")
        f.write("Lie Factor Issues:\n")
        for issue in evaluation['lie_factor_issues']:
            f.write(f"  - {issue}\n")
        f.write("\nData-Ink Ratio Issues:\n")
        for issue in evaluation['data_ink_ratio_issues']:
            f.write(f"  - {issue}\n")
    
    with open("D:/Data Scienece Assignment 2/outputs/task4_color_justification.txt", "w", encoding='utf-8') as f:
        f.write(justification)
    
    logger.info("\n=== Task 4 Summary ===")
    logger.info(f"3D Proposal Decision: {evaluation['decision']}")
    logger.info("Alternative Implemented: Bivariate Mapping + Small Multiples")
    logger.info("Color Scale: Sequential (YlOrRd)")
    
    return auditor, evaluation, justification


if __name__ == "__main__":
    run_task4()

