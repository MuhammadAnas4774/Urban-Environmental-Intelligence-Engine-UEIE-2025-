"""
Task 1: The Dimensionality Challenge
Apply PCA to project 6-dimensional environmental data into 2D
Analyze Industrial vs Residential zone clustering
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from data_processor import BigDataProcessor
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DimensionalityReducer:
    """Handles dimensionality reduction for environmental data"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.feature_names = ['PM25', 'PM10', 'NO2', 'Ozone', 'Temperature', 'Humidity']
    
    def prepare_data(self, df: pd.DataFrame) -> tuple:
        """Prepare data for PCA analysis"""
        logger.info("Preparing data for PCA...")
        
        # Aggregate by station (mean values across time)
        station_data = df.groupby(['location_id', 'zone'])[self.feature_names].mean().reset_index()
        
        # Extract features and zones
        X = station_data[self.feature_names].values
        zones = station_data['zone'].values
        station_ids = station_data['location_id'].values
        
        return X, zones, station_ids, station_data
    
    def apply_pca(self, X: np.ndarray) -> tuple:
        """Apply PCA after standardization"""
        logger.info("Standardizing features...")
        X_scaled = self.scaler.fit_transform(X)
        
        logger.info("Applying PCA...")
        X_pca = self.pca.fit_transform(X_scaled)
        
        # Calculate explained variance
        explained_variance = self.pca.explained_variance_ratio_
        logger.info(f"Explained variance - PC1: {explained_variance[0]:.2%}, PC2: {explained_variance[1]:.2%}")
        logger.info(f"Total explained variance: {sum(explained_variance):.2%}")
        
        return X_pca, X_scaled
    
    def get_loadings(self) -> pd.DataFrame:
        """Get PCA loadings for interpretation"""
        loadings = pd.DataFrame(
            self.pca.components_.T,
            columns=['PC1', 'PC2'],
            index=self.feature_names
        )
        return loadings
    
    def visualize_clusters(self, X_pca: np.ndarray, zones: np.ndarray, 
                          station_data: pd.DataFrame, save_path: str = None):
        """Create visualization showing zone clustering"""
        logger.info("Creating cluster visualization...")
        
        # Set style - no graphical ducks
        plt.style.use('default')
        sns.set_style("whitegrid")
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot by zone
        colors = {'Industrial': '#d62728', 'Residential': '#2ca02c'}
        
        for zone in ['Industrial', 'Residential']:
            mask = zones == zone
            ax.scatter(
                X_pca[mask, 0], X_pca[mask, 1],
                c=colors[zone],
                label=zone,
                alpha=0.6,
                s=100,
                edgecolors='black',
                linewidth=0.5
            )
        
        # Add labels
        explained_var = self.pca.explained_variance_ratio_
        ax.set_xlabel(
            f'Principal Component 1 ({explained_var[0]:.1%} variance)',
            fontsize=12,
            fontweight='bold'
        )
        ax.set_ylabel(
            f'Principal Component 2 ({explained_var[1]:.1%} variance)',
            fontsize=12,
            fontweight='bold'
        )
        ax.set_title(
            'Dimensionality Reduction: Industrial vs Residential Zone Clustering',
            fontsize=14,
            fontweight='bold',
            pad=20
        )
        ax.legend(title='Zone Type', fontsize=10, frameon=True, fancybox=False)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualization saved to {save_path}")
        
        return fig
    
    def visualize_loadings(self, loadings: pd.DataFrame, save_path: str = None):
        """Visualize PCA loadings"""
        logger.info("Creating loadings visualization...")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(loadings.index))
        width = 0.35
        
        ax.bar(x - width/2, loadings['PC1'], width, label='PC1', alpha=0.8, color='#1f77b4')
        ax.bar(x + width/2, loadings['PC2'], width, label='PC2', alpha=0.8, color='#ff7f0e')
        
        ax.set_xlabel('Environmental Variables', fontsize=12, fontweight='bold')
        ax.set_ylabel('Loading Coefficient', fontsize=12, fontweight='bold')
        ax.set_title('PCA Loadings: Contribution of Variables to Principal Components', 
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(loadings.index, rotation=45, ha='right')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y', linestyle='--', linewidth=0.5)
        ax.axhline(y=0, color='black', linewidth=0.8)
        
        # Remove top and right spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Loadings visualization saved to {save_path}")
        
        return fig
    
    def analyze_loadings(self, loadings: pd.DataFrame) -> dict:
        """Analyze and interpret loadings"""
        analysis = {
            'PC1_dominant': loadings['PC1'].abs().idxmax(),
            'PC2_dominant': loadings['PC2'].abs().idxmax(),
            'PC1_contributors': loadings['PC1'].abs().sort_values(ascending=False).to_dict(),
            'PC2_contributors': loadings['PC2'].abs().sort_values(ascending=False).to_dict(),
        }
        
        logger.info("\n=== PCA Loadings Analysis ===")
        logger.info(f"PC1 is primarily driven by: {analysis['PC1_dominant']}")
        logger.info(f"PC2 is primarily driven by: {analysis['PC2_dominant']}")
        logger.info("\nPC1 Contributors (sorted by magnitude):")
        for var, val in analysis['PC1_contributors'].items():
            logger.info(f"  {var}: {val:.3f}")
        logger.info("\nPC2 Contributors (sorted by magnitude):")
        for var, val in analysis['PC2_contributors'].items():
            logger.info(f"  {var}: {val:.3f}")
        
        return analysis


def run_task1():
    """Execute Task 1 analysis"""
    logger.info("=" * 60)
    logger.info("TASK 1: DIMENSIONALITY CHALLENGE")
    logger.info("=" * 60)
    
    # Load data
    processor = BigDataProcessor()
    df = processor.load_data()
    
    # Initialize reducer
    reducer = DimensionalityReducer()
    
    # Prepare data
    X, zones, station_ids, station_data = reducer.prepare_data(df)
    
    # Apply PCA
    X_pca, X_scaled = reducer.apply_pca(X)
    
    # Get loadings
    loadings = reducer.get_loadings()
    
    # Analyze loadings
    analysis = reducer.analyze_loadings(loadings)
    
    # Visualize
    fig1 = reducer.visualize_clusters(X_pca, zones, station_data, 
                                     save_path="D:/Data Scienece Assignment 2/outputs/task1_clusters.png")
    fig2 = reducer.visualize_loadings(loadings, 
                                     save_path="D:/Data Scienece Assignment 2/outputs/task1_loadings.png")
    
    # Save results
    import os
    os.makedirs("D:/Data Scienece Assignment 2/outputs", exist_ok=True)
    
    loadings.to_csv("D:/Data Scienece Assignment 2/outputs/task1_loadings.csv")
    
    # Create summary
    summary = {
        'explained_variance_pc1': reducer.pca.explained_variance_ratio_[0],
        'explained_variance_pc2': reducer.pca.explained_variance_ratio_[1],
        'total_explained_variance': sum(reducer.pca.explained_variance_ratio_),
        'pc1_dominant_variable': analysis['PC1_dominant'],
        'pc2_dominant_variable': analysis['PC2_dominant'],
    }
    
    logger.info("\n=== Task 1 Summary ===")
    logger.info(f"Total Explained Variance: {summary['total_explained_variance']:.2%}")
    logger.info(f"PC1 Dominant Variable: {summary['pc1_dominant_variable']}")
    logger.info(f"PC2 Dominant Variable: {summary['pc2_dominant_variable']}")
    
    return reducer, X_pca, zones, loadings, analysis


if __name__ == "__main__":
    run_task1()

