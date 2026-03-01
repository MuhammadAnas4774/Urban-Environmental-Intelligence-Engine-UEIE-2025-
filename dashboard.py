"""
Interactive Streamlit Dashboard for Urban Environmental Intelligence Challenge
Uses Plotly for interactive visualizations with enhanced styling and data validation
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import sys

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

from data_processor import BigDataProcessor
from task1_dimensionality import DimensionalityReducer
from task2_temporal import TemporalAnalyzer
from task3_distribution import DistributionAnalyzer
from task4_visual_integrity import VisualIntegrityAuditor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Urban Environmental Intelligence Dashboard",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Custom CSS with modern color palette
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stPlotlyChart {
        background-color: white;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    h1 {
        color: #1f77b4;
        font-weight: 700;
    }
    h2 {
        color: #2c3e50;
        font-weight: 600;
    }
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 5px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    </style>
    """, unsafe_allow_html=True)

# Modern color palette
COLORS = {
    'primary': '#667eea',
    'secondary': '#764ba2',
    'industrial': '#e74c3c',
    'residential': '#27ae60',
    'success': '#2ecc71',
    'warning': '#f39c12',
    'danger': '#e74c3c',
    'info': '#3498db',
    'dark': '#2c3e50',
    'light': '#ecf0f1',
    'gradient_start': '#667eea',
    'gradient_end': '#764ba2'
}

# Plotly template
PLOTLY_TEMPLATE = {
    'layout': {
        'font': {'family': 'Arial, sans-serif', 'size': 12, 'color': '#2c3e50'},
        'title': {'font': {'size': 18, 'color': '#2c3e50', 'family': 'Arial, sans-serif'}},
        'plot_bgcolor': 'rgba(0,0,0,0)',
        'paper_bgcolor': 'white',
        'xaxis': {'gridcolor': '#e0e0e0', 'linecolor': '#b0b0b0'},
        'yaxis': {'gridcolor': '#e0e0e0', 'linecolor': '#b0b0b0'},
    }
}

@st.cache_data
def load_data():
    """Load processed data"""
    processor = BigDataProcessor()
    return processor.load_data()

def validate_data(df: pd.DataFrame) -> dict:
    """Validate data integrity before visualization"""
    validation = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'stats': {}
    }
    
    # Check required columns
    required_cols = ['datetime', 'location_id', 'zone', 'PM25', 'PM10', 'NO2', 'Ozone', 'Temperature', 'Humidity']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        validation['valid'] = False
        validation['errors'].append(f"Missing required columns: {missing_cols}")
    
    # Check data types
    if 'datetime' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['datetime']):
        validation['warnings'].append("Datetime column is not in datetime format")
    
    # Check for null values
    numeric_cols = ['PM25', 'PM10', 'NO2', 'Ozone', 'Temperature', 'Humidity']
    for col in numeric_cols:
        if col in df.columns:
            null_count = df[col].isnull().sum()
            null_pct = (null_count / len(df)) * 100
            if null_pct > 10:
                validation['warnings'].append(f"{col} has {null_pct:.1f}% null values")
    
    # Check for unrealistic values
    if 'PM25' in df.columns:
        negative = (df['PM25'] < 0).sum()
        extreme = (df['PM25'] > 1000).sum()
        if negative > 0:
            validation['warnings'].append(f"PM25 has {negative} negative values")
        if extreme > 0:
            validation['warnings'].append(f"PM25 has {extreme} extreme values (>1000)")
    
    # Check zone distribution
    if 'zone' in df.columns:
        zone_counts = df['zone'].value_counts()
        validation['stats']['zones'] = zone_counts.to_dict()
    
    # Check date range
    if 'datetime' in df.columns:
        validation['stats']['date_range'] = {
            'min': str(df['datetime'].min()),
            'max': str(df['datetime'].max()),
            'span_days': (df['datetime'].max() - df['datetime'].min()).days
        }
    
    # Check station count
    if 'location_id' in df.columns:
        validation['stats']['stations'] = df['location_id'].nunique()
        validation['stats']['total_records'] = len(df)
    
    return validation

def create_pca_cluster_plotly(X_pca, zones, station_data, explained_var):
    """Create interactive PCA cluster plot with enhanced styling"""
    fig = go.Figure()
    
    colors = {'Industrial': COLORS['industrial'], 'Residential': COLORS['residential']}
    
    for zone in ['Industrial', 'Residential']:
        mask = zones == zone
        fig.add_trace(go.Scatter(
            x=X_pca[mask, 0],
            y=X_pca[mask, 1],
            mode='markers',
            name=zone,
            marker=dict(
                size=12,
                color=colors[zone],
                line=dict(width=2, color='white'),
                opacity=0.8,
                symbol='circle'
            ),
            text=[f"Station {sid}<br>Zone: {zone}<br>PC1: {x:.3f}<br>PC2: {y:.3f}" 
                  for sid, x, y in zip(station_data[mask]['location_id'], 
                                       X_pca[mask, 0], X_pca[mask, 1])],
            hovertemplate='<b>%{text}</b><extra></extra>'
        ))
    
    fig.update_layout(
        title={
            'text': 'Dimensionality Reduction: Industrial vs Residential Zone Clustering',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
        },
        xaxis_title=f'Principal Component 1 ({explained_var[0]:.1%} variance)',
        yaxis_title=f'Principal Component 2 ({explained_var[1]:.1%} variance)',
        hovermode='closest',
        width=1100,
        height=650,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=True,
        legend=dict(
            title=dict(text='Zone Type', font=dict(size=14, color=COLORS['dark'])),
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor=COLORS['dark'],
            borderwidth=1
        ),
        template='plotly_white'
    )
    
    fig.update_xaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0', 
        zeroline=False,
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0', 
        zeroline=False,
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    
    return fig

def create_loadings_plotly(loadings):
    """Create interactive PCA loadings plot with enhanced styling"""
    fig = go.Figure()
    
    x = list(loadings.index)
    
    fig.add_trace(go.Bar(
        x=x,
        y=loadings['PC1'],
        name='PC1',
        marker_color=COLORS['primary'],
        opacity=0.85,
        marker_line=dict(color='white', width=1.5)
    ))
    
    fig.add_trace(go.Bar(
        x=x,
        y=loadings['PC2'],
        name='PC2',
        marker_color=COLORS['secondary'],
        opacity=0.85,
        marker_line=dict(color='white', width=1.5)
    ))
    
    fig.update_layout(
        title={
            'text': 'PCA Loadings: Contribution of Variables to Principal Components',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
        },
        xaxis_title='Environmental Variables',
        yaxis_title='Loading Coefficient',
        barmode='group',
        width=1000,
        height=550,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=True,
        hovermode='x unified',
        legend=dict(
            x=0.7,
            y=0.95,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor=COLORS['dark'],
            borderwidth=1
        ),
        template='plotly_white'
    )
    
    fig.update_xaxes(
        showgrid=False,
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0', 
        zeroline=True, 
        zerolinecolor='#b0b0b0',
        zerolinewidth=2,
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    
    return fig

def create_temporal_heatmap_plotly(df, threshold=35):
    """Create interactive temporal heatmap with enhanced styling"""
    df_copy = df.copy()
    df_copy['datetime_hour'] = df_copy['datetime'].dt.floor('h')
    df_copy['violation'] = df_copy['PM25'] > threshold
    
    # Daily pattern
    df_copy['hour'] = df_copy['datetime_hour'].dt.hour
    daily_pattern = df_copy.groupby(['location_id', 'hour'])['violation'].sum().reset_index()
    daily_pivot = daily_pattern.pivot_table(
        index='location_id',
        columns='hour',
        values='violation',
        fill_value=0
    )
    
    fig = go.Figure(data=go.Heatmap(
        z=daily_pivot.values,
        x=list(range(24)),
        y=daily_pivot.index,
        colorscale=[[0, '#fff5eb'], [0.5, '#fd8d3c'], [1, '#bd0026']],
        colorbar=dict(
            title=dict(text="Violations", font=dict(size=14, color=COLORS['dark'])),
            tickfont=dict(size=12, color=COLORS['dark'])
        ),
        hovertemplate='<b>Station:</b> %{y}<br><b>Hour:</b> %{x}:00<br><b>Violations:</b> %{z}<extra></extra>',
        showscale=True
    ))
    
    fig.update_layout(
        title={
            'text': 'Daily Pattern: PM2.5 Violations Across Stations (24-hour Traffic Cycles)',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
        },
        xaxis_title='Hour of Day',
        yaxis_title='Station ID',
        width=1300,
        height=850,
        plot_bgcolor='white',
        paper_bgcolor='white',
        template='plotly_white'
    )
    
    fig.update_xaxes(
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=11, color=COLORS['dark'])
    )
    fig.update_yaxes(
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=10, color=COLORS['dark'])
    )
    
    return fig

def create_temporal_line_plotly(df, threshold=35):
    """Create interactive temporal line plots with enhanced styling"""
    df_copy = df.copy()
    df_copy['datetime_hour'] = df_copy['datetime'].dt.floor('h')
    df_copy['violation'] = df_copy['PM25'] > threshold
    
    # Daily pattern
    df_copy['hour'] = df_copy['datetime_hour'].dt.hour
    hourly_violations = df_copy.groupby(['datetime_hour', 'zone'])['violation'].sum().reset_index()
    hourly_violations.columns = ['datetime', 'zone', 'violation_count']
    hourly_violations['hour'] = hourly_violations['datetime'].dt.hour
    daily_pattern = hourly_violations.groupby(['hour', 'zone'])['violation_count'].mean().reset_index()
    
    # Monthly pattern
    hourly_violations['day_of_year'] = hourly_violations['datetime'].dt.dayofyear
    monthly_pattern = hourly_violations.groupby(['day_of_year', 'zone'])['violation_count'].mean().reset_index()
    
    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=(
            'Daily Pattern: Average Violations by Hour of Day (24-hour Traffic Cycles)',
            'Monthly Pattern: Average Violations by Day of Year (30-day Seasonal Shifts)'
        ),
        vertical_spacing=0.15
    )
    
    zone_colors = {'Industrial': COLORS['industrial'], 'Residential': COLORS['residential']}
    
    for zone in ['Industrial', 'Residential']:
        zone_data_daily = daily_pattern[daily_pattern['zone'] == zone]
        fig.add_trace(
            go.Scatter(
                x=zone_data_daily['hour'],
                y=zone_data_daily['violation_count'],
                mode='lines+markers',
                name=f'{zone}',
                line=dict(width=3, color=zone_colors[zone]),
                marker=dict(size=6, color=zone_colors[zone]),
                fill='tonexty' if zone == 'Residential' else None,
                fillcolor='rgba(39, 174, 96, 0.1)' if zone == 'Residential' else None
            ),
            row=1, col=1
        )
        
        zone_data_monthly = monthly_pattern[monthly_pattern['zone'] == zone]
        fig.add_trace(
            go.Scatter(
                x=zone_data_monthly['day_of_year'],
                y=zone_data_monthly['violation_count'],
                mode='lines',
                name=f'{zone}',
                line=dict(width=3, color=zone_colors[zone]),
                opacity=0.85,
                showlegend=False
            ),
            row=2, col=1
        )
    
    fig.update_xaxes(
        title_text="Hour of Day", 
        row=1, col=1, 
        showgrid=True, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_xaxes(
        title_text="Day of Year", 
        row=2, col=1, 
        showgrid=True, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        title_text="Average Violations", 
        row=1, col=1, 
        showgrid=True, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        title_text="Average Violations", 
        row=2, col=1, 
        showgrid=True, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    
    fig.update_layout(
        height=850,
        width=1300,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor='rgba(255,255,255,0.8)'),
        hovermode='x unified',
        template='plotly_white',
        title_font=dict(size=18, color=COLORS['dark'])
    )
    
    return fig

def create_distribution_plotly(data, plot_type='peak'):
    """Create interactive distribution plot with enhanced styling"""
    pm25_values = data['PM25'].values
    
    if plot_type == 'peak':
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=pm25_values,
            nbinsx=50,
            marker_color=COLORS['primary'],
            opacity=0.75,
            name='PM2.5 Distribution',
            marker_line=dict(color='white', width=1),
            hovertemplate='<b>PM2.5:</b> %{x:.2f} µg/m³<br><b>Frequency:</b> %{y}<extra></extra>'
        ))
        
        # Add threshold and percentile lines
        p99 = np.percentile(pm25_values, 99)
        mean_val = pm25_values.mean()
        median_val = np.median(pm25_values)
        
        fig.add_vline(
            x=200, 
            line_dash="dash", 
            line_color=COLORS['danger'],
            line_width=2,
            annotation_text="Extreme Hazard (200 µg/m³)",
            annotation_position="top",
            annotation_font=dict(size=12, color=COLORS['danger'])
        )
        
        fig.add_vline(
            x=mean_val, 
            line_dash="dot", 
            line_color=COLORS['success'],
            line_width=2,
            annotation_text=f"Mean ({mean_val:.1f})",
            annotation_position="bottom",
            annotation_font=dict(size=11, color=COLORS['success'])
        )
        
        fig.add_vline(
            x=median_val, 
            line_dash="dot", 
            line_color=COLORS['warning'],
            line_width=2,
            annotation_text=f"Median ({median_val:.1f})",
            annotation_position="bottom",
            annotation_font=dict(size=11, color=COLORS['warning'])
        )
        
        fig.add_vline(
            x=p99, 
            line_dash="dash", 
            line_color=COLORS['secondary'],
            line_width=2,
            annotation_text=f"99th Percentile ({p99:.1f})",
            annotation_position="top",
            annotation_font=dict(size=11, color=COLORS['secondary'])
        )
        
        fig.update_layout(
            title={
                'text': 'Distribution Plot: Optimized for Peak Detection<br>(Reveals Modal Values and Central Tendency)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
            },
            xaxis_title='PM2.5 Concentration (µg/m³)',
            yaxis_title='Frequency',
            width=1100,
            height=650,
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False,
            template='plotly_white'
        )
        
    else:  # tail-optimized
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=pm25_values,
            nbinsx=100,
            marker_color=COLORS['secondary'],
            opacity=0.75,
            name='PM2.5 Distribution',
            marker_line=dict(color='white', width=0.5),
            hovertemplate='<b>PM2.5:</b> %{x:.2f} µg/m³<br><b>Frequency:</b> %{y}<extra></extra>'
        ))
        
        # Add threshold and percentile lines
        p99 = np.percentile(pm25_values, 99)
        mean_val = pm25_values.mean()
        median_val = np.median(pm25_values)
        
        fig.add_vline(
            x=200, 
            line_dash="dash", 
            line_color=COLORS['danger'],
            line_width=2,
            annotation_text="Extreme Hazard (200 µg/m³)",
            annotation_position="top",
            annotation_font=dict(size=12, color=COLORS['danger'])
        )
        
        fig.add_vline(
            x=p99, 
            line_dash="dash", 
            line_color=COLORS['secondary'],
            line_width=2,
            annotation_text=f"99th Percentile ({p99:.1f})",
            annotation_position="top",
            annotation_font=dict(size=12, color=COLORS['secondary'])
        )
        
        fig.update_layout(
            title={
                'text': 'Distribution Plot: Optimized for Tail Detection<br>(Log Scale Reveals Rare Extreme Events)',
                'x': 0.5,
                'xanchor': 'center',
                'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
            },
            xaxis_title='PM2.5 Concentration (µg/m³)',
            yaxis_title='Frequency (Log Scale)',
            yaxis_type='log',
            width=1100,
            height=650,
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False,
            template='plotly_white'
        )
    
    fig.update_xaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    
    return fig

def create_bivariate_mapping_plotly(data):
    """Create interactive bivariate mapping with enhanced styling"""
    fig = go.Figure()
    
    # Normalize population density for size
    pop_norm = (data['population_density'] - data['population_density'].min()) / \
              (data['population_density'].max() - data['population_density'].min())
    
    zone_colors = {'Industrial': COLORS['industrial'], 'Residential': COLORS['residential']}
    
    for zone in ['Industrial', 'Residential']:
        zone_data = data[data['zone'] == zone]
        zone_pop_norm = pop_norm[data['zone'] == zone]
        
        fig.add_trace(go.Scatter(
            x=zone_data['location_id'],
            y=zone_data['pollution_index'],
            mode='markers',
            name=zone,
            marker=dict(
                size=zone_pop_norm * 35 + 15,
                color=zone_data['pollution_index'],
                colorscale=[[0, '#fff5eb'], [0.5, '#fd8d3c'], [1, '#bd0026']],
                showscale=True,
                colorbar=dict(
                    title=dict(text="Pollution Index", font=dict(size=14, color=COLORS['dark'])),
                    tickfont=dict(size=12, color=COLORS['dark'])
                ),
                line=dict(width=2, color='white'),
                opacity=0.8
            ),
            text=[f"<b>Station {sid}</b><br>Zone: {zone}<br>Pollution: {p:.2f} µg/m³<br>Pop Density: {pop:.0f}" 
                  for sid, p, pop in zip(zone_data['location_id'], 
                                        zone_data['pollution_index'],
                                        zone_data['population_density'])],
            hovertemplate='%{text}<extra></extra>'
        ))
    
    fig.update_layout(
        title={
            'text': 'Bivariate Mapping: Pollution Index vs Population Density<br>(Color = Pollution, Size = Population Density)',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
        },
        xaxis_title='Station ID',
        yaxis_title='Pollution Index (µg/m³)',
        width=1300,
        height=750,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=True,
        hovermode='closest',
        legend=dict(
            x=0.02,
            y=0.98,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor=COLORS['dark'],
            borderwidth=1
        ),
        template='plotly_white'
    )
    
    fig.update_xaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    fig.update_yaxes(
        showgrid=True, 
        gridwidth=1, 
        gridcolor='#e0e0e0',
        title_font=dict(size=14, color=COLORS['dark']),
        tickfont=dict(size=12, color=COLORS['dark'])
    )
    
    return fig

def create_small_multiples_plotly(data):
    """Create interactive small multiples with enhanced styling"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            'Pollution by Zone',
            'Population Density Distribution',
            'Pollution vs Population Density',
            'Pollution by Zone and Population Density'
        ),
        specs=[[{"type": "bar"}, {"type": "histogram"}],
               [{"type": "scatter"}, {"type": "bar"}]]
    )
    
    # Plot 1: Pollution by Zone
    zone_avg = data.groupby('zone')['pollution_index'].mean().reset_index()
    colors_bar = [COLORS['industrial'] if z == 'Industrial' else COLORS['residential'] 
                  for z in zone_avg['zone']]
    fig.add_trace(
        go.Bar(
            x=zone_avg['zone'],
            y=zone_avg['pollution_index'],
            marker_color=colors_bar,
            marker_line=dict(color='white', width=2),
            name='Pollution',
            showlegend=False,
            hovertemplate='<b>Zone:</b> %{x}<br><b>Pollution:</b> %{y:.2f} µg/m³<extra></extra>'
        ),
        row=1, col=1
    )
    
    # Plot 2: Population Density Distribution
    fig.add_trace(
        go.Histogram(
            x=data['population_density'],
            nbinsx=20,
            marker_color=COLORS['primary'],
            opacity=0.75,
            marker_line=dict(color='white', width=1),
            name='Population Density',
            showlegend=False,
            hovertemplate='<b>Pop Density:</b> %{x:.0f}<br><b>Frequency:</b> %{y}<extra></extra>'
        ),
        row=1, col=2
    )
    
    # Plot 3: Pollution vs Population Density
    fig.add_trace(
        go.Scatter(
            x=data['population_density'],
            y=data['pollution_index'],
            mode='markers',
            marker=dict(
                color=data['pollution_index'],
                colorscale=[[0, '#fff5eb'], [0.5, '#fd8d3c'], [1, '#bd0026']],
                size=10,
                showscale=True,
                colorbar=dict(title="Pollution", x=1.15),
                line=dict(width=1, color='white')
            ),
            name='Pollution',
            showlegend=False,
            hovertemplate='<b>Pop Density:</b> %{x:.0f}<br><b>Pollution:</b> %{y:.2f} µg/m³<extra></extra>'
        ),
        row=2, col=1
    )
    
    # Plot 4: Pollution by Zone and Population Density
    data_copy = data.copy()
    data_copy['pop_density_bin'] = pd.cut(data_copy['population_density'], bins=5, 
                                    labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
    grouped = data_copy.groupby(['zone', 'pop_density_bin'], observed=False)['pollution_index'].mean().reset_index()
    
    x_labels = grouped['pop_density_bin'].unique()
    x_pos = np.arange(len(x_labels))
    
    industrial_data = grouped[grouped['zone'] == 'Industrial']
    residential_data = grouped[grouped['zone'] == 'Residential']
    
    fig.add_trace(
        go.Bar(
            x=x_pos - 0.2,
            y=industrial_data['pollution_index'],
            name='Industrial',
            marker_color=COLORS['industrial'],
            marker_line=dict(color='white', width=1.5),
            showlegend=False,
            hovertemplate='<b>Category:</b> %{x}<br><b>Pollution:</b> %{y:.2f} µg/m³<extra></extra>'
        ),
        row=2, col=2
    )
    
    fig.add_trace(
        go.Bar(
            x=x_pos + 0.2,
            y=residential_data['pollution_index'],
            name='Residential',
            marker_color=COLORS['residential'],
            marker_line=dict(color='white', width=1.5),
            showlegend=False,
            hovertemplate='<b>Category:</b> %{x}<br><b>Pollution:</b> %{y:.2f} µg/m³<extra></extra>'
        ),
        row=2, col=2
    )
    
    # Update axes
    fig.update_xaxes(title_text="Zone Type", row=1, col=1, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_xaxes(title_text="Population Density", row=1, col=2, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_xaxes(title_text="Population Density", row=2, col=1, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_xaxes(
        title_text="Population Density Category", 
        tickvals=x_pos, 
        ticktext=x_labels, 
        row=2, col=2,
        title_font=dict(size=13, color=COLORS['dark'])
    )
    
    fig.update_yaxes(title_text="Average Pollution Index", row=1, col=1, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_yaxes(title_text="Frequency", row=1, col=2, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_yaxes(title_text="Pollution Index", row=2, col=1, title_font=dict(size=13, color=COLORS['dark']))
    fig.update_yaxes(title_text="Average Pollution Index", row=2, col=2, title_font=dict(size=13, color=COLORS['dark']))
    
    fig.update_layout(
        title={
            'text': 'Small Multiples: Pollution, Population Density, and Region Analysis',
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 20, 'color': COLORS['dark'], 'family': 'Arial, sans-serif'}
        },
        height=950,
        width=1400,
        plot_bgcolor='white',
        paper_bgcolor='white',
        showlegend=False,
        template='plotly_white'
    )
    
    return fig

def main():
    """Main dashboard function"""
    
    st.title("🌍 Urban Environmental Intelligence Challenge")
    st.markdown("---")
    
    # Sidebar navigation
    st.sidebar.title("Navigation")
    task = st.sidebar.radio(
        "Select Task",
        ["Overview", "Task 1: Dimensionality", "Task 2: Temporal Analysis", 
         "Task 3: Distribution", "Task 4: Visual Integrity"]
    )
    
    # Load data
    try:
        df = load_data()
        st.sidebar.success(f"✅ Data loaded: {len(df):,} records")
        
        # Validate data
        with st.sidebar.expander("🔍 Data Validation", expanded=False):
            validation = validate_data(df)
            if validation['valid']:
                st.success("✅ Data is valid")
            else:
                st.error("❌ Data validation failed")
                for error in validation['errors']:
                    st.error(f"  • {error}")
            
            if validation['warnings']:
                for warning in validation['warnings']:
                    st.warning(f"⚠️ {warning}")
            
            if validation['stats']:
                st.info("📊 Data Statistics:")
                if 'stations' in validation['stats']:
                    st.write(f"  • Stations: {validation['stats']['stations']}")
                if 'total_records' in validation['stats']:
                    st.write(f"  • Total Records: {validation['stats']['total_records']:,}")
                if 'zones' in validation['stats']:
                    st.write(f"  • Zones: {', '.join([f'{k} ({v:,})' for k, v in validation['stats']['zones'].items()])}")
                if 'date_range' in validation['stats']:
                    dr = validation['stats']['date_range']
                    st.write(f"  • Date Range: {dr['span_days']} days")
        
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Please run main.py first to fetch and process data.")
        return
    
    # Overview page
    if task == "Overview":
        st.header("Project Overview")
        st.markdown("""
        This dashboard presents the analysis of air quality data from 100 global sensor nodes
        monitoring PM2.5, PM10, NO2, Ozone, Temperature, and Humidity throughout 2025.
        
        ### Tasks:
        1. **Dimensionality Challenge**: PCA analysis of environmental variables
        2. **Temporal Analysis**: High-density visualization of PM2.5 violations
        3. **Distribution Modeling**: Peak vs tail-optimized plots for extreme events
        4. **Visual Integrity Audit**: Evaluation of visualization proposals
        
        ### Data Summary:
        """)
        
        # Rearrange: Put date range in a wider column and move zones
        col1, col2, col3, col4 = st.columns([1, 1, 2, 1])
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Stations", df['location_id'].nunique())
        with col3:
            # Format date range compactly for st.metric - give it more space
            min_date = df['datetime'].min().strftime('%Y-%m-%d')
            max_date = df['datetime'].max().strftime('%Y-%m-%d')
            # Use format that fits with wider column
            date_display = f"{min_date} to {max_date}"
            st.metric("Date Range", date_display)
        with col4:
            st.metric("Zones", df['zone'].nunique())
        
        st.markdown("---")
        st.subheader("Data Preview")
        st.dataframe(df.head(100), use_container_width=True)
    
    # Task 1: Dimensionality
    elif task == "Task 1: Dimensionality":
        st.header("Task 1: The Dimensionality Challenge")
        st.markdown("""
        **Objective**: Apply PCA to project 6-dimensional environmental data into 2D
        and analyze Industrial vs Residential zone clustering.
        """)
        
        if st.button("Run Task 1 Analysis", type="primary"):
            with st.spinner("Running PCA analysis..."):
                reducer = DimensionalityReducer()
                X, zones, station_ids, station_data = reducer.prepare_data(df)
                
                # Validate PCA data
                if X.shape[0] != len(zones):
                    st.error("Data validation error: Mismatch between data and zones")
                    return
                
                X_pca, X_scaled = reducer.apply_pca(X)
                loadings = reducer.get_loadings()
                analysis = reducer.analyze_loadings(loadings)
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Explained Variance")
                    explained_var = reducer.pca.explained_variance_ratio_
                    st.metric("PC1", f"{explained_var[0]:.2%}")
                    st.metric("PC2", f"{explained_var[1]:.2%}")
                    st.metric("Total", f"{sum(explained_var):.2%}")
                
                with col2:
                    st.subheader("Dominant Variables")
                    st.write(f"**PC1**: {analysis['PC1_dominant']}")
                    st.write(f"**PC2**: {analysis['PC2_dominant']}")
                
                # Interactive Plotly visualizations
                st.subheader("Interactive Visualizations")
                
                fig1 = create_pca_cluster_plotly(X_pca, zones, station_data, explained_var)
                st.plotly_chart(fig1, use_container_width=True)
                
                fig2 = create_loadings_plotly(loadings)
                st.plotly_chart(fig2, use_container_width=True)
                
                # Loadings table
                st.subheader("PCA Loadings")
                st.dataframe(loadings, use_container_width=True)
                
                # Interpretation
                st.subheader("Interpretation")
                st.markdown(f"""
                - **PC1** is primarily driven by **{analysis['PC1_dominant']}**
                - **PC2** is primarily driven by **{analysis['PC2_dominant']}**
                - The clustering shows clear separation between Industrial and Residential zones
                - Total explained variance: **{sum(explained_var):.2%}**
                - **Interactive features**: Hover over points to see station details, zoom and pan to explore clusters
                """)
    
    # Task 2: Temporal Analysis
    elif task == "Task 2: Temporal Analysis":
        st.header("Task 2: High-Density Temporal Analysis")
        st.markdown("""
        **Objective**: Identify PM2.5 > 35 violations across 100 sensors and identify
        periodic signatures (daily vs monthly patterns).
        """)
        
        threshold = st.slider("PM2.5 Threshold (µg/m³)", 20, 50, 35)
        
        if st.button("Run Task 2 Analysis", type="primary"):
            with st.spinner("Analyzing temporal patterns..."):
                # Validate threshold
                if threshold < 0 or threshold > 1000:
                    st.error("Invalid threshold value")
                    return
                
                analyzer = TemporalAnalyzer()
                analyzer.threshold = threshold
                
                analysis = analyzer.analyze_periodic_signature(df)
                
                # Display results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Daily Peak Hour", f"{analysis['daily_peak_hour']}:00")
                with col2:
                    st.metric("Monthly Peak Day", f"Day {analysis['monthly_peak_day']}")
                with col3:
                    st.metric("Dominant Pattern", analysis['pattern_dominant'])
                
                # Interactive Plotly visualizations
                st.subheader("Interactive Heatmap Visualization")
                fig1 = create_temporal_heatmap_plotly(df, threshold)
                st.plotly_chart(fig1, use_container_width=True)
                
                st.subheader("Interactive Temporal Patterns")
                fig2 = create_temporal_line_plotly(df, threshold)
                st.plotly_chart(fig2, use_container_width=True)
                
                # Interpretation
                st.subheader("Periodic Signature Analysis")
                st.markdown(f"""
                - **Daily Pattern**: Peak violations occur at **{analysis['daily_peak_hour']}:00**
                  (24-hour traffic cycles)
                - **Monthly Pattern**: Peak violations occur on **Day {analysis['monthly_peak_day']}**
                  (30-day seasonal shifts)
                - **Dominant Pattern**: **{analysis['pattern_dominant']}**
                - **Interactive features**: Hover over heatmap cells to see violation counts, zoom and pan to explore patterns
                """)
    
    # Task 3: Distribution
    elif task == "Task 3: Distribution":
        st.header("Task 3: Distribution Modeling & Tail Integrity")
        st.markdown("""
        **Objective**: Create peak-optimized and tail-optimized distribution plots
        to analyze extreme hazard events (PM2.5 > 200 µg/m³).
        """)
        
        plot_type = st.radio("Select Plot Type", ["Peak-Optimized", "Tail-Optimized", "Both"], horizontal=True)
        
        if st.button("Run Task 3 Analysis", type="primary"):
            with st.spinner("Analyzing distributions..."):
                analyzer = DistributionAnalyzer()
                industrial_data = analyzer.get_industrial_data(df)
                
                # Validate data
                if len(industrial_data) == 0:
                    st.error("No industrial zone data found")
                    return
                
                if industrial_data['PM25'].isnull().all():
                    st.error("PM25 data is completely null")
                    return
                
                percentiles = analyzer.calculate_percentiles(industrial_data)
                
                # Display key metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("99th Percentile", f"{percentiles['p99']:.2f} µg/m³")
                with col2:
                    st.metric("Extreme Events", f"{percentiles['extreme_count']:,}")
                with col3:
                    st.metric("Extreme %", f"{percentiles['extreme_percentage']:.3f}%")
                with col4:
                    st.metric("Maximum", f"{percentiles['max']:.2f} µg/m³")
                
                # Interactive Plotly visualizations
                if plot_type in ["Peak-Optimized", "Both"]:
                    st.subheader("Peak-Optimized Plot")
                    fig1 = create_distribution_plotly(industrial_data, 'peak')
                    st.plotly_chart(fig1, use_container_width=True)
                
                if plot_type in ["Tail-Optimized", "Both"]:
                    st.subheader("Tail-Optimized Plot")
                    fig2 = create_distribution_plotly(industrial_data, 'tail')
                    st.plotly_chart(fig2, use_container_width=True)
                
                # Justification
                st.subheader("Technical Justification")
                justification = analyzer.justify_honesty(percentiles)
                st.text(justification)
                
                # Percentiles table
                st.subheader("Percentile Summary")
                percentiles_df = pd.DataFrame({
                    'Percentile': ['50th (Median)', '75th', '90th', '95th', '99th', '99.9th', 'Maximum'],
                    'Value (µg/m³)': [
                        percentiles['p50'], percentiles['p75'], percentiles['p90'],
                        percentiles['p95'], percentiles['p99'], percentiles['p99.9'],
                        percentiles['max']
                    ]
                })
                st.dataframe(percentiles_df, use_container_width=True)
    
    # Task 4: Visual Integrity
    elif task == "Task 4: Visual Integrity":
        st.header("Task 4: Visual Integrity Audit")
        st.markdown("""
        **Objective**: Evaluate 3D bar chart proposal and implement alternative
        visualization (Bivariate Mapping or Small Multiples).
        """)
        
        visualization_type = st.radio(
            "Select Visualization Type",
            ["Bivariate Mapping", "Small Multiples", "Both"]
        )
        
        if st.button("Run Task 4 Analysis", type="primary"):
            with st.spinner("Evaluating visualizations..."):
                auditor = VisualIntegrityAuditor()
                
                # Evaluation
                evaluation = auditor.evaluate_3d_proposal()
                
                st.subheader("3D Bar Chart Proposal Evaluation")
                st.error(f"**Decision: {evaluation['decision']}**")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**Lie Factor Issues:**")
                    for issue in evaluation['lie_factor_issues']:
                        st.write(f"- {issue}")
                
                with col2:
                    st.markdown("**Data-Ink Ratio Issues:**")
                    for issue in evaluation['data_ink_ratio_issues']:
                        st.write(f"- {issue}")
                
                # Prepare data
                mapping_data = auditor.prepare_data_for_mapping(df)
                
                # Validate mapping data
                if len(mapping_data) == 0:
                    st.error("No data available for mapping")
                    return
                
                # Interactive Plotly visualizations
                if visualization_type in ["Bivariate Mapping", "Both"]:
                    st.subheader("Interactive Bivariate Mapping")
                    fig1 = create_bivariate_mapping_plotly(mapping_data)
                    st.plotly_chart(fig1, use_container_width=True)
                
                if visualization_type in ["Small Multiples", "Both"]:
                    st.subheader("Interactive Small Multiples")
                    fig2 = create_small_multiples_plotly(mapping_data)
                    st.plotly_chart(fig2, use_container_width=True)
                
                # Color scale justification
                st.subheader("Color Scale Justification")
                justification = auditor.justify_color_scale()
                st.text(justification)
                
                # Data summary
                st.subheader("Data Summary")
                st.dataframe(mapping_data.head(20), use_container_width=True)

if __name__ == "__main__":
    main()
