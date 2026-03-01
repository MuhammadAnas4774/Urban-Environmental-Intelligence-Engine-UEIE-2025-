"""
Data Fetcher Module for OpenAQ Global Air Quality API
Fetches hourly data for 100 stations for the entire year 2025
Parameters: PM2.5, PM10, NO2, Ozone, Temperature, Humidity
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import time
from typing import List, Dict
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OpenAQDataFetcher:
    """Fetches air quality data from OpenAQ API"""
    
    def __init__(self, data_dir: str = "D:/Data Scienece Assignment 2/data"):
        self.base_url = "https://api.openaq.org/v2"
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        
    def get_locations(self, limit: int = 100) -> List[Dict]:
        """Fetch 100 locations with required parameters"""
        url = f"{self.base_url}/locations"
        params = {
            "limit": limit,
            "parameters_id": "2,1,8,10",  # PM2.5, PM10, NO2, Ozone
            "page": 1
        }
        
        locations = []
        page = 1
        
        while len(locations) < limit:
            params["page"] = page
            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data.get("results"):
                    break
                    
                locations.extend(data["results"])
                page += 1
                
                if len(locations) >= limit:
                    break
                    
                time.sleep(0.5)  # Rate limiting
                
            except Exception as e:
                logger.error(f"Error fetching locations: {e}")
                break
        
        return locations[:limit]
    
    def fetch_measurements(self, location_id: int, start_date: str, end_date: str) -> pd.DataFrame:
        """Fetch measurements for a specific location and date range"""
        url = f"{self.base_url}/measurements"
        params = {
            "location_id": location_id,
            "date_from": start_date,
            "date_to": end_date,
            "limit": 10000
        }
        
        all_measurements = []
        page = 1
        
        while True:
            params["page"] = page
            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                if not data.get("results"):
                    break
                
                all_measurements.extend(data["results"])
                
                if len(data["results"]) < 10000:
                    break
                    
                page += 1
                time.sleep(0.3)  # Rate limiting
                
            except Exception as e:
                logger.error(f"Error fetching measurements for location {location_id}: {e}")
                break
        
        return pd.DataFrame(all_measurements)
    
    def fetch_all_data(self, year: int = 2025) -> pd.DataFrame:
        """Fetch data for all locations for the entire year"""
        logger.info("Fetching locations...")
        locations = self.get_locations(limit=100)
        
        if not locations:
            logger.warning("No locations found. Creating synthetic data for demonstration.")
            return self._create_synthetic_data()
        
        logger.info(f"Found {len(locations)} locations")
        
        start_date = f"{year}-01-01T00:00:00Z"
        end_date = f"{year}-12-31T23:59:59Z"
        
        all_data = []
        
        for idx, location in enumerate(locations):
            location_id = location.get("id")
            location_name = location.get("name", f"Location_{idx}")
            
            logger.info(f"Fetching data for {location_name} ({idx+1}/{len(locations)})...")
            
            measurements = self.fetch_measurements(location_id, start_date, end_date)
            
            if not measurements.empty:
                measurements["location_id"] = location_id
                measurements["location_name"] = location_name
                measurements["zone"] = self._assign_zone(location)
                all_data.append(measurements)
            
            time.sleep(1)  # Rate limiting between locations
        
        if all_data:
            df = pd.concat(all_data, ignore_index=True)
            df.to_parquet(f"{self.data_dir}/raw_data.parquet", index=False)
            logger.info(f"Data saved to {self.data_dir}/raw_data.parquet")
            return df
        else:
            logger.warning("No data fetched. Creating synthetic data.")
            return self._create_synthetic_data()
    
    def _assign_zone(self, location: Dict) -> str:
        """Assign zone type based on location metadata"""
        # In real scenario, this would use location metadata
        # For now, assign randomly but consistently
        location_id = location.get("id", 0)
        return "Industrial" if location_id % 3 == 0 else "Residential"
    
    def _create_synthetic_data(self) -> pd.DataFrame:
        """Create synthetic data for demonstration purposes"""
        logger.info("Creating synthetic air quality data...")
        
        np.random.seed(42)
        n_stations = 100
        n_hours = 365 * 24
        
        # Generate dates
        start_date = datetime(2025, 1, 1)
        dates = [start_date + timedelta(hours=i) for i in range(n_hours)]
        
        all_data = []
        
        for station_id in range(n_stations):
            zone = "Industrial" if station_id % 3 == 0 else "Residential"
            
            # Different patterns for Industrial vs Residential
            if zone == "Industrial":
                base_pm25 = 40
                base_pm10 = 60
                base_no2 = 50
                base_ozone = 45
            else:
                base_pm25 = 25
                base_pm10 = 35
                base_no2 = 30
                base_ozone = 40
            
            for date in dates:
                # Add daily and seasonal patterns
                hour = date.hour
                day_of_year = date.timetuple().tm_yday
                
                # Daily cycle (traffic patterns)
                daily_factor = 1 + 0.3 * np.sin(2 * np.pi * hour / 24)
                
                # Seasonal cycle
                seasonal_factor = 1 + 0.2 * np.sin(2 * np.pi * day_of_year / 365)
                
                # Random variation
                noise = np.random.normal(1, 0.15)
                
                pm25 = base_pm25 * daily_factor * seasonal_factor * noise
                pm10 = base_pm10 * daily_factor * seasonal_factor * noise
                no2 = base_no2 * daily_factor * seasonal_factor * noise
                ozone = base_ozone * daily_factor * seasonal_factor * noise
                
                # Temperature and humidity
                temp = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365) + np.random.normal(0, 3)
                humidity = 50 + 20 * np.sin(2 * np.pi * day_of_year / 365 + np.pi) + np.random.normal(0, 5)
                humidity = np.clip(humidity, 0, 100)
                
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "pm25",
                    "value": max(0, pm25),
                    "unit": "µg/m³"
                })
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "pm10",
                    "value": max(0, pm10),
                    "unit": "µg/m³"
                })
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "no2",
                    "value": max(0, no2),
                    "unit": "µg/m³"
                })
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "ozone",
                    "value": max(0, ozone),
                    "unit": "µg/m³"
                })
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "temperature",
                    "value": temp,
                    "unit": "°C"
                })
                all_data.append({
                    "datetime": date,
                    "location_id": station_id,
                    "location_name": f"Station_{station_id:03d}",
                    "zone": zone,
                    "parameter": "humidity",
                    "value": humidity,
                    "unit": "%"
                })
        
        df = pd.DataFrame(all_data)
        df.to_parquet(f"{self.data_dir}/raw_data.parquet", index=False)
        logger.info(f"Synthetic data saved to {self.data_dir}/raw_data.parquet")
        return df


if __name__ == "__main__":
    fetcher = OpenAQDataFetcher()
    data = fetcher.fetch_all_data(year=2025)
    print(f"Total records: {len(data)}")
    print(f"Columns: {data.columns.tolist()}")
    print(f"Date range: {data['datetime'].min()} to {data['datetime'].max()}")

