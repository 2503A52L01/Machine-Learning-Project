"""
Data preprocessing module for demand forecasting
Loads and prepares the Instacart data for time series forecasting
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def load_data(data_path='../'):
    """Load all required data files"""
    print("Loading data files...")
    
    orders = pd.read_csv(f'{data_path}orders.csv')
    order_products = pd.read_csv(f'{data_path}order_products__prior.csv')
    products = pd.read_csv(f'{data_path}products.csv')
    
    print(f"Loaded {len(orders)} orders")
    print(f"Loaded {len(order_products)} order products")
    print(f"Loaded {len(products)} products")
    
    return orders, order_products, products


def prepare_time_series_data(orders, order_products, products, n_products=100):
    """
    Prepare time series data for demand forecasting
    """
    print("Preparing time series data...")
    
    # Merge orders with order_products
    merged = order_products.merge(orders, on='order_id', how='left')
    merged = merged.merge(products[['product_id', 'product_name']], on='product_id', how='left')
    
    # Get top products by order count
    top_products = order_products['product_id'].value_counts().head(n_products).index.tolist()
    
    product_time_series = {}
    
    for product_id in top_products:
        product_orders = merged[merged['product_id'] == product_id]
        daily_demand = product_orders.groupby('order_number').size().reset_index(name='demand')
        product_name = products[products['product_id'] == product_id]['product_name'].values[0]
        
        product_time_series[product_id] = {
            'product_name': product_name,
            'demand': daily_demand.set_index('order_number')['demand']
        }
    
    print(f"Prepared time series for {len(product_time_series)} products")
    return product_time_series


def prepare_weekly_demand(orders, order_products, products, n_products=50):
    """
    Prepare weekly demand data for forecasting
    """
    print("Preparing weekly demand data...")
    
    merged = order_products.merge(orders, on='order_id', how='left')
    merged = merged.merge(products[['product_id', 'product_name']], on='product_id', how='left')
    
    top_products = order_products['product_id'].value_counts().head(n_products).index.tolist()
    
    merged['week'] = (merged['order_number'] - 1) // 7
    
    weekly_demand = merged[merged['product_id'].isin(top_products)].groupby(
        ['product_id', 'week']
    ).size().reset_index(name='demand')
    
    weekly_pivot = weekly_demand.pivot(
        index='week', 
        columns='product_id', 
        values='demand'
    ).fillna(0)
    
    product_names = products.set_index('product_id')['product_name'].to_dict()
    weekly_pivot.columns = [f"{pid}: {product_names.get(pid, 'Unknown')[:30]}" for pid in weekly_pivot.columns]
    
    print(f"Prepared weekly demand data with shape: {weekly_pivot.shape}")
    return weekly_pivot


def remove_trend_outliers(series, window=5):
    """
    Remove robust outliers that deviate significantly from the time series trend.
    Outliers are identified using IQR on residuals from a rolling median trend
    and are replaced by the trend value to preserve sequence structures.
    """
    if len(series) < 5:
        return series
        
    s = series.copy()
    
    # Create robust trend using rolling median
    trend = s.rolling(window=window, center=True, min_periods=1).median()
    
    # Calculate residuals against the trend
    residuals = s - trend
    
    # Use IQR on residuals to find anomalies
    Q1 = residuals.quantile(0.25)
    Q3 = residuals.quantile(0.75)
    IQR = Q3 - Q1
    
    # Define standard acceptable bounds
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Replace anything outside bounds with the smooth trend
    outliers = (residuals < lower_bound) | (residuals > upper_bound)
    s[outliers] = trend[outliers]
    
    return s


def get_product_demand_series(orders, order_products, products, product_id, weeks=52):
    """
    Get demand time series for a specific product using global order sequence
    """
    # Create a mapping from order_id to global order sequence based on order in dataset
    order_sequence = orders[['order_id']].copy()
    order_sequence['global_order'] = range(len(order_sequence))
    
    # Merge order_sequence with order_products to get global order for each product order
    merged = order_products.merge(order_sequence, on='order_id', how='left')
    
    # Filter for specific product
    product_data = merged[merged['product_id'] == product_id].copy()
    
    if len(product_data) == 0:
        return pd.Series(dtype=int)
    
    # Use global order to create weekly aggregates
    # Approximately 100k orders per week based on ~3.4M orders
    product_data['week'] = product_data['global_order'] // 100000
    
    weekly_demand = product_data.groupby('week').size()
    
    # Get last N weeks
    weekly_demand = weekly_demand.tail(weeks)
    
    # Remove large outliers deviating from trend
    weekly_demand = remove_trend_outliers(weekly_demand)
    
    return weekly_demand


def get_top_products_summary(orders, order_products, products, n=100):
    """Get summary of top N products with product_id mapping"""
    merged = order_products.merge(products, on='product_id', how='left')
    
    # Get top products by order count
    top_products = merged['product_id'].value_counts().head(n)
    
    summary = []
    for pid, count in top_products.items():
        product_name = products[products['product_id'] == pid]['product_name'].values[0]
        summary.append({
            'product_id': pid,
            'product_name': product_name,
            'total_orders': count
        })
    
    return pd.DataFrame(summary)


def get_product_by_id(orders, order_products, products, product_id):
    """Get product details by product_id"""
    product_info = products[products['product_id'] == product_id]
    
    if len(product_info) == 0:
        return None
    
    product_name = product_info['product_name'].values[0]
    
    # Get order count for this product
    order_count = len(order_products[order_products['product_id'] == product_id])
    
    return {
        'product_id': product_id,
        'product_name': product_name,
        'total_orders': order_count
    }


def search_products(products, search_term, limit=50):
    """Search products by name or ID"""
    search_term = str(search_term).lower()
    
    # Try to parse as product_id
    try:
        product_id = int(search_term)
        matches = products[
            (products['product_id'] == product_id) | 
            (products['product_name'].str.lower().str.contains(search_term, na=False))
        ].head(limit)
    except ValueError:
        # Search by name only
        matches = products[
            products['product_name'].str.lower().str.contains(search_term, na=False)
        ].head(limit)
    
    return matches


def validate_user_csv(uploaded_file):
    """
    Validate user-uploaded CSV file format for sales data.
    Expected columns: 'date', 'product_id', 'product_name', 'quantity' (or 'sales', 'demand')
    
    Returns:
        dict with 'valid' (bool), 'message' (str), 'columns' (list)
    """
    try:
        # Try to read the file
        df = pd.read_csv(uploaded_file)
        
        # Check required columns
        required_cols = ['date', 'product_id', 'quantity']
        optional_cols = ['product_name', 'sales', 'demand']
        
        available_cols = df.columns.tolist()
        
        # Check if required columns exist
        missing_required = [col for col in required_cols if col not in available_cols]
        
        if missing_required:
            # Check for alternative column names
            alternatives = {
                'quantity': ['sales', 'demand', 'units', 'amount', 'qty'],
                'date': ['order_date', 'timestamp', 'time', 'week', 'period']
            }
            
            for missing in missing_required:
                if missing in alternatives:
                    for alt in alternatives[missing]:
                        if alt in available_cols:
                            # Rename column to standard name
                            df = df.rename(columns={alt: missing})
                            missing_required.remove(missing)
                            break
        
        if missing_required:
            return {
                'valid': False,
                'message': f"Missing required columns: {missing_required}. Please include: date, product_id, quantity",
                'columns': available_cols,
                'dataframe': None
            }
        
        # Validate data types
        try:
            df['product_id'] = df['product_id'].astype(int)
            df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
        except Exception as e:
            return {
                'valid': False,
                'message': f"Error converting data types: {str(e)}",
                'columns': available_cols,
                'dataframe': None
            }
        
        # Remove rows with invalid data
        df = df.dropna(subset=['date', 'product_id', 'quantity'])
        df['quantity'] = df['quantity'].fillna(0)
        
        # If product_name not provided, create placeholder
        if 'product_name' not in df.columns:
            df['product_name'] = 'Product_' + df['product_id'].astype(str)
        
        return {
            'valid': True,
            'message': "CSV file validated successfully!",
            'columns': df.columns.tolist(),
            'dataframe': df
        }
        
    except Exception as e:
        return {
            'valid': False,
            'message': f"Error reading CSV file: {str(e)}",
            'columns': [],
            'dataframe': None
        }


def parse_user_sales_data(df):
    """
    Parse user's sales data into demand time series format.
    
    Args:
        df: DataFrame with columns [date, product_id, product_name, quantity]
    
    Returns:
        dict: {product_id: {'product_name': str, 'demand': pd.Series}}
    """
    df = df.copy()
    
    # Convert date to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df['date']):
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Drop rows with invalid dates
    df = df.dropna(subset=['date'])
    
    # Create week number for aggregation
    df['week'] = df['date'].dt.isocalendar().week
    df['year'] = df['date'].dt.year
    df['year_week'] = df['year'].astype(str) + '_' + df['week'].astype(str).str.zfill(2)
    
    # Aggregate demand by product and week
    weekly_demand = df.groupby(['product_id', 'year_week'])['quantity'].sum().reset_index()
    
    # Pivot to get time series format
    product_time_series = {}
    
    for product_id in weekly_demand['product_id'].unique():
        product_data = weekly_demand[weekly_demand['product_id'] == product_id].copy()
        product_data = product_data.sort_values('year_week')
        
        # Get product name
        product_names = df[df['product_id'] == product_id]['product_name'].unique()
        product_name = product_names[0] if len(product_names) > 0 else f"Product_{product_id}"
        
        # Create demand series
        demand_series = product_data.set_index('year_week')['quantity']
        
        product_time_series[product_id] = {
            'product_name': product_name,
            'demand': demand_series
        }
    
    return product_time_series


def get_user_products_summary(user_data):
    """
    Get summary of products from user-uploaded data.
    
    Args:
        user_data: DataFrame with user sales data
    
    Returns:
        DataFrame with product_id, product_name, total_orders
    """
    summary = user_data.groupby('product_id').agg({
        'product_name': 'first',
        'quantity': 'sum'
    }).reset_index()
    
    summary.columns = ['product_id', 'product_name', 'total_quantity']
    summary = summary.sort_values('total_quantity', ascending=False)
    
    return summary


def get_user_product_demand_series(user_data, product_id):
    """
    Get demand time series for a specific product from user data.
    
    Args:
        user_data: DataFrame with user sales data
        product_id: Product ID to get demand for
    
    Returns:
        pd.Series with demand values
    """
    product_data = user_data[user_data['product_id'] == product_id].copy()
    
    if len(product_data) == 0:
        return pd.Series(dtype=float)
    
    # Aggregate by week
    product_data['week'] = product_data['date'].dt.isocalendar().week
    product_data['year'] = product_data['date'].dt.year
    product_data['year_week'] = product_data['year'].astype(str) + '_' + product_data['week'].astype(str).str.zfill(2)
    
    weekly_demand = product_data.groupby('year_week')['quantity'].sum()
    weekly_demand = weekly_demand.sort_index()
    
    # Remove large outliers deviating from trend
    weekly_demand = remove_trend_outliers(weekly_demand)
    
    return weekly_demand


def merge_user_with_existing_data(existing_orders, existing_order_products, existing_products, user_data, n_weeks=52):
    """
    Merge user data with existing data for model training.
    
    Args:
        existing_orders, existing_order_products, existing_products: Existing data
        user_data: User's uploaded sales data
        n_weeks: Number of weeks to include
    
    Returns:
        Merged demand data suitable for model training
    """
    # Get demand from existing data for top products
    user_products = get_user_products_summary(user_data)['product_id'].tolist()
    
    merged_demand = {}
    
    # Add user product demands
    for product_id in user_products:
        user_demand = get_user_product_demand_series(user_data, product_id)
        if len(user_demand) > 0:
            product_name = user_data[user_data['product_id'] == product_id]['product_name'].iloc[0]
            merged_demand[product_id] = {
                'product_name': product_name,
                'demand': user_demand,
                'source': 'user'
            }
    
    return merged_demand


if __name__ == "__main__":
    orders, order_products, products = load_data()
    print("\nTop 10 Products:")
    print(get_top_products_summary(orders, order_products, products, 10))
