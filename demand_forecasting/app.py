"""
Streamlit Application for Demand Forecasting & Inventory Planning
Provides interactive interface for LSTM and XGBoost models
With CSV upload support for user's sales data
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import sys
import os

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import our models
from data_preprocessing import (
    load_data, prepare_weekly_demand, get_top_products_summary, 
    get_product_demand_series, get_product_by_id, search_products,
    validate_user_csv, get_user_products_summary, get_user_product_demand_series
)
from lstm_model import LSTMDemandForecaster, train_lstm_model, save_lstm_model, load_lstm_model
from xgboost_model import XGBoostDemandForecaster, train_xgboost_model, save_xgboost_model, load_xgboost_model


# Page configuration
st.set_page_config(
    page_title="Demand Forecasting & Inventory Planning",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Model storage paths
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

PRETRAINED_LSTM_PATH = os.path.join(MODEL_DIR, 'pretrained_lstm.pkl')
PRETRAINED_XGB_PATH = os.path.join(MODEL_DIR, 'pretrained_xgb.pkl')


def load_cached_data():
    """Load data - not cached to use updated preprocessing"""
    try:
        # Get absolute path to parent directory (where data files are located)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.abspath(os.path.join(script_dir, '..'))
        data_path = parent_dir + os.sep
        print(f"Loading from: {data_path}")
        orders, order_products, products = load_data(data_path)
        return orders, order_products, products
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None, None, None


def initialize_session_state():
    """Initialize session state variables"""
    if 'models_trained' not in st.session_state:
        st.session_state.models_trained = False
    if 'lstm_model' not in st.session_state:
        st.session_state.lstm_model = None
    if 'xgb_model' not in st.session_state:
        st.session_state.xgb_model = None
    if 'lstm_metrics' not in st.session_state:
        st.session_state.lstm_metrics = None
    if 'xgb_metrics' not in st.session_state:
        st.session_state.xgb_metrics = None
    if 'selected_product' not in st.session_state:
        st.session_state.selected_product = None
    if 'demand_data' not in st.session_state:
        st.session_state.demand_data = None
    # User data variables
    if 'user_data' not in st.session_state:
        st.session_state.user_data = None
    if 'user_products' not in st.session_state:
        st.session_state.user_products = None
    if 'models_updated' not in st.session_state:
        st.session_state.models_updated = False
    if 'pretrained_loaded' not in st.session_state:
        st.session_state.pretrained_loaded = False
    if 'update_lstm_model' not in st.session_state:
        st.session_state.update_lstm_model = None
    if 'update_xgb_model' not in st.session_state:
        st.session_state.update_xgb_model = None
    if 'update_lstm_metrics' not in st.session_state:
        st.session_state.update_lstm_metrics = None
    if 'update_xgb_metrics' not in st.session_state:
        st.session_state.update_xgb_metrics = None
    if 'forecast_horizon' not in st.session_state:
        st.session_state.forecast_horizon = 12
    if 'user_demand_data' not in st.session_state:
        st.session_state.user_demand_data = None


def plot_user_demand_forecast(historical_data, lstm_forecast, xgb_forecast, product_name):
    """Create interactive plot for demand forecast - user data only"""
    
    hist_indices = list(range(len(historical_data)))
    lstm_indices = list(range(len(historical_data), len(historical_data) + len(lstm_forecast)))
    xgb_indices = list(range(len(historical_data), len(historical_data) + len(xgb_forecast)))
    
    fig = go.Figure()
    
    # Historical data (user's uploaded data only)
    fig.add_trace(go.Scatter(
        x=hist_indices,
        y=historical_data,
        mode='lines+markers',
        name='Your Historical Demand',
        line=dict(color='blue', width=2),
        marker=dict(size=4)
    ))
    
    # LSTM forecast
    fig.add_trace(go.Scatter(
        x=lstm_indices,
        y=lstm_forecast,
        mode='lines+markers',
        name='LSTM Forecast',
        line=dict(color='red', width=2, dash='dash'),
        marker=dict(size=6, symbol='diamond')
    ))
    
    # XGBoost forecast
    fig.add_trace(go.Scatter(
        x=xgb_indices,
        y=xgb_forecast,
        mode='lines+markers',
        name='XGBoost Forecast',
        line=dict(color='green', width=2, dash='dot'),
        marker=dict(size=6, symbol='square')
    ))
    
    fig.update_layout(
        title=f'Demand Forecast - {product_name}',
        xaxis_title='Week (Your Data)',
        yaxis_title='Demand (Units)',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=500,
        template='plotly_white'
    )
    
    return fig


def plot_inventory_recommendation(forecast, safety_stock, reorder_point):
    """Create inventory planning visualization"""
    
    weeks = list(range(1, len(forecast) + 1))
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=weeks,
        y=forecast,
        name='Forecasted Demand',
        marker_color='rgba(54, 162, 235, 0.7)'
    ))
    
    fig.add_trace(go.Scatter(
        x=weeks,
        y=[safety_stock] * len(weeks),
        mode='lines',
        name='Safety Stock',
        line=dict(color='orange', width=2, dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=weeks,
        y=[reorder_point] * len(weeks),
        mode='lines',
        name='Reorder Point',
        line=dict(color='red', width=2, dash='dot')
    ))
    
    fig.update_layout(
        title='Inventory Planning Recommendations',
        xaxis_title='Week',
        yaxis_title='Units',
        hovermode='x unified',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        height=400,
        template='plotly_white'
    )
    
    return fig


def calculate_inventory_metrics(forecast, service_level=0.95, lead_time_weeks=2, ordering_cost=10, holding_cost=1):
    """Calculate inventory planning metrics with detailed breakdown"""
    
    avg_demand = np.mean(forecast)
    total_demand = np.sum(forecast)
    std_demand = np.std(forecast)
    
    z_score = 1.65 if service_level == 0.95 else 1.28 if service_level == 0.90 else 2.33
    safety_stock = z_score * std_demand * np.sqrt(lead_time_weeks)
    
    lead_time_demand = avg_demand * lead_time_weeks
    
    reorder_point = lead_time_demand + safety_stock
    
    eoq = np.sqrt((2 * total_demand * ordering_cost) / holding_cost)
    
    return {
        'avg_weekly_demand': avg_demand,
        'total_demand': total_demand,
        'std_demand': std_demand,
        'safety_stock': safety_stock,
        'lead_time_demand': lead_time_demand,
        'reorder_point': reorder_point,
        'eoq': eoq,
        'lead_time_weeks': lead_time_weeks,
        'service_level': service_level,
        'z_score': z_score
    }


def main():
    """Main Streamlit application"""
    
    initialize_session_state()
    
    st.title("📈 Demand Forecasting & Inventory Planning System")
    st.markdown("""
    This application uses **LSTM (Deep Learning)** and **XGBoost (Gradient Boosting)** models 
    to forecast product demand and provide inventory planning recommendations.
    
    **New Feature:** Upload your own CSV sales data to customize the forecasts!
    """)
    
    st.sidebar.header("⚙️ Configuration")
    
    with st.spinner("Loading data..."):
        orders, order_products, products = load_cached_data()
    
    if orders is None:
        st.error("Failed to load data. Please check the data files.")
        return
    
    st.sidebar.success(f"✅ Data loaded: {len(orders):,} orders, {len(order_products):,} products")
    
    # CSV Upload Section
    st.sidebar.header("📤 Upload Your Sales Data")
    st.sidebar.markdown("""
    Upload a CSV file with your sales data. Required columns:
    - `date`: Date of sale
    - `product_id`: Product identifier
    - `quantity`: Units sold
    - `product_name`: (Optional) Product name
    """)
    
    uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Validate uploaded file
        validation_result = validate_user_csv(uploaded_file)
        
        if validation_result['valid']:
            st.sidebar.success(f"✅ {validation_result['message']}")
            
            # Store user data in session state
            st.session_state.user_data = validation_result['dataframe']
            
            # Get user products summary
            st.session_state.user_products = get_user_products_summary(st.session_state.user_data)
            
            st.sidebar.write(f"📊 Your data: {len(st.session_state.user_data)} rows, {len(st.session_state.user_products)} products")
            
            # Show preview of user data
            with st.expander("👀 Preview your uploaded data"):
                st.dataframe(st.session_state.user_data.head(10))
                st.write("Products in your data:")
                st.dataframe(st.session_state.user_products)
        else:
            st.sidebar.error(f"❌ {validation_result['message']}")
            st.sidebar.write(f"Available columns: {validation_result['columns']}")
    
    # Data source selection
    st.sidebar.header("📊 Data Source")
    data_source = st.sidebar.radio(
        "Select data source:",
        ["Use existing data", "Use uploaded data"],
        index=0 if st.session_state.user_data is None else 1
    )
    
    st.sidebar.header("📦 Inventory Parameters")
    service_level = st.sidebar.select_slider("Service Level", options=[0.90, 0.95, 0.99], value=0.95)
    lead_time_weeks = st.sidebar.slider("Lead Time (weeks)", 1, 8, 2)
    ordering_cost = st.sidebar.slider("Ordering Cost ($)", 5, 50, 10)
    holding_cost = st.sidebar.slider("Holding Cost ($/unit/week)", 0.5, 5.0, 1.0, step=0.5)
    
    st.header("📊 Data Overview")
    
    if data_source == "Use uploaded data" and st.session_state.user_data is not None:
        # Show user data overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", f"{len(st.session_state.user_data):,}")
        with col2:
            st.metric("Unique Products", f"{len(st.session_state.user_products):,}")
        with col3:
            date_range = f"{st.session_state.user_data['date'].min()} to {st.session_state.user_data['date'].max()}"
            st.metric("Date Range", date_range[:20] + "...")
        with col4:
            total_qty = st.session_state.user_data['quantity'].sum()
            st.metric("Total Quantity", f"{total_qty:,.0f}")
    else:
        # Show existing data overview
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Orders", f"{len(orders):,}")
        with col2:
            st.metric("Total Products", f"{len(products):,}")
        with col3:
            st.metric("Order Products", f"{len(order_products):,}")
        with col4:
            unique_users = orders['user_id'].nunique()
            st.metric("Unique Users", f"{unique_users:,}")
    
    st.subheader("🔍 Select Product for Forecasting")
    
    # Determine product list based on data source
    if data_source == "Use uploaded data" and st.session_state.user_products is not None:
        # Use user products - show only uploaded data demand
        product_options = {f"{row['product_id']}: {row['product_name'][:60]}" : row['product_id'] 
                         for _, row in st.session_state.user_products.iterrows()}
        
        selected_product_display = st.selectbox(
            "Select product from your data:",
            list(product_options.keys()),
            key="user_product_select"
        )
        product_id = product_options[selected_product_display]
        product_name = st.session_state.user_products[st.session_state.user_products['product_id'] == product_id]['product_name'].iloc[0]
        
        # Get demand from user data ONLY - not merging with existing data
        demand_data = get_user_product_demand_series(st.session_state.user_data, product_id)
        st.session_state.user_demand_data = demand_data  # Store user demand data
        
    else:
        # Use existing data products
        tab1, tab2 = st.tabs(["🔍 Search Products", "⭐ Top Products"])
        
        product_id = None
        
        with tab1:
            search_term = st.text_input("Enter product name or ID to search:", 
                                       placeholder="e.g., Banana or 24852", key="search")
            
            if search_term:
                search_results = search_products(products, search_term, limit=50)
                
                if len(search_results) > 0:
                    search_options = {f"{row['product_id']}: {row['product_name'][:60]}" : row['product_id'] 
                                    for _, row in search_results.iterrows()}
                    
                    selected_search = st.selectbox(
                        "Select from search results:",
                        list(search_options.keys()),
                        key="search_select"
                    )
                    product_id = search_options[selected_search]
        
        if product_id is None:
            with tab2:
                top_products = get_top_products_summary(orders, order_products, products, n=100)
                
                top_options = {f"{row['product_id']}: {row['product_name'][:60]}" : row['product_id'] 
                              for _, row in top_products.iterrows()}
                
                selected_top = st.selectbox(
                    "Select from top products:",
                    list(top_options.keys()),
                    key="top_select"
                )
                product_id = top_options[selected_top]
        
        # Get product info
        product_info = get_product_by_id(orders, order_products, products, product_id)
        product_name = product_info['product_name'] if product_info else "Unknown"
        
        # Get demand data
        demand_data = get_product_demand_series(orders, order_products, products, product_id, weeks=52)
    
    # Display product info
    if product_id:
        st.write(f"**Selected Product ID:** {product_id}")
        st.write(f"**Product Name:** {product_name}")
        
        if data_source == "Use uploaded data" and st.session_state.user_products is not None:
            total_qty = st.session_state.user_products[st.session_state.user_products['product_id'] == product_id]['total_quantity'].iloc[0]
            st.write(f"**Total Quantity (from your data):** {total_qty:,.0f}")
        else:
            st.write(f"**Total Orders:** {product_info['total_orders']:,}")
        
        # Use lower threshold for user data (since it might be newer/less historical)
        min_required = 10 if data_source == "Use uploaded data" else 20
        
        if len(demand_data) < min_required:
            st.warning(f"Insufficient data. Need at least {min_required} data points. Found: {len(demand_data)}")
        else:
            st.session_state.demand_data = demand_data.values
            
            st.header("🤖 Model Forecasting")
            
            col1, col2 = st.columns(2)
            
            with col1:
                forecast_horizon = st.slider("Forecast Horizon (weeks)", 4, 24, 12)
                st.session_state.forecast_horizon = forecast_horizon
            with col2:
                training_epochs = st.slider("LSTM Training Epochs", 10, 200, 100)
            
            # For uploaded data, show results first using only uploaded data
            if data_source == "Use uploaded data" and st.session_state.user_data is not None:
                st.markdown("### 📈 Forecasting with Your Sales Data")
                st.markdown("*Training models on your uploaded data only*")
                
                if st.button("🚀 Train Models on Uploaded Data", type="primary"):
                    # Train models directly on user data
                    with st.spinner("Training LSTM model on your data..."):
                        lstm_model, lstm_metrics = train_lstm_model(
                            demand_data.values, 
                            product_name,
                            epochs=training_epochs
                        )
                        st.session_state.user_lstm_model = lstm_model
                        st.session_state.user_lstm_metrics = lstm_metrics
                    
                    if lstm_model is not None:
                        with st.spinner("Training XGBoost model on your data..."):
                            xgb_model, xgb_metrics = train_xgboost_model(
                                demand_data.values, 
                                product_name
                            )
                            st.session_state.user_xgb_model = xgb_model
                            st.session_state.user_xgb_metrics = xgb_metrics
                            
                    st.session_state.user_models_trained = True
                    st.success("✅ Models trained successfully on your data!")
                    st.rerun()
                
                if st.session_state.get('user_models_trained', False) and st.session_state.get('user_lstm_model') is not None and st.session_state.get('user_xgb_model') is not None:

                    # Generate forecasts using user's data only
                    lstm_forecast = st.session_state.user_lstm_model.forecast_future(demand_data.values, n_weeks=forecast_horizon)
                    xgb_forecast = st.session_state.user_xgb_model.forecast_future(demand_data.values, n_weeks=forecast_horizon)
                    
                    lstm_metrics = st.session_state.user_lstm_metrics
                    xgb_metrics = st.session_state.user_xgb_metrics
                    
                    display_lstm_forecast = lstm_forecast
                    display_xgb_forecast = xgb_forecast
                    ensemble_forecast = (display_lstm_forecast + display_xgb_forecast) / 2
                    
                    st.subheader("📈 Model Performance")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("LSTM RMSE", f"{lstm_metrics.get('rmse', 0):.2f}")
                    with col2:
                        st.metric("XGBoost RMSE", f"{xgb_metrics.get('rmse', 0):.2f}")
                    with col3:
                        lstm_mape = lstm_metrics.get('mape', 0)
                        st.metric("LSTM MAPE", f"{lstm_mape:.2f}%")
                    with col4:
                        xgb_mape = xgb_metrics.get('mape', 0)
                        st.metric("XGBoost MAPE", f"{xgb_mape:.2f}%")
                    
                    st.subheader("🔮 Demand Forecast (Your Data Only)")
                    
                    # Plot using only user's uploaded data
                    fig = plot_user_demand_forecast(demand_data.values, display_lstm_forecast, display_xgb_forecast, product_name)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.header("📦 Inventory Planning Recommendations")
                    
                    inventory_metrics = calculate_inventory_metrics(ensemble_forecast)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Avg Weekly Demand", f"{inventory_metrics['avg_weekly_demand']:.1f} units",
                                 help="Average demand per week based on forecast")
                    with col2:
                        st.metric("Total Forecasted Demand", f"{inventory_metrics['total_demand']:.0f} units",
                                 help="Total demand for the forecast period")
                    with col3:
                        st.metric("Safety Stock", f"{inventory_metrics['safety_stock']:.1f} units",
                                 help="Buffer stock to prevent stockouts during demand variability\n\nFormula: Z-score × Std Dev × √Weeks\nProtects against unexpected demand spikes")
                    with col4:
                        st.metric("Reorder Point", f"{inventory_metrics['reorder_point']:.1f} units",
                                 help="Inventory level at which to place a new order\n\nFormula: (Avg Weekly Demand × Lead Time) + Safety Stock\n\nThis includes demand during lead time + buffer")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("EOQ", f"{inventory_metrics['eoq']:.1f} units",
                                 help="Economic Order Quantity - optimal order size to minimize total costs\n\nFormula: √(2 × Total Demand × Ordering Cost / Holding Cost)")
                    with col2:
                        st.metric("Lead Time", f"{inventory_metrics['lead_time_weeks']} weeks",
                                 help="Time between placing an order and receiving inventory")
                    with col3:
                        if lstm_metrics.get('rmse', 0) < xgb_metrics.get('rmse', 0):
                            better_model = "LSTM"
                        else:
                            better_model = "XGBoost"
                        st.metric("Recommended Model", better_model)
                    
                    # Show reorder point breakdown
                    with st.expander("📊 Reorder Point Calculation Breakdown"):
                        st.markdown(f"""
                        ### How Reorder Point is Calculated:
                        
                        **Formula:** Reorder Point = Lead Time Demand + Safety Stock
                        
                        | Component | Value | Explanation |
                        |-----------|-------|-------------|
                        | Avg Weekly Demand | {inventory_metrics['avg_weekly_demand']:.1f} units | Average demand per week |
                        | Lead Time | {inventory_metrics['lead_time_weeks']} weeks | Time to receive new order |
                        | **Lead Time Demand** | **{inventory_metrics['lead_time_demand']:.1f} units** | Demand during lead time ({inventory_metrics['avg_weekly_demand']:.1f} × {inventory_metrics['lead_time_weeks']}) |
                        | Safety Stock | {inventory_metrics['safety_stock']:.1f} units | Buffer for demand variability |
                        | **Reorder Point** | **{inventory_metrics['reorder_point']:.1f} units** | When to reorder |
                        
                        > 💡 **Why is Reorder Point > Weekly Demand?**  
                        > The reorder point must cover BOTH the demand during the 2-week lead time AND provide a safety buffer. This ensures you won't run out of stock while waiting for new inventory.
                        """)
                    
                    st.subheader("📊 Inventory Planning Visualization")
                    
                    fig_inv = plot_inventory_recommendation(
                        ensemble_forecast,
                        inventory_metrics['safety_stock'],
                        inventory_metrics['reorder_point']
                    )
                    st.plotly_chart(fig_inv, use_container_width=True)
                    
                    st.subheader("📋 Detailed Forecast Data")
                    
                    forecast_df = pd.DataFrame({
                        'Week': range(1, forecast_horizon + 1),
                        'LSTM Forecast': display_lstm_forecast.round(1),
                        'XGBoost Forecast': display_xgb_forecast.round(1),
                        'Ensemble Forecast': ensemble_forecast.round(1)
                    })
                    
                    st.dataframe(forecast_df, use_container_width=True)
                    
                    csv = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Forecast Data",
                        data=csv,
                        file_name=f"forecast_{product_id}.csv",
                        mime="text/csv"
                    )
                    
                    st.header("💡 Key Insights")
                    
                    insights = []
                    
                    if ensemble_forecast[-1] > ensemble_forecast[0]:
                        insights.append(f"📈 Demand is **increasing** - Consider increasing inventory levels")
                    else:
                        insights.append(f"📉 Demand is **decreasing** - Consider reducing inventory to avoid overstock")
                    
                    if inventory_metrics['std_demand'] > inventory_metrics['avg_weekly_demand'] * 0.3:
                        insights.append("⚠️ High demand volatility - Maintain higher safety stock")
                    else:
                        insights.append("✅ Stable demand pattern - Standard inventory levels sufficient")
                    
                    if lstm_metrics.get('rmse', 0) < xgb_metrics.get('rmse', 0) * 0.9:
                        insights.append("🤖 LSTM provides more accurate forecasts for your data")
                    elif xgb_metrics.get('rmse', 0) < lstm_metrics.get('rmse', 0) * 0.9:
                        insights.append("🤖 XGBoost provides more accurate forecasts for your data")
                    else:
                        insights.append("🤖 Both models perform similarly - Using ensemble for best results")
                    
                    for insight in insights:
                        st.markdown(f"- {insight}")
                    
                    st.success("✅ Forecasts generated using your sales data only!")
            
            else:
                # Existing data workflow - train models on demand
                if st.button("🚀 Train Models", type="primary"):
                    with st.spinner("Training LSTM model..."):
                        lstm_model, lstm_metrics = train_lstm_model(
                            demand_data.values, 
                            product_name,
                            epochs=training_epochs
                        )
                        st.session_state.lstm_model = lstm_model
                        st.session_state.lstm_metrics = lstm_metrics
                    
                    with st.spinner("Training XGBoost model..."):
                        xgb_model, xgb_metrics = train_xgboost_model(
                            demand_data.values, 
                            product_name
                        )
                        st.session_state.xgb_model = xgb_model
                        st.session_state.xgb_metrics = xgb_metrics
                    
                    st.session_state.models_trained = True
                    st.success("✅ Models trained successfully!")
                    st.rerun()
                
                if st.session_state.models_trained and st.session_state.lstm_model is not None and st.session_state.xgb_model is not None:
                    # Generate forecasts
                    lstm_forecast = st.session_state.lstm_model.forecast_future(
                        demand_data.values, 
                        n_weeks=forecast_horizon
                    )
                    xgb_forecast = st.session_state.xgb_model.forecast_future(
                        demand_data.values, 
                        n_weeks=forecast_horizon
                    )
                    
                    display_lstm_forecast = lstm_forecast
                    display_xgb_forecast = xgb_forecast
                    ensemble_forecast = (display_lstm_forecast + display_xgb_forecast) / 2
                    
                    st.subheader("📈 Model Performance Comparison")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("LSTM RMSE", f"{st.session_state.lstm_metrics['rmse']:.2f}", delta_color="inverse")
                    with col2:
                        st.metric("XGBoost RMSE", f"{st.session_state.xgb_metrics['rmse']:.2f}", delta_color="inverse")
                    with col3:
                        lstm_mape = st.session_state.lstm_metrics.get('mape', 0)
                        st.metric("LSTM MAPE", f"{lstm_mape:.2f}%")
                    with col4:
                        xgb_mape = st.session_state.xgb_metrics.get('mape', 0)
                        st.metric("XGBoost MAPE", f"{xgb_mape:.2f}%")
                    
                    st.subheader("🔮 Demand Forecast Comparison")
                    
                    fig = plot_user_demand_forecast(demand_data.values, display_lstm_forecast, display_xgb_forecast, product_name)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    st.header("📦 Inventory Planning Recommendations")
                    
                    inventory_metrics = calculate_inventory_metrics(ensemble_forecast)
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Avg Weekly Demand", f"{inventory_metrics['avg_weekly_demand']:.1f} units")
                    with col2:
                        st.metric("Total Forecasted Demand", f"{inventory_metrics['total_demand']:.0f} units")
                    with col3:
                        st.metric("Safety Stock", f"{inventory_metrics['safety_stock']:.1f} units")
                    with col4:
                        st.metric("Reorder Point", f"{inventory_metrics['reorder_point']:.1f} units")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("EOQ", f"{inventory_metrics['eoq']:.1f} units")
                    with col2:
                        st.metric("Lead Time", f"{inventory_metrics['lead_time_weeks']} weeks")
                    with col3:
                        if st.session_state.lstm_metrics['rmse'] < st.session_state.xgb_metrics['rmse']:
                            better_model = "LSTM"
                        else:
                            better_model = "XGBoost"
                        st.metric("Recommended Model", better_model)
                    
                    st.subheader("📊 Inventory Planning Visualization")
                    
                    fig_inv = plot_inventory_recommendation(
                        ensemble_forecast,
                        inventory_metrics['safety_stock'],
                        inventory_metrics['reorder_point']
                    )
                    st.plotly_chart(fig_inv, use_container_width=True)
                    
                    st.subheader("📋 Detailed Forecast Data")
                    
                    forecast_df = pd.DataFrame({
                        'Week': range(1, forecast_horizon + 1),
                        'LSTM Forecast': display_lstm_forecast.round(1),
                        'XGBoost Forecast': display_xgb_forecast.round(1),
                        'Ensemble Forecast': ensemble_forecast.round(1)
                    })
                    
                    st.dataframe(forecast_df, use_container_width=True)
                    
                    csv = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Forecast Data",
                        data=csv,
                        file_name=f"forecast_{product_id}.csv",
                        mime="text/csv"
                    )
                    
                    st.header("💡 Key Insights")
                    
                    insights = []
                    
                    if ensemble_forecast[-1] > ensemble_forecast[0]:
                        insights.append(f"📈 Demand is **increasing** - Consider increasing inventory levels")
                    else:
                        insights.append(f"📉 Demand is **decreasing** - Consider reducing inventory to avoid overstock")
                    
                    if inventory_metrics['std_demand'] > inventory_metrics['avg_weekly_demand'] * 0.3:
                        insights.append("⚠️ High demand volatility - Maintain higher safety stock")
                    else:
                        insights.append("✅ Stable demand pattern - Standard inventory levels sufficient")
                    
                    if st.session_state.lstm_metrics['rmse'] < st.session_state.xgb_metrics['rmse'] * 0.9:
                        insights.append("🤖 LSTM provides more accurate forecasts for this product")
                    elif st.session_state.xgb_metrics['rmse'] < st.session_state.lstm_metrics['rmse'] * 0.9:
                        insights.append("🤖 XGBoost provides more accurate forecasts for this product")
                    else:
                        insights.append("🤖 Both models perform similarly - Using ensemble for best results")
                    
                    for insight in insights:
                        st.markdown(f"- {insight}")
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center'>
        <p>Demand Forecasting & Inventory Planning System</p>
        <p>Built with Streamlit, TensorFlow (LSTM), and XGBoost</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
