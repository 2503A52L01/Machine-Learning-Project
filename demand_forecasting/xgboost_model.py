"""
XGBoost Model for Demand Forecasting
Implements gradient boosting for time series prediction as comparison to LSTM
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class XGBoostDemandForecaster:
    def __init__(self, n_lags=12, n_predictions=4, min_data_points=20):
        """
        Initialize XGBoost model for demand forecasting
        
        Args:
            n_lags: Number of past time steps to use as features
            n_predictions: Number of future time steps to predict
            min_data_points: Minimum data points required for training
        """
        self.n_lags = n_lags
        self.n_predictions = n_predictions
        self.min_data_points = min_data_points
        self.model = None
        self.scaler = StandardScaler()
        self.actual_n_lags = n_lags  # Will be adjusted based on data
        
    def create_features(self, data):
        """Create lag features for XGBoost"""
        data = np.array(data).flatten()
        n_lags = self.actual_n_lags
        X, y = [], []
        
        for i in range(len(data) - n_lags - self.n_predictions + 1):
            # Create lag features
            features = data[i:i + n_lags]
            
            # Add rolling statistics as features
            rolling_mean = np.mean(data[max(0, i-4):i+n_lags])
            rolling_std = np.std(data[max(0, i-4):i+n_lags])
            
            # Combine features
            full_features = np.concatenate([
                features,
                [rolling_mean, rolling_std]
            ])
            
            X.append(full_features)
            y.append(data[i + n_lags:i + n_lags + self.n_predictions])
        
        return np.array(X), np.array(y)
    
    def build_model(self):
        """Build XGBoost model"""
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror'
        )
        self.model = model
        return model
    
    def train(self, data, epochs=100, verbose=1):
        """
        Train the XGBoost model
        
        Args:
            data: Time series data (array-like)
            epochs: Number of boosting rounds
            verbose: Verbosity level
        
        Returns:
            Trained model
        """
        data = np.array(data).flatten()
        
        # Adjust n_lags based on available data
        min_required = self.min_data_points
        if len(data) < min_required:
            # Dynamically adjust n_lags to fit the data
            self.actual_n_lags = max(2, len(data) - self.n_predictions - 5)
        else:
            self.actual_n_lags = self.n_lags
        
        if len(data) < self.actual_n_lags + self.n_predictions + 5:
            raise ValueError(f"Data too short. Need at least {self.actual_n_lags + self.n_predictions + 5} points.")
        
        # Create features
        X, y = self.create_features(data)
        
        print(f"Training data shape: X={X.shape}, y={y.shape}")
        
        # Build model
        if self.model is None:
            self.build_model()
        
        # Train
        self.model.fit(X, y, verbose=verbose)
        
        return self.model
    
    def predict(self, data, n_future=None):
        """
        Make predictions using the trained model
        
        Args:
            data: Historical time series data
            n_future: Number of future steps to predict
        
        Returns:
            Predicted values
        """
        if n_future is None:
            n_future = self.n_predictions
        
        data = np.array(data).flatten()
        
        # Get last n_lags points
        n_lags = self.actual_n_lags
        last_segment = data[-n_lags:]
        
        # Calculate rolling statistics
        rolling_mean = np.mean(data[-min(4+n_lags, len(data)):])
        rolling_std = np.std(data[-min(4+n_lags, len(data)):])
        
        # Create feature vector
        features = np.concatenate([
            last_segment,
            [rolling_mean, rolling_std]
        ]).reshape(1, -1)
        
        # Predict
        predictions = self.model.predict(features)
        
        return predictions.flatten()[:n_future]
    
    def evaluate(self, data):
        """
        Evaluate model performance
        
        Args:
            data: Time series data for evaluation
        
        Returns:
            Dictionary of evaluation metrics
        """
        data = np.array(data).flatten()
        X, y = self.create_features(data)
        
        # Predictions
        y_pred = self.model.predict(X)
        
        # Flatten for metrics calculation
        y_actual = y.flatten()
        y_pred_flat = y_pred.flatten()
        
        # Calculate metrics
        mse = mean_squared_error(y_actual, y_pred_flat)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_actual, y_pred_flat)
        
        # MAPE
        mask = y_actual != 0
        mape = np.mean(np.abs((y_actual[mask] - y_pred_flat[mask]) / y_actual[mask])) * 100
        
        return {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape
        }
    
    def forecast_future(self, data, n_weeks=12):
        """
        Make multi-step forecasts recursively
        
        Args:
            data: Historical time series data
            n_weeks: Number of weeks to forecast ahead
        
        Returns:
            Array of forecasted values
        """
        data = np.array(data).flatten()
        predictions = []
        
        # Working copy
        working_data = data.copy()
        
        for _ in range(n_weeks):
            # Predict next point
            pred = self.predict(working_data, n_future=1)
            predictions.append(pred[0])
            
            # Update working data
            working_data = np.append(working_data, pred[0])
        
        return np.array(predictions)


def train_xgboost_model(demand_data, product_name="Product"):
    """
    Utility function to train XGBoost model on demand data
    
    Args:
        demand_data: Time series of demand values
        product_name: Name of product for display
    
    Returns:
        Trained model and evaluation metrics
    """
    print(f"\n{'='*50}")
    print(f"Training XGBoost Model for: {product_name}")
    print(f"{'='*50}")
    
    # Initialize and train model
    model = XGBoostDemandForecaster(n_lags=12, n_predictions=4, min_data_points=20)
    
    try:
        model.train(demand_data, epochs=100, verbose=0)
        
        # Evaluate
        metrics = model.evaluate(demand_data)
        
        print(f"\nModel Performance:")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        
        return model, metrics
    
    except Exception as e:
        print(f"Error training model: {e}")
        return None, None


def save_xgboost_model(model, filepath):
    """Save XGBoost model to disk"""
    import joblib
    
    try:
        # Save model using joblib
        model_data = {
            'n_lags': model.n_lags,
            'n_predictions': model.n_predictions,
            'actual_n_lags': model.actual_n_lags,
            'min_data_points': model.min_data_points,
            'scaler': model.scaler,
            'model': model.model
        }
        
        joblib.dump(model_data, filepath)
        print(f"XGBoost model saved to {filepath}")
        return True
    except Exception as e:
        print(f"Error saving XGBoost model: {e}")
        return False


def load_xgboost_model(filepath):
    """Load XGBoost model from disk"""
    import joblib
    
    try:
        model_data = joblib.load(filepath)
        
        # Create new model instance
        model = XGBoostDemandForecaster(
            n_lags=model_data['n_lags'],
            n_predictions=model_data['n_predictions'],
            min_data_points=model_data.get('min_data_points', 20)
        )
        
        # Load saved components
        model.scaler = model_data['scaler']
        model.model = model_data['model']
        model.actual_n_lags = model_data.get('actual_n_lags', model.n_lags)
        
        print(f"XGBoost model loaded from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading XGBoost model: {e}")
        return None


if __name__ == "__main__":
    # Test with synthetic data
    print("Testing XGBoost Model...")
    
    # Generate synthetic demand data
    np.random.seed(42)
    t = np.linspace(0, 50, 200)
    synthetic_demand = 100 + 20 * np.sin(t/5) + np.random.normal(0, 10, 200)
    
    # Train model
    model, metrics = train_xgboost_model(synthetic_demand, "Test Product")
    
    if model is not None:
        # Make predictions
        predictions = model.predict(synthetic_demand[-30:])
        print(f"\nSample predictions: {predictions[:4]}")
