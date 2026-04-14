"""
LSTM Model for Demand Forecasting
Enhanced version with improved architecture and performance optimizations
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (LSTM, Dense, Dropout, GRU, BatchNormalization, 
                                       Bidirectional, Conv1D, MaxPooling1D, Flatten)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class LSTMDemandForecaster:
    def __init__(self, sequence_length=14, n_predictions=4, lstm_units=64):
        self.sequence_length = sequence_length
        self.n_predictions = n_predictions
        self.lstm_units = lstm_units
        self.models = []
        self.scaler = StandardScaler()
        self.is_small_data = False
        
    def prepare_data(self, data):
        """Prepare data with proper normalization"""
        data = np.array(data).flatten().astype(float)
        
        if len(data[data > 0]) == 0:
            return data, np.zeros_like(data)
        
        median_val = np.median(data[data > 0])
        data = np.where(data <= 0, median_val * 0.1, data)
        
        Q1, Q3 = np.percentile(data, [25, 75])
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        data = np.clip(data, lower_bound, upper_bound)
        
        data_log = np.log(data + 1e-8)
        data_scaled = self.scaler.fit_transform(data_log.reshape(-1, 1)).flatten()
        
        return data, data_scaled
    
    def create_features(self, data_scaled):
        """Create lag features for models"""
        X, y = [], []
        
        for i in range(len(data_scaled) - self.sequence_length - self.n_predictions + 1):
            seq = data_scaled[i:i + self.sequence_length]
            
            features = list(seq)
            features.append(np.mean(seq))
            features.append(np.std(seq))
            features.append(np.min(seq))
            features.append(np.max(seq))
            features.append(np.median(seq))
            
            if self.sequence_length > 1:
                features.append(seq[-1] - seq[0])
                features.append(seq[-1] - seq[-2])
            
            if self.sequence_length >= 7:
                features.append(seq[-1] - seq[-7] if len(seq) >= 7 else 0)
            
            ema_span = min(self.sequence_length, 7)
            if len(seq) >= ema_span:
                weights = np.exp(np.linspace(0, 1, ema_span))
                weights /= weights.sum()
                features.append(np.convolve(seq, weights, mode='valid')[0])
            
            X.append(features)
            y.append(data_scaled[i + self.sequence_length:i + self.sequence_length + self.n_predictions])
        
        return np.array(X), np.array(y)
    
    def _create_lstm_model(self, use_bidirectional=False):
        """Create LSTM model"""
        inputs = tf.keras.Input(shape=(self.sequence_length, 1))
        x = inputs
        
        if self.is_small_data:
            x = LSTM(self.lstm_units, activation='tanh')(x)
            x = Dropout(0.1)(x)
        else:
            if use_bidirectional:
                x = Bidirectional(LSTM(self.lstm_units, activation='tanh', return_sequences=True))(x)
                x = Dropout(0.2)(x)
                x = Bidirectional(LSTM(self.lstm_units // 2, activation='tanh'))(x)
            else:
                x = LSTM(self.lstm_units, activation='tanh', return_sequences=True)(x)
                x = Dropout(0.2)(x)
                x = LSTM(self.lstm_units // 2, activation='tanh')(x)
            x = Dropout(0.2)(x)
            
        x = Dense(16, activation='relu', kernel_regularizer=l2(0.01))(x)
        outputs = Dense(self.n_predictions)(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        optimizer = Adam(learning_rate=0.0005)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def _create_gru_model(self, use_bidirectional=False):
        """Create GRU model"""
        inputs = tf.keras.Input(shape=(self.sequence_length, 1))
        x = inputs
        
        if self.is_small_data:
            x = GRU(self.lstm_units, activation='tanh')(x)
            x = Dropout(0.1)(x)
        else:
            if use_bidirectional:
                x = Bidirectional(GRU(self.lstm_units, activation='tanh', return_sequences=True))(x)
                x = Dropout(0.2)(x)
                x = Bidirectional(GRU(self.lstm_units // 2, activation='tanh'))(x)
            else:
                x = GRU(self.lstm_units, activation='tanh', return_sequences=True)(x)
                x = Dropout(0.2)(x)
                x = GRU(self.lstm_units // 2, activation='tanh')(x)
            x = Dropout(0.2)(x)
            
        x = Dense(16, activation='relu', kernel_regularizer=l2(0.01))(x)
        outputs = Dense(self.n_predictions)(x)
        
        model = tf.keras.Model(inputs=inputs, outputs=outputs)
        optimizer = Adam(learning_rate=0.0005)
        model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
        
        return model
    
    def train(self, data, epochs=100, batch_size=16, validation_split=0.2, verbose=0):
        """Train ensemble of models"""
        if len(data) < 50:
            self.is_small_data = True
            epochs = max(epochs, 200) # Give it more time to fit on small dataset
            
        data_orig, data_scaled = self.prepare_data(data)
        
        min_required = self.sequence_length + self.n_predictions + 10
        if len(data_scaled) < min_required:
            self.sequence_length = max(2, min(14, len(data_scaled) - self.n_predictions - 2))
            print(f"Adjusted sequence_length to: {self.sequence_length}")
        
        X, y = self.create_features(data_scaled)
        
        if len(X) < 10:
            self.sequence_length = max(2, len(data_scaled) - self.n_predictions - 2)
            X, y = self.create_features(data_scaled)
        
        print(f"Training data shape: X={X.shape}, y={y.shape}")
        
        self.models = []
        
        early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, mode='min', min_delta=0.001)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001, mode='min')
        
        # Model 1: Ridge Regression
        try:
            ridge = Ridge(alpha=0.5)
            ridge.fit(X, y)
            self.models.append(('Ridge', ridge))
            print("Trained Ridge model")
        except Exception as e:
            print(f"Ridge error: {e}")
        
        # Model 2: Random Forest
        try:
            rf = RandomForestRegressor(n_estimators=100, max_depth=7, random_state=42, min_samples_split=3)
            rf.fit(X, y)
            self.models.append(('RF', rf))
            print("Trained Random Forest model")
        except Exception as e:
            print(f"RF error: {e}")
        
        # Model 3: Gradient Boosting
        try:
            gb = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42, learning_rate=0.08, subsample=0.8)
            gb.fit(X, y)
            self.models.append(('GB', gb))
            print("Trained Gradient Boosting model")
        except Exception as e:
            print(f"GB error: {e}")
        
        # Model 4: LSTM
        try:
            X_lstm = X[:, :self.sequence_length].reshape(-1, self.sequence_length, 1)
            lstm = self._create_lstm_model(use_bidirectional=True)
            lstm.fit(X_lstm, y, epochs=min(epochs, 150), batch_size=32, validation_split=validation_split, callbacks=[early_stop, reduce_lr], verbose=0)
            self.models.append(('LSTM', lstm))
            print("Trained LSTM model")
        except Exception as e:
            print(f"LSTM error: {e}")
        
        # Model 5: GRU
        try:
            X_gru = X[:, :self.sequence_length].reshape(-1, self.sequence_length, 1)
            gru = self._create_gru_model(use_bidirectional=True)
            gru.fit(X_gru, y, epochs=min(epochs, 100), batch_size=batch_size, validation_split=validation_split, callbacks=[early_stop, reduce_lr], verbose=0)
            self.models.append(('GRU', gru))
            print("Trained GRU model")
        except Exception as e:
            print(f"GRU error: {e}")
        
        print(f"Total models in ensemble: {len(self.models)}")
        
    def _create_features_for_prediction(self, data_scaled):
        """Create features for prediction"""
        seq = data_scaled[-self.sequence_length:]
        
        features = list(seq)
        features.append(np.mean(seq))
        features.append(np.std(seq))
        features.append(np.min(seq))
        features.append(np.max(seq))
        features.append(np.median(seq))
        
        if self.sequence_length > 1:
            features.append(seq[-1] - seq[0])
            features.append(seq[-1] - seq[-2])
        
        if self.sequence_length >= 7 and len(seq) >= 7:
            features.append(seq[-1] - seq[-7])
        
        ema_span = min(self.sequence_length, 7)
        if len(seq) >= ema_span:
            weights = np.exp(np.linspace(0, 1, ema_span))
            weights /= weights.sum()
            features.append(np.convolve(seq, weights, mode='valid')[0])
        
        return np.array(features).reshape(1, -1)
    
    def predict_single(self, model, name, data_scaled):
        """Predict with a single model"""
        try:
            if name in ['Ridge', 'RF', 'GB']:
                features = self._create_features_for_prediction(data_scaled)
                pred_scaled = model.predict(features)[0]
            else:
                X = data_scaled[-self.sequence_length:].reshape(1, self.sequence_length, 1)
                pred_scaled = model.predict(X, verbose=0)[0]
            
            return pred_scaled
        except Exception as e:
            print(f"Prediction error ({name}): {e}")
            return np.zeros(self.n_predictions)
    
    def predict(self, data, n_future=None):
        """Ensemble prediction"""
        if n_future is None:
            n_future = self.n_predictions
        
        data = np.array(data).flatten()
        data_clean = np.where(data <= 0, np.median(data[data > 0]) * 0.1, data)
        data_log = np.log(data_clean + 1e-8)
        data_scaled = self.scaler.transform(data_log.reshape(-1, 1)).flatten()
        
        if len(self.models) == 0:
            return np.zeros(n_future)
        
        all_preds = []
        
        for name, model in self.models:
            try:
                pred = self.predict_single(model, name, data_scaled)
                all_preds.append(pred[:n_future])
            except Exception as e:
                pass
        
        if len(all_preds) == 0:
            return np.zeros(n_future)
        
        pred_avg = np.mean(all_preds, axis=0)
        pred_log = self.scaler.inverse_transform(pred_avg.reshape(-1, 1)).flatten()
        pred = np.exp(pred_log)
        
        return np.maximum(pred[:n_future], 0)
    
    def evaluate(self, data):
        """Evaluate model - FIXED version"""
        data = np.array(data).flatten()
        
        if len(data) < 10:
            return {'mse': 0, 'rmse': 0, 'mae': 0, 'mape': 0}
        
        # Use fit_transform to properly scale data (same as training)
        data_orig, data_scaled = self.prepare_data(data)
        
        X, y = self.create_features(data_scaled)
        
        if len(X) == 0:
            return {'mse': 0, 'rmse': 0, 'mae': 0, 'mape': 0}
        
        # Get predictions using full data sequence
        y_pred = []
        for i in range(len(X)):
            seq_data = data_scaled[i:i + self.sequence_length + self.n_predictions]
            if len(seq_data) >= self.sequence_length + self.n_predictions:
                all_preds = []
                for name, model in self.models:
                    try:
                        p = self.predict_single(model, name, seq_data)
                        all_preds.append(p)
                    except:
                        pass
                if all_preds:
                    y_pred.append(np.mean(all_preds, axis=0))
                else:
                    y_pred.append(np.zeros(self.n_predictions))
            else:
                y_pred.append(np.zeros(self.n_predictions))
        
        y_pred = np.array(y_pred)
        
        # Inverse transform predictions
        y_pred_flat = y_pred.flatten()
        y_pred_log = self.scaler.inverse_transform(y_pred_flat.reshape(-1, 1)).flatten()
        y_pred_final = np.exp(y_pred_log)
        
        # Inverse transform actual values
        y_actual_flat = y.flatten()
        y_actual_log = self.scaler.inverse_transform(y_actual_flat.reshape(-1, 1)).flatten()
        y_actual = np.exp(y_actual_log)
        
        # Ensure same length
        min_len = min(len(y_actual), len(y_pred_final))
        y_actual = y_actual[:min_len]
        y_pred_final = y_pred_final[:min_len]
        
        mse = mean_squared_error(y_actual, y_pred_final)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_actual, y_pred_final)
        
        mask = y_actual > 0
        if mask.sum() > 0:
            mape = np.mean(np.abs((y_actual[mask] - y_pred_final[mask]) / y_actual[mask])) * 100
        else:
            mape = 0
        
        return {'mse': mse, 'rmse': rmse, 'mae': mae, 'mape': mape}
    
    def forecast_future(self, data, n_weeks=12):
        """Multi-step forecast"""
        data = np.array(data).flatten()
        predictions = []
        
        current = data.copy()
        
        for _ in range(n_weeks):
            pred = self.predict(current, n_future=1)
            predictions.append(pred[0])
            current = np.append(current[1:], max(0, pred[0]))
        
        return np.array(predictions)


def train_lstm_model(demand_data, product_name="Product", sequence_length=7, epochs=100, batch_size=16):
    """Train LSTM model with improved parameters"""
    print(f"\n{'='*50}")
    print(f"Training LSTM Model for: {product_name}")
    print(f"{'='*50}")
    
    model = LSTMDemandForecaster(
        sequence_length=sequence_length,
        n_predictions=4,
        lstm_units=32
    )
    
    try:
        model.train(demand_data, epochs=epochs, batch_size=batch_size, verbose=0)
        metrics = model.evaluate(demand_data)
        
        print(f"\nModel Performance:")
        print(f"  RMSE: {metrics['rmse']:.2f}")
        print(f"  MAE: {metrics['mae']:.2f}")
        print(f"  MAPE: {metrics['mape']:.2f}%")
        
        return model, metrics
    
    except Exception as e:
        print(f"Error training model: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def save_lstm_model(model, filepath):
    """Save LSTM model to disk"""
    import joblib
    
    try:
        model_data = {
            'sequence_length': model.sequence_length,
            'n_predictions': model.n_predictions,
            'scaler': model.scaler,
            'models': model.models
        }
        
        joblib.dump(model_data, filepath)
        print(f"LSTM model saved to {filepath}")
        return True
    except Exception as e:
        print(f"Error saving LSTM model: {e}")
        return False


def load_lstm_model(filepath):
    """Load LSTM model from disk"""
    import joblib
    
    try:
        model_data = joblib.load(filepath)
        
        model = LSTMDemandForecaster(
            sequence_length=model_data['sequence_length'],
            n_predictions=model_data['n_predictions']
        )
        
        model.scaler = model_data['scaler']
        model.models = model_data['models']
        
        print(f"LSTM model loaded from {filepath}")
        return model
    except Exception as e:
        print(f"Error loading LSTM model: {e}")
        return None
