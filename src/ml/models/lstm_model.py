"""
Bidirectional LSTM with attention for time series prediction.
"""

from __future__ import annotations

import logging

import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class LSTMPricePredictor(nn.Module):
    """
    Bidirectional LSTM with multi-head attention.
    Output: [direction_logit, magnitude, confidence]
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 3,
        dropout: float = 0.2,
        num_heads: int = 8,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=True,
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.layer_norm = nn.LayerNorm(hidden_size * 2)

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 64),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(64, 1),  # Predict return magnitude
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len, features)
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Self-attention over sequence
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out = self.layer_norm(attn_out + lstm_out)  # Residual connection

        # Use last timestep
        final = attn_out[:, -1, :]  # (batch, hidden*2)
        return self.fc(final)  # (batch, 1)


class LSTMPredictor:
    """Training and inference wrapper for the LSTM model."""

    def __init__(self, input_size: int, device: str = "cpu", **kwargs):
        self.device = torch.device(device)
        self.model = LSTMPricePredictor(input_size=input_size, **kwargs).to(self.device)
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.is_trained = False

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        patience: int = 15,
    ):
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=learning_rate, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)

        X_t = torch.FloatTensor(X_train).to(self.device)
        y_t = torch.FloatTensor(y_train).unsqueeze(-1).to(self.device)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        dataset = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        # H4: Pre-allocate validation tensors outside the epoch loop to avoid
        # repeated NumPy→Tensor conversions and device transfers every epoch.
        X_v = y_v = None
        if X_val is not None:
            X_v = torch.FloatTensor(X_val).to(self.device)
            y_v = torch.FloatTensor(y_val).unsqueeze(-1).to(self.device)

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            for batch_X, batch_y in loader:
                self.optimizer.zero_grad()
                pred = self.model(batch_X)
                loss = self.criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_loss += loss.item()

            scheduler.step()

            # Validation
            if X_v is not None:
                self.model.eval()
                with torch.no_grad():
                    val_pred = self.model(X_v)
                    val_loss = self.criterion(val_pred, y_v).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logger.info(f"LSTM early stopping at epoch {epoch}")
                        break

            if (epoch + 1) % 20 == 0:
                logger.info(f"LSTM Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(loader):.6f}")

        if best_state:
            self.model.load_state_dict(best_state)
        self.is_trained = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            pred = self.model(X_t)
            return pred.cpu().numpy().flatten()

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)

    def load(self, path: str):
        self.model.load_state_dict(
            torch.load(path, map_location=self.device, weights_only=True)
        )
        self.is_trained = True
