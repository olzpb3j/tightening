# Runs on the gpu_cluster job cluster (15.4.x-gpu-ml-scala2.12, Standard_NC4as_T4_v3) — PyTorch
# ships preinstalled. spark is pre-configured when this runs on a Databricks cluster.
#
# Anomaly search over the tightening (ZG) curve data:
#   - ENT_TIGHTENING_ZG_VIEW    base data, every measurement (angle/torque curves as hex floats)
#   - ENT_TIGHTENING_ZG_FALSEOK measurements once suspected NOK but confirmed NOT real failures
#   - ENT_TIGHTENING_ZG_NOK     measurements confirmed as real (bad-from-the-start) failures
#
# NOK/FALSEOK give labeled example curves (label 1 / label 0). A small 1D-CNN is trained on
# them, then applied to VIEW rows whose UNITPROGRAMORIGINALPLANTID (unit + original program +
# plant, one column) never appears in either reference table — i.e. unit/program/plant groups
# nobody has ever reviewed for NOK/FALSEOK. Rows the model still scores as NOK-like are the
# anomalies: unreviewed measurements that look like real failures.

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

VIEW_TABLE = "snowflake_DB_TL_MFG_S.TL_MFG.ENT_TIGHTENING_ZG_VIEW"
NOK_TABLE = "snowflake_DB_TL_MFG_S.TL_MFG.ENT_TIGHTENING_ZG_NOK"
FALSEOK_TABLE = "snowflake_DB_TL_MFG_S.TL_MFG.ENT_TIGHTENING_ZG_FALSEOK"

CURVE_LEN = 128
BATCH_SIZE = 64
EPOCHS = 30
NOK_THRESHOLD = 0.5

CURVE_COLUMNS = """
    UNITID, PROGRAMID, UNITPROGRAMORIGINALPLANTID, RESULTID, RESULTDATETIME, UNITNAME, PROGRAMNAME,
    CAST(FINALANGLE AS DOUBLE) AS FINALANGLE, CAST(FINALTORQUE AS DOUBLE) AS FINALTORQUE,
    GRAPHANGLEHEX, GRAPHTORQUEHEX
"""
CURVE_COLUMNS_QUALIFIED = """
    v.UNITID, v.PROGRAMID, v.UNITPROGRAMORIGINALPLANTID, v.RESULTID, v.RESULTDATETIME, v.UNITNAME, v.PROGRAMNAME,
    CAST(v.FINALANGLE AS DOUBLE) AS FINALANGLE, CAST(v.FINALTORQUE AS DOUBLE) AS FINALTORQUE,
    v.GRAPHANGLEHEX, v.GRAPHTORQUEHEX
"""

def decode_curve(hex_str):
    """Hex string of concatenated 8-char groups -> little-endian float32 samples."""
    if not hex_str or len(hex_str) < 8:
        return np.zeros(1, dtype=np.float32)
    n = len(hex_str) // 8
    return np.frombuffer(bytes.fromhex(hex_str[: n * 8]), dtype="<f4")

def resample(curve, length=CURVE_LEN):
    """Linearly resample a 1D curve to a fixed length so curves of different durations compare."""
    if len(curve) < 2:
        return np.zeros(length, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(curve))
    x_new = np.linspace(0.0, 1.0, num=length)
    return np.interp(x_new, x_old, curve).astype(np.float32)

def build_features(angle_hex, torque_hex):
    """Pair of hex curves -> (2, CURVE_LEN) array: resampled angle + torque channels."""
    return np.stack([resample(decode_curve(angle_hex)), resample(decode_curve(torque_hex))])

class CurveClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        return self.head(self.conv(x).squeeze(-1)).squeeze(-1)

def load_table(table):
    return spark.sql(f"SELECT {CURVE_COLUMNS} FROM {table}").toPandas()

def curves_to_tensor(df):
    return np.stack(
        [build_features(r.GRAPHANGLEHEX, r.GRAPHTORQUEHEX) for r in df.itertuples()]
    )

def main():
    print("Betoltes: NOK es FALSEOK referenciatablak...")
    nok_df = load_table(NOK_TABLE)
    falseok_df = load_table(FALSEOK_TABLE)
    nok_df["label"] = 1.0
    falseok_df["label"] = 0.0
    train_df = pd.concat([nok_df, falseok_df], ignore_index=True)
    print(f"  NOK: {len(nok_df)} sor, FALSEOK: {len(falseok_df)} sor, tanito keszlet: {len(train_df)} sor")

    print("Gorbek dekodolasa es feature-epites a tanito adatokon...")
    X = curves_to_tensor(train_df).astype(np.float32)
    y = train_df["label"].to_numpy(dtype=np.float32)

    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-6
    X = (X - mean) / std

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Tanitas eszkoze: {device}")

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    split = max(1, int(len(idx) * 0.85))
    train_idx, val_idx = idx[:split], idx[split:]

    X_t = torch.tensor(X[train_idx], device=device)
    y_t = torch.tensor(y[train_idx], device=device)
    X_v = torch.tensor(X[val_idx], device=device)
    y_v = torch.tensor(y[val_idx], device=device)

    model = CurveClassifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    n = len(X_t)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=device)
        total_loss = 0.0
        for start in range(0, n, BATCH_SIZE):
            batch_idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(X_t[batch_idx]), y_t[batch_idx])
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(batch_idx)
        if (epoch + 1) % 5 == 0 or epoch == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                val_acc = (
                    ((torch.sigmoid(model(X_v)) > 0.5).float() == y_v).float().mean().item()
                    if len(X_v)
                    else float("nan")
                )
            print(f"  epoch {epoch + 1:2d}/{EPOCHS}  train_loss={total_loss / n:.4f}  val_acc={val_acc:.3f}")

    print("\nJeloltek keresese a VIEW tablaban (unitid+programid nem szerepel NOK-ban/FALSEOK-ban)...")
    candidates = spark.sql(
        f"""
        SELECT {CURVE_COLUMNS_QUALIFIED}
        FROM {VIEW_TABLE} v
        LEFT ANTI JOIN (
            SELECT DISTINCT UNITPROGRAMORIGINALPLANTID FROM {NOK_TABLE}
            UNION
            SELECT DISTINCT UNITPROGRAMORIGINALPLANTID FROM {FALSEOK_TABLE}
        ) known
        ON v.UNITPROGRAMORIGINALPLANTID = known.UNITPROGRAMORIGINALPLANTID
        """
    ).toPandas()

    print(f"  {len(candidates)} jelolt sor (olyan unit+program+uzem csoportbol, amit a referenciak nem ismernek)")

    if candidates.empty:
        print("Nincs olyan VIEW-rekord, amelynek UNITPROGRAMORIGINALPLANTID csoportja ne szerepelne a NOK/FALSEOK tablakban.")
        return

    print("Jeloltek pontozasa a betanitott modellel...")
    Xc = curves_to_tensor(candidates).astype(np.float32)
    Xc = (Xc - mean) / std
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(Xc, device=device))).cpu().numpy()

    candidates["nok_probability"] = probs
    anomalies = candidates[candidates["nok_probability"] > NOK_THRESHOLD].sort_values(
        "nok_probability", ascending=False
    )

    print(f"\n=== Talalt anomaliak: {len(anomalies)} / {len(candidates)} jelolt ===")
    if len(anomalies):
        cols = [
            "UNITID", "PROGRAMID", "UNITPROGRAMORIGINALPLANTID", "RESULTID", "RESULTDATETIME",
            "UNITNAME", "PROGRAMNAME", "FINALANGLE", "FINALTORQUE", "nok_probability",
        ]
        print(anomalies[cols].to_string(index=False))
    else:
        print("A jelolt rekordok kozul semelyik sem hasonlit a tanult NOK-mintazatra.")

if __name__ == "__main__":
    main()
