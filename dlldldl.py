import warnings


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline


def main():

    df = pd.read_csv("C:\mo\project\practice\AmesHousing.csv")
    df.columns = df.columns.str.strip()

    TARGET = "SalePrice"

    print(f"Строк: {df.shape[0]}, Колонок: {df.shape[1]}")
    print(f"Целевая переменная: {TARGET}")

    print("\n" + "=" * 60)
    print("  1. ОЧИСТКА ДАННЫХ ОТ ПРОПУСКОВ")
    print("=" * 60)

    none_cols = [
        "Alley", "PoolQC", "Fence", "MiscFeature",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "FireplaceQu", "MasVnrType",
    ]
    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    zero_cols = [
        "BsmtFullBath", "BsmtHalfBath", "BsmtFinSF1", "BsmtFinSF2",
        "BsmtUnfSF", "TotalBsmtSF",
        "GarageArea", "GarageCars", "GarageYrBlt",
        "MasVnrArea",
    ]
    for col in zero_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
        df["LotFrontage"] = pd.to_numeric(df["LotFrontage"], errors="coerce")
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )
        df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    misc_cols = ["MSZoning", "Electrical", "Functional", "SaleType",
                 "Exterior1st", "Exterior2nd", "KitchenQual", "Utilities"]
    for col in misc_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
    for col in cat_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].fillna("Unknown")

    print(f"Пропусков после очистки: {df.isna().sum().sum()}")

    print("\n" + "=" * 60)
    print("  2. ONE-HOT ENCODING")
    print("=" * 60)

    cat_features = df.select_dtypes(include=["object"]).columns.tolist()
    if TARGET in cat_features:
        cat_features.remove(TARGET)

    df_encoded = pd.get_dummies(df, columns=cat_features, drop_first=True)
    bool_cols = df_encoded.select_dtypes(include=["bool"]).columns
    df_encoded[bool_cols] = df_encoded[bool_cols].astype(int)

    print(f"Признаков после OHE: {df_encoded.shape[1]}")

    X = df_encoded.drop(columns=[TARGET])
    y = df_encoded[TARGET].astype(float)
    X = X.fillna(0)


    print("\n" + "=" * 60)
    print("  3. RIDGE — ТОП-10 ПРИЗНАКОВ")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    ridge = Ridge(alpha=100)
    ridge.fit(X_train_sc, y_train)

    coef_series = pd.Series(np.abs(ridge.coef_), index=X.columns)
    top10 = coef_series.nlargest(10)

    print("Топ-10 признаков по коэффициенту Ridge:")
    for name, val in top10.items():
        print(f"  {name:<40} {val:>10.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    top10.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("Топ-10 признаков Ridge (|коэффициент|)", fontsize=13)
    ax.set_xlabel("|Коэффициент|")
    plt.tight_layout()
    plt.close()


    print("\n" + "=" * 60)
    print("  4. АНАЛИЗ АНОМАЛИЙ")
    print("=" * 60)

    area_col = "GrLivArea" if "GrLivArea" in df.columns else "Gr Liv Area"
    df_vis = df[[area_col, TARGET]].copy().dropna()

    z_area = np.abs(stats.zscore(df_vis[area_col]))
    z_price = np.abs(stats.zscore(df_vis[TARGET]))
    mask_z = (z_area > 3) | (z_price > 3)
    outliers_z = df_vis[mask_z]
    print(f"Z-score: найдено аномалий = {mask_z.sum()}")

    def iqr_mask(series):
        Q1, Q3 = series.quantile(0.25), series.quantile(0.75)
        IQR = Q3 - Q1
        return (series < Q1 - 1.5 * IQR) | (series > Q3 + 1.5 * IQR)

    mask_iqr = iqr_mask(df_vis[area_col]) | iqr_mask(df_vis[TARGET])
    outliers_iqr = df_vis[mask_iqr]
    print(f"IQR: найдено аномалий = {mask_iqr.sum()}")

    iso = IsolationForest(contamination=0.02, random_state=42)
    preds_iso = iso.fit_predict(df_vis[[area_col, TARGET]])
    mask_iso = preds_iso == -1
    outliers_iso = df_vis[mask_iso]
    print(f"Isolation Forest: найдено аномалий = {mask_iso.sum()}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    titles = ["Z-score", "IQR", "Isolation Forest"]
    masks  = [mask_z, mask_iqr, mask_iso]

    for ax, title, mask in zip(axes, titles, masks):
        normal = df_vis[~mask]
        anomaly = df_vis[mask]
        ax.scatter(normal[area_col], normal[TARGET],
                   alpha=0.4, s=15, color="#4C72B0", label="Норма")
        ax.scatter(anomaly[area_col], anomaly[TARGET],
                   alpha=0.9, s=40, color="#C44E52", label="Аномалия", zorder=5)
        ax.set_xlabel("Жилая площадь (кв.фут)")
        ax.set_ylabel("Цена ($)")
        ax.set_title(f"Аномалии: {title}")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("anomalies.png", dpi=120)
    plt.close()
    print("→ Сохранено: anomalies.png")

    def quick_ridge_r2(X_df, y_ser):
        Xtr, Xte, ytr, yte = train_test_split(X_df, y_ser, test_size=0.2, random_state=42)
        sc = StandardScaler()
        r = Ridge(alpha=100)
        r.fit(sc.fit_transform(Xtr), ytr)
        pred = r.predict(sc.transform(Xte))
        return r2_score(yte, pred), np.sqrt(mean_squared_error(yte, pred))

    X_num = df_vis[[area_col]].copy()
    r2_before, rmse_before = quick_ridge_r2(X_num, df_vis[TARGET])

    clean_idx = ~mask_z
    r2_after,  rmse_after  = quick_ridge_r2(X_num[clean_idx], df_vis[TARGET][clean_idx])

    print(f"\nКачество простой регрессии (GrLivArea → SalePrice):")
    print(f"  До  удаления аномалий: R²={r2_before:.4f}, RMSE={rmse_before:,.0f}")
    print(f"  После удаления:        R²={r2_after:.4f},  RMSE={rmse_after:,.0f}")


    print("\n" + "=" * 60)
    print("  5. СЕГМЕНТАЦИЯ (K-Means, 5 сегментов)")
    print("=" * 60)

    cluster_features = [
        c for c in ["GrLivArea", "TotalBsmtSF", "GarageArea",
                    "OverallQual", "YearBuilt", "LotArea"]
        if c in df.columns
    ]

    X_clust = df[cluster_features].copy()
    for col in cluster_features:
        X_clust[col] = pd.to_numeric(X_clust[col], errors="coerce").fillna(
            X_clust[col].median() if X_clust[col].dtype != object else 0
        )

    sc_clust = StandardScaler()
    X_clust_sc = sc_clust.fit_transform(X_clust)

    inertias = []
    K_range = range(2, 9)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_clust_sc)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(K_range), inertias, "bo-")
    ax.set_xlabel("Количество кластеров K")
    ax.set_ylabel("Inertia (сумма квадратов)")
    ax.set_title("Elbow-метод для выбора K")
    plt.tight_layout()
    plt.savefig("elbow.png", dpi=120)
    plt.close()

    kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
    df["Segment"] = kmeans.fit_predict(X_clust_sc)

    seg_stats = df.groupby("Segment")[[TARGET, "GrLivArea", "OverallQual"]].mean().round(0)
    print("Средние характеристики сегментов:")
    print(seg_stats.to_string())

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]
    for seg in range(5):
        mask_seg = df["Segment"] == seg
        ax.scatter(df.loc[mask_seg, "GrLivArea"],
                   df.loc[mask_seg, TARGET],
                   alpha=0.5, s=15, color=colors[seg],
                   label=f"Сегмент {seg}")
    ax.set_xlabel("Жилая площадь (кв.фут)")
    ax.set_ylabel("Цена ($)")
    ax.set_title("Сегментация домов (K-Means, K=5)")
    ax.legend()
    plt.tight_layout()
    plt.close()

    print("\n" + "=" * 60)
    print("  6. PCA + РЕГРЕССИЯ")
    print("=" * 60)

    num_features = X.select_dtypes(include=[np.number]).columns.tolist()
    X_num_all = X[num_features].fillna(0)

    pca_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca",    PCA(n_components=0.95, random_state=42)),  # сохраняем 95% дисперсии
    ])

    Xtr, Xte, ytr, yte = train_test_split(X_num_all, y, test_size=0.2, random_state=42)
    Xtr_pca = pca_pipe.fit_transform(Xtr)
    Xte_pca = pca_pipe.transform(Xte)

    n_components = pca_pipe.named_steps["pca"].n_components_
    expl_var = pca_pipe.named_steps["pca"].explained_variance_ratio_.sum()
    print(f"PCA: компонент={n_components}, объяснённая дисперсия={expl_var:.3f}")

    rf_pca = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_pca.fit(Xtr_pca, ytr)
    pred_pca = rf_pca.predict(Xte_pca)
    r2_pca   = r2_score(yte, pred_pca)
    rmse_pca = np.sqrt(mean_squared_error(yte, pred_pca))
    print(f"RandomForest на PCA: R²={r2_pca:.4f}, RMSE={rmse_pca:,.0f}")

    rf_raw = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    rf_raw.fit(scaler.fit_transform(Xtr), ytr)
    pred_raw = rf_raw.predict(scaler.transform(Xte))
    r2_raw   = r2_score(yte, pred_raw)
    rmse_raw = np.sqrt(mean_squared_error(yte, pred_raw))
    print(f"RandomForest без PCA: R²={r2_raw:.4f}, RMSE={rmse_raw:,.0f}")

    evr = pca_pipe.named_steps["pca"].explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(np.cumsum(evr), color="#4C72B0")
    ax.axhline(0.95, color="red", linestyle="--", label="95%")
    ax.set_xlabel("Число компонент")
    ax.set_ylabel("Накопленная объяснённая дисперсия")
    ax.set_title("PCA: объяснённая дисперсия")
    ax.legend()
    plt.tight_layout()
    plt.close()
    print("\n" + "=" * 60)
    print("  7. ВРЕМЕННОЙ АНАЛИЗ ЦЕН")
    print("=" * 60)

    time_cols = ["YrSold", "MoSold", "YearBuilt", "YearRemodAdd"]
    for c in time_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "YrSold" in df.columns and "YearBuilt" in df.columns:
        df["HouseAge"]      = df["YrSold"] - df["YearBuilt"]
        df["HouseAge"]      = df["HouseAge"].clip(lower=0)
        print("Создан признак HouseAge (возраст дома на момент продажи)")

    if "YrSold" in df.columns and "YearRemodAdd" in df.columns:
        df["YearsSinceRem"] = df["YrSold"] - df["YearRemodAdd"]
        df["YearsSinceRem"] = df["YearsSinceRem"].clip(lower=0)
        print("Создан признак YearsSinceRem (лет с последнего ремонта)")

    yearly = df.groupby("YrSold")[TARGET].agg(["median", "mean", "count"])
    print("\nСредняя / медианная цена по годам:")
    print(yearly.to_string())

    if 2007 in yearly.index and 2008 in yearly.index:
        drop_pct = (yearly.loc[2008, "median"] - yearly.loc[2007, "median"]) \
                   / yearly.loc[2007, "median"] * 100
        print(f"\nИзменение медианной цены 2007→2008: {drop_pct:+.1f}%")

    season_map = {
        12: "Зима", 1: "Зима", 2: "Зима",
        3: "Весна", 4: "Весна", 5: "Весна",
        6: "Лето",  7: "Лето",  8: "Лето",
        9: "Осень", 10: "Осень", 11: "Осень",
    }
    df["Season"] = df["MoSold"].map(season_map)
    season_price = df.groupby("Season")[TARGET].median()
    print("\nМедианная цена по сезонам:")
    print(season_price.to_string())

    fig = plt.figure(figsize=(16, 10))
    gs  = gridspec.GridSpec(2, 2, figure=fig)
    ax1 = fig.add_subplot(gs[0, 0])
    yearly["median"].plot(ax=ax1, marker="o", color="#4C72B0")
    ax1.axvspan(2007.5, 2009.5, alpha=0.15, color="red", label="Кризис 2008")
    ax1.set_title("Медианная цена по годам")
    ax1.set_ylabel("$")
    ax1.legend()

    ax2 = fig.add_subplot(gs[0, 1])
    monthly = df.groupby("MoSold")[TARGET].median()
    monthly.plot(ax=ax2, marker="o", color="#DD8452")
    ax2.set_title("Медианная цена по месяцам")
    ax2.set_xlabel("Месяц")
    ax2.set_ylabel("$")
    ax2.set_xticks(range(1, 13))

    ax3 = fig.add_subplot(gs[1, 0])
    order = ["Зима", "Весна", "Лето", "Осень"]
    season_vals = [season_price.get(s, 0) for s in order]
    ax3.bar(order, season_vals, color=["#8172B2", "#55A868", "#DD8452", "#C44E52"])
    ax3.set_title("Медианная цена по сезонам")
    ax3.set_ylabel("$")

    ax4 = fig.add_subplot(gs[1, 1])
    if "HouseAge" in df.columns:
        ax4.scatter(df["HouseAge"], df[TARGET], alpha=0.3, s=10, color="#4C72B0")
        ax4.set_title("Возраст дома vs Цена")
        ax4.set_xlabel("Возраст дома (лет)")
        ax4.set_ylabel("$")

    plt.suptitle("Временной анализ цен (Ames Housing 2006–2010)", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig("time_analysis.png", dpi=120)
    plt.close()


main()

