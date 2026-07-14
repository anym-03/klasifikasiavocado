# ============================================================
# KLASIFIKASI KEMATANGAN ALPUKAT BERBASIS RANDOM FOREST
# DENGAN ANALISIS FEATURE IMPORTANCE
# ============================================================

# Tahap 1. Import Library
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.inspection import permutation_importance

warnings.filterwarnings("ignore")

# ============================================================
# Konfigurasi Gaya Visualisasi Akademik
# ============================================================

# Palet warna akademik (biru-biru tua, umum di jurnal ilmiah)
ACAD_PALETTE  = ["#2166AC", "#4393C3", "#92C5DE", "#F4A582", "#D6604D", "#B2182B"]
ACAD_SINGLE   = "#2166AC"   # warna tunggal dominan
ACAD_CMAP     = "Blues"     # colormap untuk heatmap
ACAD_CMAP_CM  = "Blues"     # colormap untuk confusion matrix

sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams.update({
    # font
    "font.family"       : "DejaVu Sans",
    "axes.titlesize"    : 14,
    "axes.titleweight"  : "bold",
    "axes.titlepad"     : 12,
    "axes.labelsize"    : 12,
    "axes.labelweight"  : "bold",
    "xtick.labelsize"   : 10,
    "ytick.labelsize"   : 10,
    "legend.fontsize"   : 10,
    "legend.title_fontsize": 11,
    # grid
    "axes.grid"         : True,
    "grid.linestyle"    : "--",
    "grid.linewidth"    : 0.6,
    "grid.alpha"        : 0.7,
    # spines
    "axes.spines.top"   : False,
    "axes.spines.right" : False,
    # figure
    "figure.facecolor"  : "white",
    "axes.facecolor"    : "white",
    "savefig.dpi"       : 300,
    "savefig.bbox"      : "tight",
    "savefig.facecolor" : "white",
})


# ============================================================
# Tahap 2. Konfigurasi Folder dan File
# ============================================================

DATA_PATH = "avocado_ripeness_dataset.csv"

OUTPUT_DIR = "outputs"
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

for folder in [OUTPUT_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR]:
    os.makedirs(folder, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20


# ============================================================
# Tahap 3. Fungsi Bantuan
# ============================================================

def save_table(df, filename):
    path = os.path.join(TABLE_DIR, filename)
    df.to_excel(path, index=False)
    print(f"Tabel tersimpan: {path}")


def save_figure(filename):
    path = os.path.join(FIGURE_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Grafik tersimpan: {path}")


def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def get_onehot_encoder():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def clean_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )
    return df


# ============================================================
# Tahap 4. Load Dataset
# ============================================================

print_section("Tahap 4. Load Dataset")

df = pd.read_csv(DATA_PATH)
df = clean_column_names(df)

print("Ukuran dataset:", df.shape)
print("\n5 data pertama:")
print(df.head())

required_columns = [
    "firmness",
    "hue",
    "saturation",
    "brightness",
    "color_category",
    "sound_db",
    "weight_g",
    "size_cm3",
    "ripeness"
]

missing_required = [col for col in required_columns if col not in df.columns]

if missing_required:
    raise ValueError(f"Kolom ini tidak ditemukan dalam dataset: {missing_required}")

target_col = "ripeness"


# ============================================================
# Tahap 5. Pemeriksaan Awal Dataset
# ============================================================

print_section("Tahap 5. Pemeriksaan Awal Dataset")

dataset_structure = pd.DataFrame({
    "column_name": df.columns,
    "data_type": df.dtypes.astype(str).values,
    "non_null_count": df.notna().sum().values,
    "missing_count": df.isna().sum().values,
    "unique_count": df.nunique().values
})

print(dataset_structure)
save_table(dataset_structure, "tabel_1_struktur_dataset.xlsx")

missing_table = pd.DataFrame({
    "column_name": df.columns,
    "missing_count": df.isna().sum().values,
    "missing_percentage": (df.isna().mean().values * 100).round(2)
})

duplicate_count = df.duplicated().sum()

duplicate_table = pd.DataFrame({
    "indicator": ["jumlah_duplikasi"],
    "value": [duplicate_count]
})

save_table(missing_table, "tabel_2_missing_value.xlsx")
save_table(duplicate_table, "tabel_3_duplikasi.xlsx")

class_distribution = (
    df[target_col]
    .value_counts()
    .reset_index()
)

class_distribution.columns = ["ripeness", "count"]
class_distribution["percentage"] = (
    class_distribution["count"] / class_distribution["count"].sum() * 100
).round(2)

print("\nDistribusi kelas:")
print(class_distribution)

save_table(class_distribution, "tabel_4_distribusi_kelas.xlsx")


# ============================================================
# Tahap 6. Statistik Deskriptif
# ============================================================

print_section("Tahap 6. Statistik Deskriptif")

numeric_cols = [
    "firmness",
    "hue",
    "saturation",
    "brightness",
    "sound_db",
    "weight_g",
    "size_cm3"
]

categorical_cols = ["color_category"]

descriptive_stats = df[numeric_cols].describe().T.reset_index()
descriptive_stats = descriptive_stats.rename(columns={"index": "feature"})

print(descriptive_stats)
save_table(descriptive_stats, "tabel_5_statistik_deskriptif_numerik.xlsx")

group_stats = (
    df.groupby(target_col)[numeric_cols]
    .agg(["mean", "median", "std", "min", "max"])
)

group_stats.columns = [
    f"{feature}_{stat}" for feature, stat in group_stats.columns
]

group_stats = group_stats.reset_index()

print("\nStatistik fitur berdasarkan kelas ripeness:")
print(group_stats)

save_table(group_stats, "tabel_6_statistik_per_kelas_ripeness.xlsx")


# ============================================================
# Tahap 7. Visualisasi EDA
# ============================================================

print_section("Tahap 7. Visualisasi EDA")

# Grafik 1. Distribusi kelas ripeness
class_distribution_plot = df[target_col].value_counts().sort_index()
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(
    class_distribution_plot.index,
    class_distribution_plot.values,
    color=ACAD_PALETTE[:len(class_distribution_plot)],
    edgecolor="white",
    linewidth=0.8,
    width=0.6
)
for bar in bars:
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{int(bar.get_height())}",
        ha="center", va="bottom",
        fontsize=10, fontweight="bold"
    )
ax.set_title("Class Distribution of Avocado Ripeness")
ax.set_xlabel("Ripeness Class")
ax.set_ylabel("Number of Samples")
ax.yaxis.set_major_locator(mticker.MaxNLocator(integer=True))
plt.xticks(rotation=30, ha="right")
save_figure("grafik_1_distribusi_kelas_ripeness.png")


# Grafik 2. Histogram setiap fitur numerik
for col in numeric_cols:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        df[col], bins=20,
        color=ACAD_SINGLE, edgecolor="white",
        linewidth=0.6, alpha=0.90
    )
    ax.set_title(f"Distribution of Feature: {col.replace('_', ' ').title()}")
    ax.set_xlabel(col.replace("_", " ").title())
    ax.set_ylabel("Frequency")
    save_figure(f"grafik_histogram_{col}.png")


# Grafik 3. Boxplot fitur numerik berdasarkan ripeness
for col in numeric_cols:
    fig, ax = plt.subplots(figsize=(10, 6))
    labels_sorted = sorted(df[target_col].unique())
    data_by_class = [
        df[df[target_col] == label][col].values
        for label in labels_sorted
    ]
    bp = ax.boxplot(
        data_by_class,
        labels=labels_sorted,
        patch_artist=True,
        notch=False,
        widths=0.5,
        medianprops=dict(color="#B2182B", linewidth=2),
        whiskerprops=dict(linestyle="--", linewidth=1, color="#555555"),
        capprops=dict(linewidth=1.5, color="#555555"),
        flierprops=dict(marker="o", markersize=4,
                        markerfacecolor="#92C5DE", alpha=0.6)
    )
    for patch, color in zip(bp["boxes"], ACAD_PALETTE[:len(labels_sorted)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_title(f"Boxplot of {col.replace('_', ' ').title()} by Ripeness Class")
    ax.set_xlabel("Ripeness Class")
    ax.set_ylabel(col.replace("_", " ").title())
    plt.xticks(rotation=30, ha="right")
    save_figure(f"grafik_boxplot_{col}_per_ripeness.png")


# Grafik 4. Count color_category
color_counts = pd.crosstab(df["color_category"], df[target_col])

fig, ax = plt.subplots(figsize=(8, 6))
color_counts.plot(
    kind="bar",
    stacked=True,
    ax=ax,
    color=ACAD_PALETTE[:color_counts.shape[1]],
    edgecolor="white",
    linewidth=0.8,
    width=0.5
)
ax.set_title("Color Category Distribution by Ripeness Class")
ax.set_xlabel("Color Category")
ax.set_ylabel("Number of Samples")
# Format label kategori warna agar kapital di awal (Title Case) dan horizontal
ax.set_xticklabels(
    [lbl.get_text().title() for lbl in ax.get_xticklabels()],
    rotation=0
)
ax.legend(title="Ripeness", bbox_to_anchor=(1.02, 1),
          loc="upper left", frameon=True, framealpha=0.9)
save_figure("grafik_color_category_per_ripeness.png")


# Grafik 5. Heatmap korelasi fitur numerik
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.zeros_like(corr, dtype=bool)
sns.heatmap(
    corr,
    ax=ax,
    annot=True,
    fmt=".2f",
    cmap="RdBu_r",
    vmin=-1, vmax=1,
    linewidths=0.5,
    linecolor="white",
    annot_kws={"size": 9},
    square=True,
    cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"}
)
ax.grid(False)
ax.set_title("Correlation Heatmap of Numeric Features")
ax.set_xticklabels(
    [lbl.get_text().replace("_", " ").title() for lbl in ax.get_xticklabels()],
    rotation=45, ha="right"
)
ax.set_yticklabels(
    [lbl.get_text().replace("_", " ").title() for lbl in ax.get_yticklabels()],
    rotation=0
)
save_figure("grafik_heatmap_korelasi_fitur_numerik.png")


# Simpan tabel korelasi
corr_table = corr.reset_index().rename(columns={"index": "feature"})
save_table(corr_table, "tabel_7_korelasi_fitur_numerik.xlsx")


# ============================================================
# Tahap 8. Persiapan Data untuk Modeling
# ============================================================

print_section("Tahap 8. Persiapan Data untuk Modeling")

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Ukuran X_train:", X_train.shape)
print("Ukuran X_test:", X_test.shape)
print("Ukuran y_train:", y_train.shape)
print("Ukuran y_test:", y_test.shape)

split_summary = pd.DataFrame({
    "dataset": ["X_train", "X_test", "y_train", "y_test"],
    "rows": [X_train.shape[0], X_test.shape[0], y_train.shape[0], y_test.shape[0]]
})

save_table(split_summary, "tabel_8_ringkasan_split_data.xlsx")

train_class_dist = y_train.value_counts().reset_index()
train_class_dist.columns = ["ripeness", "train_count"]

test_class_dist = y_test.value_counts().reset_index()
test_class_dist.columns = ["ripeness", "test_count"]

split_class_dist = pd.merge(
    train_class_dist,
    test_class_dist,
    on="ripeness",
    how="outer"
).fillna(0)

save_table(split_class_dist, "tabel_9_distribusi_kelas_train_test.xlsx")


# ============================================================
# Tahap 9. Preprocessing dan Pipeline Random Forest
# ============================================================

print_section("Tahap 9. Preprocessing dan Pipeline Random Forest")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numeric_cols),
        ("cat", get_onehot_encoder(), categorical_cols)
    ],
    remainder="drop"
)

rf_model = RandomForestClassifier(
    random_state=RANDOM_STATE,
    class_weight="balanced",
    n_jobs=-1
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", rf_model)
    ]
)

print("Pipeline berhasil dibuat.")


# ============================================================
# Tahap 10. Tuning Random Forest dengan RandomizedSearchCV
# ============================================================

print_section("Tahap 10. Tuning Random Forest")

param_grid = {
    "model__n_estimators": [100, 200, 300, 500],
    "model__max_depth": [None, 3, 5, 7, 10],
    "model__min_samples_split": [2, 3, 5, 10],
    "model__min_samples_leaf": [1, 2, 3, 4],
    "model__max_features": ["sqrt", "log2", None],
    "model__bootstrap": [True, False]
}

cv_strategy = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=50,
    scoring="f1_macro",
    cv=cv_strategy,
    random_state=RANDOM_STATE,
    n_jobs=-1,
    verbose=1,
    return_train_score=True
)

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

print("\nParameter terbaik:")
print(random_search.best_params_)

print("\nSkor CV terbaik:")
print(random_search.best_score_)

best_params_table = pd.DataFrame(
    list(random_search.best_params_.items()),
    columns=["parameter", "best_value"]
)

save_table(best_params_table, "tabel_10_parameter_terbaik_random_forest.xlsx")

cv_result_table = pd.DataFrame(random_search.cv_results_)
cv_result_table = cv_result_table.sort_values(
    by="rank_test_score",
    ascending=True
)

save_table(cv_result_table, "tabel_11_hasil_randomized_search_cv.xlsx")


# ============================================================
# Tahap 11. Evaluasi Model pada Data Uji
# ============================================================

print_section("Tahap 11. Evaluasi Model pada Data Uji")

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

evaluation_table = pd.DataFrame({
    "metric": ["accuracy", "precision_macro", "recall_macro", "f1_macro"],
    "score": [accuracy, precision_macro, recall_macro, f1_macro]
})

print(evaluation_table)
save_table(evaluation_table, "tabel_12_evaluasi_model_random_forest.xlsx")

report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report_dict).T.reset_index()
report_df = report_df.rename(columns={"index": "class_or_metric"})

print("\nClassification Report:")
print(report_df)

save_table(report_df, "tabel_13_classification_report_random_forest.xlsx")

prediction_table = X_test.copy()
prediction_table["actual_ripeness"] = y_test.values
prediction_table["predicted_ripeness"] = y_pred
prediction_table["prediction_status"] = np.where(
    prediction_table["actual_ripeness"] == prediction_table["predicted_ripeness"],
    "correct",
    "incorrect"
)

save_table(prediction_table, "tabel_14_detail_prediksi_data_uji.xlsx")


# ============================================================
# Tahap 12. Confusion Matrix
# ============================================================

print_section("Tahap 12. Confusion Matrix")

labels = sorted(y.unique())

cm = confusion_matrix(y_test, y_pred, labels=labels)

cm_table = pd.DataFrame(
    cm,
    index=[f"actual_{label}" for label in labels],
    columns=[f"predicted_{label}" for label in labels]
)

cm_table_reset = cm_table.reset_index().rename(columns={"index": "actual_class"})
save_table(cm_table_reset, "tabel_15_confusion_matrix_random_forest.xlsx")

fig, ax = plt.subplots(figsize=(9, 7))
cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
cm_percentage = np.nan_to_num(cm_percentage)

annot_labels = np.empty_like(cm, dtype=object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        count = cm[i, j]
        pct = cm_percentage[i, j]
        annot_labels[i, j] = f"{count}\n({pct:.1f}%)"

sns.heatmap(
    cm,
    annot=annot_labels,
    fmt="",
    cmap=ACAD_CMAP_CM,
    xticklabels=labels,
    yticklabels=labels,
    ax=ax,
    square=True,
    cbar=True,
    linewidths=0.5,
    linecolor="white",
    annot_kws={"size": 10, "weight": "bold"}
)
ax.grid(False)
ax.set_title("Confusion Matrix – Random Forest Classifier")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")
plt.xticks(rotation=30, ha="right")
plt.yticks(rotation=0)
save_figure("grafik_confusion_matrix_random_forest.png")


# ============================================================
# Tahap 13. Cross Validation Model Terbaik
# ============================================================

print_section("Tahap 13. Cross Validation Model Terbaik")

scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro"
}

cv_scores = cross_validate(
    best_model,
    X,
    y,
    cv=cv_strategy,
    scoring=scoring,
    n_jobs=-1,
    return_train_score=False
)

cv_score_table = pd.DataFrame(cv_scores)

cv_summary = pd.DataFrame({
    "metric": [
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_f1_macro"
    ],
    "mean_score": [
        cv_score_table["test_accuracy"].mean(),
        cv_score_table["test_precision_macro"].mean(),
        cv_score_table["test_recall_macro"].mean(),
        cv_score_table["test_f1_macro"].mean()
    ],
    "std_score": [
        cv_score_table["test_accuracy"].std(),
        cv_score_table["test_precision_macro"].std(),
        cv_score_table["test_recall_macro"].std(),
        cv_score_table["test_f1_macro"].std()
    ]
})

print(cv_summary)

save_table(cv_score_table, "tabel_16_detail_cross_validation.xlsx")
save_table(cv_summary, "tabel_17_ringkasan_cross_validation.xlsx")


# ============================================================
# Tahap 14. Feature Importance Bawaan Random Forest
# ============================================================

print_section("Tahap 14. Feature Importance Random Forest")

fitted_preprocessor = best_model.named_steps["preprocessor"]
fitted_rf = best_model.named_steps["model"]

try:
    feature_names = fitted_preprocessor.get_feature_names_out()
except AttributeError:
    feature_names = numeric_cols + list(
        fitted_preprocessor
        .named_transformers_["cat"]
        .get_feature_names(categorical_cols)
    )

feature_names = [
    name.replace("num__", "").replace("cat__", "")
    for name in feature_names
]

feature_importances = fitted_rf.feature_importances_

importance_table = pd.DataFrame({
    "feature": feature_names,
    "importance": feature_importances
})

importance_table = importance_table.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

importance_table["rank"] = np.arange(1, len(importance_table) + 1)

print(importance_table)

save_table(importance_table, "tabel_18_feature_importance_random_forest.xlsx")

fig, ax = plt.subplots(figsize=(10, 6))
_feat_rev  = importance_table["feature"].iloc[::-1]
_imp_rev   = importance_table["importance"].iloc[::-1]
_colors_fi = [ACAD_PALETTE[0]] * len(_feat_rev)
_colors_fi[-1] = ACAD_PALETTE[4]  # highlight top feature
ax.barh(
    _feat_rev,
    _imp_rev,
    color=_colors_fi,
    edgecolor="white",
    linewidth=0.5
)
ax.set_title("Feature Importance – Random Forest (MDI)")
ax.set_xlabel("Importance Score (Mean Decrease in Impurity)")
ax.set_ylabel("Feature")
ax.set_yticklabels([f.replace("_", " ").title() for f in _feat_rev])
save_figure("grafik_feature_importance_random_forest.png")


# ============================================================
# Tahap 15. Permutation Feature Importance
# ============================================================

print_section("Tahap 15. Permutation Feature Importance")

perm_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1_macro",
    n_repeats=30,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

permutation_table = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": perm_result.importances_mean,
    "importance_std": perm_result.importances_std
})

permutation_table = permutation_table.sort_values(
    by="importance_mean",
    ascending=False
).reset_index(drop=True)

permutation_table["rank"] = np.arange(1, len(permutation_table) + 1)

print(permutation_table)

save_table(permutation_table, "tabel_19_permutation_feature_importance.xlsx")

fig, ax = plt.subplots(figsize=(10, 6))
_pf_rev  = permutation_table["feature"].iloc[::-1]
_pm_rev  = permutation_table["importance_mean"].iloc[::-1]
_ps_rev  = permutation_table["importance_std"].iloc[::-1]
_colors_pf = [ACAD_PALETTE[0]] * len(_pf_rev)
_colors_pf[-1] = ACAD_PALETTE[4]  # highlight top feature
ax.barh(
    _pf_rev,
    _pm_rev,
    xerr=_ps_rev,
    color=_colors_pf,
    edgecolor="white",
    linewidth=0.5,
    error_kw=dict(ecolor="#555555", capsize=4, capthick=1.2, elinewidth=1.2)
)
ax.set_title("Permutation Feature Importance")
ax.set_xlabel("Mean Decrease in F1-Macro Score")
ax.set_ylabel("Feature")
ax.set_yticklabels([f.replace("_", " ").title() for f in _pf_rev])
save_figure("grafik_permutation_feature_importance.png")


# ============================================================
# Tahap 16. Grafik Gabungan Top Feature Importance
# ============================================================

print_section("Tahap 16. Grafik Top Feature Importance")

top_n = min(10, len(importance_table))

top_importance = importance_table.head(top_n)

fig, ax = plt.subplots(figsize=(10, 6))
_ti_feat = top_importance["feature"].iloc[::-1]
_ti_imp  = top_importance["importance"].iloc[::-1]
_colors_ti = [
    ACAD_PALETTE[min(i, len(ACAD_PALETTE)-1)]
    for i in range(len(_ti_feat))
]
ax.barh(
    _ti_feat,
    _ti_imp,
    color=_colors_ti[::-1],
    edgecolor="white",
    linewidth=0.5
)
ax.set_title(f"Top {top_n} Feature Importance – Random Forest (MDI)")
ax.set_xlabel("Importance Score (Mean Decrease in Impurity)")
ax.set_ylabel("Feature")
ax.set_yticklabels([f.replace("_", " ").title() for f in _ti_feat])
save_figure("grafik_top_feature_importance_random_forest.png")

top_perm = permutation_table.head(top_n)

fig, ax = plt.subplots(figsize=(10, 6))
_tp_feat = top_perm["feature"].iloc[::-1]
_tp_mean = top_perm["importance_mean"].iloc[::-1]
_tp_std  = top_perm["importance_std"].iloc[::-1]
_colors_tp = [
    ACAD_PALETTE[min(i, len(ACAD_PALETTE)-1)]
    for i in range(len(_tp_feat))
]
ax.barh(
    _tp_feat,
    _tp_mean,
    xerr=_tp_std,
    color=_colors_tp[::-1],
    edgecolor="white",
    linewidth=0.5,
    error_kw=dict(ecolor="#555555", capsize=4, capthick=1.2, elinewidth=1.2)
)
ax.set_title(f"Top {top_n} Permutation Feature Importance")
ax.set_xlabel("Mean Decrease in F1-Macro Score")
ax.set_ylabel("Feature")
ax.set_yticklabels([f.replace("_", " ").title() for f in _tp_feat])
save_figure("grafik_top_permutation_feature_importance.png")


# ============================================================
# Tahap 17. Simpan Model
# ============================================================

print_section("Tahap 17. Simpan Model")

model_path = os.path.join(MODEL_DIR, "random_forest_avocado_ripeness_model.joblib")
joblib.dump(best_model, model_path)

print(f"Model tersimpan: {model_path}")


# ============================================================
# Tahap 18. Buat Ringkasan Hasil untuk Bahan Jurnal
# ============================================================

print_section("Tahap 18. Ringkasan Hasil untuk Bahan Jurnal")

top_feature_mdi = importance_table.iloc[0]["feature"]
top_feature_mdi_score = importance_table.iloc[0]["importance"]

top_feature_perm = permutation_table.iloc[0]["feature"]
top_feature_perm_score = permutation_table.iloc[0]["importance_mean"]

summary_text = f"""
RINGKASAN HASIL PENELITIAN

Judul:
Klasifikasi Kematangan Alpukat Berbasis Random Forest dengan Analisis Feature Importance

Jumlah data:
{df.shape[0]} baris

Jumlah fitur:
{X.shape[1]} fitur prediktor

Jumlah kelas target:
{y.nunique()} kelas

Kelas target:
{", ".join(sorted(y.unique()))}

Metode:
Random Forest Classifier

Skema pembagian data:
Training {int((1 - TEST_SIZE) * 100)} persen dan testing {int(TEST_SIZE * 100)} persen dengan stratified split.

Hasil evaluasi data uji:
Accuracy: {accuracy:.4f}
Precision Macro: {precision_macro:.4f}
Recall Macro: {recall_macro:.4f}
F1-Score Macro: {f1_macro:.4f}

Hasil cross validation:
Mean Accuracy: {cv_summary.loc[cv_summary["metric"] == "test_accuracy", "mean_score"].values[0]:.4f}
Mean Precision Macro: {cv_summary.loc[cv_summary["metric"] == "test_precision_macro", "mean_score"].values[0]:.4f}
Mean Recall Macro: {cv_summary.loc[cv_summary["metric"] == "test_recall_macro", "mean_score"].values[0]:.4f}
Mean F1 Macro: {cv_summary.loc[cv_summary["metric"] == "test_f1_macro", "mean_score"].values[0]:.4f}

Fitur terpenting berdasarkan Random Forest Feature Importance:
{top_feature_mdi} dengan skor {top_feature_mdi_score:.4f}

Fitur terpenting berdasarkan Permutation Feature Importance:
{top_feature_perm} dengan skor {top_feature_perm_score:.4f}

Interpretasi awal:
Random Forest mampu mengklasifikasikan tingkat kematangan alpukat berdasarkan fitur fisik. Feature importance membantu menjelaskan fitur mana yang paling kuat dalam membedakan kelas kematangan. Hasil ini dapat menjadi dasar awal untuk sistem pendukung klasifikasi kematangan alpukat berbasis data fisik non-destruktif.
"""

summary_path = os.path.join(OUTPUT_DIR, "ringkasan_hasil_penelitian.txt")

with open(summary_path, "w", encoding="utf-8") as file:
    file.write(summary_text)

print(summary_text)
print(f"Ringkasan tersimpan: {summary_path}")


# ============================================================
# Tahap 19. Buat Template Narasi Hasil untuk Artikel Jurnal
# ============================================================

print_section("Tahap 19. Template Narasi Hasil")

journal_narrative = f"""
TEMPLATE NARASI HASIL DAN PEMBAHASAN

1. Deskripsi Dataset

Penelitian ini menggunakan dataset klasifikasi kematangan alpukat yang terdiri atas {df.shape[0]} data dan {df.shape[1]} kolom. Variabel target dalam penelitian ini adalah ripeness, sedangkan variabel prediktor terdiri atas firmness, hue, saturation, brightness, color_category, sound_db, weight_g, dan size_cm3. Hasil pemeriksaan awal menunjukkan bahwa dataset tidak memiliki nilai kosong dan jumlah data duplikat sebanyak {duplicate_count}.

2. Distribusi Kelas

Variabel target terdiri atas {y.nunique()} kelas, yaitu {", ".join(sorted(y.unique()))}. Distribusi kelas perlu diperiksa untuk memastikan model tidak berat pada kelas tertentu. Hasil distribusi kelas tersimpan pada Tabel 4 dan divisualisasikan pada Grafik 1.

3. Hasil Evaluasi Random Forest

Model Random Forest diuji menggunakan data uji sebesar {int(TEST_SIZE * 100)} persen dari total data. Hasil evaluasi menunjukkan nilai accuracy sebesar {accuracy:.4f}, precision macro sebesar {precision_macro:.4f}, recall macro sebesar {recall_macro:.4f}, dan f1-score macro sebesar {f1_macro:.4f}. Nilai tersebut menunjukkan kemampuan model dalam membedakan tingkat kematangan alpukat berdasarkan fitur fisik yang tersedia.

4. Hasil Confusion Matrix

Confusion matrix digunakan untuk melihat jumlah prediksi benar dan salah pada setiap kelas kematangan. Hasil confusion matrix menunjukkan pola kesalahan model pada kelas tertentu. Informasi ini penting karena akurasi saja belum cukup untuk menjelaskan kualitas prediksi pada data multi-kelas.

5. Analisis Feature Importance

Analisis feature importance menunjukkan bahwa fitur {top_feature_mdi} memiliki kontribusi terbesar berdasarkan Random Forest Feature Importance. Sementara itu, permutation feature importance menunjukkan bahwa fitur {top_feature_perm} memberikan penurunan performa terbesar ketika nilainya diacak. Hasil ini menunjukkan bahwa fitur tersebut memiliki peran penting dalam proses klasifikasi kematangan alpukat.

6. Implikasi

Hasil penelitian ini menunjukkan bahwa Random Forest dapat digunakan sebagai model awal untuk klasifikasi kematangan alpukat berbasis fitur fisik non-destruktif. Model ini juga memberikan informasi mengenai fitur yang paling berpengaruh, sehingga hasil prediksi lebih mudah dijelaskan. Karena dataset bersifat sintetis, penelitian lanjutan perlu menguji model pada data lapangan dari pengukuran alpukat nyata.
"""

journal_path = os.path.join(OUTPUT_DIR, "template_narasi_hasil_jurnal.txt")

with open(journal_path, "w", encoding="utf-8") as file:
    file.write(journal_narrative)

print(journal_narrative)
print(f"Template narasi tersimpan: {journal_path}")


# ============================================================
# Tahap 20. Selesai
# ============================================================

print_section("Tahap 20. Selesai")

print("Seluruh proses selesai.")
print("Cek folder outputs untuk melihat tabel, grafik, model, dan ringkasan hasil.")
print("Folder tabel:", TABLE_DIR)
print("Folder grafik:", FIGURE_DIR)
print("Folder model:", MODEL_DIR)