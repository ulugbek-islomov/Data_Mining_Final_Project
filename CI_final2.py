# ============================================
# CI_final.py
# Final Project – Causal Inference Analysis
# Author: Ulugbek Islomov
# IMPORTANT: Run this file inside the Python 3.12 econml_env environment
# ============================================

# -------------------------
# 1) Imports and settings
# -------------------------
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import statsmodels.api as sm
import statsmodels.formula.api as smf
from linearmodels.iv import IV2SLS

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor

from econml.dml import CausalForestDML

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10
})

BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
PURPLE = "#9467bd"
ORANGE = "#ff7f0e"
GRAY = "#7f7f7f"
DARK = "#222222"

# -------------------------
# 2) Load data
# -------------------------
df = pd.read_csv("communitycollege.csv")

print("\n=== DATA OVERVIEW ===")
print("Shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isna().sum().sort_values(ascending=False))
print("\nFirst 5 rows:")
print(df.head())

# -------------------------
# 3) Define variables
# -------------------------
outcome = "educ86"
treatment = "twoyr"

core_confounders = [
    "bytest", "fincome", "female", "black", "hispanic",
    "ownhome", "urban", "perwhite"
]

# -------------------------
# 4) Helper functions
# -------------------------
def smd(x_treat, x_control):
    """Standardized mean difference."""
    m1, m0 = x_treat.mean(), x_control.mean()
    v1, v0 = x_treat.var(ddof=1), x_control.var(ddof=1)
    return (m1 - m0) / np.sqrt((v1 + v0) / 2)


def psm_effect_for_subset(df_sub, confounders):
    """
    Estimate PSM effect inside a subgroup:
    1) estimate propensity score with logistic regression,
    2) match treated to nearest control by propensity score,
    3) compute treated mean - matched control mean.
    """
    df_sub = df_sub.copy()

    X_sub = df_sub[confounders].copy()
    y_sub = df_sub[treatment].copy()

    scaler_sub = StandardScaler()
    X_sub_scaled = scaler_sub.fit_transform(X_sub)

    ps_model_sub = LogisticRegression(max_iter=1000)
    ps_model_sub.fit(X_sub_scaled, y_sub)

    df_sub["ps"] = ps_model_sub.predict_proba(X_sub_scaled)[:, 1]

    treated_sub = df_sub[df_sub[treatment] == 1].copy()
    control_sub = df_sub[df_sub[treatment] == 0].copy()

    nn_sub = NearestNeighbors(n_neighbors=1)
    nn_sub.fit(control_sub[["ps"]])
    _, indices_sub = nn_sub.kneighbors(treated_sub[["ps"]])

    matched_control_sub = control_sub.iloc[indices_sub.flatten()].copy()

    treated_mean_sub = treated_sub[outcome].mean()
    control_mean_sub = matched_control_sub[outcome].mean()
    effect_sub = treated_mean_sub - control_mean_sub

    return effect_sub, treated_mean_sub, control_mean_sub


# ============================================================
# 5) Naïve comparison
# ============================================================
print("\n=== NAIVE COMPARISON ===")

group_means = df.groupby(treatment)[outcome].mean()
group_counts = df[treatment].value_counts().sort_index()
naive_diff = group_means[1] - group_means[0]

print("\nMean educ86 by treatment:")
print(group_means)
print("\nCounts by treatment:")
print(group_counts)
print("\nNaive difference (treated - control):", round(naive_diff, 4))

# Figure 1: Better naïve visual for Slide 3
# Distribution + means + direct raw gap annotation
control_y = df.loc[df[treatment] == 0, outcome]
treated_y = df.loc[df[treatment] == 1, outcome]

fig, ax = plt.subplots(figsize=(9.5, 5.5))

parts = ax.violinplot(
    [control_y, treated_y],
    positions=[0, 1],
    showmeans=False,
    showmedians=False,
    widths=0.75
)

for i, body in enumerate(parts["bodies"]):
    body.set_alpha(0.35)
    body.set_facecolor(BLUE if i == 0 else RED)
    body.set_edgecolor(DARK)

box = ax.boxplot(
    [control_y, treated_y],
    positions=[0, 1],
    widths=0.22,
    patch_artist=True,
    showfliers=False
)

for i, patch in enumerate(box["boxes"]):
    patch.set_facecolor(BLUE if i == 0 else RED)
    patch.set_alpha(0.65)

for item in ["whiskers", "caps", "medians"]:
    for line in box[item]:
        line.set_color(DARK)
        line.set_linewidth(1.3)

ax.scatter([0, 1], [group_means[0], group_means[1]], s=180, color="white", edgecolor=DARK, zorder=5)
ax.text(0, group_means[0] + 0.20, f"{group_means[0]:.2f}", ha="center", weight="bold", fontsize=14)
ax.text(1, group_means[1] + 0.20, f"{group_means[1]:.2f}", ha="center", weight="bold", fontsize=14)

ax.annotate(
    f"Raw gap = {naive_diff:.2f} years",
    xy=(0.5, (group_means[0] + group_means[1]) / 2),
    xytext=(0.5, 17.0),
    ha="center",
    fontsize=14,
    weight="bold",
    arrowprops=dict(arrowstyle="<->", linewidth=1.8, color=DARK),
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=DARK, alpha=0.95)
)

ax.set_xticks([0, 1])
ax.set_xticklabels(["Control\n(twoyr=0)", "Treated\n(twoyr=1)"])
ax.set_ylabel("Years of education by 1986")
ax.set_title("Figure 1. Educational attainment differs before causal adjustment")
ax.grid(axis="y", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig1_naive_distribution.png", dpi=300)
plt.close()


# ============================================================
# 6) Selection bias: differences in covariates
# ============================================================
print("\n=== DIFFERENCES IN CONFOUNDERS BY TREATMENT ===")

balance_rows = []
for var in core_confounders:
    mean0 = df.loc[df[treatment] == 0, var].mean()
    mean1 = df.loc[df[treatment] == 1, var].mean()
    diff = mean1 - mean0
    balance_rows.append([var, mean0, mean1, diff])
    print(f"{var:>10s} | mean(0)={mean0:10.4f} | mean(1)={mean1:10.4f} | diff={diff:10.4f}")

balance_df = pd.DataFrame(
    balance_rows,
    columns=["variable", "mean_control", "mean_treated", "difference"]
)

# Figure 2: Pre-treatment imbalance using standardized mean differences
rows = []
for v in core_confounders:
    treated_v = df[df[treatment] == 1][v]
    control_v = df[df[treatment] == 0][v]
    rows.append([v, smd(treated_v, control_v)])

smd_df = pd.DataFrame(rows, columns=["variable", "smd"])
smd_df = smd_df.sort_values("smd")

plt.figure(figsize=(7.5, 5.2))
colors = [RED if x < 0 else BLUE for x in smd_df["smd"]]
plt.scatter(smd_df["smd"], smd_df["variable"], s=110, color=colors, edgecolor=DARK, linewidth=0.6)
plt.axvline(0, color="black", linewidth=0.9)
plt.axvline(0.1, color="gray", linestyle="--", linewidth=1)
plt.axvline(-0.1, color="gray", linestyle="--", linewidth=1)
plt.xlabel("Standardized mean difference")
plt.title("Figure 2. Pre-treatment imbalance across covariates")
plt.grid(axis="x", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig2_pre_treatment_imbalance_smd.png", dpi=300)
plt.close()


# ============================================================
# 7) Confounders and outcome
# ============================================================
print("\n=== CORRELATION OF CONFOUNDERS WITH OUTCOME ===")

corr_rows = []
for var in core_confounders:
    corr = df[var].corr(df[outcome])
    corr_rows.append([var, corr])
    print(f"{var:>10s} | corr with educ86 = {corr:10.4f}")

corr_df = pd.DataFrame(corr_rows, columns=["variable", "corr_with_outcome"])
corr_df["abs_corr"] = corr_df["corr_with_outcome"].abs()
corr_df = corr_df.sort_values("abs_corr")

# Figure 3: Better academic visual for Slide 5
# Lollipop chart with larger values
fig, ax = plt.subplots(figsize=(9.2, 5.4))

colors = [GREEN if x > 0 else RED for x in corr_df["corr_with_outcome"]]
y_pos = np.arange(len(corr_df))

ax.hlines(y=y_pos, xmin=0, xmax=corr_df["corr_with_outcome"], color=colors, linewidth=4, alpha=0.75)
ax.scatter(corr_df["corr_with_outcome"], y_pos, s=230, color=colors, edgecolor=DARK, linewidth=0.7, zorder=3)

for y, val in zip(y_pos, corr_df["corr_with_outcome"]):
    x_offset = 0.022 if val >= 0 else -0.022
    ha = "left" if val >= 0 else "right"
    ax.text(
        val + x_offset,
        y,
        f"{val:.3f}",
        va="center",
        ha=ha,
        fontsize=13,
        weight="bold"
    )

ax.axvline(0, color="black", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(corr_df["variable"])
ax.set_xlabel("Correlation with educ86")
ax.set_title("Figure 3. Key covariates are associated with educational attainment")
ax.set_xlim(-0.17, 0.45)
ax.grid(axis="x", linestyle="--", alpha=0.25)

# highlight strongest confounders
ax.text(0.31, len(corr_df) - 1.2, "Strongest:\nbytest = 0.380", fontsize=12,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRAY, alpha=0.95))

plt.tight_layout()
plt.savefig(FIG_DIR / "fig3_ranked_correlations.png", dpi=300)
plt.close()


# ============================================================
# 8) Propensity Score Matching
# ============================================================
print("\n=== PROPENSITY SCORE MATCHING ===")

X_ps = df[core_confounders].copy()
y_ps = df[treatment].copy()

scaler = StandardScaler()
X_ps_scaled = scaler.fit_transform(X_ps)

ps_model = LogisticRegression(max_iter=1000)
ps_model.fit(X_ps_scaled, y_ps)

df["propensity_score"] = ps_model.predict_proba(X_ps_scaled)[:, 1]

print("\nPropensity score summary:")
print(df["propensity_score"].describe())

# Figure 4: Propensity score overlap before matching
plt.figure(figsize=(8.5, 5.3))
plt.hist(
    df.loc[df[treatment] == 0, "propensity_score"],
    bins=30,
    alpha=0.65,
    label="Control (0)",
    color=BLUE
)
plt.hist(
    df.loc[df[treatment] == 1, "propensity_score"],
    bins=30,
    alpha=0.60,
    label="Treated (1)",
    color=RED
)
plt.title("Figure 4. Propensity score distributions before matching")
plt.xlabel("Propensity score")
plt.ylabel("Frequency")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig4_propensity_overlap.png", dpi=300)
plt.close()

# 1-to-1 nearest-neighbor matching
treated = df[df[treatment] == 1].copy()
control = df[df[treatment] == 0].copy()

nn = NearestNeighbors(n_neighbors=1)
nn.fit(control[["propensity_score"]])
_, indices = nn.kneighbors(treated[["propensity_score"]])

matched_control = control.iloc[indices.flatten()].copy()
matched_data = pd.concat([treated, matched_control], axis=0).reset_index(drop=True)

print("\nMatched dataset shape:", matched_data.shape)

treated_mean_psm = treated[outcome].mean()
control_mean_psm = matched_control[outcome].mean()
psm_effect = treated_mean_psm - control_mean_psm

print("\n=== PSM RESULTS ===")
print("Mean educ86 (treated):", round(treated_mean_psm, 4))
print("Mean educ86 (matched control):", round(control_mean_psm, 4))
print("PSM effect:", round(psm_effect, 4))

# Figure 5: Covariate balance before and after matching
treated_full = df[df[treatment] == 1]
control_full = df[df[treatment] == 0]

rows = []
for var in core_confounders:
    smd_before = smd(treated_full[var], control_full[var])
    smd_after = smd(treated[var], matched_control[var])
    rows.append([var, smd_before, smd_after])

love_df = pd.DataFrame(rows, columns=["variable", "Before matching", "After matching"])
love_df["abs_before"] = love_df["Before matching"].abs()
love_df = love_df.sort_values("abs_before")

plt.figure(figsize=(8.5, 5.4))
plt.scatter(love_df["Before matching"], love_df["variable"], label="Before matching", s=110, color=RED, edgecolor=DARK)
plt.scatter(love_df["After matching"], love_df["variable"], label="After matching", s=110, color=BLUE, edgecolor=DARK)
plt.axvline(0, color="black", linewidth=0.8)
plt.axvline(0.1, color="gray", linestyle="--", linewidth=1)
plt.axvline(-0.1, color="gray", linestyle="--", linewidth=1)
plt.xlabel("Standardized mean difference")
plt.title("Figure 5. Covariate balance before and after matching")
plt.legend()
plt.grid(axis="x", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig5_love_plot_balance.png", dpi=300)
plt.close()

# Figure 6: Naïve vs PSM effect comparison
plt.figure(figsize=(7.5, 5.3))

effect_labels = ["Naïve\n(raw)", "PSM\n(matched)"]
effect_values = [naive_diff, psm_effect]

bars = plt.bar(effect_labels, effect_values, color=[RED, BLUE], alpha=0.85)
plt.axhline(0, color="black", linewidth=0.8)

for bar, val in zip(bars, effect_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        val - 0.06,
        f"{val:.2f}",
        ha="center",
        va="top",
        fontsize=14,
        weight="bold"
    )

plt.annotate(
    "Observable adjustment\nreduces the gap",
    xy=(1, psm_effect),
    xytext=(0.35, -0.35),
    arrowprops=dict(arrowstyle="->", linewidth=1.5),
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=GRAY, alpha=0.95)
)

plt.ylabel("Estimated effect on educ86")
plt.title("Figure 6. Effect before and after matching")
plt.ylim(-1.65, 0.25)
plt.grid(axis="y", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig6_psm_vs_naive.png", dpi=300)
plt.close()


# ============================================================
# 9) Baseline Instrumental Variables
# ============================================================
print("\n=== BASELINE IV ===")

first_stage_formula = """
twoyr ~ dist2yr + dist4yr + bytest + fincome + female + black + hispanic
        + ownhome + urban + perwhite
"""

first_stage_model = smf.ols(first_stage_formula, data=df).fit()

print("\nFirst-stage summary:")
print(first_stage_model.summary())

f_test = first_stage_model.f_test("dist2yr = 0, dist4yr = 0")
print("\nJoint F-test for instruments:")
print(f_test)

y_iv = df[outcome]
X_iv = sm.add_constant(df[core_confounders])
D_iv = df[treatment]
Z_iv = df[["dist2yr", "dist4yr"]]

iv_model = IV2SLS(y_iv, X_iv, D_iv, Z_iv).fit(cov_type="robust")

print("\n=== BASELINE IV (2SLS) RESULTS ===")
print(iv_model.summary)

# Figure 7: Better IV visual for Slide 8
iv_coef = float(iv_model.params["twoyr"])
iv_conf = iv_model.conf_int().loc["twoyr"]
iv_lower = float(iv_conf.iloc[0])
iv_upper = float(iv_conf.iloc[1])

fig, ax = plt.subplots(figsize=(8.8, 4.4))

ax.axvspan(iv_lower, iv_upper, color=ORANGE, alpha=0.18, label="95% CI")
ax.hlines(0, iv_lower, iv_upper, color=ORANGE, linewidth=8, alpha=0.85)
ax.scatter(iv_coef, 0, s=320, color=ORANGE, edgecolor=DARK, linewidth=1.2, zorder=3)

ax.axvline(0, color="black", linewidth=1.2, linestyle="--")
ax.text(iv_coef, 0.18, f"IV effect = {iv_coef:.2f}", ha="center", fontsize=15, weight="bold")
ax.text((iv_lower + iv_upper) / 2, -0.30, f"95% CI [{iv_lower:.2f}, {iv_upper:.2f}]", ha="center", fontsize=13)

ax.text(
    0.02,
    0.76,
    "First-stage F = 61.13\np-value = 0.1389\nCI includes 0",
    transform=ax.transAxes,
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRAY, alpha=0.95)
)

ax.set_ylim(-0.55, 0.55)
ax.set_yticks([])
ax.set_xlabel("Estimated effect on educ86")
ax.set_title("Figure 7. Baseline IV estimate is smaller and statistically uncertain")
ax.grid(axis="x", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig7_baseline_iv_ci.png", dpi=300)
plt.close()


# ============================================================
# 10) Double Machine Learning: CausalForestDML
# ============================================================
print("\n=== CAUSAL FOREST DML ===")

Y_cf = df[outcome].values
T_cf = df[treatment].values
X_cf = df[core_confounders].values

cf_dml = CausalForestDML(
    model_y=RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=10,
        random_state=42
    ),
    model_t=LogisticRegression(
        max_iter=1000,
        solver="lbfgs"
    ),
    discrete_treatment=True,
    n_estimators=500,
    min_samples_leaf=10,
    max_depth=None,
    max_samples=0.5,
    random_state=42
)

cf_dml.fit(Y_cf, T_cf, X=X_cf)

cf_ate = float(cf_dml.ate(X=X_cf))
cf_ate_lb, cf_ate_ub = cf_dml.ate_interval(X=X_cf)
cf_ate_lb = float(cf_ate_lb)
cf_ate_ub = float(cf_ate_ub)

cf_te = cf_dml.effect(X_cf)
cf_summary = pd.Series(cf_te).describe()

print("\n=== CAUSAL FOREST DML RESULTS ===")
print(f"ATE: {cf_ate:.4f}")
print(f"95% CI: [{cf_ate_lb:.4f}, {cf_ate_ub:.4f}]")
print("\nTreatment effect summary:")
print(cf_summary)

# Figure 8: Distribution of CausalForestDML treatment effects
plt.figure(figsize=(8.7, 5.3))
plt.hist(cf_te, bins=32, edgecolor="white", color=PURPLE, alpha=0.78)
plt.axvline(np.mean(cf_te), linestyle="--", linewidth=2.5, color=DARK, label=f"Mean = {np.mean(cf_te):.2f}")
plt.axvline(0, color="black", linewidth=1.1)
plt.xlabel("Estimated individual treatment effect")
plt.ylabel("Frequency")
plt.title("Figure 8. Distribution of estimated treatment effects from CausalForestDML")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig8_causal_forest_dml_distribution.png", dpi=300)
plt.close()


# ============================================================
# 11) Heterogeneity by academic ability
# ============================================================
print("\n=== HETEROGENEITY BY ABILITY ===")

median_score = df["bytest"].median()
df["ability_group"] = np.where(df["bytest"] <= median_score, "low", "high")

print("\nGroup sizes:")
print(df["ability_group"].value_counts())

heterogeneity_effects = {}

for group in ["low", "high"]:
    print(f"\n--- Ability group: {group} ---")

    effect_sub, treated_mean_sub, control_mean_sub = psm_effect_for_subset(
        df[df["ability_group"] == group],
        core_confounders
    )

    heterogeneity_effects[group] = effect_sub

    print("Treated mean:", round(treated_mean_sub, 4))
    print("Matched control mean:", round(control_mean_sub, 4))
    print("Effect:", round(effect_sub, 4))

# Figure 9: Better ability heterogeneity visual for Slide 10
# Dumbbell plot of treated vs matched control means
fig, ax = plt.subplots(figsize=(9, 4.8))

ability_rows = [
    ("Low ability", heterogeneity_effects["low"]),
    ("High ability", heterogeneity_effects["high"])
]

low_effect, low_treated_mean, low_control_mean = psm_effect_for_subset(
    df[df["ability_group"] == "low"], core_confounders
)
high_effect, high_treated_mean, high_control_mean = psm_effect_for_subset(
    df[df["ability_group"] == "high"], core_confounders
)

plot_rows = [
    ("Low ability", low_treated_mean, low_control_mean, low_effect),
    ("High ability", high_treated_mean, high_control_mean, high_effect)
]

y_positions = [1, 0]

for y, (label, treated_mean, control_mean, effect) in zip(y_positions, plot_rows):
    ax.plot([treated_mean, control_mean], [y, y], color=GRAY, linewidth=3, alpha=0.7)
    ax.scatter(treated_mean, y, s=260, color=RED, edgecolor=DARK, label="Treated" if y == 1 else "")
    ax.scatter(control_mean, y, s=260, color=BLUE, edgecolor=DARK, label="Matched control" if y == 1 else "")

    ax.text(treated_mean, y + 0.11, f"{treated_mean:.2f}", ha="center", fontsize=12, weight="bold")
    ax.text(control_mean, y + 0.11, f"{control_mean:.2f}", ha="center", fontsize=12, weight="bold")
    ax.text(
        (treated_mean + control_mean) / 2,
        y - 0.18,
        f"Effect = {effect:.2f}",
        ha="center",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, alpha=0.95)
    )

ax.set_yticks(y_positions)
ax.set_yticklabels(["Low ability", "High ability"])
ax.set_xlabel("Mean educ86 after PSM")
ax.set_title("Figure 9. High-ability students show a stronger diversion pattern")
ax.legend(loc="lower right")
ax.grid(axis="x", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig9_heterogeneity_psm.png", dpi=300)
plt.close()


# ============================================================
# 12) Rouse-style IV with relative distance
# ============================================================
print("\n=== ROUSE-STYLE IV ===")

df["dist_diff"] = df["dist2yr"] - df["dist4yr"]

print("\nSummary of dist_diff:")
print(df["dist_diff"].describe())

first_stage_rouse = smf.ols(
    """
    twoyr ~ dist_diff + bytest + fincome + female + black + hispanic
            + ownhome + urban + perwhite
    """,
    data=df
).fit()

print("\nFirst-stage (Rouse-style):")
print(first_stage_rouse.summary())

f_test_rouse = first_stage_rouse.f_test("dist_diff = 0")
print("\nF-test for dist_diff:")
print(f_test_rouse)

Z_rouse = df[["dist_diff"]]
iv_rouse = IV2SLS(y_iv, X_iv, D_iv, Z_rouse).fit(cov_type="robust")

print("\n=== ROUSE-STYLE IV RESULTS ===")
print(iv_rouse.summary)

# Figure 10: First-stage relationship using relative distance
bins = pd.qcut(df["dist_diff"], q=20, duplicates="drop")
bin_plot = df.groupby(bins, observed=False).agg(
    mean_dist_diff=("dist_diff", "mean"),
    mean_twoyr=("twoyr", "mean")
).reset_index(drop=True)

plt.figure(figsize=(7.8, 5.0))
plt.scatter(bin_plot["mean_dist_diff"], bin_plot["mean_twoyr"], s=90, color=GREEN, edgecolor=DARK, alpha=0.85)
z = np.polyfit(bin_plot["mean_dist_diff"], bin_plot["mean_twoyr"], 1)
p = np.poly1d(z)
plt.plot(bin_plot["mean_dist_diff"], p(bin_plot["mean_dist_diff"]), linewidth=3, color=DARK)
plt.xlabel("Relative distance: dist2yr - dist4yr")
plt.ylabel("Mean probability of twoyr")
plt.title("Figure 10. Relative distance strongly predicts two-year college attendance")
plt.grid(linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig10_rouse_first_stage.png", dpi=300)
plt.close()

# Figure 11: Rouse-style IV coefficient with 95% CI
rouse_coef = float(iv_rouse.params["twoyr"])
rouse_conf = iv_rouse.conf_int().loc["twoyr"]
rouse_lower = float(rouse_conf.iloc[0])
rouse_upper = float(rouse_conf.iloc[1])

plt.figure(figsize=(7.8, 4.2))
plt.errorbar(
    rouse_coef,
    0,
    xerr=[[rouse_coef - rouse_lower], [rouse_upper - rouse_coef]],
    fmt="o",
    capsize=6,
    markersize=13,
    color=GREEN,
    ecolor=GREEN,
    elinewidth=5
)
plt.axvline(0, color="black", linewidth=1.1, linestyle="--")
plt.text(rouse_coef, 0.18, f"Rouse IV = {rouse_coef:.2f}", ha="center", fontsize=14, weight="bold")
plt.text((rouse_lower + rouse_upper) / 2, -0.26, f"95% CI [{rouse_lower:.2f}, {rouse_upper:.2f}]", ha="center", fontsize=12)
plt.yticks([])
plt.xlabel("Estimated effect on educ86")
plt.title("Figure 11. Rouse-style IV estimate remains statistically uncertain")
plt.grid(axis="x", linestyle="--", alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "fig11_rouse_iv_ci.png", dpi=300)
plt.close()


# ============================================================
# 13) Exploratory subgroup checks: Rouse-style democratization
# ============================================================
print("\n=== EXPLORATORY SUBGROUP CHECKS ===")

df["low_income"] = (df["fincome"] <= df["fincome"].median()).astype(int)
df["minority"] = ((df["black"] == 1) | (df["hispanic"] == 1)).astype(int)

low_income_effect, _, _ = psm_effect_for_subset(df[df["low_income"] == 1], core_confounders)
high_income_effect, _, _ = psm_effect_for_subset(df[df["low_income"] == 0], core_confounders)
minority_effect, _, _ = psm_effect_for_subset(df[df["minority"] == 1], core_confounders)
nonminority_effect, _, _ = psm_effect_for_subset(df[df["minority"] == 0], core_confounders)

print("Low-income PSM effect:", round(low_income_effect, 4))
print("High-income PSM effect:", round(high_income_effect, 4))
print("Minority PSM effect:", round(minority_effect, 4))
print("Non-minority PSM effect:", round(nonminority_effect, 4))

# Figure 12: Better subgroup democratization comparison for Slide 12
fig, ax = plt.subplots(figsize=(10.5, 6.0))

y_income = 2.0
y_minority = 0.5

pairs = [
    ("Income subgroup", y_income, low_income_effect, high_income_effect, "Low income", "High income"),
    ("Minority subgroup", y_minority, minority_effect, nonminority_effect, "Minority", "Non-minority")
]

for group_name, y, disadvantaged, advantaged, d_label, a_label in pairs:
    ax.plot([disadvantaged, advantaged], [y, y], color=GRAY, linewidth=4, alpha=0.55)
    ax.scatter(disadvantaged, y, s=420, color=BLUE, edgecolor=DARK, linewidth=1.2, zorder=3,
               label="Disadvantaged" if y == y_income else "")
    ax.scatter(advantaged, y, s=420, color=RED, edgecolor=DARK, linewidth=1.2, zorder=3,
               label="More advantaged" if y == y_income else "")

    ax.text(disadvantaged, y + 0.22, f"{disadvantaged:.2f}", ha="center", fontsize=15, weight="bold", color=BLUE)
    ax.text(advantaged, y + 0.22, f"{advantaged:.2f}", ha="center", fontsize=15, weight="bold", color=RED)

    ax.text(disadvantaged, y - 0.28, d_label, ha="center", fontsize=12, color=BLUE)
    ax.text(advantaged, y - 0.28, a_label, ha="center", fontsize=12, color=RED)

    gap = advantaged - disadvantaged
    ax.text(
        (disadvantaged + advantaged) / 2,
        y - 0.55,
        f"Difference in magnitude ≈ {abs(gap):.2f}",
        ha="center",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=GRAY, alpha=0.95)
    )

ax.axvline(0, color="black", linewidth=1.1, linestyle="--")
ax.set_yticks([y_income, y_minority])
ax.set_yticklabels(["Income subgroup", "Minority subgroup"])
ax.set_xlabel("Estimated PSM effect on educ86")
ax.set_title("Figure 12. Disadvantaged groups show weaker negative effects", pad=18)
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="x", linestyle="--", alpha=0.25)
ax.set_xlim(-1.45, -0.70)
ax.set_ylim(-0.35, 2.65)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig12_subgroup_democratization.png", dpi=300)
plt.close()


# ============================================================
# 14) Final comparison across methods
# ============================================================
print("\n=== FINAL EFFECT COMPARISON ===")

effects_summary = pd.Series({
    "Naive": naive_diff,
    "PSM": psm_effect,
    "DML": cf_ate,
    "IV_baseline": float(iv_model.params["twoyr"]),
    "Rouse_IV": float(iv_rouse.params["twoyr"]),
    "PSM_low_ability": heterogeneity_effects["low"],
    "PSM_high_ability": heterogeneity_effects["high"],
    "PSM_low_income": low_income_effect,
    "PSM_high_income": high_income_effect,
    "PSM_minority": minority_effect,
    "PSM_nonminority": nonminority_effect
})
print(effects_summary)

# Figure 13: Smarter final comparison for Slide 13
methods = ["Naïve", "PSM", "CausalForestDML", "Baseline IV", "Rouse-style IV"]
coefs = np.array([
    naive_diff,
    psm_effect,
    cf_ate,
    float(iv_model.params["twoyr"]),
    float(iv_rouse.params["twoyr"])
])

# Confidence intervals only where available/meaningful in this script
ci_lower = np.array([
    np.nan,
    np.nan,
    cf_ate_lb,
    iv_lower,
    rouse_lower
])

ci_upper = np.array([
    np.nan,
    np.nan,
    cf_ate_ub,
    iv_upper,
    rouse_upper
])

method_colors = [RED, BLUE, PURPLE, ORANGE, GREEN]
y_pos = np.arange(len(methods))[::-1]

fig, ax = plt.subplots(figsize=(10.5, 6.0))

# background zones
ax.axvspan(-1.6, -0.9, color=RED, alpha=0.06)
ax.axvspan(-0.9, -0.2, color=GREEN, alpha=0.06)
ax.axvline(0, color="black", linewidth=1.2, linestyle="--")

for y, method, coef_value, lo, hi, color in zip(y_pos, methods, coefs, ci_lower, ci_upper, method_colors):
    if not np.isnan(lo):
        ax.plot([lo, hi], [y, y], color=color, linewidth=6, alpha=0.60)
        ax.plot([lo, lo], [y - 0.08, y + 0.08], color=color, linewidth=2)
        ax.plot([hi, hi], [y - 0.08, y + 0.08], color=color, linewidth=2)

    ax.scatter(coef_value, y, s=360, color=color, edgecolor=DARK, linewidth=1.2, zorder=3)

    label_x = coef_value + 0.08
    if coef_value > -0.55:
        label_x = coef_value + 0.10
    ax.text(label_x, y, f"{coef_value:.2f}", va="center", fontsize=15, weight="bold", color=DARK)

ax.set_yticks(y_pos)
ax.set_yticklabels(methods)
ax.set_xlabel("Estimated effect on educ86")
ax.set_title("Figure 13. Treatment effect depends strongly on identification strategy", pad=18)

ax.text(
    -1.25,
    -0.65,
    "Observed-confounding methods\nshow stronger negative effects",
    ha="center",
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=RED, alpha=0.90)
)

ax.text(
    -0.48,
    -0.65,
    "IV methods reduce magnitude\nand are statistically uncertain",
    ha="center",
    fontsize=11,
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GREEN, alpha=0.90)
)

ax.set_xlim(-1.65, 0.25)
ax.set_ylim(-1.0, len(methods))
ax.grid(axis="x", linestyle="--", alpha=0.25)

plt.tight_layout()
plt.savefig(FIG_DIR / "fig13_method_comparison.png", dpi=300)
plt.close()

print("\nSaved figures to:", FIG_DIR.resolve())