# shared generators for descriptive plots of recorded capybara collisions.

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from .data import filter_analysis_period
from .labels import INTENSITY_CUTOFF
from .publication_style import CLASS_COLORS, HI_PROPORTION


BLUE = CLASS_COLORS["LI"]
RED = CLASS_COLORS["HI"]
TEAL = "#72B7B2"
GREY = "#777777"


def wilson_interval(successes, totals, z=1.96):
    """compute Wilson intervals for binomial proportions (95% by default)."""
    successes = np.asarray(successes, dtype=float)
    totals = np.asarray(totals, dtype=float)
    valid_totals = np.where(totals > 0, totals, np.nan)

    proportion = successes / valid_totals
    denominator = 1 + z**2 / valid_totals
    centre = (proportion + z**2 / (2 * valid_totals)) / denominator
    half_width = z * np.sqrt((proportion * (1 - proportion) / valid_totals) + z**2 / (4 * valid_totals**2)) / denominator
    return np.clip(centre - half_width, 0, 1), np.clip(centre + half_width, 0, 1)


def load_descriptive_data(path):
    df = filter_analysis_period(pd.read_csv(path)).copy()

    df['Year'] = df['Year'].astype(int)
    df['Month'] = df['Month'].astype(int)
    df['Count'] = df['Count'].astype(int)
    df['Date'] = pd.to_datetime(dict(year=df['Year'], month=df['Month'], day=1))

    df['HighRisk'] = df['Count'] > INTENSITY_CUTOFF
    df = df.sort_values(['Date', 'Km']).reset_index(drop=True)
    return df


def aggregate_temporal(df):
    year_index = pd.Index(range(df['Year'].min(), df['Year'].max() + 1), name='Year')
    annual = df.groupby('Year').agg(
        Records=('Count', 'size'),
        TotalCollisions=('Count', 'sum'),
        HighRiskRecords=('HighRisk', 'sum'),
        HighRiskProportion=('HighRisk', 'mean'),
    ).reindex(year_index)
    annual[['Records', 'TotalCollisions', 'HighRiskRecords']] = annual[['Records', 'TotalCollisions', 'HighRiskRecords']].fillna(0).astype(int)
    annual['CILow'], annual['CIHigh'] = wilson_interval(annual['HighRiskRecords'], annual['Records'])

    month_index = pd.Index(range(1, 13), name='Month')
    monthly = df.groupby('Month').agg(
        Records=('Count', 'size'),
        TotalCollisions=('Count', 'sum'),
        HighRiskRecords=('HighRisk', 'sum'),
        HighRiskProportion=('HighRisk', 'mean'),
    ).reindex(month_index)
    monthly['CILow'], monthly['CIHigh'] = wilson_interval(monthly['HighRiskRecords'], monthly['Records'])
    year_month_proportion = df.groupby(['Year', 'Month'])['HighRisk'].mean().rename('HighRiskProportion').reset_index()
    return annual, monthly, year_month_proportion


def aggregate_spatial(df):
    spatial = df.groupby('Km').agg(
        Records=('Count', 'size'),
        TotalCollisions=('Count', 'sum'),
        MeanCount=('Count', 'mean'),
        MedianCount=('Count', 'median'),
        HighRiskRecords=('HighRisk', 'sum'),
        HighRiskProportion=('HighRisk', 'mean'),
        ObservedYears=('Year', 'nunique'),
    ).sort_index()

    high_risk_years = df.loc[df['HighRisk']].groupby('Km')['Year'].nunique().rename('HighRiskYears')
    spatial = spatial.join(high_risk_years).fillna({'HighRiskYears': 0})
    spatial['HighRiskYears'] = spatial['HighRiskYears'].astype(int)
    spatial['HighRiskYearProportion'] = spatial['HighRiskYears'] / spatial['ObservedYears']
    spatial['CILow'], spatial['CIHigh'] = wilson_interval(spatial['HighRiskRecords'], spatial['Records'])
    return spatial


def plot_annual(annual):
    fig, ax = plt.subplots(1, 1, figsize=(15, 9.5))
    x = annual.index.to_numpy()
    width = 0.38

    observed = annual.loc[annual['HighRiskProportion'].notna()]
    ax.bar(observed.index - width / 2, observed['TotalCollisions'], width=width, color=BLUE, label='Recorded fatalities')
    ax.bar(observed.index + width / 2, observed['Records'], width=width, color=TEAL, label='Positive kilometer–months')
    if {2007, 2008, 2009}.issubset(annual.index) and not observed.index.isin([2007, 2008, 2009]).any():
        ax.axvspan(2006.5, 2009.5, color='#E9EDF0', zorder=0)
        ax.text(2008, .57, 'Monitoring gap\n2007–2009', ha='center', va='center', color='#444444',
                transform=ax.get_xaxis_transform())
    ax.set_ylabel('Observed count')
    ax.legend(frameon=False, ncol=2)

    label_years = x[::2]
    ax.set_xticks(label_years)
    ax.set_xticks(x, minor=True)
    ax.tick_params(axis='x', which='major', bottom=True, length=7, width=1.0, pad=7)
    ax.tick_params(axis='x', which='minor', bottom=True, length=3.5, width=0.8)
    ax.set_xlim(x.min() - 0.6, x.max() + 0.6)
    ax.grid(axis='x', which='both', visible=False)

    fig.suptitle('Annual capybara collision records', y=1.01, fontweight='bold')
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_seasonality(df, monthly, year_month_proportion):
    month_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

    fig, ax = plt.subplots(figsize=(14, 7.5))
    for month, group in year_month_proportion.groupby('Month'):
        offsets = np.linspace(-0.18, 0.18, len(group)) if len(group) > 1 else np.array([0.0])
        ax.scatter(np.full(len(group), month) + offsets, group['HighRiskProportion'], color=GREY, alpha=0.25, s=32, edgecolor='none')

    yerr = np.vstack([monthly['HighRiskProportion'] - monthly['CILow'], monthly['CIHigh'] - monthly['HighRiskProportion']])
    ax.errorbar(monthly.index, monthly['HighRiskProportion'], yerr=yerr, color=RED, marker='o', markersize=8, linewidth=2.5, capsize=5, zorder=4)
    ax.axhline(df['HighRisk'].mean(), color=GREY, linestyle=':', linewidth=1.6)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    seasonal_upper_limit = min(1.0, max(0.45, year_month_proportion['HighRiskProportion'].max() + 0.08))
    ax.set(xlabel='Month', ylabel=HI_PROPORTION, xticks=monthly.index, xticklabels=month_labels, ylim=(0, seasonal_upper_limit))
    ax.set_title('Seasonal distribution of HI records', pad=18)
    ax.legend(
        handles=[
            plt.Line2D([], [], color=RED, marker='o', label='Pooled monthly proportion (95% CI)'),
            plt.Line2D([], [], color=GREY, marker='o', linestyle='None', alpha=0.35, label='Year-specific estimates'),
            plt.Line2D([], [], color=GREY, linestyle=':', label='Study-period average'),
        ], frameon=False, loc='upper right',
    )
    sns.despine(ax=ax)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_spatial(df, spatial):
    plot_km = pd.Index(range(int(df['Km'].min()), int(df['Km'].max()) + 1), name='Km')
    spatial_plot = spatial.reindex(plot_km)

    fig, axes = plt.subplots(2, 1, figsize=(15, 9.5), sharex=True, gridspec_kw={'height_ratios': [1.3, 0.8]})
    valid = spatial_plot['Records'].notna()
    # preserve the archived plot cutoff. the notebook's descriptive shortlist uses 30.
    supported = spatial_plot['Records'].ge(10).fillna(False)
    sparse = valid & ~supported
    x = spatial_plot.index.to_numpy()
    prop = spatial_plot['HighRiskProportion'].to_numpy(dtype=float)
    lower_error = prop - spatial_plot['CILow'].to_numpy(dtype=float)
    upper_error = spatial_plot['CIHigh'].to_numpy(dtype=float) - prop
    supported_prop = prop.copy()
    supported_prop[~supported.to_numpy()] = np.nan

    axes[0].plot(x, supported_prop, color=RED, marker='o', linewidth=2.2, label='Sufficient support (n ≥ 10)')
    axes[0].errorbar(x[supported], prop[supported], yerr=np.vstack([lower_error[supported], upper_error[supported]]), color=RED, fmt='none', capsize=4)
    axes[0].errorbar(x[sparse], prop[sparse], yerr=np.vstack([lower_error[sparse], upper_error[sparse]]), color=GREY, marker='o', markerfacecolor='white', linestyle='none', capsize=4, label='Sparse support (n < 10)')
    axes[0].axhline(df['HighRisk'].mean(), color=GREY, linestyle=':', label='Study-period average')
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    axes[0].set_ylabel(HI_PROPORTION)
    axes[0].legend(frameon=False)

    axes[1].bar(x, spatial_plot['Records'].fillna(0), color=BLUE, alpha=0.78)
    axes[1].set(xlabel='BR-471 kilometer', ylabel='Km-month records', xticks=plot_km)
    for km, n in spatial_plot['Records'].dropna().items():
        if n < 10:
            axes[1].text(km, n + 2, f'n={int(n)}', ha='center', fontsize=9, color=GREY)

    fig.suptitle('Observed HI along BR-471', y=1.01, fontweight='bold')
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig
