"""Общие функции для лабораторных работ по набору CVE: загрузка, валидация, очистка, статистика.

Модуль используется и ноутбуком, и скриптом `lab1_eda_cve.py`, чтобы логика очистки и
статистические формулы не расходились между ними.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# Порядок категорий (для графиков и таблиц)
AV_ORDER = ['NETWORK', 'ADJACENT', 'LOCAL', 'PHYSICAL']
SEV_ORDER = ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
JUNK_VENDORS = {'unknown', 'n/a', 'na', '-', ''}
CWE_PLACEHOLDERS = {'NVD-CWE-Other': np.nan, 'NVD-CWE-noinfo': np.nan}

CVSS_VERSION_LABELS = {3.0: 'v3.0', 3.1: 'v3.1', 4.0: 'v4.0'}


# --------------------------------------------------------------------------- загрузка
def load_dataset(path: str | Path = 'cve_dataset.csv') -> pd.DataFrame:
    """Читает cve_dataset.csv и приводит типы (даты, год, версия CVSS)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f'Нет файла {path}. Соберите его командой `python build_dataset.py` (см. README.md).')
    df = pd.read_csv(path, low_memory=False)
    for c in ('date_published', 'date_reserved'):
        df[c] = pd.to_datetime(df[c], format='mixed', errors='coerce')
    df['cvss_version'] = df['cvss_version'].map(CVSS_VERSION_LABELS)
    df['year'] = df['year'].astype('Int64')
    for c in ('vendor', 'product'):  # пустая строка при сборке = «не указан»
        df[c] = df[c].replace('', np.nan)
    return df


def severity_band(x: float):
    """Качественная шкала CVSS v3/v4 по числовой оценке."""
    if pd.isna(x):
        return np.nan
    return 'NONE' if x == 0 else 'LOW' if x < 4 else 'MEDIUM' if x < 7 else 'HIGH' if x < 9 else 'CRITICAL'


# --------------------------------------------------------------------------- валидация
def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Проверка целостности по классификации проблем качества данных (недопустимые значения,
    нарушение зависимости атрибутов, противоречивые/неинформативные записи)."""
    snapshot = df['date_published'].max()
    exp_sev = df['cvss_score'].map(severity_band)
    v3 = df['cvss_version'].isin(['v3.0', 'v3.1'])
    v4 = df['cvss_version'].eq('v4.0')
    rows = [
        ('Недопустимое значение', 'формат cve_id ≠ CVE-ГГГГ-N…',
         (~df['cve_id'].str.match(r'^CVE-\d{4}-\d{4,}$')).sum()),
        ('Недопустимое значение', 'cvss_score вне диапазона [0; 10]',
         ((df['cvss_score'] < 0) | (df['cvss_score'] > 10)).sum()),
        ('Недопустимое значение', 'год публикации раньше 1999',
         (df['year'] < 1999).sum()),
        ('Недопустимое значение', 'пустая дата публикации/резервирования',
         (df['date_published'].isna() | df['date_reserved'].isna()).sum()),
        ('Нарушение зависимости', 'severity не соответствует диапазону cvss_score',
         ((exp_sev != df['severity']) & df['cvss_score'].notna()).sum()),
        ('Нарушение зависимости', 'date_published раньше date_reserved',
         (df['date_published'] < df['date_reserved']).sum()),
        ('Нарушение зависимости', 'есть cvss_score, но нет attack_vector',
         (df['cvss_score'].notna() & df['attack_vector'].isna()).sum()),
        ('Нарушение зависимости', 'CVSS v3.x со значением user_interaction из v4 (PASSIVE/ACTIVE)',
         (v3 & df['user_interaction'].isin(['PASSIVE', 'ACTIVE'])).sum()),
        ('Нарушение зависимости', 'CVSS v4.0 со значением user_interaction из v3 (REQUIRED)',
         (v4 & df['user_interaction'].eq('REQUIRED')).sum()),
        ('Нарушение зависимости', 'n_cwe = 0, но cwe_id заполнен',
         ((df['n_cwe'] == 0) & df['cwe_id'].notna()).sum()),
        ('Нарушение зависимости', 'есть оценка CVSS, но нет версии CVSS',
         (df['cvss_score'].notna() & df['cvss_version'].isna()).sum()),
        ('Противоречивая/неинформативная', 'vendor = unknown / n/a',
         df['vendor'].str.lower().isin(JUNK_VENDORS - {''}).sum()),
        ('Противоречивая/неинформативная', 'cwe_id = NVD-CWE-Other / noinfo (заглушка)',
         df['cwe_id'].isin(CWE_PLACEHOLDERS).sum()),
    ]
    out = pd.DataFrame(rows, columns=['тип проблемы', 'проверка', 'записей'])
    out['записей'] = out['записей'].astype(int)
    out['% от набора'] = (out['записей'] / len(df) * 100).round(3)
    out.attrs['snapshot'] = snapshot
    return out


# --------------------------------------------------------------------------- очистка
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Стандартизация и коррекция. Исходный DataFrame не изменяется."""
    df = df.copy()
    df['attack_vector'] = df['attack_vector'].replace({'ADJACENT_NETWORK': 'ADJACENT'})
    df.loc[df['vendor'].str.lower().isin(JUNK_VENDORS), 'vendor'] = np.nan
    df['days_reserved_to_published'] = df['days_reserved_to_published'].clip(lower=0)
    df['cwe_id'] = df['cwe_id'].replace(CWE_PLACEHOLDERS)
    return df


# --------------------------------------------------------------------------- статистика
def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V Крамера с поправкой Бергсма на смещение (для таблиц сопряжённости r × k)."""
    t = pd.crosstab(x, y)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(t, correction=False)[0]
    n = t.values.sum()
    r, k = t.shape
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / max(1e-9, min(kc - 1, rc - 1))))


def eta_squared(cat: pd.Series, num: pd.Series) -> float:
    """Корреляционное отношение η²: доля дисперсии числового признака, объяснённая категорией."""
    d = pd.concat([cat, num], axis=1).dropna()
    c, y = d.columns
    g = d.groupby(c, observed=True)[y]
    ss_between = (g.count() * (g.mean() - d[y].mean()) ** 2).sum()
    ss_total = ((d[y] - d[y].mean()) ** 2).sum()
    return float(ss_between / ss_total)


def kruskal_epsilon_squared(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """Критерий Краскела–Уоллиса и его размер эффекта ε² = H / (n − 1) (0…1)."""
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return float(h), float(p), float(h / (n - 1))


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Δ Клиффа через статистику U: вероятность «a > b» минус вероятность «a < b» (−1…1)."""
    u = stats.mannwhitneyu(a, b, alternative='two-sided').statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Доверительный интервал Уилсона для доли k/n (корректен и при малых k)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def iqr_outliers(s: pd.Series) -> dict:
    """Границы правила Тьюки и число выбросов."""
    x = s.dropna()
    q1, q3 = x.quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (x < lo) | (x > hi)
    return dict(Q1=q1, Q3=q3, low=lo, high=hi, n_out=int(mask.sum()), pct_out=mask.mean() * 100, max=x.max())
