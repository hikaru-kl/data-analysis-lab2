# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Лабораторная работа №2. Предварительная обработка данных и оптимизация признакового пространства
# **Курс:** Введение в интеллектуальный анализ данных  
# **Набор данных:** CVE (CVE List V5 + каталог CISA KEV), собран в лабораторной №1 (`build_dataset.py`)
#
# **Цель:** провести предварительную обработку и оптимизировать признаковое пространство.
#
# **Опора на лекции.** Структура работы повторяет две лекции курса:
# * *«Предварительная обработка данных»*: классификация проблем качества (Single-/Multi-Source, Schema-/Instance-Level), этапы очистки
#   I–V (анализ → правила преобразования → верификация → трансформация → обратная загрузка), профилирование и «извлечение данных»
#   (ограничения целостности), валидация, стандартизация, нормирование, дискретизация;
# * *«Оптимизация признакового пространства»*: постановка задачи (D, N, n, m), причины и требования к новым признакам, «лёгкие» случаи
#   (исключение дублирующих и неинформативных, агрегирование однотипных), **трансформация (метод главных компонент)** и **выбор признаков без
#   трансформации (метод Джеффриса–Матуситы, усечённый/полный/случайный/эволюционный перебор)**.
#
# **Задача классификации:** предсказать по описанию уязвимости (тип ошибки CWE, метрики CVSS, технологический стек, служебные признаки записи),
# попадёт ли CVE в каталог **CISA KEV** (`in_kev = 1`), то есть будет ли она реально эксплуатироваться. Класс редкий (≈ 0,4 %), поэтому качество
# измеряется **PR-AUC (average precision)**.
#
# > Каждое решение проверяется на данных: способы заполнения — **искусственным скрытием известных значений** и по PR-AUC; кодирование,
# > нормирование, выбросы и сжатие признаков — по PR-AUC на отложенной выборке с **разбиением по времени** (обучение — CVE до 2023 г., тест — 2024–2025 гг.;
# > 2026 г. в оценку не входит, т. к. метки KEV у свежих CVE ещё «не дозрели»).

# %%
import itertools
import os
import pickle
import sys
import time
import warnings
from math import comb
from pathlib import Path

import matplotlib
IN_NOTEBOOK = 'ipykernel' in sys.modules
if not IN_NOTEBOOK:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler

if IN_NOTEBOOK:
    from IPython.display import Markdown, display
else:
    display, Markdown = print, str

import cve_lib as cl
import cve_prep as cp

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'savefig.bbox': 'tight', 'axes.titleweight': 'bold'})
pd.set_option('display.max_columns', 60, 'display.width', 190, 'display.max_colwidth', 80)
FIGS = Path('figs2'); FIGS.mkdir(exist_ok=True)
RNG = np.random.default_rng(42)
USE_CACHE = os.environ.get('LAB2_CACHE') == '1'     # только для отладки: кэш тяжёлых шагов в cache2/
CACHE = Path('cache2'); CACHE.mkdir(exist_ok=True)


def savefig(name):
    plt.tight_layout(); plt.savefig(FIGS / name)
    plt.show() if IN_NOTEBOOK else plt.close()


def cached(name, fn):
    f = CACHE / f'{name}.pkl'
    if USE_CACHE and f.exists():
        return pickle.load(open(f, 'rb'))
    out = fn()
    if USE_CACHE:
        pickle.dump(out, open(f, 'wb'))
    return out


fmt = lambda n: f'{n:,}'.replace(',', '\u00a0')                     # noqa: E731
r = lambda x, d=1: f'{x:.{d}f}'.replace('.', ',')                  # noqa: E731
pc = lambda x, d=1: r(x, d) + ' %'                                  # noqa: E731

# %% [markdown]
# ## 1. Выбор набора данных, постановка задачи, аудит утечек цели
#
# Набор удовлетворяет требованиям: ≈ 417 тыс. строк, 33 столбца разных типов, есть пропуски и категориальные признаки.
# Источник один (CVE List V5), поэтому к нему применимы проблемы *Single-Source*; присоединение каталога KEV — это интеграция второго
# источника (*Multi-Source*), её целостность проверяется в разделе 2.

# %%
df_raw = cl.load_dataset('cve_dataset.csv')
df = cl.clean(df_raw)
print(f'Набор: {fmt(len(df))} строк × {df.shape[1]} столбцов; KEV: {fmt(int(df.in_kev.sum()))} ({pc(df.in_kev.mean() * 100, 2)})')

# %% [markdown]
# В задаче классификации важно не дать модели «подсмотреть» ответ, поэтому сначала проверим признаки на утечки цели.
# **Утечка №1: `ssvc_exploitation`.** CISA выставляет значение `active` по каталогу KEV, то есть признак почти дублирует цель.

# %%
display(pd.crosstab(df.ssvc_exploitation.fillna('нет данных'), df.in_kev.map({0: 'не KEV', 1: 'KEV'})))

# %% [markdown]
# **Утечка №2: происхождение оценки CVSS.** Если оценку добавляет не сам CNA, а CISA (блок ADP), то у KEV-записей оценка есть почти всегда.
# Проверим, как доля KEV зависит от того, *кто* поставил оценку.

# %%
src = df.cvss_source.fillna('нет оценки').str.replace(r'^adp:.*', 'ADP (в основном CISA)', regex=True).replace({'cna': 'CNA'})
tab = pd.crosstab(src, df.in_kev)
tab['доля KEV, %'] = tab[1] / tab.sum(axis=1) * 100
ci = tab.apply(lambda x: cl.wilson_ci(int(x[1]), int(x[0] + x[1])), axis=1, result_type='expand') * 100
tab['ДИ от'], tab['ДИ до'] = ci[0], ci[1]
tab = tab.rename(columns={0: 'не KEV', 1: 'KEV'})
display(tab.round(3))
LEAK = dict(adp=tab.loc['ADP (в основном CISA)', 'доля KEV, %'], cna=tab.loc['CNA', 'доля KEV, %'], none=tab.loc['нет оценки', 'доля KEV, %'],
            ssvc_nonkev=int(((df.ssvc_exploitation == 'active') & (df.in_kev == 0)).sum()))

fig, ax = plt.subplots(figsize=(8, 3.6))
t = tab.sort_values('доля KEV, %')
ax.barh(t.index, t['доля KEV, %'], xerr=[t['доля KEV, %'] - t['ДИ от'], t['ДИ до'] - t['доля KEV, %']], color=['#999', '#4f81bd', '#c0504d'], capsize=3)
ax.set_xlabel('доля CVE из KEV, % (95 % ДИ Уилсона)'); ax.set_title('Доля KEV в зависимости от того, кто поставил оценку CVSS')
savefig('01_leak_cvss_source.png')

# %% [markdown]
# Среди записей **без оценки KEV нет совсем**, а среди записей с оценкой от CISA доля KEV на порядок выше: модель научилась бы правилу
# «оценку поставил CISA ⇒ вероятно KEV», не связанному со свойствами уязвимости. **Решение:** оценки CVSS, поставленные не CNA, заменяются пропусками.
# Одновременно применяется стандартизация названий (раздел 2); обе операции выполняет `cve_prep.make_frame`.

# %%
X, y, meta = cp.make_frame(df)
has = X.cvss_score.notna()
LEAK['after_with'], LEAK['after_without'] = y[has].mean() * 100, y[~has].mean() * 100
print(f'Доля KEV среди записей с оценкой CNA: {pc(y[has].mean() * 100, 3)}; без оценки (включая замаскированные): {pc(y[~has].mean() * 100, 3)}')
print(f'Пропусков в блоке CVSS после маскирования: {pc((~has).mean() * 100)} (было {pc(df.cvss_score.isna().mean() * 100)})')
display(pd.DataFrame({'причина исключения': cp.EXCLUDED}))

# %% [markdown]
# ### 1.1. Постановка задачи (обозначения лекции)
# Обучающая выборка **D = {(xᵢ, yᵢ)}**, xᵢ ∈ X, yᵢ ∈ Y, i = 1…N; xᵢ = (x₁, …, xₙ) — вектор признаков; yᵢ — метка (m = 1).
# Требуется восстановить зависимость y = f(x), то есть по новому объекту предсказать, попадёт ли CVE в KEV.

# %%
yr = meta.year.to_numpy()
is_tr, is_te = yr <= 2023, (yr >= 2024) & (yr <= 2025)
Xtr, ytr, Xte, yte = X[is_tr], y[is_tr], X[is_te], y[is_te]
roles = pd.DataFrame({'роль': ['числовой'] * len(cp.NUM) + ['бинарный'] * len(cp.BIN) + ['категориальный'] * len(cp.CAT)}, index=cp.NUM + cp.BIN + cp.CAT)
roles['уникальных'] = X.nunique(); roles['пропусков, %'] = (X.isna().mean() * 100).round(1)
display(roles)
print(f'N (вся выборка) = {fmt(len(X))};  n (признаков) = {X.shape[1]};  m = 1')
print(f'Обучение: N = {fmt(len(Xtr))} (KEV: {fmt(int(ytr.sum()))});  тест: N = {fmt(len(Xte))} (KEV: {fmt(int(yte.sum()))});  PR-AUC случайной модели ≈ {yte.mean():.4f}')
print(f'Положительных примеров на признак: {ytr.sum() / (X.shape[1] + 1):.0f} (N/(p+1) для положительного класса — аргумент лекции о точности выводов)')

# %% [markdown]
# ## 2. Предварительная обработка данных (лекция 1)
# ### 2.1. Классификация проблем качества и результаты проверки
# Лекция делит проблемы на *Single-Source* и *Multi-Source*, а каждую из групп — на *Schema-Level* (ограничения схемы) и *Instance-Level* (собственно записи).
# Проверим набор по каждому классу, считая нарушения **до** и **после** очистки.

# %%
def variant_spellings(s):
    """Названия, записанные в нескольких вариантах написания (регистр/пробелы): (число названий, число затронутых строк)."""
    s = s.dropna()
    norm = s.str.strip().str.replace(r'\s+', ' ', regex=True).str.lower()
    k = pd.DataFrame({'raw': s, 'norm': norm}).groupby('norm').raw.nunique()
    return int((k > 1).sum()), int(norm.map(k).gt(1).sum())


kev_ids = pd.read_csv('data/known_exploited_vulnerabilities.csv')['cveID'] if Path('data/known_exploited_vulnerabilities.csv').exists() else None
chk_raw = cl.validate(df_raw).set_index('проверка')['записей']
chk_cln = cl.validate(df).set_index('проверка')['записей']
std = cp.standardize_text(df)
vb, vr = variant_spellings(df['vendor']); va, vra = variant_spellings(std['vendor'])
merged = int(df.vendor.dropna().str.contains(r';| / ', regex=True).sum())
dup_cve = int(df.cve_id.duplicated().sum())
kev_missing = int((~kev_ids.isin(set(df.cve_id))).sum()) if kev_ids is not None else None
rows = [
    ('Single-Source / Schema', 'Атрибут: недопустимые значения', 'cvss_score ∉ [0; 10]', chk_raw['cvss_score вне диапазона [0; 10]'], chk_cln['cvss_score вне диапазона [0; 10]']),
    ('Single-Source / Schema', 'Атрибут: недопустимые значения', 'формат cve_id', chk_raw['формат cve_id ≠ CVE-ГГГГ-N…'], chk_cln['формат cve_id ≠ CVE-ГГГГ-N…']),
    ('Single-Source / Schema', 'Запись: нарушение зависимости атрибутов', 'severity ≠ f(cvss_score)', chk_raw['severity не соответствует диапазону cvss_score'], chk_cln['severity не соответствует диапазону cvss_score']),
    ('Single-Source / Schema', 'Запись: нарушение зависимости атрибутов', 'срок резервирования → публикации < 0 (даты перепутаны)', int((df_raw['date_published'] < df_raw['date_reserved']).sum()), int((df['days_reserved_to_published'] < 0).sum())),
    ('Single-Source / Schema', 'Запись: нарушение зависимости атрибутов', 'есть оценка CVSS, нет вектора атаки', chk_raw['есть cvss_score, но нет attack_vector'], chk_cln['есть cvss_score, но нет attack_vector']),
    ('Single-Source / Schema', 'Тип записи: нарушение уникальности', 'повторы cve_id', dup_cve, dup_cve),
    ('Single-Source / Instance', 'Атрибут: пропущенное/неинформативное значение', 'vendor = unknown / n/a', chk_raw['vendor = unknown / n/a'], chk_cln['vendor = unknown / n/a']),
    ('Single-Source / Instance', 'Атрибут: пропущенное/неинформативное значение', 'cwe_id — заглушка NVD-CWE-*', chk_raw['cwe_id = NVD-CWE-Other / noinfo (заглушка)'], chk_cln['cwe_id = NVD-CWE-Other / noinfo (заглушка)']),
    ('Single-Source / Instance', 'Атрибут: разные написания в одной номенклатуре', f'vendor: названий в нескольких написаниях ({fmt(vb)})', vr, vra),
    ('Single-Source / Instance', 'Атрибут: объединённые значения', 'vendor со списком через «;» или « / »', merged, merged),
    ('Single-Source / Instance', 'Запись: нарушение зависимости атрибутов', 'версия CVSS и допустимые значения UI', chk_raw['CVSS v3.x со значением user_interaction из v4 (PASSIVE/ACTIVE)'] + chk_raw['CVSS v4.0 со значением user_interaction из v3 (REQUIRED)'],
     chk_cln['CVSS v3.x со значением user_interaction из v4 (PASSIVE/ACTIVE)'] + chk_cln['CVSS v4.0 со значением user_interaction из v3 (REQUIRED)']),
    ('Single-Source / Instance', 'Запись: нарушение зависимости атрибутов', 'n_cwe = 0, но cwe_id указан', chk_raw['n_cwe = 0, но cwe_id заполнен'], chk_cln['n_cwe = 0, но cwe_id заполнен']),
]
if kev_missing is not None:
    rows.append(('Multi-Source (CVE + KEV)', 'Источник: нарушение ссылочной целостности', 'идентификаторы KEV, которых нет в наборе CVE', kev_missing, kev_missing))
    rows.append(('Multi-Source (CVE + KEV)', 'Тип записи: дубликаты после слияния', 'повторы cveID в KEV', int(kev_ids.duplicated().sum()), int(kev_ids.duplicated().sum())))
dirty = pd.DataFrame(rows, columns=['уровень', 'класс проблемы (лекция)', 'проверка', 'до очистки', 'после очистки'])
display(dirty)
DIRTY = dict(vendor_names=vb, vendor_rows=vr, vendor_before=df.vendor.nunique(), vendor_after=std.vendor.nunique())

# %% [markdown]
# Найденные проблемы: (1) **разные написания одного вендора** (`TP-Link` / `Tp-Link` / `TP-LINK`) — пример из лекции про «разные наименования в пределах одной номенклатуры»;
# исправляется стандартизацией; (2) заглушки вместо пропусков (`unknown`, `NVD-CWE-noinfo`); (3) единичные нарушения порядка дат. Остальное — в норме.
# Интеграция с KEV чистая: ссылочная целостность соблюдена, повторов нет.
#
# ### 2.2. Этап I. Анализ данных: профилирование и «извлечение данных»
# **Профилирование** (лекция): для каждого атрибута — тип, диапазон/длина, частота дискретных значений, дисперсия, уникальность, доля `null`.

# %%
def profile(Xd):
    rows = []
    for c in Xd.columns:
        s = Xd[c]
        isnum = pd.api.types.is_numeric_dtype(s)
        vc = s.value_counts(dropna=True)
        rows.append(dict(признак=c, тип='число' if isnum else 'строка', диапазон_или_длина=(f'{s.min():.4g} … {s.max():.4g}' if isnum else
                         f'{s.dropna().astype(str).str.len().min()} … {s.dropna().astype(str).str.len().max()} симв.'),
                         уникальных=s.nunique(), доля_топ1_pct=vc.iloc[0] / vc.sum() * 100, дисперсия=(s.var() if isnum else np.nan),
                         null_pct=s.isna().mean() * 100))
    return pd.DataFrame(rows).set_index('признак').round(3)


display(profile(X))

# %% [markdown]
# **Извлечение данных (data mining):** поиск связей между атрибутами и **ограничений целостности**, по которым можно судить о пропусках и ошибках.

# %%
blk = X[cp.CVSS_BLOCK].isna()
print(f'Ограничение 1. Блок CVSS (9 столбцов) пропущен/заполнен целиком у {pc((blk.all(axis=1) | ~blk.any(axis=1)).mean() * 100)} строк → пропуски общие, а не независимые.')
print(f'Ограничение 2. n_cwe = 0 ⇔ CWE не указан: расхождений {fmt(int(((df.n_cwe == 0) != df.cwe_id.isna()).sum()))} из {fmt(len(df))}.')
print(f'Ограничение 3. severity однозначно определяется cvss_score: нарушений {chk_cln["severity не соответствует диапазону cvss_score"]}.')
print('Связь пропуска vendor с издателем (assigner):'); display((df.assign(vendor_пуст=df.vendor.isna()).groupby('assigner').vendor_пуст.agg(['mean', 'size'])
      .query('size > 5000').sort_values('mean', ascending=False).head(6).assign(mean=lambda d: (d['mean'] * 100).round(1)).rename(columns={'mean': 'vendor пуст, %', 'size': 'CVE'})))
print('Пересечение пропусков vendor × cwe_id × CVSS (% по строке):')
display(pd.crosstab([X.vendor.isna().map({True: 'vendor пуст', False: 'vendor есть'}), X.cwe_id.isna().map({True: 'CWE пуст', False: 'CWE есть'})],
                    X.cvss_score.isna().map({True: 'CVSS пуст', False: 'CVSS есть'}), normalize='index').mul(100).round(1))

# %% [markdown]
# ### 2.3. Этап II. Правила преобразования (transformation workflow & mapping rules)
# Правила выводятся из этапа I; каждое привязано к классу проблем лекции.

# %%
rules = pd.DataFrame([
    ('Извлечение значений из атрибутов (attribute split)', 'date_published, date_reserved → year, days_reserved_to_published; cwe_id «CWE-79» → проверка формата ^CWE-\\d+$ (нарушений нет)'),
    ('Валидация и коррекция', 'ADJACENT_NETWORK → ADJACENT; отрицательные интервалы дат → 0; проверка зависимостей (раздел 2.1)'),
    ('Стандартизация', 'vendor, assigner: убрать пробелы по краям, схлопнуть повторные пробелы, единый регистр'),
    ('Неинформативные значения', 'vendor = unknown / n/a и NVD-CWE-Other / noinfo → пропуск (NaN)'),
    ('Утечка цели (аудит, раздел 1)', 'оценки CVSS не от CNA → пропуск; исключить ssvc_exploitation, severity, product, служебные поля'),
    ('Интеграция источников (multi-source)', 'in_kev = 1, если cveID есть в KEV; соединение 1:1 по cve_id, ссылочная целостность и повторы проверены (раздел 2.1)'),
], columns=['этап по лекции', 'правило'])
display(rules)

# %% [markdown]
# ### 2.4. Этап III. Верификация на небольшой выборке
# Прежде чем применять правила ко всему набору, применим их к случайным 20 000 строк и убедимся, что нарушения исчезли и ничего лишнего не испорчено.

# %%
smp = df_raw.sample(20000, random_state=0)
v_before = cl.validate(smp).set_index('проверка')['записей']
smp_c = cp.standardize_text(cl.clean(smp))
v_after = cl.validate(smp_c).set_index('проверка')['записей']
ver = pd.DataFrame({'нарушений до': v_before, 'нарушений после': v_after}); ver = ver[(ver > 0).any(axis=1)]
display(ver)
chg = pd.DataFrame({'до': smp.vendor, 'после': smp_c.vendor}).dropna()
chg = chg[chg['до'] != chg['после']]
print(f'Изменено значений vendor на выборке: {len(chg)} из {smp.vendor.notna().sum()}; примеры:'); display(chg.sample(6, random_state=1))
print('Контроль: число строк и столбцов не изменилось:', smp.shape == smp_c.shape)

# %% [markdown]
# ### 2.5. Этап IV. Трансформация всего набора
# Правила применены ко всему набору (`cl.clean` + `cp.standardize_text` + маскирование оценок не от CNA = `cp.make_frame`). Результат:

# %%
print(f'vendor: {fmt(DIRTY["vendor_before"])} уникальных названий → {fmt(DIRTY["vendor_after"])} после стандартизации '
      f'(объединено {fmt(DIRTY["vendor_before"] - DIRTY["vendor_after"])} вариантов написания; затронуто {fmt(DIRTY["vendor_rows"])} строк)')
print('Этап V (обратная загрузка очищенных данных) — раздел 8: очищенный набор сохраняется в cve_clean_imputed.csv.gz.')

# %% [markdown]
# ### 2.6. Дубликаты и категориальные признаки

# %%
print('Полных дубликатов строк (с cve_id):', df.duplicated().sum(), '| повторов cve_id:', dup_cve)
dup = X.duplicated(keep=False)
print(f'Строк, чей набор признаков встречается более одного раза: {fmt(int(dup.sum()))} ({pc(dup.mean() * 100)}); среди KEV: {pc(dup[y == 1].mean() * 100)}')
conflict = X[dup].assign(y=y[dup]).groupby(list(X.columns), dropna=False)['y'].agg(['nunique', 'size'])
print(f'Групп одинаковых векторов признаков: {fmt(len(conflict))}; из них с противоречивой меткой: {fmt(int((conflict["nunique"] > 1).sum()))}')

# %% [markdown]
# Повторы векторов признаков — не ошибки (разные CVE, например десятки XSS в одном плагине, имеют одинаковые значения); удалять их не нужно, но группы с
# **противоречивой меткой** — нижняя граница достижимой точности. Характеристики категориальных признаков:

# %%
rows = []
for c in cp.CAT:
    vc = X[c].value_counts(dropna=True); n = vc.sum()
    rows.append(dict(признак=c, уровней=len(vc), пропусков_pct=X[c].isna().mean() * 100, топ_значение=vc.index[0], доля_топ1_pct=vc.iloc[0] / n * 100,
                     доля_топ10_pct=vc.head(10).sum() / n * 100, редких_уровней_pct=(vc / n < 0.001).mean() * 100, доля_KEV_топ1_pct=y[X[c] == vc.index[0]].mean() * 100))
cat_char = pd.DataFrame(rows).set_index('признак').round(1)
display(cat_char)

# %% [markdown]
# CVSS-метрики имеют 2–4 уровня, `tech_stack` — 15; а **`vendor`, `cwe_id`, `assigner`** — длинный хвост редких уровней: One-Hot без сжатия взорвёт размерность,
# порядковый код даёт бессмысленный порядок. Это определяет выбор способов кодирования (раздел 5).
#
# ## 3. Корреляционная матрица и её пригодность для отбора признаков
# Корреляция по Спирмену (устойчива к выбросам и тяжёлым хвостам, применима к порядковым признакам), попарно по наблюдаемым значениям.
# CVSS-метрики включены как порядковые (от менее к более опасному); номинальные признаки с условным порядком не включены.

# %%
Xo = X[cp.NUM + cp.BIN].astype(float).copy()
for c in cp.CVSS_CATS:
    Xo[c] = X[c].map({v: i for i, v in enumerate(cp.ORDERS[c])})
Xo[cp.TARGET] = y
corr = Xo.corr('spearman')
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(corr, mask=np.triu(np.ones_like(corr, dtype=bool), 1), annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0, square=True,
            annot_kws={'size': 7}, cbar_kws={'shrink': .7}, ax=ax)
ax.set_title('Корреляционная матрица (Спирмен, попарно по наблюдаемым значениям)')
savefig('03_corr_matrix.png')
pairs = (corr.where(np.tril(np.ones(corr.shape, bool), -1)).stack().rename('rho').to_frame().assign(abs_rho=lambda d: d.rho.abs()).sort_values('abs_rho', ascending=False))
print('Самые сильные связи между признаками (кандидаты на исключение как дубли):'); display(pairs.head(8).round(3)[['rho']])
tgt = corr[cp.TARGET].drop(cp.TARGET).sort_values(key=abs, ascending=False)
print('Связь признаков с целью in_kev (Спирмен):'); display(tgt.round(3).head(6).to_frame('rho'))

# %% [markdown]
# **Оценка пригодности.** Матрица хороша для поиска *дублирующих* признаков (пары с большим |ρ|). Для отбора *релевантных* — слабый инструмент: цель бинарная и
# очень редкая (|ρ| с ней не превышает нескольких сотых даже у заведомо полезных признаков), измеряется только монотонная связь, а категориальные
# признаки с большим числом уровней в матрицу не попадают. Сравнение с методом Джеффриса–Матуситы и взаимной информацией — в разделе 9.

# %% [markdown]
# ## 4. Заполнение пропусков: три способа
# * **M1 — медиана / мода** по обучающей выборке (простейший способ; пропуск «стирается»).
# * **M2 — уровень «MISSING» + индикаторы** (категории получают отдельный уровень, числа — медиана плюс флаг пропуска; пропуск сохраняется как информация).
# * **M3 — модельное заполнение («извлечение данных» по лекции):** для каждого столбца с пропусками градиентный бустинг, обученный на известных значениях,
#   предсказывает недостающие по остальным признакам, то есть использует связи между атрибутами.
#
# ### 4.1. Точность восстановления: скрываем известные значения и сравниваем с истиной

# %%
mask_res, mask_info = cached('masking', lambda: cp.masking_eval(X, n=60000, frac=0.25, seed=0))
display(mask_res.T.round(3))

# %% [markdown]
# M2 восстановлением не является (константа «MISSING» ничего не предсказывает), а для числового `cvss_score` совпадает с M1 (медиана). Поэтому сравниваются M1 и M3.
# Важно смотреть не только на ошибку, но и на **разброс восстановленных значений**: медиана даёт нулевую дисперсию (все пропуски превращаются в одно число),
# модель сжимает разброс, но не уничтожает его.

# %%
true_s, m3_s = mask_info['truth']['cvss_score'], mask_info['imputed']['M3'].loc[mask_info['hide'], 'cvss_score']
m1_s = mask_info['imputed']['M1'].loc[mask_info['hide'], 'cvss_score']
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
sns.kdeplot(true_s, label='истинные значения', ax=axes[0], color='k', lw=2, bw_adjust=.6)
sns.kdeplot(m3_s, label='M3: модель', ax=axes[0], color='#c0504d', bw_adjust=.6)
axes[0].axvline(m1_s.iloc[0], color='#4f81bd', ls='--', label='M1: медиана (одно число)')
axes[0].set_title('cvss_score: истинное и восстановленное распределение (скрытые 25 %)'); axes[0].set_xlabel('CVSS'); axes[0].legend()
axes[1].scatter(true_s + RNG.uniform(-.1, .1, len(true_s)), m3_s + RNG.uniform(-.1, .1, len(m3_s)), s=3, alpha=.15, color='#c0504d')
axes[1].plot([0, 10], [0, 10], 'k--', lw=1)
axes[1].set_xlabel('истинное значение'); axes[1].set_ylabel('M3: предсказание'); axes[1].set_title('M3: предсказание vs истина')
savefig('04_imputation_quality.png')
print(f'Корреляция предсказания M3 с истиной: {np.corrcoef(true_s, m3_s)[0, 1]:.2f}')

# %% [markdown]
# ### 4.2. Влияние на итоговую задачу (классификация KEV)
# Заполнители обучаются **только на обучающей части**. Классификатор — градиентный бустинг на сбалансированной по классам обучающей выборке
# (все положительные + 30× отрицательных); метрика — PR-AUC на полном тесте, среднее по 3 случайным подвыборкам отрицательных примеров.

# %%
def evaluate(A_tr, y_tr, A_te, y_te, seeds=(0, 1, 2), neg_ratio=30):
    """PR-AUC и ROC-AUC (среднее и σ по подвыборкам отрицательных примеров)."""
    pos = np.flatnonzero(y_tr.to_numpy() == 1); neg = np.flatnonzero(y_tr.to_numpy() == 0)
    ap, auc = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = np.concatenate([pos, rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)])
        clf = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_leaf_nodes=15, early_stopping=False, random_state=s)
        clf.fit(A_tr.iloc[idx], y_tr.iloc[idx])
        p = clf.predict_proba(A_te)[:, 1]
        ap.append(average_precision_score(y_te, p)); auc.append(roc_auc_score(y_te, p))
    return dict(PR_AUC=np.mean(ap), PR_AUC_std=np.std(ap), ROC_AUC=np.mean(auc))


def run_imputation_experiment():
    out, cache = {}, {}
    for key in ('M1', 'M2', 'M3'):
        imp = cp.IMPUTERS[key]().fit(Xtr)
        Itr, Ite = imp.transform(Xtr), imp.transform(Xte)
        coder = cp.OrdinalCoder().fit(Itr)
        out[cp.IMPUTERS[key].name] = evaluate(coder.transform(Itr), ytr, coder.transform(Ite), yte)
        cache[key] = (imp, Itr, Ite)
    mp = {c: {v: i for i, v in enumerate(Xtr[c].value_counts().index)} for c in cp.CAT}
    nan_enc = lambda A: A.assign(**{c: A[c].map(mp[c]) for c in cp.CAT}).astype(float)          # noqa: E731
    out['без заполнения (NaN → бустинг)'] = evaluate(nan_enc(Xtr), ytr, nan_enc(Xte), yte)
    return out, cache


imp_out, imp_cache = cached('imputation_exp', run_imputation_experiment)
imp_res = pd.DataFrame(imp_out).T
display(imp_res.round(4))


def pick(res, order):
    """Лучший по PR-AUC; при неразличимости (в пределах σ лучшего) — самый простой из перечисленных."""
    best = res['PR_AUC'].max(); tol = res.loc[res['PR_AUC'].idxmax(), 'PR_AUC_std']
    return [k for k in order if k in res.index and res.loc[k, 'PR_AUC'] >= best - tol][0]


BEST_IMP_NAME = pick(imp_res, [cp.IMPUTERS[k].name for k in ('M1', 'M2', 'M3')])
BEST_IMP = {cp.IMPUTERS[k].name: k for k in cp.IMPUTERS}[BEST_IMP_NAME]
print('Выбран способ заполнения:', BEST_IMP_NAME, '(правило: лучший по PR-AUC, при неразличимости в пределах σ — самый простой)')

# %% [markdown]
# ## 5. Кодирование категориальных переменных: три способа
# * **A — порядковое:** для CVSS-метрик осмысленный порядок (NONE < LOW < HIGH и т. п.), для остальных — номера по убыванию частоты.
# * **B — One-Hot** с объединением редких уровней в «infrequent» (не более 16 уровней на признак).
# * **C — целевое (TargetEncoder):** уровень → сглаженная доля KEV; на обучающей выборке считается вне фолда (cross-fitting), чтобы строка не «видела» собственную метку.

# %%
imp_obj, Itr, Ite = imp_cache[BEST_IMP]
rows, enc_cache = {}, {}
for key, Cc in cp.CODERS.items():
    cod = Cc()
    Ztr = cp.fit_transform_coder(cod, Itr, ytr)
    Zte = cod.transform(Ite)
    res = evaluate(Ztr, ytr, Zte, yte)
    res['признаков после кодирования'] = Ztr.shape[1]
    rows[cod.name] = res
    enc_cache[key] = (cod, Ztr, Zte)
enc_res = pd.DataFrame(rows).T
display(enc_res.round(4))

# %%
cod_a, cod_c = enc_cache['A'][0], enc_cache['C'][0]
ex = pd.DataFrame({'A: номер': pd.Series(cod_a.maps_['tech_stack']),
                   'C: сглаженная доля KEV, %': pd.Series(dict(zip(cod_c.enc_.categories_[cod_c.cats_.index('tech_stack')],
                                                                   cod_c.enc_.encodings_[cod_c.cats_.index('tech_stack')]))) * 100,
                   'число CVE (обучение)': Itr['tech_stack'].value_counts()})
display(ex.sort_values('A: номер').round(3))
print('Способ B для tech_stack порождает', sum(n.startswith('tech_stack_') for n in enc_cache['B'][1].columns), 'бинарных столбцов; всего столбцов после кодирования:', enc_cache['B'][1].shape[1])
BEST_ENC_NAME = pick(enc_res, [cp.CODERS[k]().name for k in ('A', 'B', 'C')])
BEST_ENC = {cp.CODERS[k]().name: k for k in cp.CODERS}[BEST_ENC_NAME]
print('Выбран способ кодирования:', BEST_ENC_NAME, '(при неразличимости в пределах σ предпочитаем кодирование, не использующее цель: целевое строит признаки из метки и завышает ДМ, взаимную информацию и картину PCA)')
cod_best, Ztr_b, Zte_b = enc_cache[BEST_ENC]
Ztr_b, Zte_b = Ztr_b.astype(float), Zte_b.astype(float)

# %% [markdown]
# ## 6. Выбросы
# Выбросы оцениваем по **z-оценке** на логарифмической шкале (`log1p`): признаки-счётчики имеют тяжёлый правый хвост, и z-оценка по сырым значениям почти ничего не
# отмечает (хвост «раздувает» σ). Граница |z| > 3. Для наглядности — ящики с усами до и после удаления.

# %%
OUT = cp.OUTLIER_COLS
fl_all = cp.zscore_flags(X, OUT, thr=3.0, log=True)
fl_raw = cp.zscore_flags(X, OUT, thr=3.0, log=False)
tab = pd.DataFrame({'выбросов (z по log1p)': fl_all.sum(), '% строк': fl_all.mean() * 100,
                    'KEV среди выбросов': [int((fl_all[c] & (y == 1)).sum()) for c in OUT],
                    'доля KEV среди выбросов, %': [y[fl_all[c]].mean() * 100 for c in OUT], 'выбросов (z по сырым)': fl_raw.sum()})
tab['обогащение KEV, ×'] = tab['доля KEV среди выбросов, %'] / (y.mean() * 100)
display(tab.round(2))
any_out = fl_all.any(axis=1)
print(f'Строк хотя бы с одним выбросом: {fmt(int(any_out.sum()))} ({pc(any_out.mean() * 100)}); среди KEV: {pc(any_out[y == 1].mean() * 100)}')

fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
keep = ~any_out
for j, c in enumerate(OUT):
    for i, (m, ttl) in enumerate([(np.ones(len(X), bool), 'до удаления'), (keep.to_numpy(), 'после удаления')]):
        sns.boxplot(y=np.log1p(X.loc[m, c]), color='#9bbb59' if i else '#c0504d', fliersize=1, ax=axes[i, j])
        axes[i, j].set_title(f'{c}: {ttl}', fontsize=10); axes[i, j].set_ylabel('log1p')
savefig('05_outliers.png')

# %% [markdown]
# Выбросы здесь — не ошибки ввода, а реальные записи: продукты с сотнями версий (Windows, браузеры, ядро Linux) и «громкие» уязвимости с большим
# числом ссылок. Они **обогащены положительным классом**, поэтому удаление всех выбросов выбрасывает непропорционально много KEV. Сравним три политики.
# Выбросы чистим **только в обучающей выборке** (тест остаётся как есть: на реальных данных выбросы тоже придут).

# %%
def outlier_experiment():
    flags = cp.zscore_flags(Xtr, OUT, 3.0, True, ref=Xtr).any(axis=1).to_numpy()
    res = {}
    for name, drop in [('не удалять', np.zeros(len(Xtr), bool)), ('удалить все выбросы', flags),
                       ('удалить выбросы, кроме KEV', flags & (ytr.to_numpy() == 0))]:
        Xt, yt_ = Xtr[~drop], ytr[~drop]
        imp = cp.GlobalImputer().fit(Xt); It, Ie = imp.transform(Xt), imp.transform(Xte)
        cod = cp.OrdinalCoder().fit(It)
        r_ = evaluate(cod.transform(It), yt_, cod.transform(Ie), yte)
        r_['строк в обучении'] = len(Xt); r_['KEV в обучении'] = int(yt_.sum())
        res[name] = r_
    return pd.DataFrame(res).T


out_res = cached('outlier_exp', outlier_experiment)
display(out_res.round(4))

# %% [markdown]
# Результат нужно читать внимательно. Политика «удалить выбросы, кроме KEV» выглядит бережной к редкому классу, но **резко ухудшает** качество: в обучении остаются выбросы
# только положительного класса, и модель выучивает ложное правило «выброс ⇒ KEV», которое на тесте (где выбросы есть и у обычных CVE) даёт массу ложных срабатываний.
# Фильтрация, зависящая от метки, создаёт искусственную связь между признаком и целью. Удаление *всех* выбросов, напротив, убирает и шум, и часть положительных примеров.

# %%
def pick_outlier(res):
    best = res['PR_AUC'].max(); tol = res.loc[res['PR_AUC'].idxmax(), 'PR_AUC_std']
    for k in ['удалить выбросы, кроме KEV', 'удалить все выбросы', 'не удалять']:
        if res.loc[k, 'PR_AUC'] >= best - tol:
            return k


OUT_POLICY = pick_outlier(out_res)
print('Выбрана политика:', OUT_POLICY)

# %% [markdown]
# ## 7. Трансформация данных: нормирование и дискретизация (лекция 1)
# Лекция выделяет виды нормирования: **стандартное**, **в заданном диапазоне**, **для разреженных данных**, **для данных с выбросами**, а также переход от
# непрерывных значений к категориальным (**дискретизация**). Нормирование не влияет на деревья решений (они инвариантны к масштабу), но критично для методов,
# опирающихся на расстояния и дисперсии, — в частности для метода главных компонент (раздел 9). Поэтому сравним варианты нормирования на PCA: сколько дисперсии
# объясняют первые компоненты и сколько информации о цели они сохраняют.

# %%
def norm_experiment():
    res = []
    for name, sc in cp.make_scalers().items():
        a, b = sc.fit_transform(Ztr_b), sc.transform(Zte_b)
        p = PCA(n_components=10, random_state=0).fit(a)
        row = {'нормирование': name, 'min после': a.min(), 'max после': a.max(), 'дисперсия 2 комп., %': p.explained_variance_ratio_[:2].sum() * 100,
               'дисперсия 3 комп., %': p.explained_variance_ratio_[:3].sum() * 100}
        for k in (3, 10):
            pk = PCA(n_components=k, random_state=0).fit(a)
            cols = [f'PC{i + 1}' for i in range(k)]
            e = evaluate(pd.DataFrame(pk.transform(a), columns=cols, index=Ztr_b.index), ytr, pd.DataFrame(pk.transform(b), columns=cols, index=Zte_b.index), yte)
            row[f'PR-AUC, PCA-{k}'] = e['PR_AUC']
        res.append(row)
    raw = evaluate(Ztr_b, ytr, Zte_b, yte)
    return pd.DataFrame(res).set_index('нормирование'), raw


norm_res, raw_full = cached('norm_exp', norm_experiment)
display(norm_res.round(4))
print(f'Для сравнения: бустинг на всех {Ztr_b.shape[1]} признаках без нормирования — PR-AUC {raw_full["PR_AUC"]:.4f} (деревья от масштаба не зависят).')

# %% [markdown]
# **Дискретизация** (числовые → категориальные) для признаков-счётчиков: равной ширины, равной частоты (квантили), k-средних; плюс `cvss_score`
# в качественные уровни (так устроена шкала severity). Для деревьев ожидается слабый эффект, для линейных/метрических методов дискретизация важнее.

# %%
def disc_experiment():
    cols = OUT + ['cvss_score']
    out = {'без дискретизации': evaluate(Ztr_b, ytr, Zte_b, yte)}
    for strat in ('uniform', 'quantile', 'kmeans'):
        kb = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy=strat, subsample=None)
        a, b = Ztr_b.copy(), Zte_b.copy()
        a[cols] = kb.fit_transform(Ztr_b[cols]); b[cols] = kb.transform(Zte_b[cols])
        out[f'5 интервалов: {strat}'] = evaluate(a, ytr, b, yte)
    return pd.DataFrame(out).T


disc_res = cached('disc_exp', disc_experiment)
display(disc_res.round(4))

# %% [markdown]
# Для итогового набора нормирование не применяется (хранятся «сырые» значения: вид нормирования выбирается под метод, а масштабирующие параметры должны
# обучаться только на обучающей части).
#
# ## 8. Итоговая предобработка и сохранение набора (этап V — обратная загрузка очищенных данных)
# Финальный набор строится по всем строкам: выбросы удаляются по выбранной политике, пропуски заполняются выбранным способом, категории кодируются выбранным
# способом. Преобразователи обучены на *всех* данных (для сохранённого набора это допустимо; при оценке качества выше они обучались только на обучающей части).

# %%
def build_final():
    flags = cp.zscore_flags(X, OUT, 3.0, True).any(axis=1)
    if OUT_POLICY == 'удалить все выбросы':
        drop = flags
    elif OUT_POLICY == 'удалить выбросы, кроме KEV':
        drop = flags & (y == 0)
    else:
        drop = pd.Series(False, index=X.index)
    Xk, yk, mk = X[~drop], y[~drop], meta[~drop]
    imp = cp.IMPUTERS[BEST_IMP]().fit(Xk); Ik = imp.transform(Xk)
    cod = cp.CODERS[BEST_ENC](); Zk = cp.fit_transform_coder(cod, Ik, yk)
    return Zk, yk, mk, int(drop.sum()), Ik


Zf, yf, mf, n_dropped, Ik = cached('final', build_final)
final = pd.concat([mf[['cve_id']], Zf, yf.rename(cp.TARGET)], axis=1)
final.to_csv('cve_preprocessed.csv.gz', index=False, compression='gzip')
# очищенный набор без кодирования категорий — «обратная загрузка» (этап V) и заготовка для следующих работ, где кодировать нужно внутри кросс-валидации
pd.concat([mf[['cve_id']], Ik, yf.rename(cp.TARGET)], axis=1).to_csv('cve_clean_imputed.csv.gz', index=False, compression='gzip')
print(f'Удалено строк: {fmt(n_dropped)} ({pc(n_dropped / len(X) * 100)}). Сохранено: cve_preprocessed.csv.gz — {fmt(len(final))} строк × {final.shape[1]} столбцов; KEV: {fmt(int(yf.sum()))} из {fmt(int(y.sum()))}')
print('Дополнительно: cve_clean_imputed.csv.gz — то же заполнение без кодирования категорий.')
print('Пропусков в итоговом наборе:', int(final.isna().sum().sum()), '| бесконечных значений:', int(np.isinf(final.select_dtypes("number")).sum().sum()))
display(final.head(3).T)

# %% [markdown]
# ## 9. Оптимизация признакового пространства (лекция 2)
# ### 9.1. Зачем и какими должны быть новые признаки
# Лекция называет причины сокращения размерности (сжатие данных, наглядность при p = 1, 2, 3, лаконичность моделей, рост точности выводов
# ∝ N/(p+1), борьба с мультиколлинеарностью) и **три требования к новым показателям**: максимальная информативность, взаимная некоррелированность, минимальное
# искажение геометрической структуры данных. Каждое из требований ниже проверяется числом.
#
# Подходы делятся на два класса: **с трансформацией** пространства (метод главных компонент) и **без трансформации** (выбор наиболее информативных признаков:
# полный или усечённый перебор, ветви и границы, эволюционные методы, случайный выбор; критерий — расстояние Джеффриса–Матуситы).
#
# ### 9.2. «Лёгкие» случаи снижения размерности (лекция)
# 1. **Дублирование информации** → исключение. 2. **Неинформативные переменные** → исключение. 3. **Однотипные переменные** → агрегирование.

# %%
cols = list(Ztr_b.columns)
n_feat = len(cols)


def easy_experiment():
    ctr = Ztr_b.corr('spearman')
    pr = ctr.where(np.tril(np.ones(ctr.shape, bool), -1)).stack().abs()
    dup_pairs = pr[pr > 0.7].sort_values(ascending=False)
    dup_cols = sorted({b for (a, b) in dup_pairs.index})
    # неинформативные: одномерная различимость классов (AUC) неотличима от случайной.
    # Порог — 95-й процентиль |AUC − 0,5| на данных с перемешанной целью (нулевое распределение).
    auc_dev = pd.Series({c: abs(roc_auc_score(ytr, Ztr_b[c]) - 0.5) for c in cols})
    null = np.concatenate([[abs(roc_auc_score(np.random.default_rng(s).permutation(ytr.to_numpy()), Ztr_b[c]) - 0.5) for c in cols] for s in range(3)])
    thr = float(np.quantile(null, 0.95))
    noninfo = [c for c in cols if auc_dev[c] <= thr]
    # взаимная информация (понадобится для сравнения критериев отбора)
    sub = np.random.default_rng(1).choice(len(Ztr_b), min(60000, len(Ztr_b)), replace=False)
    disc = [bool(Ztr_b[c].nunique() <= 2) for c in cols]
    mi = pd.Series(mutual_info_classif(Ztr_b.iloc[sub], ytr.iloc[sub], discrete_features=disc, random_state=0), index=cols)
    res = {f'все признаки ({n_feat})': raw_full}
    res[f'без дублирующих ({n_feat - len(dup_cols)})'] = evaluate(Ztr_b.drop(columns=dup_cols), ytr, Zte_b.drop(columns=dup_cols), yte)
    res[f'без неинформативных ({n_feat - len(noninfo)})'] = evaluate(Ztr_b.drop(columns=noninfo), ytr, Zte_b.drop(columns=noninfo), yte)
    # агрегирование C/I/A: три метрики влияния → одна сумма уровней
    Gtr, Gte = cp.aggregate_cia(Itr), cp.aggregate_cia(Ite)
    cg = cp.CODERS[BEST_ENC]()
    Ztr_g = cp.fit_transform_coder(cg, Gtr, ytr).astype(float); Zte_g = cg.transform(Gte).astype(float)
    res[f'агрегирование C/I/A ({Ztr_g.shape[1]})'] = evaluate(Ztr_g, ytr, Zte_g, yte)
    drop_g = [c for c in set(dup_cols) | set(noninfo) if c in Ztr_g.columns]
    res[f'все три приёма ({Ztr_g.shape[1] - len(drop_g)})'] = evaluate(Ztr_g.drop(columns=drop_g), ytr, Zte_g.drop(columns=drop_g), yte)
    return pd.DataFrame(res).T, dup_pairs, noninfo, mi, thr, auc_dev


easy_res, dup_pairs, noninfo, mi_s, auc_thr, auc_dev = cached('easy_exp', easy_experiment)
print(f'Дублирующие пары (|ρ| > 0,7 на обучающей выборке): {len(dup_pairs)}'); display(dup_pairs.head(8).round(3).to_frame('|ρ|') if len(dup_pairs) else 'нет')
print(f'Неинформативные признаки (|AUC − 0,5| ≤ {auc_thr:.4f}, нулевое распределение при перемешанной цели): {len(noninfo)} из {n_feat}; примеры: {noninfo[:6]}')
display(easy_res.round(4))

# %% [markdown]
# ### 9.3. Выбор признаков без трансформации: метод Джеффриса–Матуситы (ДМ)
# **Идея (лекция):** перебирать подмножества признаков и выбирать то, которое максимизирует критерий разделимости классов. Для двух классов (KEV / не KEV) при нормальных
# условных плотностях расстояние ДМ равно **JM = 2(1 − e^(−B))**, где B — расстояние Бхаттачарья:
# B = ⅛(μ₁ − μ₀)ᵀ[(Σ₁ + Σ₀)/2]⁻¹(μ₁ − μ₀) + ½ ln{ |(Σ₁ + Σ₀)/2| / (|Σ₁|^½ |Σ₀|^½) }.
# JM ∈ [0; 2]: 2,0 — классы абсолютно разделимы. Интегральная метрика JM_ave = Σᵢ Σⱼ>ᵢ p(ωᵢ)p(ωⱼ)JMᵢⱼ взвешивает пары классов их априорными вероятностями.
# Критерий считается **на обучающей части**, по стандартизованным признакам итогового (закодированного) набора.

# %%
A_all = StandardScaler().fit_transform(Ztr_b)
st_raw = cp.class_stats(A_all, ytr.to_numpy())
pos_mask = ytr.to_numpy() == 1
deg = pd.Series([cp.jm_distance(st_raw, [j])[0] for j in range(n_feat)], index=cols)
print('Нормальное приближение на всех признаках без проверки допустимости — самые «разделимые» одиночные признаки:')
deg_tab = pd.DataFrame({'JM (нормальное)': deg, 'в KEV-классе значение 1 встречается раз': [int((Ztr_b[c].to_numpy()[pos_mask] == 1).sum()) if Ztr_b[c].nunique() <= 2 else np.nan for c in cols],
                        'AUC признака': [roc_auc_score(ytr, Ztr_b[c]) for c in cols]}).set_index(deg.index).sort_values('JM (нормальное)', ascending=False)
display(deg_tab.head(6).round(4))

# %% [markdown]
# **Вырождение критерия.** У редких бинарных признаков (например, `assigner_wpscan`) в классе KEV нет ни одного значения 1: дисперсия класса равна нулю, ковариационная
# матрица вырождена, слагаемое ln(|Σ|/…) в расстоянии Бхаттачарья уходит в бесконечность, и такой признак получает JM ≈ 1,9, хотя AUC равен 0,5 (то есть признак бесполезен).
# Это проявление предположения о нормальности, на которое указывает лекция. Поэтому для нормального приближения допускаем только признаки с **достаточной вариативностью
# внутри положительного класса**: для бинарных — не менее 20 наблюдений каждого значения среди KEV, для непрерывных — ненулевая дисперсия. Для непараметрической оценки
# (по частотам и ядерным плотностям) такого ограничения не требуется.

# %%
def eligible(c):
    v = Ztr_b[c].to_numpy()[pos_mask]
    return min(int((v == 0).sum()), int((v == 1).sum())) >= 20 if Ztr_b[c].nunique() <= 2 else bool(v.std() > 0)


elig = [j for j, c in enumerate(cols) if eligible(c)]
cols_e = [cols[j] for j in elig]; n_e = len(elig)
st = cp.class_stats(A_all[:, elig], ytr.to_numpy())
jm_all, B_all = cp.jm_distance(st, range(n_e))
print(f'Допустимых признаков для нормального приближения: {n_e} из {n_feat}')
print(f'JM на всех допустимых признаках: {jm_all:.4f} (B = {B_all:.4f}); JM_ave = p(ω₁)p(ω₀)·JM = {st["p1"] * st["p0"] * jm_all:.5f}')

# одномерная разделимость: нормальное приближение vs непараметрическая оценка (Монте-Карло по ядерным плотностям)
pos_idx = np.flatnonzero(pos_mask)
neg_idx = np.random.default_rng(0).choice(np.flatnonzero(~pos_mask), 6000, replace=False)
single = pd.DataFrame({'JM, нормальное (допустимые)': pd.Series({cols[j]: cp.jm_distance(st, [i])[0] for i, j in enumerate(elig)}),
                       'JM, непараметрическая (Монте-Карло)': [cp.jm_nonparametric_1d(Ztr_b.iloc[pos_idx, j].to_numpy(), Ztr_b.iloc[neg_idx, j].to_numpy()) for j in range(n_feat)],
                       'взаимная информация': mi_s.to_numpy()}, index=cols)
display(single.sort_values('JM, непараметрическая (Монте-Карло)', ascending=False).head(10).round(4))
rk = single.corr('spearman')
print('Согласие рейтингов признаков (ρ Спирмена, по допустимым для нормального приближения):'); display(rk.round(2))

# %% [markdown]
# **Усечённый перебор** (лекция): на каждом шаге ищем информативный поднабор из 1–2 признаков, максимально повышающий критерий (в расчёте на добавленный признак),
# добавляем его в набор и пересчитываем JM для всего набора. Остановка — при JM ≥ 1,9 либо когда признаки закончились.

# %%
hist_tr = cp.jm_truncated_search(st, n_e, target=1.9, max_size=30)
order_tr = [i for h in hist_tr for i in h['добавлено']]
ht = pd.DataFrame([{**h, 'добавлено': ', '.join(cols_e[i] for i in h['добавлено'])} for h in hist_tr])
display(ht.round(4))
reached = max(h['JM'] for h in hist_tr)
print(f'Максимум JM при усечённом переборе: {reached:.4f} (порог остановки 1,9 {"достигнут" if reached >= 1.9 else "НЕ достигнут: классы перекрываются, признаков не хватает для абсолютной разделимости"})')

# %% [markdown]
# **Сравнение стратегий перебора** при фиксированном размере набора k: полный перебор (эталон; возможен лишь для малых k — число сочетаний C(n, k) растёт
# комбинаторно), усечённый (жадный), эволюционный (генетический алгоритм), случайный (лучшее из 3000 случайных подмножеств). Метод ветвей и границ опирается на
# монотонность критерия (B не убывает при добавлении признака), здесь не используется: для n = 100 и k ≥ 4 он всё равно требует слишком много узлов дерева.

# %%
def search_experiment():
    rows, sets = [], {}
    for k in (2, 3):
        t0 = time.time(); best, v, cnt = cp.jm_exhaustive(st, n_e, k)
        rows.append(dict(k=k, метод='полный перебор', JM=v, перебрано=cnt, секунд=time.time() - t0)); sets[(k, 'полный перебор')] = best
    for k in (2, 3, 5, 10, 20):
        trunc = tuple(order_tr[:k])
        rows.append(dict(k=k, метод='усечённый (жадный)', JM=cp.jm_distance(st, trunc)[0], перебрано=len(hist_tr) * (n_e + comb(30, 2)), секунд=np.nan)); sets[(k, 'усечённый (жадный)')] = trunc
        t0 = time.time(); bg, vg, _ = cp.jm_genetic(st, n_e, k)
        rows.append(dict(k=k, метод='эволюционный (ГА)', JM=vg, перебрано=40 * 40, секунд=time.time() - t0)); sets[(k, 'эволюционный (ГА)')] = bg
        t0 = time.time(); br, vr_, allv = cp.jm_random_search(st, n_e, k, 3000)
        rows.append(dict(k=k, метод='случайный (лучший из 3000)', JM=vr_, перебрано=3000, секунд=time.time() - t0)); sets[(k, 'случайный (лучший из 3000)')] = br
    return pd.DataFrame(rows), sets


search_res, sel_sets = cached('search_exp', search_experiment)
search_tab = search_res.pivot(index='метод', columns='k', values='JM')
display(search_tab.round(4))
print(f'Число сочетаний C(n, k) при n = {n_e}: ' + ', '.join(f'k={k}: {fmt(comb(n_e, k))}' for k in (2, 3, 5, 10, 20)))
gap3 = search_tab.loc['полный перебор', 3] - search_tab.loc['усечённый (жадный)', 3]
print(f'Отставание усечённого перебора от оптимума при k = 3: ΔJM = {gap3:.4f}; случайный перебор отстаёт на {search_tab.loc["полный перебор", 3] - search_tab.loc["случайный (лучший из 3000)", 3]:.4f}')

fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
axes[0].plot([h['размер_набора'] for h in hist_tr], [h['JM'] for h in hist_tr], 'o-', color='#c0504d', label='усечённый перебор')
axes[0].axhline(jm_all, color='k', ls=':', label=f'все {n_e} допустимых признаков'); axes[0].axhline(1.9, color='g', ls='--', label='порог остановки 1,9')
axes[0].set_xlabel('число признаков в наборе'); axes[0].set_ylabel('JM'); axes[0].set_title('Рост критерия ДМ при усечённом переборе'); axes[0].legend()
_, _, allv3 = cp.jm_random_search(st, n_e, 3, 3000)
axes[1].hist(allv3, bins=40, color='#9bbb59'); axes[1].axvline(search_tab.loc['полный перебор', 3], color='k', label='полный перебор (оптимум)')
axes[1].axvline(search_tab.loc['усечённый (жадный)', 3], color='#c0504d', ls='--', label='усечённый'); axes[1].axvline(search_tab.loc['эволюционный (ГА)', 3], color='#4f81bd', ls='-.', label='ГА')
axes[1].set_xlabel('JM случайного подмножества из 3 признаков'); axes[1].set_title('Случайные подмножества (k = 3) и найденные оптимумы'); axes[1].legend()
savefig('09_jm_search.png')

# %% [markdown]
# Проверим главное: **даёт ли высокий JM лучший классификатор?** Оцениваем PR-AUC бустинга на отобранных подмножествах (k = 5 и k = 20) и сравниваем
# с отбором по |ρ| с целью (идея корреляционной матрицы из раздела 3), по взаимной информации и по **непараметрической** одномерной оценке ДМ
# (лекция: она снимает требование нормальности).

# %%
def subset_eval():
    ctr = Ztr_b.assign(**{cp.TARGET: ytr}).corr('spearman')[cp.TARGET].drop(cp.TARGET).abs().fillna(0).sort_values(ascending=False)
    mi_rank = mi_s.sort_values(ascending=False)
    np_rank = single['JM, непараметрическая (Монте-Карло)'].sort_values(ascending=False)
    out, names = {}, {}
    g = lambda idx: tuple(elig[i] for i in idx)                                    # локальные индексы допустимых → глобальные  # noqa: E731
    for k in (5, 20):
        cand = {'ДМ (нормальное): усечённый': g(sel_sets[(k, 'усечённый (жадный)')]), 'ДМ (нормальное): эволюционный': g(sel_sets[(k, 'эволюционный (ГА)')]),
                'ДМ (нормальное): случайный': g(sel_sets[(k, 'случайный (лучший из 3000)')]),
                'ДМ непараметрический (1D): топ-k': tuple(cols.index(c) for c in np_rank.index[:k]),
                'по взаимной информации': tuple(cols.index(c) for c in mi_rank.index[:k]), 'по |ρ| с целью': tuple(cols.index(c) for c in ctr.index[:k])}
        for name, idx in cand.items():
            sel = [cols[i] for i in idx]
            e = evaluate(Ztr_b[sel], ytr, Zte_b[sel], yte); e['JM (нормальное)'] = cp.jm_distance(st_raw, list(idx))[0]
            out[f'{name} (k={k})'] = e; names[f'{name} (k={k})'] = sel
    return pd.DataFrame(out).T, names


sub_res, sub_names = cached('subset_eval', subset_eval)
display(sub_res[['JM (нормальное)', 'PR_AUC', 'PR_AUC_std', 'ROC_AUC']].round(4))
for k_, v_ in sub_names.items():
    if k_.endswith('(k=5)'):
        print(f'{k_}: {v_}')

# %% [markdown]
# ### 9.4. Трансформация пространства: метод главных компонент (МГК)
# **Шаги лекции, выполненные явно:** (1) центрирование и нормирование признаков; (2) матрица ковариаций Σ; (3) характеристическое уравнение |Σ − λE| = 0 → собственные числа
# λ₁ ≥ … ≥ λₚ и собственные векторы (Σ − λₖE)l = 0, ‖l‖ = 1; (4) переход к новым переменным Y = X·L. Число компонент P′ выбирается по доле дисперсии
# Ψ(P′) = (Dy₁ + … + Dy_P′) / (Dx₁ + … + Dx_P).

# %%
lam, L, Ytr = cp.pca_manual(Ztr_b.to_numpy())
psi = np.cumsum(lam) / lam.sum()
sk = PCA().fit(StandardScaler().fit_transform(Ztr_b))
sign_ok = np.abs(np.diag(L.T @ sk.components_.T))
Xs = (Ztr_b.to_numpy() - Ztr_b.to_numpy().mean(0)) / Ztr_b.to_numpy().std(0)
print(f'Σλ = {lam.sum():.4f}; сумма дисперсий исходных признаков = {np.var(Xs, axis=0, ddof=1).sum():.4f} (лекция: сумма дисперсий главных компонент равна сумме дисперсий исходных признаков)')
print(f'Явный расчёт против sklearn.PCA: макс. |Δλ| = {np.abs(lam - sk.explained_variance_).max():.2e}; совпадение направлений компонент |cos| ≥ {sign_ok[:10].min():.6f} (первые 10)')
nz = lam > 1e-8
rank = int(nz.sum())
cc = np.corrcoef(Ytr[:, nz], rowvar=False); np.fill_diagonal(cc, 0)
print(f'Ранг пространства: {rank} из {n_feat} (One-Hot: сумма дамми одного признака = 1 ⇒ линейные зависимости ⇒ нулевые собственные числа)')
print(f'Требование «некоррелированность»: макс. |corr| между {rank} главными компонентами с ненулевой дисперсией = {np.abs(cc).max():.2e}')

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
axes[0].bar(range(1, 11), lam[:10] / lam.sum() * 100, color='#4f81bd', label='доля дисперсии λₖ/Σλ')
axes[0].plot(range(1, 11), psi[:10] * 100, 'o-', color='#c0504d', label='накопленная Ψ(P′)'); axes[0].axhline(80, color='g', ls='--', lw=1)
axes[0].set_xlabel('главная компонента'); axes[0].set_ylabel('% дисперсии'); axes[0].set_title('Объяснённая дисперсия (scree plot)'); axes[0].legend()
load = pd.DataFrame(L[:, :3], index=cols, columns=['PC1', 'PC2', 'PC3'])
sns.heatmap(load.loc[load.abs().max(axis=1).sort_values(ascending=False).index[:14]], annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-.7, vmax=.7, ax=axes[1], annot_kws={'size': 8})
axes[1].set_title('Вклад признаков в первые 3 компоненты (собственные векторы)')
savefig('10_pca_variance.png')
n80 = int(np.searchsorted(psi, 0.8) + 1)
print(f'Ψ(2) = {pc(psi[1] * 100)}, Ψ(3) = {pc(psi[2] * 100)}; для 80 % нужно {n80} компонент из {n_feat}')

# %% [markdown]
# **Недостаток 1 (лекция): МГК предполагает нормальное распределение.** Проверим: асимметрия и эксцесс признаков и квантильные графики главных компонент.

# %%
nm = pd.DataFrame({'асимметрия': Ztr_b.skew(), 'эксцесс': Ztr_b.kurt(), 'уникальных значений': Ztr_b.nunique()})
share_skew = (nm['асимметрия'].abs() > 1).mean() * 100
share_disc = (nm['уникальных значений'] <= 10).mean() * 100
display(nm.round(2).sort_values('асимметрия', key=abs, ascending=False).head(8))
print(f'Признаков с |асимметрией| > 1: {pc(share_skew, 0)}; дискретных (≤ 10 значений): {pc(share_disc, 0)}  →  гипотеза нормальности не выполняется')
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for i, ax in enumerate(axes):
    stats.probplot(Ytr[RNG.choice(len(Ytr), 5000, replace=False), i], dist='norm', plot=ax)
    ax.set_title(f'Квантильный график PC{i + 1} (прямая = нормальность)')
savefig('11_pca_qq.png')

# %% [markdown]
# **Недостаток 2 (лекция): трансформация может снизить разделимость классов.** Сравним критерий ДМ в исходном пространстве и в пространстве первых k главных компонент,
# а заодно проверим требования «информативность» (PR-AUC) и «минимальное искажение геометрии» (ранговая корреляция попарных расстояний).

# %%
def pca_experiment():
    rows = []
    scl = StandardScaler().fit(Ztr_b); a, b = scl.transform(Ztr_b), scl.transform(Zte_b)
    for k in (2, 3, 5, 10, 20, 50):
        p = PCA(n_components=k, random_state=0).fit(a)
        cols_k = [f'PC{i + 1}' for i in range(k)]
        ptr, pte = pd.DataFrame(p.transform(a), columns=cols_k, index=Ztr_b.index), pd.DataFrame(p.transform(b), columns=cols_k, index=Zte_b.index)
        e = evaluate(ptr, ytr, pte, yte)
        stk = cp.class_stats(ptr.to_numpy(), ytr.to_numpy())
        rows.append({'k': k, 'Ψ(k), %': p.explained_variance_ratio_.sum() * 100, 'JM в PC-пространстве': cp.jm_distance(stk, range(k))[0],
                     'сохранение геометрии (ρ расстояний)': cp.geometry_preservation(a, p.transform(a)), **{kk: e[kk] for kk in ('PR_AUC', 'PR_AUC_std', 'ROC_AUC')}})
    rows.append({'k': n_feat, 'Ψ(k), %': 100.0, 'JM в PC-пространстве': jm_all, 'сохранение геометрии (ρ расстояний)': 1.0, **{kk: raw_full[kk] for kk in ('PR_AUC', 'PR_AUC_std', 'ROC_AUC')}})
    return pd.DataFrame(rows).set_index('k')


pca_res = cached('pca_exp', pca_experiment)
display(pca_res.round(4))

# %% [markdown]
# ### 9.5. Визуализация: 2 и 3 главные компоненты относительно целевой переменной
# PCA на всех строках итогового набора (для картинки); для оценки полезности сжатия выше PCA обучался только на обучающей части. Кодирование One-Hot не использует цель,
# поэтому разделимость классов на картинке не «подсмотрена» у метки.

# %%
F = Zf.astype(np.float32)
lam_f, L_f, P = cp.pca_manual(F.to_numpy(), n_scores=3)
ev = lam_f / lam_f.sum()
pos, neg = (yf.to_numpy() == 1), (yf.to_numpy() == 0)
neg_idx = RNG.choice(np.flatnonzero(neg), 40000, replace=False)
lo, hi = np.percentile(P, 0.2, axis=0), np.percentile(P, 99.8, axis=0)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].scatter(P[neg_idx, 0], P[neg_idx, 1], s=4, alpha=.12, color='#4f81bd', label=f'не KEV (выборка {fmt(len(neg_idx))})')
axes[0].scatter(P[pos, 0], P[pos, 1], s=7, alpha=.55, color='#c0504d', label=f'KEV (все {fmt(int(pos.sum()))})')
axes[0].set_xlim(lo[0], hi[0]); axes[0].set_ylim(lo[1], hi[1])
axes[0].set_xlabel(f'PC1 ({ev[0] * 100:.1f} %)'); axes[0].set_ylabel(f'PC2 ({ev[1] * 100:.1f} %)'); axes[0].legend(markerscale=3); axes[0].set_title('МГК, 2 компоненты, цвет — in_kev')
hb = axes[1].hexbin(P[neg, 0], P[neg, 1], gridsize=45, extent=(lo[0], hi[0], lo[1], hi[1]), bins='log', cmap='Blues', mincnt=1)
axes[1].scatter(P[pos, 0], P[pos, 1], s=3, alpha=.25, color='#c0504d'); axes[1].set_xlim(lo[0], hi[0]); axes[1].set_ylim(lo[1], hi[1])
axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2'); axes[1].set_title('Плотность не-KEV (оттенки) и KEV (точки)')
plt.colorbar(hb, ax=axes[1], label='log10(число CVE)')
savefig('12_pca_2d.png')

fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection='3d')
ax.scatter(P[neg_idx, 0], P[neg_idx, 1], P[neg_idx, 2], s=2, alpha=.08, color='#4f81bd')
ax.scatter(P[pos, 0], P[pos, 1], P[pos, 2], s=6, alpha=.5, color='#c0504d')
ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_zlabel('PC3'); ax.set_title('МГК, 3 компоненты (красные — KEV)')
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.view_init(22, 40)
savefig('13_pca_3d.png')

shift = pd.DataFrame({'среднее не-KEV': P[neg].mean(axis=0), 'среднее KEV': P[pos].mean(axis=0), 'σ всех': P.std(axis=0)}, index=['PC1', 'PC2', 'PC3'])
shift['сдвиг, σ'] = (shift['среднее KEV'] - shift['среднее не-KEV']) / shift['σ всех']
display(shift.round(3))

# %% [markdown]
# ### 9.6. Сводное сравнение способов оптимизации пространства
# Все способы оцениваются одинаково: PR-AUC бустинга на тесте 2024–2025 гг.

# %%
rows = [(f'все признаки', n_feat, raw_full)]
for key in easy_res.index:
    if key.startswith('все три приёма'):
        rows.append(('«лёгкие» случаи: дубли + неинформативные + агрегирование', int(key.split('(')[1].rstrip(')')), easy_res.loc[key]))
for k in (20, 5):
    for name in ('ДМ (нормальное): усечённый', 'ДМ (нормальное): эволюционный', 'ДМ непараметрический (1D): топ-k', 'по взаимной информации', 'по |ρ| с целью'):
        rows.append((f'{name} (k={k})', k, sub_res.loc[f'{name} (k={k})']))
for k in (20, 10, 3, 2):
    rows.append((f'МГК, {k} компонент', k, pca_res.loc[k]))
summary = pd.DataFrame([{'способ': n, 'признаков': d, 'PR-AUC': e['PR_AUC'], 'σ': e['PR_AUC_std'], 'ROC-AUC': e['ROC_AUC'], '% от всех признаков': e['PR_AUC'] / raw_full['PR_AUC'] * 100} for n, d, e in rows])
display(summary.round(4))
fig, ax = plt.subplots(figsize=(10, 5.2))
ss = summary.iloc[::-1]
ax.barh(ss['способ'], ss['PR-AUC'], xerr=ss['σ'], color=['#c0504d' if 'МГК' in s_ else '#4f81bd' if 'ДМ' in s_ else '#9bbb59' for s_ in ss['способ']], capsize=2)
ax.axvline(raw_full['PR_AUC'], color='k', ls=':'); ax.set_xlabel('PR-AUC на тесте (пунктир — все признаки)'); ax.set_title('Способы оптимизации признакового пространства')
savefig('14_summary.png')

# %% [markdown]
# ## 10. Выводы
# Числа в этом разделе считаются из результатов выше; формулировки о направлении эффектов написаны по запуску на срезе данных
# из лабораторной №1 — при пересборке датасета их стоит перечитать.

# %%
M1n, M2n, M3n = (cp.IMPUTERS[k].name for k in ('M1', 'M2', 'M3'))
ap = lambda df_, k: df_.loc[k, 'PR_AUC']                              # noqa: E731
sd = lambda df_, k: df_.loc[k, 'PR_AUC_std']                          # noqa: E731
mm = mask_res
dr = dirty.set_index('проверка')
cat_gain = np.mean([mm.loc[M3n, f'{c}, accuracy'] - mm.loc[M1n, f'{c}, accuracy'] for c in cp.CVSS_CATS]) * 100
base_ap = yte.mean()
n_pos_removed = int(y.sum()) - int(yf.sum())
enr = tab['обогащение KEV, ×'][tab['обогащение KEV, ×'] > 1]
ek = {k_: v_ for k_, v_ in easy_res.index.to_series().items() for v_ in [k_]}
easy_all = [k_ for k_ in easy_res.index if k_.startswith('все три приёма')][0]
easy_dup = [k_ for k_ in easy_res.index if k_.startswith('без дублирующих')][0]
easy_non = [k_ for k_ in easy_res.index if k_.startswith('без неинформативных')][0]
easy_cia = [k_ for k_ in easy_res.index if k_.startswith('агрегирование')][0]
n_easy = int(easy_all.split('(')[1].rstrip(')'))
n80 = int(np.searchsorted(psi, 0.8) + 1)
pca2_rel, pca3_rel, pca10_rel, pca50_rel = (pca_res.loc[k, 'PR_AUC'] / raw_full['PR_AUC'] * 100 for k in (2, 3, 10, 50))
dm_np20, dm_n20, dm_ga20 = (sub_res.loc[f'{n_} (k=20)', 'PR_AUC'] for n_ in ('ДМ непараметрический (1D): топ-k', 'ДМ (нормальное): усечённый', 'ДМ (нормальное): эволюционный'))
mi20, rho20 = sub_res.loc['по взаимной информации (k=20)', 'PR_AUC'], sub_res.loc['по |ρ| с целью (k=20)', 'PR_AUC']
dm_n5, mi5, rho5, np5 = (sub_res.loc[f'{n_} (k=5)', 'PR_AUC'] for n_ in ('ДМ (нормальное): усечённый', 'по взаимной информации', 'по |ρ| с целью', 'ДМ непараметрический (1D): топ-k'))
norm_names = list(norm_res.index)
nm_std, nm_rob = norm_res.loc[norm_names[0]], norm_res.loc[norm_names[3]]
disc_best = disc_res.drop('без дискретизации')['PR_AUC'].max()

text = f"""
**Задача и данные.** Классификация CVE по признаку «попала в каталог эксплуатируемых уязвимостей CISA KEV» ({fmt(int(y.sum()))} из {fmt(len(X))}, {pc(y.mean() * 100, 2)}): в обозначениях лекции
N = {fmt(len(X))}, n = {X.shape[1]} признаков ({len(cp.NUM)} числовых, {len(cp.BIN)} бинарных, {len(cp.CAT)} категориальных), m = 1. Для редкого класса accuracy бессмысленна (константа «не KEV» даёт {pc((1 - y.mean()) * 100, 1)}),
поэтому качество измерялось PR-AUC при разбиении по времени (PR-AUC случайной модели ≈ {r(base_ap, 4)}).

**Очистка данных (лекция 1).** По классификации лекции проверены Schema- и Instance-проблемы единственного источника и целостность интеграции с KEV. Найдено: **разные написания одного вендора**
(`TP-Link` / `Tp-Link` / `TP-LINK`) — {fmt(DIRTY['vendor_names'])} названий в нескольких вариантах, затронуто {fmt(DIRTY['vendor_rows'])} строк; стандартизация сократила число вендоров с {fmt(DIRTY['vendor_before'])} до {fmt(DIRTY['vendor_after'])};
{fmt(int(dr.loc['vendor = unknown / n/a', 'до очистки']))} заглушек `unknown`/`n/a` вместо пропуска; {fmt(int(dr.loc['срок резервирования → публикации < 0 (даты перепутаны)', 'до очистки']))} записей с датой публикации раньше резервирования (производный признак исправлен);
{fmt(int(dr.loc['vendor со списком через «;» или « / »', 'до очистки']))} вендоров-списков оставлены без изменений (редкость). Интеграция с KEV чистая: все идентификаторы найдены, повторов нет. Этапы I–V выполнены: анализ (профилирование + ограничения
целостности) → правила → верификация на 20 000 строк → применение ко всему набору → обратная загрузка (`cve_clean_imputed.csv.gz`).

**Утечки цели — главный риск.** (1) `ssvc_exploitation = active` выставляется по каталогу KEV: у всех {fmt(int(y.sum()))} KEV-записей и лишь у {LEAK['ssvc_nonkev']} остальных. (2) Происхождение оценки CVSS: доля KEV среди записей с оценкой от CISA — {pc(LEAK['adp'], 2)},
от CNA — {pc(LEAK['cna'], 2)}, без оценки — {pc(LEAK['none'], 2)}; после маскирования оценок не от CNA доли сравнялись ({pc(LEAK['after_with'], 2)} против {pc(LEAK['after_without'], 2)}), ценой роста пропусков блока CVSS до {pc((~has).mean() * 100)}.

**Пропуски.** Они структурные: блок CVSS (9 столбцов) пропущен целиком у {pc((~has).mean() * 100)} строк, у `vendor` пропуск почти всегда у издателей `mitre` и `WPScan` (≈ 98 %), а пропуски vendor, CWE и CVSS взаимосвязаны.
По точности восстановления скрытых значений модельный способ ({M3n}) лучше медианы/моды: MAE `cvss_score` {r(mm.loc[M3n, 'cvss_score MAE'], 2)} против {r(mm.loc[M1n, 'cvss_score MAE'], 2)}, категориальные CVSS-метрики точнее в среднем на {r(cat_gain, 0)} п. п.,
CWE — {pc(mm.loc[M3n, 'cwe_id, accuracy'] * 100, 0)} против {pc(mm.loc[M1n, 'cwe_id, accuracy'] * 100, 0)}; но он **сжимает разброс** (σ восстановленных составляет {r(mm.loc[M3n, 'σ восстановленных / σ истинных'], 2)} от истинной, у медианы — ноль).
На итоговой задаче PR-AUC: {r(ap(imp_res, M1n), 4)} (M1), {r(ap(imp_res, M2n), 4)} (M2), {r(ap(imp_res, M3n), 4)} (M3), {r(ap(imp_res, 'без заполнения (NaN → бустинг)'), 4)} без заполнения; выбран **{BEST_IMP_NAME}**.

**Кодирование.** PR-AUC {r(ap(enc_res, enc_res.index[0]), 4)} (порядковое), {r(ap(enc_res, enc_res.index[1]), 4)} (One-Hot; {int(enc_res.iloc[1]['признаков после кодирования'])} признаков) и {r(ap(enc_res, enc_res.index[2]), 4)} (целевое; {int(enc_res.iloc[2]['признаков после кодирования'])} признака).
One-Hot и целевое различаются в пределах шума, но целевое строит признаки из метки (завышает ДМ, взаимную информацию и картину PCA и требует cross-fitting), поэтому при ничьей выбрано кодирование без использования цели: **{BEST_ENC_NAME}**.
Порядковый код уместен для упорядоченных CVSS-уровней, но навязывает бессмысленный порядок вендорам и CWE.

**Выбросы.** По z-оценке на шкале log1p выбросами оказались {pc(any_out.mean() * 100)} строк; по трём признакам-счётчикам из четырёх они **обогащены KEV** в {r(enr.min(), 1)}–{r(enr.max(), 1)} раза (по `desc_length` обогащения нет):
в выбросах {pc(any_out[y == 1].mean() * 100)} всех KEV-записей. Удаление всех выбросов из обучения улучшило PR-AUC ({r(ap(out_res, 'не удалять'), 4)} → {r(ap(out_res, 'удалить все выбросы'), 4)}), но ценой {fmt(n_pos_removed)} положительных примеров ({pc(n_pos_removed / y.sum() * 100)} класса)
в сохранённом наборе. «Бережная» политика (удалять выбросы только у не-KEV) оказалась самой плохой ({r(ap(out_res, 'удалить выбросы, кроме KEV'), 4)}): фильтрация по метке создаёт ложную связь «выброс ⇒ KEV». Выбрано: **{OUT_POLICY}**.

**Трансформация: нормирование и дискретизация.** Деревья от масштаба не зависят, поэтому нормирование проверено на PCA. Доля дисперсии, объяснённая двумя компонентами, сильно зависит от нормирования — от {pc(nm_std['дисперсия 2 комп., %'])} (стандартное)
до {pc(nm_rob['дисперсия 2 комп., %'])} (медиана/IQR), но высокая доля дисперсии — артефакт: робастное нормирование растягивает признаки-счётчики с тяжёлым хвостом (максимум {fmt(int(nm_rob['max после']))} после нормирования), и они «забирают» дисперсию, а PR-AUC у такого PCA-3 хуже всех
({r(nm_rob['PR-AUC, PCA-3'], 4)} против {r(nm_std['PR-AUC, PCA-3'], 4)}). Разреженным One-Hot-данным соответствует max-abs. Дискретизация числовых признаков в 5 интервалов **снизила** PR-AUC бустинга ({r(raw_full['PR_AUC'], 4)} → не выше {r(disc_best, 4)}): для деревьев это потеря информации.

**Оптимизация пространства: «лёгкие» случаи.** Найдено {len(dup_pairs)} пар дублирующих признаков (|ρ| > 0,7; например взаимно дополняющие дамми одного признака, |ρ| ≈ 1), {len(noninfo)} из {n_feat} признаков статистически неотличимы от шума по одномерному AUC, три метрики C/I/A агрегируются в одну.
Исключение дублей ({r(ap(easy_res, easy_dup), 4)}), неинформативных ({r(ap(easy_res, easy_non), 4)}) и агрегирование ({r(ap(easy_res, easy_cia), 4)}) не ухудшают качество (σ ≈ {r(raw_full['PR_AUC_std'], 4)}; полный набор {r(raw_full['PR_AUC'], 4)}), а все три приёма вместе сокращают пространство
со {n_feat} до {n_easy} признаков ({pc((1 - n_easy / n_feat) * 100, 0)}) при PR-AUC {r(ap(easy_res, easy_all), 4)}. Это самый выгодный способ сжатия: качество сохранено, признаки остаются интерпретируемыми.

**Выбор без трансформации: метод Джеффриса–Матуситы.** Нормальное приближение **вырождается** на редких бинарных признаках: у признака `{deg_tab.index[0]}` JM = {r(deg_tab.iloc[0, 0], 2)} при AUC = {r(deg_tab.iloc[0, 2], 2)}, потому что в классе KEV он ни разу не равен 1 (дисперсия класса нулевая).
Поэтому допущены только признаки с достаточной вариативностью внутри положительного класса ({n_e} из {n_feat}). Усечённый перебор показал, что критерий растёт медленно и порог 1,9 за {max(h["размер_набора"] for h in hist_tr)} признаков не достигнут
(максимум {r(max(h["JM"] for h in hist_tr), 3)}; на всех допустимых — {r(jm_all, 3)}). Как стратегии перебора: усечённый и эволюционный совпадают с полным перебором при k = 3 (ΔJM = {r(gap3, 4)}), случайный отстаёт; при n = {n_e} полный перебор уже для k = 20
невозможен ({fmt(comb(n_e, 20))} сочетаний). **Но высокий JM не означает хорошего классификатора:** при k = 5 набор, оптимальный по JM, даёт PR-AUC {r(dm_n5, 4)}, а набор по взаимной информации — {r(mi5, 4)}; при k = 20 — {r(dm_n20, 4)} (усечённый) и {r(dm_ga20, 4)} (эволюционный) против {r(mi20, 4)} (взаимная информация) и
{r(rho20, 4)} (по |ρ| с целью). Лучший результат у **непараметрического** ДМ (одномерная оценка по частотам и ядерным плотностям, метод Монте-Карло): {r(dm_np20, 4)} на 20 признаках — на уровне полного набора ({r(raw_full['PR_AUC'], 4)}, σ = {r(sub_res.loc['ДМ непараметрический (1D): топ-k (k=20)', 'PR_AUC_std'], 4)}),
что подтверждает довод лекции о необходимости непараметрической оценки при ненормальных данных. JM, посчитанный на обучающей выборке, растёт и от одного лишь числа признаков (даже лучший из 3000 случайных наборов по 20 признаков из {n_e} даёт {r(search_tab.loc['случайный (лучший из 3000)', 20], 2)}), то есть сам по себе завышает разделимость.
Отбор по корреляции с целью (идея раздела 3) оказался худшим: {r(rho5, 4)} при k = 5 и {r(rho20, 4)} при k = 20.

**Трансформация: метод главных компонент.** Явный расчёт по шагам лекции (ковариационная матрица → собственные числа и векторы → Y = XL) совпадает с `sklearn` (|Δλ| ≈ 6·10⁻¹⁵); сумма дисперсий компонент равна сумме дисперсий признаков ({r(lam.sum(), 1)}); компоненты некоррелированы
(макс. |corr| = {np.abs(cc).max():.0e} среди {rank} компонент с ненулевой дисперсией; ранг {rank} из {n_feat} из-за линейных зависимостей One-Hot). Но **сжатие здесь неудачно**: Ψ(2) = {pc(psi[1] * 100)}, Ψ(3) = {pc(psi[2] * 100)}, для 80 % дисперсии нужно {n80} компонент из {n_feat} —
признаки почти независимы, главных направлений нет. Оба недостатка МГК из лекции подтверждены. (1) Нормальность: {pc(share_skew, 0)} признаков имеют |асимметрию| > 1, {pc(share_disc, 0)} — дискретны. (2) Потеря разделимости: критерий ДМ в пространстве первых компонент равен {r(pca_res.loc[2, 'JM в PC-пространстве'], 2)} (k = 2), {r(pca_res.loc[10, 'JM в PC-пространстве'], 2)} (k = 10),
{r(pca_res.loc[50, 'JM в PC-пространстве'], 2)} (k = 50; для сравнения, на {n_e} допустимых исходных признаках — {r(jm_all, 2)}), PR-AUC сохраняет {pc(pca2_rel, 0)} (2 компоненты), {pc(pca3_rel, 0)} (3), {pc(pca10_rel, 0)} (10), {pc(pca50_rel, 0)} (50) от полного набора; геометрия расстояний сохраняется на ρ = {r(pca_res.loc[2, 'сохранение геометрии (ρ расстояний)'], 2)} (k = 2) … {r(pca_res.loc[50, 'сохранение геометрии (ρ расстояний)'], 2)} (k = 50).
На плоскости PC1–PC2 и в 3D положительный класс не отделяется от остальных (сдвиг KEV вдоль PC1 {r(shift.loc['PC1', 'сдвиг, σ'], 2)} σ): он редок и по профилю признаков похож на обычные CVE. Кодирование One-Hot не использует цель, поэтому картина не «подсмотрена» у метки.

**Общий итог.** (1) Главные риски данных — утечки (`ssvc_exploitation`, происхождение CVSS) и грязь уровня записей (разные написания вендора), а не сами пропуски. (2) Решения по предобработке проверялись на целевой задаче: кодирование и политика выбросов меняют PR-AUC в разы, дискретизация вредит, а способ нормирования
определяет «успех» PCA лишь по видимости. (3) Лучший способ оптимизации — «лёгкие» случаи лекции (исключение дублей и неинформативных, агрегирование): {n_easy} признаков вместо {n_feat} без потери качества; на втором месте отбор по непараметрическому ДМ;
метод главных компонент и параметрический ДМ на этих данных дают худший результат, потому что нарушены предположения о нормальности. (4) Даже при аккуратной подготовке метаданные уязвимости предсказывают эксплуатацию слабо: ROC-AUC ≈ {r(raw_full['ROC_AUC'], 2)}, PR-AUC ≈ {r(raw_full['PR_AUC'], 3)}
при {r(base_ap, 4)} у случайной модели (выигрыш ≈ ×{r(raw_full['PR_AUC'] / base_ap, 0)}), для приоритизации патчей нужны данные об актуальной активности (EPSS, телеметрия, наличие PoC).

**Ограничения.** Положительных примеров в тесте всего {int(yte.sum())}, поэтому PR-AUC шумит (σ по подвыборкам указана в таблицах; различия в пределах σ значимыми не считаются). Один временной разрез; 2026 год исключён из оценки (метки «не дозрели»). Метка KEV отражает решения CISA (США, преимущественно
популярное ПО). `tech_stack` — эвристика из лабораторной №1. Критерий ДМ считается на обучающей выборке и оценён без отложенной проверки самого критерия; непараметрический ДМ применён к одномерным подпространствам (как в лекции — для 1–2 признаков), совместная непараметрическая оценка не строилась.
Метод ветвей и границ не реализован (его условие — монотонность критерия — выполнено, но при n = {n_e} и k = 20 перебор дерева непосилен). Сохранённый набор подготовлен по всем данным; для честной оценки новых моделей преобразователи нужно пересчитывать внутри кросс-валидации (приложен `cve_clean_imputed.csv.gz`).
"""
display(Markdown(text))
