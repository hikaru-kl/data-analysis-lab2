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
# **Задача классификации:** предсказать по описанию уязвимости (тип ошибки CWE, метрики CVSS, технологический стек, служебные
# признаки записи), попадёт ли CVE в каталог **CISA KEV** (`in_kev = 1`) — то есть будет ли она реально эксплуатироваться в атаках.
# Класс редкий (≈ 0,4 %), поэтому качество измеряется **PR-AUC (average precision)**, а не accuracy.
#
# **Цель:** провести предобработку и оптимизировать признаковое пространство.
#
# **План:**
# 1. Выбор признаков и аудит утечек цели → 2. Пропуски, дубликаты, категориальные признаки → 3. Корреляционная матрица →
# 4. Заполнение пропусков (3 способа) → 5. Кодирование категорий (3 способа) → 6. Выбросы → 7. Сохранение →
# 8. Корреляции и отбор признаков → 9. Метод главных компонент → 10. Выводы.
#
# > Как и в лабораторной №1, качество каждого шага проверяется на данных: способы заполнения — **искусственным скрытием
# > известных значений**, способы кодирования, обработка выбросов и сжатие признаков — по PR-AUC на отложенной выборке
# > с **разбиением по времени** (обучение: CVE до 2023 г., тест: 2024–2025 гг.; 2026 г. не берётся в оценку из-за недозревших меток).

# %%
import os
import pickle
import sys
import warnings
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
from sklearn.preprocessing import StandardScaler

if IN_NOTEBOOK:
    from IPython.display import Markdown, display
else:
    display, Markdown = print, str

import cve_lib as cl
import cve_prep as cp

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({'figure.dpi': 110, 'savefig.bbox': 'tight', 'axes.titleweight': 'bold'})
pd.set_option('display.max_columns', 60, 'display.width', 190, 'display.max_colwidth', 70)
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
# ## 1. Выбор набора данных и признаков. Аудит утечек цели
#
# Набор удовлетворяет требованиям: ≈ 417 тыс. строк, 33 столбца разных типов, есть пропуски и категориальные признаки.
# В задаче классификации важно не дать модели «подсмотреть» ответ, поэтому сначала проверим признаки на утечки цели.

# %%
df_raw = cl.load_dataset('cve_dataset.csv')
df = cl.clean(df_raw)
print(f'Набор: {fmt(len(df))} строк × {df.shape[1]} столбцов; KEV: {fmt(int(df.in_kev.sum()))} ({pc(df.in_kev.mean() * 100, 2)})')

# %% [markdown]
# **Утечка №1: `ssvc_exploitation`.** CISA выставляет значение `active` по каталогу KEV, то есть признак почти дублирует цель.

# %%
display(pd.crosstab(df.ssvc_exploitation.fillna('нет данных'), df.in_kev.map({0: 'не KEV', 1: 'KEV'})))

# %% [markdown]
# **Утечка №2: происхождение оценки CVSS.** Если оценку CVSS в запись добавляет не сам CNA, а CISA (блок ADP), то у KEV-записей
# оценка есть почти всегда. Проверим, как доля KEV зависит от того, *кто* поставил оценку.

# %%
src = df.cvss_source.fillna('нет оценки').str.replace(r'^adp:.*', 'ADP (в основном CISA)', regex=True).replace({'cna': 'CNA'})
tab = pd.crosstab(src, df.in_kev)
tab['доля KEV, %'] = tab[1] / tab.sum(axis=1) * 100
ci = tab.apply(lambda x: cl.wilson_ci(int(x[1]), int(x[0] + x[1])), axis=1, result_type='expand') * 100
tab['ДИ от'], tab['ДИ до'] = ci[0], ci[1]
tab = tab.rename(columns={0: 'не KEV', 1: 'KEV'})
display(tab.round(3))
LEAK = dict(adp=tab.loc['ADP (в основном CISA)', 'доля KEV, %'], cna=tab.loc['CNA', 'доля KEV, %'], none=tab.loc['нет оценки', 'доля KEV, %'],
            ssvc_nonkev=int(((df.ssvc_exploitation == 'active') & (df.in_kev == 0)).sum()),
            adp_share_kev=tab.loc['ADP (в основном CISA)', 'KEV'] / tab['KEV'].sum() * 100)

fig, ax = plt.subplots(figsize=(8, 3.6))
t = tab.sort_values('доля KEV, %')
ax.barh(t.index, t['доля KEV, %'], xerr=[t['доля KEV, %'] - t['ДИ от'], t['ДИ до'] - t['доля KEV, %']], color=['#999', '#4f81bd', '#c0504d'], capsize=3)
ax.set_xlabel('доля CVE из KEV, % (95 % ДИ Уилсона)'); ax.set_title('Доля KEV в зависимости от того, кто поставил оценку CVSS')
savefig('01_leak_cvss_source.png')

# %% [markdown]
# Среди записей **без оценки KEV нет совсем**, а среди записей с оценкой от CISA доля KEV на порядок выше. Это утечка через *происхождение*:
# модель научится «если оценку поставил CISA — вероятно KEV», хотя к свойствам самой уязвимости это не относится. **Решение:** оценки
# CVSS, поставленные не CNA, заменяются пропусками (`cve_prep.make_frame`). Проверим, что утечка устранена:

# %%
X, y, meta = cp.make_frame(df)
has = X.cvss_score.notna()
LEAK['after_with'], LEAK['after_without'] = y[has].mean() * 100, y[~has].mean() * 100
print(f'Доля KEV среди записей с оценкой CNA: {pc(y[has].mean() * 100, 3)}; без оценки (включая замаскированные): {pc(y[~has].mean() * 100, 3)}')
print(f'Пропусков в блоке CVSS после маскирования: {pc((~has).mean() * 100)} (было {pc(df.cvss_score.isna().mean() * 100)})')

# %% [markdown]
# **Итоговый состав признаков и исключённые столбцы**

# %%
display(pd.DataFrame({'причина исключения': cp.EXCLUDED}))
roles = pd.DataFrame({'роль': ['числовой'] * len(cp.NUM) + ['бинарный'] * len(cp.BIN) + ['категориальный'] * len(cp.CAT)},
                     index=cp.NUM + cp.BIN + cp.CAT)
roles['уникальных'] = X.nunique(); roles['пропусков, %'] = (X.isna().mean() * 100).round(1)
display(roles)
print(f'Признаков в модели: {X.shape[1]} (числовых {len(cp.NUM)}, бинарных {len(cp.BIN)}, категориальных {len(cp.CAT)}); цель: {cp.TARGET}')

# %% [markdown]
# ## 2. Оценка пропусков, дубликатов и категориальных переменных
# ### 2.1. Пропуски

# %%
miss = (X.isna().mean() * 100).sort_values(ascending=False); miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(8, 4.2))
sns.barplot(x=miss.values, y=miss.index, color='#c0504d', ax=ax)
for i, v in enumerate(miss.values):
    ax.text(v + .5, i, f'{v:.1f}%', va='center', fontsize=8)
ax.set_xlabel('% пропусков'); ax.set_xlim(0, 70); ax.set_title('Пропуски в признаках модели')
savefig('02_missing.png')

blk = X[cp.CVSS_BLOCK].isna()
print(f'Блок CVSS (9 столбцов) пропущен/заполнен целиком у {pc((blk.all(axis=1) | ~blk.any(axis=1)).mean() * 100)} строк → пропуски общие, а не независимые')
print('Пересечение пропусков vendor × cwe_id × CVSS:')
display(pd.crosstab([X.vendor.isna().map({True: 'vendor пуст', False: 'vendor есть'}), X.cwe_id.isna().map({True: 'CWE пуст', False: 'CWE есть'})],
                    X.cvss_score.isna().map({True: 'CVSS пуст', False: 'CVSS есть'}), normalize='index').mul(100).round(1))

# пропуск как информация: как доля KEV зависит от факта пропуска
pat = pd.DataFrame({'признак': ['vendor', 'cwe_id', 'блок CVSS']})
rows = []
for name, mask in [('vendor', X.vendor.isna()), ('cwe_id', X.cwe_id.isna()), ('блок CVSS', X.cvss_score.isna())]:
    rows.append((name, y[mask].mean() * 100, y[~mask].mean() * 100))
display(pd.DataFrame(rows, columns=['признак', 'доля KEV при пропуске, %', 'доля KEV при наличии, %']).round(3))

# %% [markdown]
# ### 2.2. Дубликаты

# %%
print('Полных дубликатов строк (с cve_id):', df.duplicated().sum(), '| дубликатов cve_id:', df.cve_id.duplicated().sum())
dup = X.duplicated(keep=False)
print(f'Строк, чей набор признаков встречается более одного раза: {fmt(int(dup.sum()))} ({pc(dup.mean() * 100)}); среди KEV: {pc(dup[y == 1].mean() * 100)}')
conflict = X[dup].assign(y=y[dup]).groupby(list(X.columns), dropna=False)['y'].agg(['nunique', 'size'])
print(f'Групп одинаковых векторов признаков: {fmt(len(conflict))}; из них с противоречивой меткой (и KEV, и не KEV): {fmt(int((conflict["nunique"] > 1).sum()))}')

# %% [markdown]
# Это не ошибки: разные CVE (например, десятки XSS в одном плагине) могут иметь одинаковые значения признаков. Удалять такие строки не нужно, но
# часть из них содержит **противоречивые метки** при совпадающих признаках — это нижняя граница достижимой точности классификации.
#
# ### 2.3. Категориальные признаки: характеристики

# %%
rows = []
for c in cp.CAT:
    vc = X[c].value_counts(dropna=True); n = vc.sum()
    rows.append(dict(признак=c, уровней=len(vc), пропусков_pct=X[c].isna().mean() * 100, топ_значение=vc.index[0],
                     доля_топ1_pct=vc.iloc[0] / n * 100, доля_топ10_pct=vc.head(10).sum() / n * 100,
                     редких_уровней_pct=(vc / n < 0.001).mean() * 100, доля_KEV_топ1_pct=y[X[c] == vc.index[0]].mean() * 100))
cat_char = pd.DataFrame(rows).set_index('признак').round(1)
display(cat_char)

# %% [markdown]
# Низкая кардинальность у CVSS-метрик (2–4 уровня) и `tech_stack` (15) — их можно кодировать любым способом. **`vendor`, `cwe_id`, `assigner`** —
# десятки–сотни–тысячи уровней с длинным хвостом: One-Hot без сжатия взорвёт размерность, а порядковый код даёт бессмысленный порядок.
# Это определяет выбор способов кодирования в разделе 5.
#
# ## 3. Корреляционная матрица и её пригодность для отбора признаков
# Корреляцию считаем по Спирмену (устойчива к выбросам и тяжёлым хвостам, применима к порядковым признакам), попарно по наблюдаемым значениям.
# CVSS-метрики включены как порядковые (порядок — от менее к более опасному); номинальные признаки с условным порядком не включены.

# %%
Xo = X[cp.NUM + cp.BIN].astype(float).copy()
for c in cp.CVSS_CATS:
    Xo[c] = X[c].map({v: i for i, v in enumerate(cp.ORDERS[c])})
Xo[cp.TARGET] = y
corr = Xo.corr('spearman')
fig, ax = plt.subplots(figsize=(13, 11))
mask = np.triu(np.ones_like(corr, dtype=bool), 1)
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0, square=True,
            annot_kws={'size': 7}, cbar_kws={'shrink': .7}, ax=ax)
ax.set_title('Корреляционная матрица (Спирмен, попарно по наблюдаемым значениям)')
savefig('03_corr_matrix.png')

# %%
pairs = (corr.where(np.tril(np.ones(corr.shape, bool), -1)).stack().rename('rho').to_frame()
         .assign(abs_rho=lambda d: d.rho.abs()).sort_values('abs_rho', ascending=False))
print('Самые сильные связи между признаками (кандидаты на удаление как избыточные):'); display(pairs.head(10).round(3)[['rho']])
tgt = corr[cp.TARGET].drop(cp.TARGET).sort_values(key=abs, ascending=False)
print('Связь признаков с целью in_kev (Спирмен):'); display(tgt.round(3).head(8).to_frame('rho'))
print(f'Максимум |ρ| с целью: {tgt.abs().max():.3f}; число пар признаков с |ρ| > 0.7: {int((pairs.abs_rho > 0.7).sum())}')

# %% [markdown]
# **Оценка возможности отбора признаков по корреляционной матрице.** Матрица пригодна, чтобы найти *избыточные* признаки (пары с большим |ρ|:
# метрики конфиденциальности/целостности/доступности и сама оценка CVSS образуют кластер). Но для отбора *релевантных* признаков она
# слабый инструмент: (1) цель бинарная и очень редкая, поэтому |ρ| с ней не превышает нескольких сотых даже у признаков, заведомо полезных;
# (2) измеряется только монотонная связь, а нелинейные эффекты и взаимодействия невидимы; (3) категориальные признаки с
# высокой кардинальностью (`vendor`, `cwe_id`) в матрицу не попадают. Сравнение с взаимной информацией и проверку на практике сделаем в разделе 8.
#
# ## 4. Заполнение пропусков: три способа
# * **M1 — медиана / мода** по обучающей выборке (простейший способ; пропуск «стирается»).
# * **M2 — уровень «MISSING» + индикаторы** (категории получают отдельный уровень, числа — медиана плюс флаг пропуска; пропуск сохраняется как информация).
# * **M3 — модельное заполнение:** для каждого столбца с пропусками градиентный бустинг, обученный на известных значениях, предсказывает недостающие по остальным признакам.
#
# ### 4.1. Точность восстановления: скрываем известные значения и сравниваем с истиной

# %%
mask_res, mask_info = cached('masking', lambda: cp.masking_eval(X, n=60000, frac=0.25, seed=0))
display(mask_res.T.round(3))

# %% [markdown]
# M2 восстановлением не является (константа «MISSING» ничего не предсказывает), а для числового `cvss_score` совпадает с M1 (медиана). Поэтому в
# таблице сравниваются M1 и M3. Важно смотреть не только на ошибку, но и на **разброс восстановленных значений**: медиана даёт нулевую дисперсию
# (все пропуски превращаются в одно число), модель сжимает разброс, но не уничтожает его.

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
# Разбиение по времени: обучение — CVE до 2023 г. включительно, тест — 2024–2025 гг. Заполнители обучаются **только на обучающей части**.
# Классификатор — градиентный бустинг на сбалансированной по классам обучающей выборке (все положительные + 30× отрицательных); метрика — PR-AUC на
# полном тесте, среднее по 3 случайным подвыборкам отрицательных примеров. PR-AUC случайной модели равна доле положительных в тесте.

# %%
yr = meta.year.to_numpy()
is_tr, is_te = yr <= 2023, (yr >= 2024) & (yr <= 2025)
Xtr, ytr, Xte, yte = X[is_tr], y[is_tr], X[is_te], y[is_te]
print(f'Обучение: {fmt(len(Xtr))} строк, KEV {fmt(int(ytr.sum()))}; тест: {fmt(len(Xte))} строк, KEV {fmt(int(yte.sum()))}; PR-AUC случайной модели ≈ {yte.mean():.4f}')


def evaluate(A_tr, y_tr, A_te, y_te, seeds=(0, 1, 2), neg_ratio=30):
    """PR-AUC и ROC-AUC (среднее и σ по подвыборкам отрицательных примеров)."""
    pos = np.flatnonzero(y_tr.to_numpy() == 1); neg = np.flatnonzero(y_tr.to_numpy() == 0)
    ap, auc = [], []
    for s in seeds:
        rng = np.random.default_rng(s)
        idx = np.concatenate([pos, rng.choice(neg, min(len(neg), neg_ratio * len(pos)), replace=False)])
        clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.08, max_leaf_nodes=15, early_stopping=False, random_state=s)
        clf.fit(A_tr.iloc[idx], y_tr.iloc[idx])
        p = clf.predict_proba(A_te)[:, 1]
        ap.append(average_precision_score(y_te, p)); auc.append(roc_auc_score(y_te, p))
    return dict(PR_AUC=np.mean(ap), PR_AUC_std=np.std(ap), ROC_AUC=np.mean(auc))


def fit_imputer(key, Xt):
    return cp.IMPUTERS[key]().fit(Xt)


def run_imputation_experiment():
    out, cache = {}, {}
    for key in ('M1', 'M2', 'M3'):
        imp = fit_imputer(key, Xtr)
        Itr, Ite = imp.transform(Xtr), imp.transform(Xte)
        coder = cp.OrdinalCoder().fit(Itr)
        out[cp.IMPUTERS[key].name] = evaluate(coder.transform(Itr), ytr, coder.transform(Ite), yte)
        cache[key] = (imp, Itr, Ite)
    # ориентир: без заполнения вовсе (бустинг умеет работать с NaN)
    mp = {c: {v: i for i, v in enumerate(Xtr[c].value_counts().index)} for c in cp.CAT}
    nan_enc = lambda A: A.assign(**{c: A[c].map(mp[c]) for c in cp.CAT}).astype(float)          # noqa: E731
    out['без заполнения (NaN → бустинг)'] = evaluate(nan_enc(Xtr), ytr, nan_enc(Xte), yte)
    return out, cache


imp_out, imp_cache = cached('imputation_exp', run_imputation_experiment)
imp_res = pd.DataFrame(imp_out).T
display(imp_res.round(4))

# %% [markdown]
# ### 4.3. Выбор способа заполнения
# Правило выбора: способ с лучшим PR-AUC; если несколько способов в пределах одного стандартного отклонения от лучшего, берём самый простой
# (M1 → M2 → M3), поскольку выигрыш сложного метода неотличим от шума.

# %%
def pick(res, order):
    best = res['PR_AUC'].max(); tol = res.loc[res['PR_AUC'].idxmax(), 'PR_AUC_std']
    cand = [k for k in order if k in res.index and res.loc[k, 'PR_AUC'] >= best - tol]
    return cand[0]


BEST_IMP_NAME = pick(imp_res, [cp.IMPUTERS[k].name for k in ('M1', 'M2', 'M3')])
BEST_IMP = {cp.IMPUTERS[k].name: k for k in cp.IMPUTERS}[BEST_IMP_NAME]
print('Выбран способ заполнения:', BEST_IMP_NAME)

# %% [markdown]
# ## 5. Кодирование категориальных переменных: три способа
# * **A — порядковое:** для CVSS-метрик осмысленный порядок (например NONE < LOW < HIGH), для остальных — номера по убыванию частоты.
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
# Как выглядит кодирование на примере tech_stack (способ A — номер, способ C — сглаженная доля KEV)
cod_a, cod_c = enc_cache['A'][0], enc_cache['C'][0]
ex = pd.DataFrame({'A: номер': pd.Series(cod_a.maps_['tech_stack']),
                   'C: сглаженная доля KEV, %': pd.Series(dict(zip(cod_c.enc_.categories_[cp.CAT.index('tech_stack')],
                                                                   cod_c.enc_.encodings_[cp.CAT.index('tech_stack')]))) * 100,
                   'число CVE (обучение)': Itr['tech_stack'].value_counts()})
display(ex.sort_values('A: номер').round(3))
print('Способ B для tech_stack порождает', sum(n.startswith('tech_stack_') for n in enc_cache['B'][1].columns), 'бинарных столбцов; всего столбцов после кодирования:', enc_cache['B'][1].shape[1])

BEST_ENC_NAME = pick(enc_res, [cp.CODERS[k]().name for k in ('A', 'C', 'B')])
BEST_ENC = {cp.CODERS[k]().name: k for k in cp.CODERS}[BEST_ENC_NAME]
print('Выбран способ кодирования:', BEST_ENC_NAME)

# %% [markdown]
# ## 6. Выбросы
# Выбросы оцениваем по **z-оценке** на логарифмической шкале (`log1p`): признаки-счётчики имеют тяжёлый правый хвост, и z-оценка по сырым значениям
# почти ничего не отмечает (хвост «раздувает» σ). Граница |z| > 3. Для наглядности — ящики с усами до и после удаления.

# %%
OUT = cp.OUTLIER_COLS
fl_all = cp.zscore_flags(X, OUT, thr=3.0, log=True)
fl_raw = cp.zscore_flags(X, OUT, thr=3.0, log=False)
tab = pd.DataFrame({'выбросов (z по log1p)': fl_all.sum(), '% строк': fl_all.mean() * 100,
                    'KEV среди выбросов': [int((fl_all[c] & (y == 1)).sum()) for c in OUT],
                    'доля KEV среди выбросов, %': [y[fl_all[c]].mean() * 100 for c in OUT],
                    'выбросов (z по сырым)': fl_raw.sum()})
tab['обогащение KEV, ×'] = tab['доля KEV среди выбросов, %'] / (y.mean() * 100)
display(tab.round(2))
any_out = fl_all.any(axis=1)
print(f'Строк хотя бы с одним выбросом: {fmt(int(any_out.sum()))} ({pc(any_out.mean() * 100)}); среди KEV: {pc(any_out[y == 1].mean() * 100)}')

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 7.5))
keep = ~any_out
for j, c in enumerate(OUT):
    for i, (m, ttl) in enumerate([(np.ones(len(X), bool), 'до удаления'), (keep.to_numpy(), 'после удаления')]):
        sns.boxplot(y=np.log1p(X.loc[m, c]), color='#9bbb59' if i else '#c0504d', fliersize=1, ax=axes[i, j])
        axes[i, j].set_title(f'{c}: {ttl}', fontsize=10); axes[i, j].set_ylabel('log1p')
savefig('05_outliers.png')

# %% [markdown]
# Выбросы здесь — не ошибки ввода, а реальные записи: продукты с сотнями версий (Windows, браузеры, ядро Linux) и «громкие» уязвимости с большим
# числом ссылок. Они **обогащены положительным классом** (доля KEV среди них в разы выше средней), поэтому удаление всех выбросов
# выбрасывает непропорционально много KEV. Сравним три политики. Выбросы чистим **только в обучающей выборке** (тест остаётся как есть, ведь на
# реальных данных выбросы тоже придут).

# %%
def outlier_experiment():
    ref = Xtr
    flags = cp.zscore_flags(Xtr, OUT, 3.0, True, ref=ref).any(axis=1).to_numpy()
    res = {}
    for name, drop in [('не удалять', np.zeros(len(Xtr), bool)),
                       ('удалить все выбросы', flags),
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
# Политика выбора: удаление выбросов — требование задания, но если оно ухудшает PR-AUC, это нужно честно показать. Если все три политики
# в пределах шума, берём «удалить выбросы, кроме KEV»: чистка не должна лишать нас редкого класса.

# %% [markdown]
# Результат нужно читать внимательно. Политика «удалить выбросы, кроме KEV» выглядит бережной к редкому классу, но **резко ухудшает** качество:
# в обучении остаются выбросы только положительного класса, и модель выучивает ложное правило «выброс ⇒ KEV», которое на тесте (где выбросы
# есть и у обычных CVE) даёт массу ложных срабатываний. Фильтрация, зависящая от метки, создаёт искусственную связь между признаком и целью.
# Удаление *всех* выбросов, напротив, убирает и шум, и часть положительных примеров.

# %%
def pick_outlier(res):
    best = res['PR_AUC'].max(); tol = res.loc[res['PR_AUC'].idxmax(), 'PR_AUC_std']
    for k in ['удалить выбросы, кроме KEV', 'удалить все выбросы', 'не удалять']:
        if res.loc[k, 'PR_AUC'] >= best - tol:
            return k


OUT_POLICY = pick_outlier(out_res)
print('Выбрана политика:', OUT_POLICY)

# %% [markdown]
# ## 7. Итоговая предобработка и сохранение набора
# Финальный набор строится по всем строкам: выбросы удаляются по выбранной политике, пропуски заполняются выбранным способом, категории
# кодируются выбранным способом. Преобразователи обучены на *всех* данных (для сохранённого набора это допустимо; в разделах 4–6 при оценке
# качества они обучались только на обучающей части).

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
final = pd.concat([mf[['cve_id']], Zf, yf.rename(cp.TARGET)], axis=1)          # year — уже среди признаков
final.to_csv('cve_preprocessed.csv.gz', index=False, compression='gzip')
# второй файл: те же строки и заполнение, но категории НЕ закодированы — для следующих работ, где кодировать нужно заново
# внутри кросс-валидации (целевое кодирование в cve_preprocessed.csv.gz посчитано по всем данным)
pd.concat([mf[['cve_id']], Ik, yf.rename(cp.TARGET)], axis=1).to_csv('cve_clean_imputed.csv.gz', index=False, compression='gzip')
print(f'Удалено строк: {fmt(n_dropped)} ({pc(n_dropped / len(X) * 100)}). Сохранено: cve_preprocessed.csv.gz — {fmt(len(final))} строк × {final.shape[1]} столбцов; KEV: {fmt(int(yf.sum()))} из {fmt(int(y.sum()))}')
print('Дополнительно: cve_clean_imputed.csv.gz — то же заполнение без кодирования категорий.')
print('Пропусков в итоговом наборе:', int(final.isna().sum().sum()), '| бесконечных значений:', int(np.isinf(final.select_dtypes("number")).sum().sum()))
display(final.head(3).T)

# %% [markdown]
# ## 8. Корреляции и отбор признаков на итоговом наборе
# Теперь все признаки числовые (в том числе закодированные категории). Проверим на практике, насколько полезна корреляционная матрица для отбора
# признаков, и сравним её с взаимной информацией (она ловит и нелинейные связи).

# %%
CORR_THR = 0.7                               # порог избыточности: из каждой пары признаков с |ρ| выше порога удаляется второй
F = Zf.astype(float)
corr2 = F.assign(**{cp.TARGET: yf}).corr('spearman')
fig, ax = plt.subplots(figsize=(14, 12))
m = np.triu(np.ones_like(corr2, dtype=bool), 1)
sns.heatmap(corr2, mask=m, annot=len(corr2) <= 30, fmt='.1f', cmap='RdBu_r', vmin=-1, vmax=1, center=0, square=True,
            annot_kws={'size': 6}, cbar_kws={'shrink': .6}, ax=ax)
ax.set_title(f'Корреляционная матрица итоговых признаков (Спирмен), кодирование: {BEST_ENC_NAME}')
savefig('06_corr_final.png')

pairs2 = (corr2.drop(index=cp.TARGET, columns=cp.TARGET).where(np.tril(np.ones((len(F.columns),) * 2, bool), -1)).stack()
          .rename('rho').to_frame().assign(abs_rho=lambda d: d.rho.abs()).sort_values('abs_rho', ascending=False))
redundant = pairs2[pairs2.abs_rho > CORR_THR]
print(f'Пар признаков с |ρ| > {CORR_THR}: {len(redundant)}'); display(redundant.head(10)[['rho']].round(3))

# %%
idx = RNG.choice(len(F), min(60000, len(F)), replace=False)
disc = [c in cp.BIN or c in cp.CAT or c.endswith('_missing') for c in F.columns]
mi = pd.Series(mutual_info_classif(F.iloc[idx], yf.iloc[idx], discrete_features=disc, random_state=0), index=F.columns)
rho_t = corr2[cp.TARGET].drop(cp.TARGET).abs()
cmp_tab = pd.DataFrame({'|ρ| с целью': rho_t, 'взаимная информация': mi})
cmp_tab['ранг по |ρ|'] = cmp_tab['|ρ| с целью'].rank(ascending=False).astype(int)
cmp_tab['ранг по MI'] = cmp_tab['взаимная информация'].rank(ascending=False).astype(int)
display(cmp_tab.sort_values('взаимная информация', ascending=False).head(12).round(4))
sp = stats.spearmanr(cmp_tab['|ρ| с целью'], cmp_tab['взаимная информация'])[0]
print(f'Согласие рейтингов признаков по |ρ| и по взаимной информации: ρ Спирмена = {sp:.2f}')

# %% [markdown]
# **Оговорка.** Здесь закодированные категории (`assigner`, `vendor`, `tech_stack`, …) построены из доли KEV, поэтому их корреляция с целью частично
# «встроена» кодированием; для таких признаков ранжирование по |ρ| завышает значимость. Поэтому дальше сравниваем способы отбора
# не по самим рейтингам, а по качеству классификатора, обученного на отобранных признаках.
#
# Проверим на классификаторе, помогает ли отбор. Наборы: все признаки; без избыточных (из каждой пары |ρ| > 0,7 удаляется второй признак);
# топ-k по |ρ| с целью; топ-k по взаимной информации. Все преобразования обучены на обучающей части; для сравнимости берём то же кодирование.

# %%
def selection_experiment():
    cod = cp.CODERS[BEST_ENC]()
    Ztr = cp.fit_transform_coder(cod, Itr, ytr); Zte = cod.transform(Ite)
    Ztr, Zte = Ztr.astype(float), Zte.astype(float)
    ctr = Ztr.assign(**{cp.TARGET: ytr}).corr('spearman')
    pr = (ctr.drop(index=cp.TARGET, columns=cp.TARGET).where(np.tril(np.ones((Ztr.shape[1],) * 2, bool), -1)).stack().abs())
    drop_cols = sorted({b for (a, b), v in pr.items() if v > CORR_THR})
    rho_tr = ctr[cp.TARGET].drop(cp.TARGET).abs().sort_values(ascending=False)
    sub = RNG.choice(len(Ztr), min(60000, len(Ztr)), replace=False)
    dsc = [c in cp.BIN or c in cp.CAT or c.endswith('_missing') for c in Ztr.columns]
    mi_tr = pd.Series(mutual_info_classif(Ztr.iloc[sub], ytr.iloc[sub], discrete_features=dsc, random_state=0), index=Ztr.columns).sort_values(ascending=False)
    sets = {f'все признаки ({Ztr.shape[1]})': list(Ztr.columns),
            f'без избыточных ({Ztr.shape[1] - len(drop_cols)})': [c for c in Ztr.columns if c not in drop_cols],
            'топ-10 по |ρ|': list(rho_tr.index[:10]), 'топ-10 по MI': list(mi_tr.index[:10]),
            'топ-5 по |ρ|': list(rho_tr.index[:5]), 'топ-5 по MI': list(mi_tr.index[:5])}
    res = {k: evaluate(Ztr[v], ytr, Zte[v], yte) for k, v in sets.items()}
    return pd.DataFrame(res).T, {k: v for k, v in sets.items() if k.startswith('топ-5')}, drop_cols


sel_res, sel_sets, drop_cols = cached('selection_exp', selection_experiment)
display(sel_res.round(4))
print('Топ-5 по |ρ|:', sel_sets['топ-5 по |ρ|']); print('Топ-5 по MI :', sel_sets['топ-5 по MI']); print('Избыточные (удалены):', drop_cols)

# %% [markdown]
# ## 9. Метод главных компонент (PCA)
# PCA применяется к стандартизованным итоговым признакам. Для визуализации обучаем PCA на всех строках итогового набора; для оценки полезности сжатия —
# только на обучающей части.

# %%
sc_ = StandardScaler().fit(F)
pca = PCA(n_components=min(10, F.shape[1]), random_state=0).fit(sc_.transform(F))
ev = pca.explained_variance_ratio_
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
axes[0].bar(range(1, len(ev) + 1), ev * 100, color='#4f81bd', label='доля дисперсии')
axes[0].plot(range(1, len(ev) + 1), np.cumsum(ev) * 100, 'o-', color='#c0504d', label='накопленная')
axes[0].set_xlabel('главная компонента'); axes[0].set_ylabel('% дисперсии'); axes[0].set_title('Объяснённая дисперсия (scree plot)'); axes[0].legend()
load = pd.DataFrame(pca.components_[:3].T, index=F.columns, columns=['PC1', 'PC2', 'PC3'])
top_load = load.loc[load.abs().max(axis=1).sort_values(ascending=False).index[:14]]
sns.heatmap(top_load, annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-.7, vmax=.7, ax=axes[1], annot_kws={'size': 8})
axes[1].set_title('Вклад признаков в первые 3 компоненты (14 крупнейших)')
savefig('07_pca_variance.png')
print(f'Дисперсия: PC1 {pc(ev[0] * 100)}, PC1–2 {pc(ev[:2].sum() * 100)}, PC1–3 {pc(ev[:3].sum() * 100)}; для 80 % нужно {int(np.searchsorted(np.cumsum(ev), 0.8) + 1)} компонент (из {F.shape[1]})')

# %%
P = PCA(n_components=3, random_state=0).fit_transform(sc_.transform(F))
pos, neg = (yf.to_numpy() == 1), (yf.to_numpy() == 0)
neg_idx = RNG.choice(np.flatnonzero(neg), 40000, replace=False)
lo, hi = np.percentile(P, 0.2, axis=0), np.percentile(P, 99.8, axis=0)      # границы осей без единичных экстремумов
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].scatter(P[neg_idx, 0], P[neg_idx, 1], s=4, alpha=.12, color='#4f81bd', label=f'не KEV (выборка {fmt(len(neg_idx))})')
axes[0].scatter(P[pos, 0], P[pos, 1], s=7, alpha=.55, color='#c0504d', label=f'KEV (все {fmt(int(pos.sum()))})')
axes[0].set_xlim(lo[0], hi[0]); axes[0].set_ylim(lo[1], hi[1])
axes[0].set_xlabel(f'PC1 ({ev[0] * 100:.1f} %)'); axes[0].set_ylabel(f'PC2 ({ev[1] * 100:.1f} %)'); axes[0].legend(markerscale=3)
axes[0].set_title('PCA, 2 компоненты, цвет — in_kev')
hb = axes[1].hexbin(P[neg, 0], P[neg, 1], gridsize=45, extent=(lo[0], hi[0], lo[1], hi[1]), bins='log', cmap='Blues', mincnt=1)
axes[1].scatter(P[pos, 0], P[pos, 1], s=3, alpha=.25, color='#c0504d')
axes[1].set_xlim(lo[0], hi[0]); axes[1].set_ylim(lo[1], hi[1])
axes[1].set_xlabel('PC1'); axes[1].set_ylabel('PC2'); axes[1].set_title('Плотность не-KEV (оттенки) и KEV (точки)')
plt.colorbar(hb, ax=axes[1], label='log10(число CVE)')
savefig('08_pca_2d.png')

fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection='3d')
ax.scatter(P[neg_idx, 0], P[neg_idx, 1], P[neg_idx, 2], s=2, alpha=.08, color='#4f81bd')
ax.scatter(P[pos, 0], P[pos, 1], P[pos, 2], s=6, alpha=.5, color='#c0504d')
ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_zlabel('PC3'); ax.set_title('PCA, 3 компоненты (красные — KEV)')
ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.view_init(22, 40)
savefig('09_pca_3d.png')

# сдвиг положительного класса вдоль компонент
shift = pd.DataFrame({'среднее не-KEV': P[neg].mean(axis=0), 'среднее KEV': P[pos].mean(axis=0), 'σ всех': P.std(axis=0)}, index=['PC1', 'PC2', 'PC3'])
shift['сдвиг, σ'] = (shift['среднее KEV'] - shift['среднее не-KEV']) / shift['σ всех']
display(shift.round(3))

# %% [markdown]
# Визуально классы не разделяются линейно — положительный класс «сидит» внутри облака отрицательных: он редок и по профилю признаков похож на
# обычные CVE. Количественно проверим, сколько информации о цели сохраняется при сжатии (PCA обучается на обучающей части):

# %%
def pca_experiment(enc_key):
    cod = cp.CODERS[enc_key]()
    Ztr = cp.fit_transform_coder(cod, Itr, ytr).astype(float); Zte = cod.transform(Ite).astype(float)
    s = StandardScaler().fit(Ztr); Atr, Ate = s.transform(Ztr), s.transform(Zte)
    res = {}
    for k in (2, 3, 5, 10, 15):
        p = PCA(n_components=k, random_state=0).fit(Atr)
        cols = [f'PC{i + 1}' for i in range(k)]
        a, b = pd.DataFrame(p.transform(Atr), columns=cols, index=Ztr.index), pd.DataFrame(p.transform(Ate), columns=cols, index=Zte.index)
        r_ = evaluate(a, ytr, b, yte); r_['дисперсии объяснено, %'] = p.explained_variance_ratio_.sum() * 100
        res[f'PCA, {k} комп.'] = r_
    r_ = evaluate(Ztr, ytr, Zte, yte); r_['дисперсии объяснено, %'] = 100.0
    res[f'без сжатия ({Ztr.shape[1]} признаков)'] = r_
    return pd.DataFrame(res).T


pca_res = cached('pca_exp', lambda: pca_experiment(BEST_ENC))
display(pca_res.round(4))

# %% [markdown]
# **Контроль: PCA без использования цели.** Выбранное кодирование (целевое) строит признаки из доли KEV, поэтому часть различимости классов на
# картинке и в метриках может быть «подсмотрена» у цели. Повторим на порядковом кодировании (метки не используются) — заведомо менее удобном
# для PCA (порядок номеров у `vendor`, `cwe_id`, `assigner` условный), зато честном.

# %%
codA = cp.OrdinalCoder().fit(Ik)
FA = codA.transform(Ik).astype(float)
scA = StandardScaler().fit(FA)
pcaA = PCA(n_components=min(10, FA.shape[1]), random_state=0).fit(scA.transform(FA))
PA = PCA(n_components=3, random_state=0).fit_transform(scA.transform(FA))
shiftA = pd.DataFrame({'сдвиг KEV, σ (целевое кодирование)': shift['сдвиг, σ'].to_numpy(),
                       'сдвиг KEV, σ (порядковое, без цели)': [(PA[pos, i].mean() - PA[neg, i].mean()) / PA[:, i].std() for i in range(3)]},
                      index=['PC1', 'PC2', 'PC3'])
display(shiftA.round(3))
print(f'Объяснённая дисперсия, 2/3 компоненты: целевое {pc(ev[:2].sum() * 100)} / {pc(ev[:3].sum() * 100)}; порядковое {pc(pcaA.explained_variance_ratio_[:2].sum() * 100)} / {pc(pcaA.explained_variance_ratio_[:3].sum() * 100)}')
pca_resA = cached('pca_expA', lambda: pca_experiment('A'))
display(pd.concat({'целевое кодирование': pca_res, 'порядковое (без цели)': pca_resA}).round(4))

# %% [markdown]
# ## 10. Выводы
# Числа в этом разделе считаются из результатов выше; формулировки о направлении эффектов написаны по запуску на срезе данных
# из лабораторной №1 — при пересборке датасета их стоит перечитать.

# %%
M1n, M3n = cp.IMPUTERS['M1'].name, cp.IMPUTERS['M3'].name
mm = mask_res
ap = lambda df_, k: df_.loc[k, 'PR_AUC']                              # noqa: E731
sd = lambda df_, k: df_.loc[k, 'PR_AUC_std']                          # noqa: E731
full_key = [k for k in pca_res.index if k.startswith('без сжатия')][0]
cat_gain = np.mean([mm.loc[M3n, f'{c}, accuracy'] - mm.loc[M1n, f'{c}, accuracy'] for c in cp.CVSS_CATS]) * 100
base_ap = yte.mean()
n_pos_removed = int(y.sum()) - int(yf.sum())
shift_pc2, shift_pc2_free = shift.loc['PC2', 'сдвиг, σ'], shiftA.iloc[1, 1]
pca2_rel, pca3_rel = ap(pca_res, 'PCA, 2 комп.') / ap(pca_res, full_key) * 100, ap(pca_res, 'PCA, 3 комп.') / ap(pca_res, full_key) * 100
pca2_free_rel = ap(pca_resA, 'PCA, 2 комп.') / ap(pca_resA, [k for k in pca_resA.index if k.startswith('без сжатия')][0]) * 100
best_k_name = 'топ-10 по MI'
n80 = int(np.searchsorted(np.cumsum(ev), 0.8) + 1)
enr = tab['обогащение KEV, ×'][tab['обогащение KEV, ×'] > 1]
evA2 = pcaA.explained_variance_ratio_[:2].sum() * 100

text = f"""
**Задача и данные.** Классификация CVE по признаку «попала в каталог эксплуатируемых уязвимостей CISA KEV» ({fmt(int(y.sum()))} из {fmt(len(X))}, {pc(y.mean() * 100, 2)}) по {X.shape[1]} признакам
({len(cp.NUM)} числовых, {len(cp.BIN)} бинарных, {len(cp.CAT)} категориальных). Для редкого класса accuracy бессмысленна: константный ответ «не KEV» даёт {pc((1 - y.mean()) * 100, 1)}; качество измерялось PR-AUC при разбиении по времени
(PR-AUC случайной модели ≈ {r(base_ap, 4)}).

**Утечки цели — главный результат предобработки.** (1) Признак `ssvc_exploitation` выставляется по каталогу KEV: все {fmt(int(y.sum()))} KEV-записей имеют значение `active`, у не-KEV оно встречается лишь у {LEAK['ssvc_nonkev']} записей. (2) Происхождение оценки CVSS:
доля KEV среди записей с оценкой от CISA — {pc(LEAK['adp'], 2)}, с оценкой от CNA — {pc(LEAK['cna'], 2)}, без оценки — {pc(LEAK['none'], 2)}. Из-за этого сам факт «оценка есть» подсказывал бы ответ. После маскирования оценок, поставленных не CNA, доли
сравнялись ({pc(LEAK['after_with'], 2)} против {pc(LEAK['after_without'], 2)}); цена — доля пропусков в блоке CVSS выросла до {pc((~has).mean() * 100)}. Любая модель на непроверенном наборе дала бы красивые, но бесполезные метрики.

**Пропуски, дубликаты, категории.** Пропуски структурные: блок CVSS (9 столбцов) пропущен целиком у {pc((~has).mean() * 100)} строк, `vendor` — у {pc(X.vendor.isna().mean() * 100)}, `cwe_id` — у {pc(X.cwe_id.isna().mean() * 100)}, причём пропуски вендора, CWE и CVSS взаимосвязаны.
Полных дубликатов нет; у {pc(dup.mean() * 100)} строк набор признаков повторяется (это разные CVE одного продукта), а групп одинаковых векторов с противоречивой меткой всего {int((conflict['nunique'] > 1).sum())}, поэтому дубли не ограничивают достижимое качество.
Из {len(cp.CAT)} категориальных признаков восемь (CVSS) имеют 2–4 уровня, а `vendor` ({fmt(int(cat_char.loc['vendor', 'уровней']))}), `cwe_id` ({fmt(int(cat_char.loc['cwe_id', 'уровней']))}) и `assigner` ({fmt(int(cat_char.loc['assigner', 'уровней']))}) — длинный хвост редких уровней, что и определило выбор способов кодирования.

**Корреляционная матрица и отбор признаков.** Матрица хороша для поиска избыточности: пар с |ρ| > 0,7 мало ({int((pairs.abs_rho > 0.7).sum())} до кодирования; сильнейшая — `{pairs.index[0][0]}` ↔ `{pairs.index[0][1]}`, ρ = {r(pairs.rho.iloc[0], 2)}), удаление избыточных почти ничего не меняет
(PR-AUC {r(ap(sel_res, sel_res.index[1]), 4)} против {r(ap(sel_res, sel_res.index[0]), 4)} на всём наборе). Для отбора *релевантных* признаков она слабый инструмент: максимальная |ρ| с целью всего {r(tgt.abs().max(), 3)}, а рейтинг по |ρ| и по взаимной информации совпадает лишь частично
(ρ Спирмена = {r(sp, 2)}). Практический тест решающий: пять признаков, отобранных по |ρ|, дают PR-AUC {r(ap(sel_res, 'топ-5 по |ρ|'), 4)}, а пять отобранных по взаимной информации — {r(ap(sel_res, 'топ-5 по MI'), 4)}
(на всех признаках {r(ap(sel_res, sel_res.index[0]), 4)}); десять признаков по взаимной информации сохраняют качество всего набора ({r(ap(sel_res, best_k_name), 4)}). Вывод: корреляционная матрица пригодна для удаления дублирующих признаков, но не для выбора информативных.
Оговорка: у целевого кодирования корреляция с целью частично встроена самим кодированием.

**Заполнение пропусков.** По точности восстановления скрытых значений модельный способ ({M3n}) заметно лучше медианы/моды: MAE `cvss_score` {r(mm.loc[M3n, 'cvss_score MAE'], 2)} против {r(mm.loc[M1n, 'cvss_score MAE'], 2)},
точность категориальных метрик CVSS выше в среднем на {r(cat_gain, 0)} п. п., точность CWE — {pc(mm.loc[M3n, 'cwe_id, accuracy'] * 100, 0)} против {pc(mm.loc[M1n, 'cwe_id, accuracy'] * 100, 0)}. Но восстановление *приблизительное* (корреляция предсказания с истиной {r(np.corrcoef(true_s, m3_s)[0, 1], 2)}) и **сжимает разброс**:
σ восстановленных значений составляет {r(mm.loc[M3n, 'σ восстановленных / σ истинных'], 2)} от истинной, а у медианы — нулевую. На итоговой задаче способы неразличимы в пределах шума: PR-AUC {r(ap(imp_res, M1n), 4)} (M1), {r(ap(imp_res, cp.IMPUTERS['M2'].name), 4)} (M2), {r(ap(imp_res, M3n), 4)} (M3),
{r(ap(imp_res, 'без заполнения (NaN → бустинг)'), 4)} без заполнения; σ между подвыборками — до {r(imp_res.PR_AUC_std.max(), 4)}. Причина понятна: модельное заполнение берёт информацию из тех же признаков, которые видит классификатор, и нового сигнала не добавляет.
По правилу выбора (при неразличимости — самый простой) принят **{BEST_IMP_NAME}**; если важна не классификация, а сами значения (например, статистика CVSS по стекам), надёжнее модельное заполнение с оговоркой о сжатии разброса.

**Кодирование категорий.** Способ влияет на качество сильнее, чем заполнение: PR-AUC {r(ap(enc_res, enc_res.index[0]), 4)} (порядковое), {r(ap(enc_res, enc_res.index[1]), 4)} (One-Hot; признаков после кодирования: {int(enc_res.iloc[1]['признаков после кодирования'])}) и {r(ap(enc_res, enc_res.index[2]), 4)} (целевое; признаков: {int(enc_res.iloc[2]['признаков после кодирования'])}).
Порядковый код уместен для упорядоченных CVSS-уровней, но навязывает бессмысленный порядок вендорам и CWE; One-Hot с объединением редких уровней теряет хвост; целевое кодирование передаёт «опасность» уровня одним числом и выигрывает на признаках с длинным хвостом
(например, Windows/Microsoft получает сглаженную долю KEV {pc(ex.loc['Windows/Microsoft', 'C: сглаженная доля KEV, %'], 1)} при среднем {pc(y.mean() * 100, 2)}). Цена — риск утечки: кодирование должно считаться только внутри обучающей части (cross-fitting), поэтому в `cve_preprocessed.csv.gz` оно посчитано
вне фолда, а для будущих работ приложен набор без кодирования `cve_clean_imputed.csv.gz`. Выбрано: **{BEST_ENC_NAME}**.

**Выбросы.** По z-оценке на шкале log1p выбросами оказались {pc(any_out.mean() * 100)} строк. Это реальные записи (продукты с сотнями версий, «громкие» уязвимости), и по трём признакам-счётчикам из четырёх они **обогащены KEV** в {r(enr.min(), 1)}–{r(enr.max(), 1)} раза (по `desc_length` обогащения нет): в выбросах оказалось {pc(any_out[y == 1].mean() * 100)} всех KEV-записей против {pc(any_out.mean() * 100)} строк набора.
Удаление всех выбросов из обучающей выборки не ухудшило, а улучшило PR-AUC ({r(ap(out_res, 'не удалять'), 4)} → {r(ap(out_res, 'удалить все выбросы'), 4)}), но ценой {fmt(n_pos_removed)} положительных примеров ({pc(n_pos_removed / y.sum() * 100)} класса) в сохранённом наборе. «Бережная» политика —
удалять выбросы только у не-KEV — оказалась самой плохой ({r(ap(out_res, 'удалить выбросы, кроме KEV'), 4)}): фильтрация по метке создаёт ложную связь «выброс ⇒ KEV». Выбрано: **{OUT_POLICY}**; чистка применяется только к обучающим данным, тестовые остаются как есть.
Улучшение невелико (≈ {r((ap(out_res, 'удалить все выбросы') - ap(out_res, 'не удалять')) / max(sd(out_res, 'удалить все выбросы'), sd(out_res, 'не удалять')), 1)} σ), поэтому для решающей модели его стоит перепроверить.

**Метод главных компонент.** Признаки слабо коррелируют друг с другом, поэтому сжатие даётся плохо: 2 компоненты объясняют {pc(ev[:2].sum() * 100)} дисперсии, 3 — {pc(ev[:3].sum() * 100)}, а для 80 % нужно {n80} компонент из {F.shape[1]}. На графике положительный класс не отделяется от остальных:
он смещён вдоль PC2 на {r(shift_pc2, 1)} σ, но облака сильно перекрываются. Количественно сжатие до 2 компонент сохраняет лишь {pc(pca2_rel, 0)} PR-AUC полного набора ({r(ap(pca_res, 'PCA, 2 комп.'), 4)} против {r(ap(pca_res, full_key), 4)}), до 3 — {pc(pca3_rel, 0)}.
Контроль без использования цели (порядковое кодирование) даёт сопоставимую долю дисперсии ({pc(evA2)}), смещение по PC2 — {r(shift_pc2_free, 1)} σ и {pc(pca2_free_rel, 0)} качества: часть различимости на картинке с целевым кодированием «подсмотрена» у метки. Итог: PCA полезен как инструмент *визуализации*
и диагностики (структура стеков, избыточность), но для сжатия признаков в этой задаче хуже отбора: {best_k_name} оставляет 10 признаков без потери качества.

**Общий итог.** (1) Главный риск в данных — утечки (`ssvc_exploitation`, происхождение CVSS), а не пропуски: без их устранения метрики были бы завышены. (2) Решение по предобработке нужно проверять на целевой задаче: способ кодирования и политика выбросов меняют PR-AUC в разы, а способ заполнения — в пределах шума.
(3) Даже при аккуратной подготовке метаданные уязвимости предсказывают эксплуатацию слабо: ROC-AUC ≈ {r(enc_res.loc[BEST_ENC_NAME, 'ROC_AUC'], 2)}, PR-AUC ≈ {r(ap(enc_res, BEST_ENC_NAME), 3)} при {r(base_ap, 4)} у случайной модели (выигрыш ≈ ×{r(ap(enc_res, BEST_ENC_NAME) / base_ap, 0)}), то есть этого мало для приоритизации патчей и нужны данные об актуальной активности (EPSS, телеметрия, наличие PoC).

**Ограничения.** Тест содержит {int(yte.sum())} положительных примеров, поэтому PR-AUC шумит (σ по подвыборкам указана в таблицах; различия в пределах σ не считаются значимыми). Оценка использует один временной разрез; 2026 год исключён из оценки, так как у свежих CVE метки ещё «не дозрели».
Метка KEV отражает решения CISA (США, преимущественно популярное ПО), а не всю реальную эксплуатацию. `tech_stack` — эвристика из лабораторной №1. Целевое кодирование и отбор признаков по цели в сохранённом наборе посчитаны по всем данным, поэтому для честной оценки новых моделей их нужно пересчитывать внутри кросс-валидации.
"""
display(Markdown(text))
