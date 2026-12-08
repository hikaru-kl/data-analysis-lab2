"""Предобработка для лабораторной №2: формирование признаков, три способа заполнения пропусков,
три способа кодирования категорий, выбросы. Все преобразователи имеют интерфейс fit / transform,
поэтому их можно обучать только на обучающей части и применять к тестовой (без утечки)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

TARGET = 'in_kev'

# ---------------------------------------------------------------------------- состав признаков
NUM = ['cvss_score', 'n_references', 'desc_length', 'title_len', 'n_version_ranges', 'n_affected_entries',
       'n_cwe', 'days_reserved_to_published', 'year']
BIN = ['has_patch_ref', 'has_exploit_ref', 'has_vendor_advisory']
CVSS_CATS = ['cvss_version', 'attack_vector', 'attack_complexity', 'privileges_required', 'user_interaction',
             'conf_impact', 'integ_impact', 'avail_impact']
OTHER_CATS = ['assigner', 'vendor', 'cwe_id', 'tech_stack']
CAT = CVSS_CATS + OTHER_CATS
CVSS_BLOCK = ['cvss_score'] + CVSS_CATS          # эти поля пропущены всегда одновременно
FEATURES = NUM + BIN + CAT

# порядок уровней для порядкового кодирования (от «менее опасного» к «более опасному»)
ORDERS = {
    'cvss_version': ['v3.0', 'v3.1', 'v4.0'],
    'attack_vector': ['PHYSICAL', 'LOCAL', 'ADJACENT', 'NETWORK'],
    'attack_complexity': ['HIGH', 'LOW'],
    'privileges_required': ['HIGH', 'LOW', 'NONE'],
    'user_interaction': ['ACTIVE', 'REQUIRED', 'PASSIVE', 'NONE'],
    'conf_impact': ['NONE', 'LOW', 'HIGH'],
    'integ_impact': ['NONE', 'LOW', 'HIGH'],
    'avail_impact': ['NONE', 'LOW', 'HIGH'],
}

# Признаки, исключённые из модели, и причина (для таблицы «аудит утечек»)
EXCLUDED = {
    'cve_id': 'идентификатор: не несёт информации о свойствах уязвимости',
    'ssvc_exploitation': 'утечка цели: значение «active» ⇔ запись в KEV (CISA выставляет его по каталогу)',
    'severity': 'функция cvss_score (полностью дублирует числовую оценку)',
    'product': 'почти уникальный идентификатор (десятки тысяч значений)',
    'stack_source': 'артефакт эвристической разметки, а не свойство уязвимости',
    'cvss_source': 'происхождение оценки: использована только для маскирования оценок, поставленных не CNA',
    'date_published': 'заменена на year', 'date_reserved': 'заменена на days_reserved_to_published',
}


def standardize_text(df: pd.DataFrame) -> pd.DataFrame:
    """Стандартизация (лекция: единый формат записи). Одно и то же название вендора встречается в разных написаниях
    (TP-Link / Tp-Link / TP-LINK): убираем пробелы по краям, схлопываем повторные пробелы, приводим регистр."""
    d = df.copy()
    for c in ('vendor', 'assigner'):
        d[c] = d[c].str.strip().str.replace(r'\s+', ' ', regex=True).str.lower()
    return d


def make_frame(df: pd.DataFrame, cna_only: bool = True, standardize: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Признаки X, цель y и служебные поля meta.

    cna_only=True: оценки CVSS, добавленные не издателем CNA (в основном CISA-ADP), заменяются пропусками.
    Причина — утечка через происхождение: CISA добавляет оценки, в первую очередь, записям из KEV,
    поэтому сам факт наличия оценки «подсказывает» цель (см. раздел 1 ноутбука)."""
    d = standardize_text(df) if standardize else df.copy()
    if cna_only:
        non_cna = d['cvss_source'].fillna('none') != 'cna'
        d.loc[non_cna, CVSS_BLOCK] = np.nan
    X = d[FEATURES].copy()
    for c in CAT:
        X[c] = X[c].astype('object')
    X['year'] = X['year'].astype(float)
    meta = d[['cve_id', 'year', 'cvss_source']].copy()
    meta['year'] = meta['year'].astype(float)
    return X, d[TARGET].astype(int), meta


# ---------------------------------------------------------------------------- способы заполнения пропусков
class GlobalImputer:
    """Способ 1. Медиана для числовых и мода для категориальных признаков (по всей обучающей выборке)."""
    name = 'M1: медиана / мода'

    def fit(self, X: pd.DataFrame, y=None):
        self.med_ = {c: X[c].median() for c in NUM + BIN}
        self.mode_ = {c: X[c].mode(dropna=True).iloc[0] for c in CAT}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, v in self.med_.items():
            X[c] = X[c].fillna(v)
        for c, v in self.mode_.items():
            X[c] = X[c].fillna(v)
        return X


class IndicatorImputer:
    """Способ 2. Категории → отдельный уровень «MISSING»; числа → медиана + бинарный индикатор пропуска.
    Пропуск сохраняется как информация (полезно, если он неслучаен)."""
    name = 'M2: «MISSING» + индикаторы'

    def fit(self, X: pd.DataFrame, y=None):
        self.med_ = {c: X[c].median() for c in NUM + BIN}
        self.ind_ = {'cvss_missing': 'cvss_score', 'vendor_missing': 'vendor', 'cwe_missing': 'cwe_id'}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for name, col in self.ind_.items():
            X[name] = X[col].isna().astype(int)
        for c, v in self.med_.items():
            X[c] = X[c].fillna(v)
        for c in CAT:
            X[c] = X[c].fillna('MISSING')
        return X


class ModelImputer:
    """Способ 3. Модельное заполнение: для каждого столбца с пропусками обучается градиентный бустинг
    (HistGradientBoosting) на строках, где значение известно, по остальным признакам.
    Блок CVSS заполняется по признакам вне блока (внутри блока пропуски всегда общие, опираться на него нельзя);
    при заполнении cwe_id исключается n_cwe (он выдаёт пропуск: n_cwe = 0 ⇔ CWE не указан).
    Категориальные признаки с большим числом значений сворачиваются в топ-K + «Other»."""
    name = 'M3: модель (HGB)'

    def __init__(self, topk: int = 30, max_train: int = 30000, max_iter: int = 60, seed: int = 0):
        self.topk, self.max_train, self.max_iter, self.seed = topk, max_train, max_iter, seed

    # --- внутреннее числовое представление (NaN сохраняются; HGB умеет с ними работать)
    def _codes(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = pd.DataFrame(index=X.index)
        for c in NUM + BIN:
            Z[c] = X[c].astype(float)
        for c in CAT:
            m = self.maps_[c]
            s = X[c].map(m)                                   # известные значения → код
            s = s.where(X[c].isna() | s.notna(), len(m))      # неизвестные → код «Other»
            Z[c] = s.astype(float)
        return Z

    def fit(self, X: pd.DataFrame, y=None):
        rng = np.random.default_rng(self.seed)
        self.maps_ = {c: {v: i for i, v in enumerate(X[c].value_counts().head(self.topk).index)} for c in CAT}
        self.inv_ = {c: {i: v for v, i in m.items()} | {len(m): 'Other'} for c, m in self.maps_.items()}
        self.cols_ = [c for c in X.columns if X[c].isna().any()]
        self.fallback_ = GlobalImputer().fit(X)
        Z = self._codes(X)
        self.models_ = {}
        for c in self.cols_:
            feats = [f for f in Z.columns if f != c and f not in (CVSS_BLOCK if c in CVSS_BLOCK else [])]
            if c == 'cwe_id':
                feats = [f for f in feats if f != 'n_cwe']
            obs = np.flatnonzero(Z[c].notna().to_numpy())
            if len(obs) < 200:
                continue                                       # слишком мало наблюдений: медиана/мода
            idx = rng.choice(obs, size=min(self.max_train, len(obs)), replace=False)
            is_cat = c in CAT
            cat_mask = [f in CAT for f in feats]
            mdl = (HistGradientBoostingClassifier if is_cat else HistGradientBoostingRegressor)(
                max_iter=self.max_iter, learning_rate=0.1, max_leaf_nodes=24, categorical_features=cat_mask,
                early_stopping=False, random_state=self.seed)
            mdl.fit(Z.iloc[idx][feats], Z.iloc[idx][c].astype(int) if is_cat else Z.iloc[idx][c])
            self.models_[c] = (mdl, feats)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = self._codes(X)
        out = X.copy()
        for c in self.cols_:
            miss = X[c].isna().to_numpy()
            if not miss.any():
                continue
            if c not in self.models_:
                continue
            mdl, feats = self.models_[c]
            pred = mdl.predict(Z.loc[miss, feats])
            if c in CAT:
                out.loc[miss, c] = pd.Series(pred, index=X.index[miss]).astype(int).map(self.inv_[c]).to_numpy()
            else:
                out.loc[miss, c] = pred
        return self.fallback_.transform(out)                   # то, что модель не покрыла (например 2 строки days)


IMPUTERS = {'M1': GlobalImputer, 'M2': IndicatorImputer, 'M3': ModelImputer}


# ---------------------------------------------------------------------------- способы кодирования категорий
class OrdinalCoder:
    """Способ A. Порядковое кодирование: для CVSS-уровней — осмысленный порядок (ORDERS), для остальных —
    номера по убыванию частоты (порядок условный)."""
    name = 'A: порядковое'

    def fit(self, X: pd.DataFrame, y=None):
        self.cats_ = [c for c in CAT if c in X.columns]
        self.maps_ = {}
        for c in self.cats_:
            base = [v for v in ORDERS.get(c, [])]
            rest = [v for v in X[c].value_counts().index if v not in base]
            order = (['MISSING'] if 'MISSING' in rest else []) + base + [v for v in rest if v != 'MISSING']
            if c not in ORDERS:
                order = list(X[c].value_counts().index)
            self.maps_[c] = {v: i for i, v in enumerate(order)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in self.cats_:
            out[c] = X[c].map(self.maps_[c]).fillna(-1).astype(float)
        return out


class OneHotCoder:
    """Способ B. One-Hot; редкие уровни (за пределами топ-K) объединяются в «infrequent»."""
    name = 'B: one-hot (топ-K)'

    def __init__(self, max_categories: int = 16):
        self.max_categories = max_categories

    def fit(self, X: pd.DataFrame, y=None):
        self.cats_ = [c for c in CAT if c in X.columns]
        self.enc_ = OneHotEncoder(max_categories=self.max_categories, handle_unknown='infrequent_if_exist',
                                  sparse_output=False, dtype=np.float32).fit(X[self.cats_])
        self.names_ = list(self.enc_.get_feature_names_out(self.cats_))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        oh = pd.DataFrame(self.enc_.transform(X[self.cats_]), columns=self.names_, index=X.index)
        return pd.concat([X.drop(columns=self.cats_), oh], axis=1)


class TargetCoder:
    """Способ C. Целевое кодирование: уровень → сглаженная доля положительного класса. На обучающей выборке
    считается вне фолда (cross-fitting, cv=5), поэтому строка не «видит» собственную метку."""
    name = 'C: целевое (TargetEncoder)'

    def fit(self, X: pd.DataFrame, y=None):
        self.cats_ = [c for c in CAT if c in X.columns]
        self.enc_ = TargetEncoder(target_type='binary', smooth='auto', cv=5, random_state=0)
        self._train_enc = pd.DataFrame(self.enc_.fit_transform(X[self.cats_], y), columns=self.cats_, index=X.index)
        return self

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        self.fit(X, y)
        return pd.concat([X.drop(columns=self.cats_), self._train_enc], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        enc = pd.DataFrame(self.enc_.transform(X[self.cats_]), columns=self.cats_, index=X.index)
        return pd.concat([X.drop(columns=self.cats_), enc], axis=1)


CODERS = {'A': OrdinalCoder, 'B': OneHotCoder, 'C': TargetCoder}


def fit_transform_coder(coder, X: pd.DataFrame, y) -> pd.DataFrame:
    """fit на обучающих данных и преобразование их (для TargetCoder — вне фолда)."""
    if isinstance(coder, TargetCoder):
        return coder.fit_transform(X, y)
    return coder.fit(X, y).transform(X)


# ---------------------------------------------------------------------------- выбросы
OUTLIER_COLS = ['n_references', 'desc_length', 'n_version_ranges', 'n_affected_entries']


def zscore_flags(X: pd.DataFrame, cols=OUTLIER_COLS, thr: float = 3.0, log: bool = True,
                 ref: pd.DataFrame | None = None) -> pd.DataFrame:
    """Булевы флаги |z| > thr по каждому признаку. Признаки с тяжёлым хвостом берём на шкале log1p
    (z-оценка по сырым значениям размазана выбросами и почти ничего не отмечает). Среднее и σ — по ref (по умолчанию X)."""
    ref = X if ref is None else ref
    f = pd.DataFrame(index=X.index)
    for c in cols:
        a, b = (np.log1p(X[c]), np.log1p(ref[c])) if log else (X[c], ref[c])
        f[c] = ((a - b.mean()) / b.std()).abs() > thr
    return f


# ---------------------------------------------------------------------------- оценка качества заполнения
def masking_eval(X: pd.DataFrame, n: int = 60000, frac: float = 0.25, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Искусственно скрывает известные значения и сравнивает, насколько точно их восстанавливают M1 и M3.

    * Блок CVSS скрывается целиком у доли frac строк, где он известен (так же, как он пропадает в реальности).
    * cwe_id скрывается случайно (MCAR) у доли frac известных значений.
    * vendor не оценивается: tech_stack получен из вендора, поэтому скрытый вендор «подсказывался» бы стеком —
      оценка получилась бы завышенной (в реальных пропусках стек определён по описанию).
    M2 (уровень «MISSING» и медиана) восстановлением не является; для числового признака он совпадает с M1."""
    rng = np.random.default_rng(seed)
    S = X.sample(min(n, len(X)), random_state=seed).copy()
    obs = S.index[S['cvss_score'].notna()]
    hide = rng.choice(obs, int(frac * len(obs)), replace=False)
    truth = S.loc[hide, CVSS_BLOCK].copy()
    S.loc[hide, CVSS_BLOCK] = np.nan
    o = S.index[S['cwe_id'].notna()]
    hide_cwe = rng.choice(o, int(frac * len(o)), replace=False)
    truth_cwe = S.loc[hide_cwe, 'cwe_id'].copy()
    S.loc[hide_cwe, 'cwe_id'] = np.nan
    top_cwe = set(S['cwe_id'].value_counts().head(30).index)

    rows, imputed = [], {}
    for key in ('M1', 'M3'):
        imp = IMPUTERS[key]().fit(S)
        T = imp.transform(S)
        imputed[key] = T
        err = T.loc[hide, 'cvss_score'] - truth['cvss_score']
        r = {'метод': IMPUTERS[key].name, 'cvss_score MAE': err.abs().mean(), 'cvss_score RMSE': np.sqrt((err ** 2).mean()),
             'σ восстановленных / σ истинных': T.loc[hide, 'cvss_score'].std() / truth['cvss_score'].std()}
        for c in CVSS_CATS:
            r[f'{c}, accuracy'] = (T.loc[hide, c] == truth[c]).mean()
        r['cwe_id, accuracy'] = (T.loc[hide_cwe, 'cwe_id'] == truth_cwe).mean()
        # accuracy только там, где истинный CWE входит в топ-30 (остальное модель назвать не может)
        known = truth_cwe.isin(top_cwe)
        r['cwe_id (топ-30), accuracy'] = (T.loc[hide_cwe, 'cwe_id'][known] == truth_cwe[known]).mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index('метод'), {'truth': truth, 'hide': hide, 'imputed': imputed}


# ---------------------------------------------------------------------------- агрегирование однотипных признаков
CIA = ['conf_impact', 'integ_impact', 'avail_impact']


def aggregate_cia(X: pd.DataFrame) -> pd.DataFrame:
    """Агрегирование однотипных переменных (лекция): три метрики влияния (C, I, A) → одна сумма уровней NONE=0, LOW=1, HIGH=2."""
    lvl = {'NONE': 0, 'LOW': 1, 'HIGH': 2}
    out = X.copy()
    out['cia_sum'] = sum(X[c].map(lvl) for c in CIA)
    return out.drop(columns=CIA)


# ---------------------------------------------------------------------------- нормирование (лекция)
def make_scalers():
    from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler
    return {'стандартное (z-оценка)': StandardScaler(), 'в заданном диапазоне [0; 1] (min-max)': MinMaxScaler(),
            'для разреженных данных (max-abs)': MaxAbsScaler(), 'для данных с выбросами (медиана/IQR)': RobustScaler()}


# ---------------------------------------------------------------------------- метод Джеффриса–Матуситы (ДМ)
def class_stats(A: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> dict:
    """Параметры двух нормальных классов: средние и ковариационные матрицы (с малой регуляризацией)."""
    A1, A0 = A[y == 1], A[y == 0]
    eye = np.eye(A.shape[1])
    return dict(mu1=A1.mean(0), mu0=A0.mean(0), S1=np.cov(A1, rowvar=False) + ridge * eye,
                S0=np.cov(A0, rowvar=False) + ridge * eye, p1=float(y.mean()), p0=float(1 - y.mean()))


def jm_distance(st: dict, idx) -> tuple[float, float]:
    """Расстояние Бхаттачарья B и расстояние ДМ: JM = 2(1 − e^(−B)) для подпространства признаков idx (нормальное приближение)."""
    idx = np.atleast_1d(np.asarray(idx, dtype=int))
    m = st['mu1'][idx] - st['mu0'][idx]
    S1, S0 = st['S1'][np.ix_(idx, idx)], st['S0'][np.ix_(idx, idx)]
    S = (S1 + S0) / 2
    B = m @ np.linalg.solve(S, m) / 8 + 0.5 * (np.linalg.slogdet(S)[1] - 0.5 * (np.linalg.slogdet(S1)[1] + np.linalg.slogdet(S0)[1]))
    B = max(float(B), 0.0)
    return 2 * (1 - np.exp(-B)), B


def jm_truncated_search(st: dict, n_feat: int, target: float = 1.9, max_size: int | None = None, pair_pool: int = 30) -> list[dict]:
    """Усечённый перебор (лекция): на каждом шаге ищем информативный поднабор из 1–2 признаков, который даёт максимальный
    прирост критерия ДМ на один добавленный признак; добавляем его в набор y и пересчитываем критерий для всего набора.
    Пары перебираются среди pair_pool признаков с лучшим одиночным приростом (при сотнях признаков иначе слишком дорого).
    Остановка: JM ≥ target (обычно 1,9–2,0), достигнут max_size или исчерпаны признаки."""
    import itertools
    chosen: list[int] = []
    history = []
    cur = 0.0
    while len(chosen) < (max_size or n_feat):
        rest = [i for i in range(n_feat) if i not in chosen]
        single = {i: jm_distance(st, chosen + [i])[0] for i in rest}
        pool = sorted(rest, key=lambda i: -single[i])[:pair_pool]
        best = None
        for sub in itertools.chain(((i,) for i in rest), itertools.combinations(pool, 2)):
            val = jm_distance(st, chosen + list(sub))[0]
            score = (val - cur) / len(sub)
            if best is None or score > best[0]:
                best = (score, sub, val)
        _, sub, cur = best
        chosen += list(sub)
        history.append(dict(шаг=len(history) + 1, добавлено=list(sub), размер_набора=len(chosen), JM=cur))
        if cur >= target:
            break
    return history


def jm_exhaustive(st: dict, n_feat: int, k: int) -> tuple[tuple, float, int]:
    """Полный перебор всех сочетаний из n_feat по k (эталон для малых k)."""
    import itertools
    best, best_v, n = None, -1.0, 0
    for sub in itertools.combinations(range(n_feat), k):
        v = jm_distance(st, sub)[0]
        n += 1
        if v > best_v:
            best, best_v = sub, v
    return best, best_v, n


def jm_random_search(st: dict, n_feat: int, k: int, n_iter: int = 3000, seed: int = 0) -> tuple[tuple, float, np.ndarray]:
    """Выбор со случайным перебором: лучшее из n_iter случайных подмножеств размера k (и их распределение)."""
    rng = np.random.default_rng(seed)
    vals, subs = [], []
    for _ in range(n_iter):
        sub = tuple(sorted(rng.choice(n_feat, k, replace=False)))
        subs.append(sub); vals.append(jm_distance(st, sub)[0])
    vals = np.array(vals)
    i = int(vals.argmax())
    return subs[i], float(vals[i]), vals


def jm_genetic(st: dict, n_feat: int, k: int, pop: int = 40, gens: int = 40, seed: int = 0) -> tuple[tuple, float, list]:
    """Эволюционный выбор: особь — подмножество из k признаков; приспособленность — JM; отбор элиты, скрещивание (случайные k признаков
    из объединения родителей), мутация (замена одного признака)."""
    rng = np.random.default_rng(seed)
    population = [tuple(sorted(rng.choice(n_feat, k, replace=False))) for _ in range(pop)]
    trace = []
    for _ in range(gens):
        fit = np.array([jm_distance(st, s)[0] for s in population])
        order = np.argsort(-fit)
        trace.append(float(fit[order[0]]))
        elite = [population[i] for i in order[:pop // 4]]
        children = []
        while len(elite) + len(children) < pop:
            a, b = (elite[i] for i in rng.choice(len(elite), 2))
            child = list(rng.choice(sorted(set(a) | set(b)), k, replace=False))
            if rng.random() < 0.3:
                pool = [i for i in range(n_feat) if i not in child]
                child[rng.integers(k)] = int(rng.choice(pool))
            children.append(tuple(sorted(int(c) for c in child)))
        population = elite + children
    fit = np.array([jm_distance(st, s)[0] for s in population])
    i = int(fit.argmax())
    return population[i], float(fit[i]), trace


def jm_nonparametric_1d(x1: np.ndarray, x0: np.ndarray, n_mc: int = 4000, seed: int = 0, max_discrete: int = 30) -> float:
    """Непараметрическая оценка JM для одного признака без гипотезы о нормальности: JM = 2(1 − BC), BC = ∫√(p1·p0)dx.
    Дискретные признаки (≤ max_discrete значений): BC точно по частотам. Непрерывные: метод Монте-Карло с ядерными оценками плотностей;
    точки берутся из смеси классов m = (p1 + p0)/2, а подынтегральное выражение √(p1·p0)/m ограничено единицей по построению
    (√(p1·p0) ≤ m), поэтому оценка устойчива даже при тяжёлых хвостах."""
    from scipy.stats import gaussian_kde
    vals = np.unique(np.r_[x1, x0])
    if len(vals) <= max_discrete:
        p1 = np.array([(x1 == v).mean() for v in vals]); p0 = np.array([(x0 == v).mean() for v in vals])
        bc = np.sqrt(p1 * p0).sum()
    else:
        rng = np.random.default_rng(seed)
        k1, k0 = gaussian_kde(x1), gaussian_kde(x0)
        pts = np.r_[rng.choice(x1, n_mc // 2), rng.choice(x0, n_mc // 2)]
        d1, d0 = k1(pts), k0(pts)
        bc = np.mean(np.sqrt(d1 * d0) / np.maximum(0.5 * (d1 + d0), 1e-300))
    return float(2 * (1 - min(bc, 1.0)))


# ---------------------------------------------------------------------------- метод главных компонент «по лекции»
def pca_manual(Z: np.ndarray, n_scores: int | None = None, chunk: int = 50000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """МГК по шагам лекции: 1) центрирование и нормирование, 2) матрица ковариаций Σ, 3) характеристическое уравнение |Σ − λE| = 0
    (собственные числа λ1 ≥ … ≥ λp), собственные векторы (Σ − λE)l = 0, ‖l‖ = 1, 4) переход Y = X·L.
    Возвращает (λ, L, Y); Y содержит первые n_scores компонент (по умолчанию все). Расчёт блочный (экономит память на больших выборках)."""
    Z = np.asarray(Z)
    n, p = Z.shape
    mu = Z.mean(0, dtype=np.float64)
    ss = np.zeros(p)
    for i in range(0, n, chunk):
        ss += ((Z[i:i + chunk] - mu) ** 2).sum(0)
    sd = np.sqrt(ss / n)
    sd = np.where(sd > 0, sd, 1.0)
    S = np.zeros((p, p))
    for i in range(0, n, chunk):
        blk = (Z[i:i + chunk] - mu) / sd
        S += blk.T @ blk
    S /= (n - 1)
    lam, L = np.linalg.eigh(S)
    order = np.argsort(lam)[::-1]
    lam, L = lam[order], L[:, order]
    k = n_scores or p
    Y = np.vstack([((Z[i:i + chunk] - mu) / sd) @ L[:, :k] for i in range(0, n, chunk)]).astype(np.float32)
    return lam, L, Y


def geometry_preservation(Z_full: np.ndarray, Z_low: np.ndarray, n: int = 1500, seed: int = 0) -> float:
    """Требование «минимальное искажение геометрической структуры»: ранговая корреляция попарных расстояний
    в исходном и в сжатом пространстве на случайной выборке."""
    from scipy.spatial.distance import pdist
    from scipy.stats import spearmanr
    idx = np.random.default_rng(seed).choice(len(Z_full), min(n, len(Z_full)), replace=False)
    return float(spearmanr(pdist(Z_full[idx]), pdist(Z_low[idx]))[0])
