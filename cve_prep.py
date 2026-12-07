from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, TargetEncoder

TARGET = 'in_kev'

NUM = ['cvss_score', 'n_references', 'desc_length', 'title_len', 'n_version_ranges', 'n_affected_entries',
       'n_cwe', 'days_reserved_to_published', 'year']
BIN = ['has_patch_ref', 'has_exploit_ref', 'has_vendor_advisory']
CVSS_CATS = ['cvss_version', 'attack_vector', 'attack_complexity', 'privileges_required', 'user_interaction',
             'conf_impact', 'integ_impact', 'avail_impact']
OTHER_CATS = ['assigner', 'vendor', 'cwe_id', 'tech_stack']
CAT = CVSS_CATS + OTHER_CATS
CVSS_BLOCK = ['cvss_score'] + CVSS_CATS
FEATURES = NUM + BIN + CAT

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

EXCLUDED = {
    'cve_id': 'идентификатор: не несёт информации о свойствах уязвимости',
    'ssvc_exploitation': 'утечка цели: значение «active» ⇔ запись в KEV (CISA выставляет его по каталогу)',
    'severity': 'функция cvss_score (полностью дублирует числовую оценку)',
    'product': 'почти уникальный идентификатор (десятки тысяч значений)',
    'stack_source': 'артефакт эвристической разметки, а не свойство уязвимости',
    'cvss_source': 'происхождение оценки: использована только для маскирования оценок, поставленных не CNA',
    'date_published': 'заменена на year', 'date_reserved': 'заменена на days_reserved_to_published',
}


def make_frame(df: pd.DataFrame, cna_only: bool = True) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Признаки X, цель y и служебные поля meta.

    cna_only=True: оценки CVSS, добавленные не издателем CNA (в основном CISA-ADP), заменяются пропусками.
    Причина — утечка через происхождение: CISA добавляет оценки, в первую очередь, записям из KEV,
    поэтому сам факт наличия оценки «подсказывает» цель (см. раздел 1 ноутбука)."""
    d = df.copy()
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

    def _codes(self, X: pd.DataFrame) -> pd.DataFrame:
        Z = pd.DataFrame(index=X.index)
        for c in NUM + BIN:
            Z[c] = X[c].astype(float)
        for c in CAT:
            m = self.maps_[c]
            s = X[c].map(m)
            s = s.where(X[c].isna() | s.notna(), len(m))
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
                continue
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
        return self.fallback_.transform(out)


IMPUTERS = {'M1': GlobalImputer, 'M2': IndicatorImputer, 'M3': ModelImputer}


class OrdinalCoder:
    """Способ A. Порядковое кодирование: для CVSS-уровней — осмысленный порядок (ORDERS), для остальных —
    номера по убыванию частоты (порядок условный)."""
    name = 'A: порядковое'

    def fit(self, X: pd.DataFrame, y=None):
        self.maps_ = {}
        for c in CAT:
            base = [v for v in ORDERS.get(c, [])]
            rest = [v for v in X[c].value_counts().index if v not in base]
            order = (['MISSING'] if 'MISSING' in rest else []) + base + [v for v in rest if v != 'MISSING']
            if c not in ORDERS:
                order = list(X[c].value_counts().index)
            self.maps_[c] = {v: i for i, v in enumerate(order)}
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for c in CAT:
            out[c] = X[c].map(self.maps_[c]).fillna(-1).astype(float)
        return out


class OneHotCoder:
    """Способ B. One-Hot; редкие уровни (за пределами топ-K) объединяются в «infrequent»."""
    name = 'B: one-hot (топ-K)'

    def __init__(self, max_categories: int = 16):
        self.max_categories = max_categories

    def fit(self, X: pd.DataFrame, y=None):
        self.enc_ = OneHotEncoder(max_categories=self.max_categories, handle_unknown='infrequent_if_exist',
                                  sparse_output=False, dtype=np.float32).fit(X[CAT])
        self.names_ = list(self.enc_.get_feature_names_out(CAT))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        oh = pd.DataFrame(self.enc_.transform(X[CAT]), columns=self.names_, index=X.index)
        return pd.concat([X.drop(columns=CAT), oh], axis=1)


class TargetCoder:
    """Способ C. Целевое кодирование: уровень → сглаженная доля положительного класса. На обучающей выборке
    считается вне фолда (cross-fitting, cv=5), поэтому строка не «видит» собственную метку."""
    name = 'C: целевое (TargetEncoder)'

    def fit(self, X: pd.DataFrame, y=None):
        self.enc_ = TargetEncoder(target_type='binary', smooth='auto', cv=5, random_state=0)
        self._train_enc = pd.DataFrame(self.enc_.fit_transform(X[CAT], y), columns=CAT, index=X.index)
        return self

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        self.fit(X, y)
        return pd.concat([X.drop(columns=CAT), self._train_enc], axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        enc = pd.DataFrame(self.enc_.transform(X[CAT]), columns=CAT, index=X.index)
        return pd.concat([X.drop(columns=CAT), enc], axis=1)


CODERS = {'A': OrdinalCoder, 'B': OneHotCoder, 'C': TargetCoder}


def fit_transform_coder(coder, X: pd.DataFrame, y) -> pd.DataFrame:
    """fit на обучающих данных и преобразование их (для TargetCoder — вне фолда)."""
    if isinstance(coder, TargetCoder):
        return coder.fit_transform(X, y)
    return coder.fit(X, y).transform(X)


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
        known = truth_cwe.isin(top_cwe)
        r['cwe_id (топ-30), accuracy'] = (T.loc[hide_cwe, 'cwe_id'][known] == truth_cwe[known]).mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index('метод'), {'truth': truth, 'hide': hide, 'imputed': imputed}
