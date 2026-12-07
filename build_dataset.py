#!/usr/bin/env python3
"""Сборка датасета CVE: официальная выгрузка CVE List V5 (CVEProject/cvelistV5) + каталог CISA KEV.

Одна JSON-запись CVE -> одна строка таблицы. Берутся только записи со статусом PUBLISHED.

Пример:
    python build_dataset.py --zip data/cves.zip --kev data/known_exploited_vulnerabilities.csv --out cve_dataset.csv

Источники (см. README.md):
    * CVE List V5: https://github.com/CVEProject/cvelistV5/releases  (файл *_all_CVEs_at_midnight.zip.zip,
      внутри него cves.zip)
    * CISA KEV:    https://github.com/cisagov/kev-data/blob/develop/known_exploited_vulnerabilities.csv
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------------------
# 1. Технологический стек (tech_stack): эвристика в два уровня
# --------------------------------------------------------------------------------------
# Уровень A — «идентичность»: вендор, продукт, имя пакета, репозиторий, заголовок и короткое имя CNA.
#             Это надёжные поля, по ним решение принимается в первую очередь.
# Уровень B — «описание»: только если уровень A ничего не дал. Паттерны здесь намеренно уже,
#             потому что в свободном тексте слова вроде "database" или "cloud" встречаются повсюду.
# Все паттерны с границами слов (\b), чтобы "aws" не находилось в "flaws", а "edge" — в "knowledge".
# Порядок правил важен: побеждает первое совпадение; более специфичные стеки стоят выше общих.

_R = lambda p: re.compile(p, re.I)  # noqa: E731

# (стек, паттерн по идентичности, паттерн по описанию или None)
STACK_RULES = [
    ('Linux kernel',
     _R(r'\blinux kernel\b|^linux\s+linux$|^linux$|\blinux[-_ ]kernel\b'),
     _R(r'\bin the linux kernel\b|\blinux kernel\b')),
    ('Web browser',
     _R(r'\bchrome\b|\bchromium\b|\bfirefox\b|\bsafari\b|\bwebkit\b|\bmicrosoft edge\b|\bopera\b|\bbrave\b'
        r'|\bthunderbird\b|\bv8\b'),
     _R(r'\b(google chrome|chromium|mozilla firefox|firefox|safari|webkit)\b')),
    ('Windows/Microsoft',
     _R(r'\bmicrosoft\b|(?:^|\|\s*)windows\b|\.net framework|\bsharepoint\b|exchange server'),
     _R(r'\bmicrosoft (windows|office|exchange|sharepoint)\b|\bwindows (server|kernel|10|11|xp|vista|2000|nt)\b')),
    ('Java ecosystem',
     _R(r'\bjenkins\b|\bjava\b|\bspring\b|tomcat|struts|\bmaven\b|\bjdk\b|\bjvm\b|log4j|\bkeycloak\b'
        r'|\bjetty\b|\bquarkus\b|\bgradle\b|\bapache (camel|kafka|activemq|solr|flink|hadoop)\b'),
     _R(r'\bjava (se|ee|applet|runtime|virtual machine|web start|deserialization)\b|\bspring (boot|framework|security)\b'
        r'|\bapache tomcat\b|\bjenkins\b|\blog4j\b|\bkeycloak\b')),
    ('WordPress/CMS plugin',
     _R(r'\bwordpress\b|\bwoocommerce\b|\bdrupal\b|\bjoomla\b|\belementor\b|\btypo3\b|\bmagento\b'
        r'|\bprestashop\b|\bwp[-_]|\bwpbakery\b|\bwpforms\b|\bplugin\b|\btheme\b'),
     _R(r'\bwordpress\b|\bwoocommerce\b|\bwp[- ]admin\b|\bjoomla\b|\bdrupal\b')),
    ('Mobile (Android/iOS)',
     _R(r'\bandroid\b|\bios\b|\biphone\b|\bipados\b|\bwatchos\b|\bmobile app\b|\bharmonyos\b|\bemui\b'),
     _R(r'\bandroid\b|\biphone\b|\bipados\b|\bin ios\b|\bios app\b|\bmobile app\b')),
    ('PHP',
     _R(r'\bphp\b|\blaravel\b|\bsymfony\b|\bphpmyadmin\b|\bcodeigniter\b|\bcakephp\b|\byii\b|\bphpbb\b'),
     _R(r'\bphp\b|\blaravel\b|\bsymfony\b|\bcodeigniter\b')),
    ('Network device/IoT',
     _R(r'\brouter\b|\bfirmware\b|\bcamera\b|\biot\b|tp-link|d-link|netgear|\btenda\b|zyxel|\bcisco\b|fortinet'
        r'|ubiquiti|juniper|palo alto|\bmikrotik\b|\bdahua\b|\bhikvision\b|\bsonicwall\b|\bf5\b'
        r'|\bruijie\b|\bnetwork device\b'),
     _R(r'\brouter\b|\bfirmware\b|\bip camera\b|\biot device\b|\bwireless access point\b|\bnetwork device\b')),
    ('Database',
     _R(r'\bmysql\b|\bpostgres(ql)?\b|oracle database|\bmongodb\b|\bredis\b|\bsqlite\b|\bmariadb\b|\bmssql\b'
        r'|\bclickhouse\b|\bcassandra\b|\belasticsearch\b'),
     _R(r'\bmysql\b|\bpostgres(ql)?\b|\bmongodb\b|\bredis\b|\bsqlite\b|\bmariadb\b|\bmssql\b')),
    ('Cloud/Container',
     _R(r'\bdocker\b|\bkubernetes\b|\bk8s\b|\bopenshift\b|\baws\b|\bamazon web services\b|\bterraform\b'
        r'|\bhelm\b|\bcontainerd\b|\brunc\b|\bistio\b|\bazure\b'),
     _R(r'\bdocker\b|\bkubernetes\b|\bk8s\b|\bopenshift\b|\bterraform\b|\bcontainerd\b')),
    ('AI/ML',
     _R(r'\bllm\b|\blangchain\b|\bollama\b|machine learning|\bhuggingface\b|\bopenai\b|\bllama\b|\bmlflow\b'
        r'|\bgradio\b|\bcomfyui\b'),
     _R(r'\bllm\b|\blangchain\b|\bollama\b|machine learning|\bhugging ?face\b|\bprompt injection\b')),
    ('Python',
     _R(r'\bpython\b|\bdjango\b|\bflask\b|\bpypi\b|\bpip\b|\btensorflow\b|\bpytorch\b|\bfastapi\b|\bpandas\b'),
     _R(r'\bpython\b|\bdjango\b|\bflask\b|\bpypi\b|\bpytorch\b|\btensorflow\b')),
    ('JavaScript/Node.js',
     _R(r'node\.?js|\bnpm\b|\bjavascript\b|\breact\b|\bangular\b|\bexpress\b|\bvue\b|\belectron\b|\bnext\.js\b'
        r'|\bdeno\b|\bwebpack\b'),
     _R(r'\bnode\.?js\b|\bnpm (package|module)\b|\bjavascript library\b|\breact\b|\bexpress\.js\b|\belectron\b')),
    ('Go/Rust',
     _R(r'\bgolang\b|\bgo module\b|\brust\b|\bcargo\b|crates\.io'),
     _R(r'\bgolang\b|\bgo module\b|\brust crate\b|\brust\b')),
]

# Короткие имена CNA, однозначно указывающие на стек (определяется по полю assignerShortName).
ASSIGNER_STACK = {
    'wordfence': 'WordPress/CMS plugin',
    'wpscan': 'WordPress/CMS plugin',
    'patchstack': 'WordPress/CMS plugin',
    'linux': 'Linux kernel',
    'microsoft': 'Windows/Microsoft',
    'google_android': 'Mobile (Android/iOS)',
    'jenkins': 'Java ecosystem',
}


def classify_stack(vendor: str, product: str, package: str, repo: str, title: str, desc: str,
                   assigner: str) -> tuple[str, str]:
    """Возвращает (стек, источник решения): 'assigner' | 'vendor_product' | 'description' | 'none'."""
    ident = ' | '.join((vendor, product, package, repo, title))
    for name, id_re, _ in STACK_RULES:
        if id_re.search(ident):
            return name, 'vendor_product'
    a = (assigner or '').lower()
    if a in ASSIGNER_STACK:
        return ASSIGNER_STACK[a], 'assigner'
    head = desc[:300]
    for name, _, d_re in STACK_RULES:
        if d_re is not None and d_re.search(head):
            return name, 'description'
    return 'Other', 'none'


# --------------------------------------------------------------------------------------
# 2. Разбор одной записи CVE JSON 5.x
# --------------------------------------------------------------------------------------
LV = {'N': 'NONE', 'L': 'LOW', 'H': 'HIGH'}
AVM = {'N': 'NETWORK', 'A': 'ADJACENT', 'L': 'LOCAL', 'P': 'PHYSICAL'}
CVSS_KEYS = ('cvssV4_0', 'cvssV3_1', 'cvssV3_0')


def cvss_components(cv: dict | None) -> dict:
    """Метрики CVSS из явных полей, а при их отсутствии — из vectorString
    (часть CNA публикует только строку вектора)."""
    out = dict(av=None, ac=None, pr=None, ui=None, c=None, i=None, a=None)
    if not cv:
        return out
    p = {}
    for t in (cv.get('vectorString') or '').split('/')[1:]:
        if ':' in t:
            k, v = t.split(':', 1)
            p[k] = v
    ver = str(cv.get('version', ''))
    av = cv.get('attackVector') or AVM.get(p.get('AV'))
    out['av'] = 'ADJACENT' if av == 'ADJACENT_NETWORK' else av  # v3: ADJACENT_NETWORK, v4: ADJACENT
    out['ac'] = cv.get('attackComplexity') or LV.get(p.get('AC'))
    out['pr'] = cv.get('privilegesRequired') or LV.get(p.get('PR'))
    ui_map = {'N': 'NONE', 'R': 'REQUIRED'} if ver.startswith('3') else {'N': 'NONE', 'P': 'PASSIVE', 'A': 'ACTIVE'}
    out['ui'] = cv.get('userInteraction') or ui_map.get(p.get('UI'))
    out['c'] = cv.get('confidentialityImpact') or cv.get('vulnConfidentialityImpact') or LV.get(p.get('C') or p.get('VC'))
    out['i'] = cv.get('integrityImpact') or cv.get('vulnIntegrityImpact') or LV.get(p.get('I') or p.get('VI'))
    out['a'] = cv.get('availabilityImpact') or cv.get('vulnAvailabilityImpact') or LV.get(p.get('A') or p.get('VA'))
    return out


def severity_band(score) -> str | None:
    """Качественная шкала CVSS v3/v4 по числовой оценке."""
    if score is None:
        return None
    return 'NONE' if score == 0 else 'LOW' if score < 4 else 'MEDIUM' if score < 7 else 'HIGH' if score < 9 else 'CRITICAL'


def find_cvss(containers: list[dict]) -> tuple[dict | None, str | None]:
    """Первая найденная метрика CVSS: сначала блок CNA, затем ADP; внутри — v4.0, v3.1, v3.0.
    Возвращает (метрика, источник): 'cna' или 'adp:<короткое имя издателя ADP>' (например 'adp:CISA-ADP')."""
    for i, cont in enumerate(containers):
        for mt in cont.get('metrics', []) or []:
            for k in CVSS_KEYS:
                if k in mt:
                    if i == 0:
                        return mt[k], 'cna'
                    who = (cont.get('providerMetadata', {}) or {}).get('shortName') or 'unknown'
                    return mt[k], f'adp:{who}'
    return None, None


def parse_record(d: dict) -> dict | None:
    m = d.get('cveMetadata', {})
    if m.get('state') != 'PUBLISHED':
        return None
    conts = d.get('containers', {})
    c = conts.get('cna', {})
    adps = conts.get('adp', []) or []

    cv, cvss_source = find_cvss([c] + adps)
    vv = cvss_components(cv)

    aff = c.get('affected', []) or []
    a0 = aff[0] if aff else {}
    vendor = (a0.get('vendor') or '').strip()
    product = (a0.get('product') or '').strip()
    package = (a0.get('packageName') or '').strip()
    repo = (a0.get('repo') or '').strip()
    n_ranges = sum(len(a.get('versions', []) or []) for a in aff)

    cwe, n_cwe = None, 0
    for pt in c.get('problemTypes', []) or []:
        for ds in pt.get('descriptions', []) or []:
            if ds.get('cweId'):
                n_cwe += 1
                cwe = cwe or ds['cweId']

    desc = ''
    for ds in c.get('descriptions', []) or []:
        if (ds.get('lang') or '').startswith('en'):
            desc = ds.get('value', '') or ''
            break
    title = c.get('title', '') or ''

    refs = c.get('references', []) or []
    tags = {t for r in refs for t in r.get('tags', []) or []}

    # SSVC (CISA ADP): оценка эксплуатации none / poc / active
    ssvc = None
    for a in adps:
        for mt in a.get('metrics', []) or []:
            o = mt.get('other', {})
            if o.get('type') == 'ssvc':
                for opt in o.get('content', {}).get('options', []):
                    if 'Exploitation' in opt:
                        ssvc = opt['Exploitation']

    assigner = m.get('assignerShortName')
    stack, stack_source = classify_stack(vendor, product, package, repo, title, desc, assigner)

    ver = cv.get('version') if cv else None
    score = cv.get('baseScore') if cv else None
    return dict(
        cve_id=m.get('cveId'),
        date_reserved=m.get('dateReserved'), date_published=m.get('datePublished'),
        assigner=assigner,
        vendor=vendor, product=product,
        n_affected_entries=len(aff), n_version_ranges=n_ranges,
        cwe_id=cwe, n_cwe=n_cwe,
        cvss_version=ver, cvss_score=score, cvss_source=cvss_source,
        severity=(cv.get('baseSeverity') or severity_band(score)) if cv else None,
        attack_vector=vv['av'], attack_complexity=vv['ac'],
        privileges_required=vv['pr'], user_interaction=vv['ui'],
        conf_impact=vv['c'], integ_impact=vv['i'], avail_impact=vv['a'],
        n_references=len(refs),
        has_patch_ref=int('patch' in tags), has_exploit_ref=int('exploit' in tags),
        has_vendor_advisory=int('vendor-advisory' in tags),
        desc_length=len(desc), title_len=len(title),
        ssvc_exploitation=ssvc,
        tech_stack=stack, stack_source=stack_source,
        # служебные текстовые поля (для аудита классификатора; удаляются без --keep-text)
        _description=desc[:500], _package=package, _repo=repo, _title=title,
    )


# --------------------------------------------------------------------------------------
# 3. Параллельный обход архива
# --------------------------------------------------------------------------------------
_ZIP_PATH: str | None = None
_ZF: zipfile.ZipFile | None = None


def _init(path: str) -> None:
    global _ZIP_PATH, _ZF
    _ZIP_PATH, _ZF = path, zipfile.ZipFile(path)


def _worker(names: list[str]) -> list[dict]:
    out = []
    for n in names:
        try:
            rec = parse_record(json.loads(_ZF.read(n)))
        except (json.JSONDecodeError, KeyError, AttributeError, UnicodeDecodeError):
            continue  # битая/нестандартная запись пропускается
        if rec:
            out.append(rec)
    return out


def build(zip_path: Path, kev_path: Path, limit: int | None, workers: int) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        names = [n for n in z.namelist() if n.endswith('.json') and '/CVE-' in n]
    names.sort()
    if limit:
        names = names[:limit]
    chunks = [names[i:i + 2000] for i in range(0, len(names), 2000)]
    rows: list[dict] = []
    with Pool(workers, initializer=_init, initargs=(str(zip_path),)) as pool:
        for i, part in enumerate(pool.imap_unordered(_worker, chunks), 1):
            rows += part
            if i % 20 == 0 or i == len(chunks):
                print(f'  обработано чанков {i}/{len(chunks)}, записей: {len(rows):,}', flush=True)

    df = pd.DataFrame(rows)
    for col in ('date_published', 'date_reserved'):
        df[col] = pd.to_datetime(df[col], utc=True, errors='coerce').dt.tz_localize(None)
    df['year'] = df['date_published'].dt.year
    df['days_reserved_to_published'] = (df['date_published'] - df['date_reserved']).dt.days

    kev = pd.read_csv(kev_path)
    df['in_kev'] = df['cve_id'].isin(set(kev['cveID'])).astype(int)
    return df.sort_values('cve_id').reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', default='data/cves.zip', type=Path, help='cves.zip из релиза cvelistV5')
    ap.add_argument('--kev', default='data/known_exploited_vulnerabilities.csv', type=Path)
    ap.add_argument('--out', default='cve_dataset.csv', type=Path)
    ap.add_argument('--limit', type=int, default=None, help='обработать только первые N файлов (для отладки)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--keep-text', action='store_true',
                    help='оставить служебные текстовые столбцы (_description, _package, _repo, _title)')
    args = ap.parse_args()

    for p in (args.zip, args.kev):
        if not p.exists():
            sys.exit(f'Не найден файл: {p}. См. README.md, раздел «Получение данных».')

    print(f'Чтение {args.zip} ...')
    df = build(args.zip, args.kev, args.limit, args.workers)
    if not args.keep_text:
        df = df.drop(columns=[c for c in df.columns if c.startswith('_')])
    df.to_csv(args.out, index=False)
    print(f'Готово: {df.shape[0]:,} строк × {df.shape[1]} столбцов -> {args.out}')


if __name__ == '__main__':
    main()
