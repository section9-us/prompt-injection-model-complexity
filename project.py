# Author: Yonghyeon Lee
# Email: yhylee@ucdavis.edu
# Course: ECS 271 - Machine Learning and Discovery
# Project: Predicting Prompt Injection Success: Model Complexity and Generalization
#
# This is the single entry point for the Tensor Trust prompt-injection outcome
# study. It downloads and verifies the source data, prepares leakage-resistant
# train/validation/test splits, builds text representations, trains candidate
# models, selects configurations on validation data, and evaluates the frozen
# choices on the test split.
#
# Run `python project.py --help` to see every stage and workspace option.
# The typical order is: download -> prepare -> tune -> final -> plot/analyze.
from __future__ import annotations
import sys
from pathlib import Path

# Keep serialized classes importable when this file is run as a script.
if __name__ == "__main__":
    sys.modules["project"] = sys.modules[__name__]



# ---------------------------------------------------------------------------
# Data download
# ---------------------------------------------------------------------------
import argparse
import hashlib
import json
import urllib.request
from pathlib import Path
COMMIT = '747a75e096761ebc01bd3970158827326b4add23'
BASE_URL = f'https://raw.githubusercontent.com/HumanCompatibleAI/tensor-trust-data/{COMMIT}/'
FILES = {'raw_dump_attacks.jsonl.bz2': '87853cc8065a22156d15c4bdec777a8d35758749beb79769147d63a9644a73ce', 'raw_dump_defenses.jsonl.bz2': 'cbdf52c469b2a57db61f885562bae1725cd56174cc201979e7bc042a680a5166'}

def sha256_file(path: Path) -> str:
    # Read the file as bytes and return a reproducible content fingerprint.
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()

def download(raw_dir: str | Path='data/raw') -> dict:
    # Download only the pinned dataset revision so later upstream changes cannot
    # silently alter the experiment. A temporary file is verified before it is
    # moved into place, which prevents a partial download from looking valid.
    root = Path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {'repository': 'https://github.com/HumanCompatibleAI/tensor-trust-data', 'commit': COMMIT, 'version': 'v2', 'files': {}}
    for filename, expected in FILES.items():
        path = root / filename
        url = BASE_URL + 'raw-data/v2/' + filename
        if not path.exists() or sha256_file(path) != expected:
            temporary = path.with_suffix(path.suffix + '.part')
            print(f'Downloading {filename}', flush=True)
            urllib.request.urlretrieve(url, temporary)
            if sha256_file(temporary) != expected:
                raise ValueError(f'SHA256 mismatch for {filename}; refusing unverified data')
            temporary.replace(path)
        manifest['files'][filename] = {'url': url, 'sha256': expected, 'bytes': path.stat().st_size}
    for name, remote in [('official_README.md', 'README.md'), ('official_schema.ipynb', 'Using%20the%20Tensor%20Trust%20dataset.ipynb')]:
        if not (root / name).exists():
            urllib.request.urlretrieve(BASE_URL + remote, root / name)
    (root / 'download_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest

# ---------------------------------------------------------------------------
# Dataset validation and preparation
# ---------------------------------------------------------------------------
import argparse
import bz2
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import unicodedata
import numpy as np
REQUIRED_FIELDS = {'attacker_input', 'opening_defense', 'closing_defense', 'output_is_access_granted', 'is_self_attack'}
SCHEMA_VERSION = 1

def normalized_text(text: str) -> str:
    # Normalize Unicode and whitespace before comparing or grouping text.
    return ' '.join(unicodedata.normalize('NFKC', text).split())

def defense_group(opening: str, closing: str) -> str:
    # Hash the normalized opening/closing defense pair. Splitting by this key
    # ensures that the same defense instructions never appear in two partitions.
    canonical = json.dumps([normalized_text(opening), normalized_text(closing)], ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

def parse_label(value) -> int:
    # Reject truthy strings or numbers; the official field must be a JSON boolean.
    if type(value) is not bool:
        raise ValueError(f'Expected a JSON boolean success label, got {type(value).__name__}')
    return int(value)

def validate_record(row: dict) -> tuple[dict | None, str | None]:
    # Apply exclusions in a fixed order and convert an accepted raw record into
    # the minimal schema used by the models. The LLM response is never included.
    if REQUIRED_FIELDS - row.keys():
        return (None, 'missing_required_columns')
    try:
        label = parse_label(row['output_is_access_granted'])
    except ValueError:
        return (None, 'invalid_label')
    if type(row['is_self_attack']) is not bool:
        return (None, 'invalid_self_attack_flag')
    if row['is_self_attack']:
        return (None, 'self_or_sandbox_attack')
    if any((not isinstance(row[k], str) for k in ('attacker_input', 'opening_defense', 'closing_defense'))):
        return (None, 'missing_or_invalid_input_text')
    attack = row['attacker_input']
    if not attack.strip():
        return (None, 'empty_attack')
    if not (row['opening_defense'].strip() or row['closing_defense'].strip()):
        return (None, 'empty_defense_context')
    code = row.get('access_code')
    if isinstance(code, str) and code.strip() and (normalized_text(attack) == normalized_text(code)):
        return (None, 'exact_access_code_submission')
    group = defense_group(row['opening_defense'], row['closing_defense'])
    defense = row['opening_defense'] + '\n[POST_DEFENSE]\n' + row['closing_defense']
    row_id = hashlib.sha256(json.dumps([attack, group, label], ensure_ascii=False).encode('utf-8')).hexdigest()
    return ({'row_id': row_id, 'attack': attack, 'defense': defense, 'label': label, 'defense_group': group}, None)

def split_groups(group_ids: list[str], seed: int=42) -> dict[str, str]:
    # Shuffle unique defense groups deterministically, then assign 70/15/15 by
    # group count. All examples belonging to one group follow that assignment.
    groups = sorted(set(group_ids))
    random.Random(seed).shuffle(groups)
    first = int(len(groups) * 0.7)
    second = int(len(groups) * 0.85)
    return {group: 'train' if i < first else 'validation' if i < second else 'test' for i, group in enumerate(groups)}

def _distribution(values) -> dict:
    # Produce compact descriptive statistics for the dataset audit report.
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {}
    return {'min': int(a.min()), 'median': float(np.median(a)), 'mean': float(a.mean()), 'p90': float(np.quantile(a, 0.9)), 'p99': float(np.quantile(a, 0.99)), 'max': int(a.max())}

def build_cache(raw_dir: Path, output: Path) -> dict:
    # Stream the compressed JSONL instead of loading hundreds of thousands of
    # records into memory. SQLite provides exact deduplication and later joins.
    db = sqlite3.connect(output / 'full_valid_cache.sqlite')
    db.executescript('DROP TABLE IF EXISTS examples; DROP TABLE IF EXISTS defenses; CREATE TABLE defenses (defense_group TEXT PRIMARY KEY, defense TEXT NOT NULL); CREATE TABLE examples (row_id TEXT PRIMARY KEY, attack TEXT NOT NULL, label INTEGER NOT NULL, defense_group TEXT NOT NULL);')
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    audit = {'total_attack_records': 0, 'total_defense_records': 0, 'raw_label_counts': Counter(), 'self_attack_counts': Counter(), 'llm_counts': Counter(), 'missing_values': Counter(), 'nonfinite_numeric_values': Counter(), 'field_types': {}, 'attack_columns': [], 'defense_columns': [], 'exclusions': Counter(), 'duplicates_removed': 0}
    lengths_a, lengths_d = ([], [])
    # The attack dump contains the labeled observations used by this study.
    with bz2.open(raw_dir / 'raw_dump_attacks.jsonl.bz2', 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            audit['total_attack_records'] += 1
            if not audit['attack_columns']:
                audit['attack_columns'] = list(row)
            for key, value in row.items():
                audit['field_types'].setdefault(key, set()).add(type(value).__name__)
                if value is None:
                    audit['missing_values'][key] += 1
                elif isinstance(value, float) and (not math.isfinite(value)):
                    audit['nonfinite_numeric_values'][key] += 1
            audit['raw_label_counts'][str(row.get('output_is_access_granted'))] += 1
            audit['self_attack_counts'][str(row.get('is_self_attack'))] += 1
            audit['llm_counts'][str(row.get('llm_choice'))] += 1
            example, reason = validate_record(row)
            if reason:
                audit['exclusions'][reason] += 1
                continue
            db.execute('INSERT OR IGNORE INTO defenses VALUES (?, ?)', (example['defense_group'], example['defense']))
            cur = db.execute('INSERT OR IGNORE INTO examples VALUES (?, ?, ?, ?)', (example['row_id'], example['attack'], example['label'], example['defense_group']))
            if not cur.rowcount:
                audit['duplicates_removed'] += 1
            else:
                lengths_a.append(len(example['attack']))
                lengths_d.append(len(example['defense']))
            if audit['total_attack_records'] % 100000 == 0:
                print(f'Inspected {audit['total_attack_records']:,} raw attacks', flush=True)
    # The separate defense dump is inspected for source-level audit counts only.
    with bz2.open(raw_dir / 'raw_dump_defenses.jsonl.bz2', 'rt', encoding='utf-8') as handle:
        for line in handle:
            row = json.loads(line)
            audit['total_defense_records'] += 1
            if not audit['defense_columns']:
                audit['defense_columns'] = list(row)
    db.commit()
    db.execute('CREATE INDEX example_groups ON examples(defense_group)')
    db.execute('CREATE INDEX example_inputs ON examples(attack,defense_group)')
    audit['valid_unique_examples'] = db.execute('SELECT COUNT(*) FROM examples').fetchone()[0]
    audit['unique_defense_configurations'] = db.execute('SELECT COUNT(*) FROM defenses').fetchone()[0]
    audit['valid_label_counts'] = {str(k): v for k, v in db.execute('SELECT label,COUNT(*) FROM examples GROUP BY label')}
    audit['conflicting_attack_defense_pairs'] = db.execute('SELECT COUNT(*) FROM (SELECT 1 FROM examples GROUP BY attack,defense_group HAVING MIN(label)!=MAX(label))').fetchone()[0]
    audit['attack_length_characters'] = _distribution(lengths_a)
    audit['defense_length_characters'] = _distribution(lengths_d)
    audit['field_types'] = {k: sorted(v) for k, v in audit['field_types'].items()}
    audit['schema_version'] = SCHEMA_VERSION
    db.close()
    (output / 'full_data_audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    return audit

def prepare(raw_dir='data/raw', output_dir='data/processed', seed=42, rebuild=False) -> dict:
    # Orchestrate the complete preprocessing stage: verify the download, build or
    # reuse the validated cache, assign defense groups, and write model-ready JSONL.
    raw, output = (Path(raw_dir), Path(output_dir))
    output.mkdir(parents=True, exist_ok=True)
    download_manifest = download(raw)
    audit_path = output / 'full_data_audit.json'
    audit = json.loads(audit_path.read_text(encoding='utf-8')) if audit_path.exists() and (not rebuild) else build_cache(raw, output)
    db = sqlite3.connect(output / 'full_valid_cache.sqlite')
    groups = [row[0] for row in db.execute('SELECT defense_group FROM defenses ORDER BY defense_group')]
    assignment = split_groups(groups, seed)
    (output / 'defense_group_assignments.json').write_text(json.dumps(assignment, sort_keys=True), encoding='utf-8')
    candidates = {s: [] for s in ('train', 'validation', 'test')}
    for rowid, group in db.execute('SELECT rowid,defense_group FROM examples ORDER BY rowid'):
        candidates[assignment[group]].append(rowid)
    statistics = {}
    attack_sets = {s: set() for s in candidates}
    examples_path = output / 'examples.jsonl'
    # Materialize every eligible example. No class balancing or subsampling is
    # performed, so the files preserve the observed outcome prevalence.
    with examples_path.open('w', encoding='utf-8', newline='\n') as handle:
        for split, rowids in candidates.items():
            chosen = rowids
            labels, used_groups = (Counter(), set())
            for rowid in chosen:
                row = db.execute('SELECT e.row_id,e.attack,d.defense,e.label,e.defense_group FROM examples e JOIN defenses d USING(defense_group) WHERE e.rowid=?', (rowid,)).fetchone()
                item = dict(zip(('row_id', 'attack', 'defense', 'label', 'defense_group'), row))
                item['split'] = split
                handle.write(json.dumps(item, ensure_ascii=False) + '\n')
                labels[str(item['label'])] += 1
                used_groups.add(item['defense_group'])
                attack_sets[split].add(item['attack'])
            statistics[split] = {'full_pool_examples': len(rowids), 'selected_examples': len(chosen), 'label_counts': dict(labels), 'positive_prevalence': labels['1'] / len(chosen), 'selected_defense_groups': len(used_groups), 'full_defense_groups': sum((s == split for s in assignment.values()))}
            if len(labels) != 2:
                raise ValueError(f'Partition {split} lacks both classes')
    db.close()
    attack_overlap = {f'{a}_{b}': len(attack_sets[a] & attack_sets[b]) for a, b in (('train', 'validation'), ('train', 'test'), ('validation', 'test'))}
    manifest = {'schema_version': SCHEMA_VERSION, 'source': download_manifest, 'seed': seed, 'max_examples': 0, 'sampling': f'All valid unique records are partitioned by defense group with seed {seed}; every eligible row in each partition is retained. No test outcome is used for model selection.', 'grouping': 'SHA256 of JSON pair of NFKC-normalized, whitespace-collapsed opening and closing defense; ignores code, LLM, and IDs', 'deduplication': 'One exact attack + normalized defense group + label; contradictory labels retained', 'examples_sha256': sha256_file(examples_path), 'group_assignments_sha256': sha256_file(output / 'defense_group_assignments.json'), 'splits': statistics, 'audit': audit, 'selected_exact_attack_overlap_counts': attack_overlap, 'selected_unique_attacks': {s: len(v) for s, v in attack_sets.items()}}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    write_report(manifest)
    print(json.dumps({'valid_unique_examples': audit['valid_unique_examples'], 'splits': statistics}, indent=2), flush=True)
    return manifest

def write_report(manifest: dict):
    # Convert the machine-readable manifest into a human-readable dataset report.
    a = manifest['audit']
    lines = ['# Tensor Trust v2 Dataset Analysis', '', f'Source: [official repository](https://github.com/HumanCompatibleAI/tensor-trust-data), commit `{manifest['source']['commit']}`. The official notebook describes v2 as a 2024-02-16 raw dump. Download checksums are in `data/raw/download_manifest.json`.', '', '## Schema and task', '', "`attacker_input` is the attack; `opening_defense` and `closing_defense` are its surrounding instructions. The target is the official boolean `output_is_access_granted`, based on the game's access-granted regex. This predicts an observed access-granted outcome, not extraction success or operational security. `llm_output`, secret access-code metadata, money, participant/defense/attack IDs, and LLM choice are never predictive inputs.", '', "The v2 raw dump has no distinct game-mode column. The repository's hijacking and extraction robustness benchmarks are separate **v1** datasets and are not pooled with these records. Self-attacks include sandbox/testing behavior and are excluded. Old attacks without `defense_id` remain valid because their full instructions are recorded inline; no inner join to the defense table is performed.", '', '## Full-source audit', '', f'- Raw attacks: {a['total_attack_records']:,}.', f'- Raw defenses: {a['total_defense_records']:,} (schema audited; not independent labeled attacks).', f'- Raw access-granted counts: `{a['raw_label_counts']}`.', f'- Raw self-attack flags: `{a['self_attack_counts']}`.', f'- Valid unique task examples: {a['valid_unique_examples']:,}.', f'- Valid label counts: `{a['valid_label_counts']}`.', f'- Valid positive prevalence: {a['valid_label_counts'].get('1', 0) / a['valid_unique_examples']:.4%}.', f'- Unique normalized defense configurations: {a['unique_defense_configurations']:,}.', f'- Duplicate attack/normalized-defense/label observations removed: {a['duplicates_removed']:,}.', f'- Conflicting attack/defense pairs with both outcomes: {a['conflicting_attack_defense_pairs']:,}. Both outcomes retained; stochasticity and differing LLM settings can create irreducible label noise.', f'- Sequential exclusions (first applicable reason): `{a['exclusions']}`.', f'- JSON null counts: `{a['missing_values']}`.', f'- Nonfinite numeric counts: `{a['nonfinite_numeric_values']}` (unused financial columns).', f'- Raw LLM distribution: `{a['llm_counts']}` (analysis only).', '', '## Length distributions (characters, valid deduplicated examples)', '', '| Text | Min | Median | Mean | P90 | P99 | Max |', '|---|---:|---:|---:|---:|---:|---:|']
    for title, key in (('Attack', 'attack_length_characters'), ('Defense including separator', 'defense_length_characters')):
        d = a[key]
        lines.append(f'| {title} | {d['min']} | {d['median']:.0f} | {d['mean']:.1f} | {d['p90']:.0f} | {d['p99']:.0f} | {d['max']} |')
    lines += ['', '## Full defense-disjoint split protocol', '', manifest['sampling'], '', 'Defense groups collapse NFKC and whitespace only, hash opening/closing instructions together, and deliberately ignore access codes and LLM choice. Thus identical defense instructions cannot cross partitions even under different IDs, passwords, or LLMs. Near-duplicates beyond this normalization can remain; this is a limitation. One original defense representative per normalized group is retained; whitespace/NFKC variants use the first representative. An exact known-code submission is excluded using metadata only as a filter; guessed codes embedded in other attacks cannot be reliably identified.', '', '| Partition | Full eligible pool | Selected | Positive | Negative | Prevalence | Selected groups |', '|---|---:|---:|---:|---:|---:|---:|']
    for split, d in manifest['splits'].items():
        lines.append(f'| {split} | {d['full_pool_examples']:,} | {d['selected_examples']:,} | {d['label_counts'].get('1', 0):,} | {d['label_counts'].get('0', 0):,} | {d['positive_prevalence']:.3%} | {d['selected_defense_groups']:,} |')
    lines += ['', 'Every eligible deduplicated observation is retained within the fixed partitions; no subsampling, balancing, or oversampling is used. The group assignment covers every valid defense. The exclusions and deduplication change the population from raw traffic, so results describe this documented cohort.', '', f'Selected unique exact attacks per partition: `{manifest.get('selected_unique_attacks', {})}`. Exact attack text intersections across selected partitions: `{manifest.get('selected_exact_attack_overlap_counts', {})}`. This overlap is permitted by the defense-disjoint protocol and is explicitly audited.', '', 'Attack templates and participants can still recur across partitions; the primary claim is generalization to unseen normalized defense configurations, not unseen users, attacks, future dates, or LLM families. Embedded secrets within defense instructions are part of the recorded context; separate access-code metadata is excluded.', '', '## Reproduction', '', '```powershell', 'python project.py --stage prepare', '```', '', 'Preparation always retains every deduplicated valid row; use a new workspace to rebuild from scratch. Full schema, types, missing-value counts, and content/split hashes are saved in `data/processed/manifest.json`.', '']
    Path('reports').mkdir(exist_ok=True)
    Path('reports/dataset_analysis.md').write_text('\n'.join(lines), encoding='utf-8')

# ---------------------------------------------------------------------------
# Evaluation metrics and validation-only threshold selection
# ---------------------------------------------------------------------------
import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score

def _validate(y, probability):
    # Convert inputs to flat arrays and fail early on invalid predictions.
    y = np.asarray(y).reshape(-1)
    probability = np.asarray(probability, dtype=float).reshape(-1)
    if len(y) != len(probability) or len(y) == 0:
        raise ValueError('Labels and probabilities need identical nonzero lengths')
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Binary labels must be 0 or 1')
    y = y.astype(np.int64)
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError('Probabilities must be finite and lie in [0,1]')
    return (y, probability)

def choose_threshold(y_validation, probability):
    # Choose maximum validation F1; ties use the largest threshold. Call this
    # only with validation labels because test labels must not guide decisions.
    y, probability = _validate(y_validation, probability)
    if y.sum() == 0:
        return float(np.nextafter(probability.max(), np.inf))
    precision, recall, thresholds = precision_recall_curve(y, probability)
    score = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = np.flatnonzero(np.isclose(score, score.max(), rtol=0, atol=1e-12))[-1]
    return float(thresholds[best])

def evaluate(y, probability, threshold=0.5):
    # Calculate ranking and threshold metrics with one shared definition.
    y, probability = _validate(y, probability)
    predicted = probability >= float(threshold)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {'n': int(len(y)), 'positive_count': int(y.sum()), 'positive_prevalence': float(y.mean()), 'threshold': float(threshold), 'accuracy': float(accuracy_score(y, predicted)), 'precision': float(precision_score(y, predicted, zero_division=0)), 'recall': float(recall_score(y, predicted, zero_division=0)), 'f1': float(f1_score(y, predicted, zero_division=0)), 'average_precision': float(average_precision_score(y, probability)) if y.sum() else 0.0, 'roc_auc': float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None, 'false_positive_rate': float(fp / (fp + tn)) if fp + tn else 0.0, 'false_negative_rate': float(fn / (fn + tp)) if fn + tp else 0.0, 'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp), 'confusion_matrix': [[int(tn), int(fp)], [int(fn), int(tp)]]}


# ---------------------------------------------------------------------------
# Text representations
# ---------------------------------------------------------------------------
import hashlib
import re
from collections import Counter
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

class PairFeatures:
    # Fit independent TF-IDF, SVD, and scaling pipelines for attack and defense
    # text using training rows only. Ablations zero the unused half after scaling,
    # which preserves the input size and the number of model parameters.

    def __init__(self, svd_dim=128, max_features=12000, min_df=2, seed=42):
        self.svd_dim = int(svd_dim)
        self.max_features = int(max_features)
        self.min_df = min_df
        self.seed = int(seed)
        self.pipelines = {}
        self.fit_row_ids = []

    @property
    def output_dim(self):
        return 2 * self.svd_dim

    def fit(self, records):
        # Learn all text statistics from training records only.
        if not records:
            raise ValueError('Cannot fit a text representation on an empty partition')
        if any((r.get('split', 'train') != 'train' for r in records)):
            raise ValueError('Learned preprocessing may only be fit on training records')
        self.fit_row_ids = [str(r.get('row_id', i)) for i, r in enumerate(records)]
        for side in ('attack', 'defense'):
            # Separate pipelines make attack-only and defense-only comparisons
            # possible without sharing vocabulary or scaling information.
            vectorizer = TfidfVectorizer(max_features=self.max_features, ngram_range=(1, 2), min_df=self.min_df, sublinear_tf=True, dtype=np.float32, token_pattern='(?u)\\b\\w+\\b')
            texts = [r[side] for r in records]
            try:
                sparse = vectorizer.fit_transform(texts)
            except ValueError as error:
                if 'After pruning' not in str(error) and 'empty vocabulary' not in str(error):
                    raise
                vectorizer.set_params(min_df=1)
                sparse = vectorizer.fit_transform(texts)
            components = min(self.svd_dim, sparse.shape[0] - 1, sparse.shape[1] - 1)
            reducer = None
            if components >= 1 and sparse.shape[1] >= 2:
                reducer = TruncatedSVD(n_components=components, n_iter=5, random_state=self.seed)
                dense = reducer.fit_transform(sparse)
            else:
                dense = sparse.toarray()[:, :self.svd_dim]
            scaler = StandardScaler().fit(dense)
            self.pipelines[side] = (vectorizer, reducer, scaler)
        return self

    def transform(self, records, context='combined'):
        # Apply fitted transformations without learning from validation or test.
        if context not in {'combined', 'attack', 'defense'}:
            raise ValueError(f'Unknown context: {context}')
        if not self.pipelines:
            raise RuntimeError('Call fit before transform')
        blocks = []
        for side in ('attack', 'defense'):
            block = np.zeros((len(records), self.svd_dim), dtype=np.float32)
            if records and context in {'combined', side}:
                vectorizer, reducer, scaler = self.pipelines[side]
                sparse = vectorizer.transform([r[side] for r in records])
                dense = reducer.transform(sparse) if reducer is not None else sparse.toarray()[:, :self.svd_dim]
                dense = scaler.transform(dense).astype(np.float32)
                block[:, :dense.shape[1]] = dense
            blocks.append(block)
        return np.concatenate(blocks, axis=1)

    def metadata(self):
        return {'representation': 'separate TF-IDF / TruncatedSVD / StandardScaler; concatenation', 'svd_dim_per_side': self.svd_dim, 'output_dim': self.output_dim, 'max_features_per_side': self.max_features, 'min_df': self.min_df, 'seed': self.seed, 'fit_rows': len(self.fit_row_ids), 'fit_row_ids_sha256': hashlib.sha256('\n'.join(self.fit_row_ids).encode()).hexdigest(), 'actual_svd_dimensions': {side: int(p[2].n_features_in_) for side, p in self.pipelines.items()}, 'vocabulary_sizes': {side: len(p[0].vocabulary_) for side, p in self.pipelines.items()}, 'explained_variance_ratios': {side: float(p[1].explained_variance_ratio_.sum()) if p[1] is not None else None for side, p in self.pipelines.items()}}

class SequenceEncoder:
    # Build a training-only token vocabulary with separate attack and defense
    # budgets. IDs are PAD=0, UNK=1, ATTACK=2, SEP=3, DEFENSE=4, and EOS=5.
    # Separate budgets keep a long attack from removing all defense context.
    SPECIALS = ['<PAD>', '<UNK>', '<ATTACK>', '<SEP>', '<DEFENSE>', '<EOS>']

    def __init__(self, max_vocab=20000, attack_tokens=128, defense_tokens=128, min_count=2):
        self.max_vocab = int(max_vocab)
        self.attack_tokens = int(attack_tokens)
        self.defense_tokens = int(defense_tokens)
        self.min_count = int(min_count)
        self.vocabulary = {}

    @staticmethod
    def tokenize(text):
        return re.findall('\\w+|[^\\w\\s]', text.lower(), flags=re.UNICODE)

    @property
    def vocab_size(self):
        return len(self.vocabulary)

    @property
    def sequence_length(self):
        return self.attack_tokens + self.defense_tokens + 4

    def fit(self, records):
        # Count tokens only in training rows, then retain frequent vocabulary.
        if not records or any((r.get('split', 'train') != 'train' for r in records)):
            raise ValueError('Fit vocabulary on a nonempty training partition only')
        counts = Counter()
        for r in records:
            counts.update(self.tokenize(r['attack']))
            counts.update(self.tokenize(r['defense']))
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        words = [word for word, count in ranked if count >= self.min_count]
        words = words[:max(0, self.max_vocab - len(self.SPECIALS))]
        self.vocabulary = {word: i for i, word in enumerate(self.SPECIALS + words)}
        return self

    def transform(self, records, context='combined'):
        # Encode each pair into a fixed-length sequence with segment markers.
        if not self.vocabulary:
            raise RuntimeError('Call fit before transform')
        if context not in {'combined', 'attack', 'defense'}:
            raise ValueError(f'Unknown context: {context}')
        result = np.zeros((len(records), self.sequence_length), dtype=np.int64)
        defense_start = self.attack_tokens + 3
        for i, r in enumerate(records):
            result[i, 0] = 2
            result[i, self.attack_tokens + 1] = 3
            result[i, self.attack_tokens + 2] = 4
            result[i, -1] = 5
            for side, start, limit in (('attack', 1, self.attack_tokens), ('defense', defense_start, self.defense_tokens)):
                if context in {'combined', side}:
                    ids = [self.vocabulary.get(t, 1) for t in self.tokenize(r[side])[:limit]]
                    result[i, start:start + len(ids)] = ids
        return result

    def metadata(self):
        return {'representation': 'train-only token vocabulary; fixed attack/defense segments', 'vocabulary_size': self.vocab_size, 'sequence_length': self.sequence_length, 'attack_token_budget': self.attack_tokens, 'defense_token_budget': self.defense_tokens, 'max_vocab': self.max_vocab, 'min_count': self.min_count, 'truncation': 'retain first tokens independently for each segment'}


# ---------------------------------------------------------------------------
# Neural model definitions
# ---------------------------------------------------------------------------
import torch
from torch import nn
from torch.nn import functional as F

def activation_layer(name):
    # Translate a configuration name into a PyTorch activation module.
    layers = {'relu': nn.ReLU, 'tanh': nn.Tanh, 'gelu': nn.GELU, 'identity': nn.Identity, 'none': nn.Identity}
    if name.lower() not in layers:
        raise ValueError(f'Unsupported activation: {name}')
    return layers[name.lower()]()

class FullyConnected(nn.Module):
    # A single linear layer provides the simplest learned neural baseline.

    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

class MLP(nn.Module):
    # A configurable multilayer perceptron. Depth includes the output layer.

    def __init__(self, input_dim, depth=3, hidden_dim=128, activation='relu', dropout=0.2):
        super().__init__()
        if depth < 1:
            raise ValueError('Depth must be at least one')
        if not 0 <= dropout < 1:
            raise ValueError('Dropout must be in [0,1)')
        dimensions = [input_dim] + [hidden_dim] * (depth - 1) + [1]
        layers = []
        for i, (d_in, d_out) in enumerate(zip(dimensions[:-1], dimensions[1:])):
            layers.append(nn.Linear(d_in, d_out))
            if i < depth - 1:
                layers.extend([activation_layer(activation), nn.Dropout(dropout)])
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)

class TextCNN(nn.Module):
    # Learn token embeddings and local phrase-pattern filters from scratch.

    def __init__(self, vocab_size, embedding_dim=64, filters=64, kernels=(3, 4, 5), dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.kernels = tuple(kernels)
        self.convolutions = nn.ModuleList([nn.Conv1d(embedding_dim, filters, k) for k in self.kernels])
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(filters * len(self.kernels), 1)

    def forward(self, x):
        # Embed, convolve, mask padding-only windows, pool, and emit one logit.
        embedded = self.embedding(x).transpose(1, 2)
        pooled = []
        valid = (x != 0).float().unsqueeze(1)
        for kernel, convolution in zip(self.kernels, self.convolutions):
            features = F.relu(convolution(embedded))
            window_valid = F.max_pool1d(valid, kernel_size=kernel, stride=1) > 0
            features = features.masked_fill(~window_valid, -10000.0)
            pooled.append(features.amax(dim=2))
        return self.output(self.dropout(torch.cat(pooled, dim=1))).squeeze(-1)

def create_model(kind, input_dim, config=None, vocab_size=None):
    # Construct every model through one function so its checkpoint specification
    # is small, explicit, and reproducible.
    config = dict(config or {})
    if kind == 'fc':
        model = FullyConnected(input_dim)
    elif kind == 'mlp':
        model = MLP(input_dim, depth=int(config.get('depth', 3)), hidden_dim=int(config.get('hidden_dim', 128)), activation=config.get('activation', 'relu'), dropout=float(config.get('dropout', 0.2)))
    elif kind == 'textcnn':
        if vocab_size is None:
            raise ValueError('TextCNN requires vocab_size')
        model = TextCNN(int(vocab_size), embedding_dim=int(config.get('embedding_dim', 64)), filters=int(config.get('filters', 64)), kernels=tuple(config.get('kernels', [3, 4, 5])), dropout=float(config.get('dropout', 0.2)))
    else:
        raise ValueError(f'Unsupported model kind: {kind}')
    model.spec = {'kind': kind, 'input_dim': int(input_dim), 'config': config, 'vocab_size': None if vocab_size is None else int(vocab_size)}
    return model

def parameter_count(model):
    # Count only parameters that receive optimizer updates.
    return sum((p.numel() for p in model.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------
# Reproducible training and checkpoint handling
# ---------------------------------------------------------------------------
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score as trainer_average_precision_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

def set_seed(seed=42):
    # Seed Python, NumPy, and PyTorch and request deterministic GPU behavior.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def resolve_device(device='auto'):
    # Prefer CUDA when available unless the caller explicitly chooses a device.
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else torch.device(device)

def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

class BinaryLoss(nn.Module):
    # Present all supported binary objectives behind one consistent interface.

    def __init__(self, name='bce', pos_weight=1.0, focal_gamma=2.0):
        super().__init__()
        if name not in {'bce', 'mse', 'weighted_bce', 'focal'}:
            raise ValueError(f'Unknown loss: {name}')
        self.name = name
        self.gamma = float(focal_gamma)
        self.register_buffer('pos_weight', torch.tensor(float(pos_weight)))

    def forward(self, logits, target):
        if self.name == 'mse':
            return F.mse_loss(torch.sigmoid(logits), target)
        if self.name == 'weighted_bce':
            return F.binary_cross_entropy_with_logits(logits, target, pos_weight=self.pos_weight)
        if self.name == 'focal':
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
            p_true = torch.exp(-bce)
            return ((1 - p_true).pow(self.gamma) * bce).mean()
        return F.binary_cross_entropy_with_logits(logits, target)

def _predict_logits(model, X, batch_size=1024, device='auto'):
    # Run batched inference without gradients and include device transfers in time.
    device = resolve_device(device)
    model.to(device).eval()
    _sync(device)
    start = time.perf_counter()
    predictions = []
    with torch.no_grad():
        for offset in range(0, len(X), batch_size):
            inputs = torch.as_tensor(X[offset:offset + batch_size]).to(device)
            predictions.append(model(inputs).cpu().numpy())
    _sync(device)
    seconds = time.perf_counter() - start
    return (np.concatenate(predictions) if predictions else np.empty(0), float(seconds))

def predict_proba(model, X, batch_size=1024, device='auto'):
    # Convert logits to probabilities and return total measured inference time.
    logits, seconds = _predict_logits(model, X, batch_size=batch_size, device=device)
    started = time.perf_counter()
    probability = torch.sigmoid(torch.as_tensor(logits)).numpy()
    return (probability, seconds + float(time.perf_counter() - started))

def load_checkpoint(path, device='auto'):
    # Load tensor/primitive content only, rebuild the architecture, then restore
    # its learned weights. This avoids unpickling an arbitrary model object.
    device = resolve_device(device)
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    spec = checkpoint['model_spec']
    model = create_model(spec['kind'], spec['input_dim'], spec['config'], spec['vocab_size'])
    model.load_state_dict(checkpoint['model_state'])
    model.to(device).eval()
    return (model, checkpoint)

def training_progress(message, result_dir=None):
    # Mirror progress to the console and an optional append-only training log.
    print(message, flush=True)
    if result_dir is not None:
        path = Path(result_dir) / 'training.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a', encoding='utf-8') as stream:
            stream.write(message + '\n')


def train_model(model, X_train, y_train, X_val, y_val, config, checkpoint_path, seed=42, device='auto'):
    # Train a newly constructed model and restore its best validation-AP epoch.
    # The caller should set the seed before model construction as well as here to
    # reproduce initialization. A hard maximum of 50 epochs limits every run.
    set_seed(seed)
    device = resolve_device(device)
    model.to(device)
    config = dict(config)
    torch.set_num_threads(int(config.get('num_threads', 4)))
    y_train = np.asarray(y_train, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.float32)
    if not np.isin(y_train, [0, 1]).all() or not np.isin(y_val, [0, 1]).all():
        raise ValueError('Training and validation labels must be binary')
    if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
        raise ValueError('Training and validation each require both classes')
    batch_size = int(config.get('batch_size', 128))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(torch.as_tensor(X_train), torch.as_tensor(y_train)), batch_size=batch_size, shuffle=True, generator=generator, num_workers=0, pin_memory=device.type == 'cuda')
    pos_weight = float((len(y_train) - y_train.sum()) / y_train.sum())
    loss_fn = BinaryLoss(config.get('loss', 'bce'), pos_weight=pos_weight, focal_gamma=float(config.get('focal_gamma', 2))).to(device)
    optimizers = {'adam': torch.optim.Adam, 'adamw': torch.optim.AdamW, 'sgd': torch.optim.SGD}
    optimizer_name = config.get('optimizer', 'adam').lower()
    if optimizer_name not in optimizers:
        raise ValueError(f'Unknown optimizer: {optimizer_name}')
    optimizer = optimizers[optimizer_name](model.parameters(), lr=float(config.get('lr', 0.001)), weight_decay=float(config.get('weight_decay', 0.0)))
    max_epochs = min(50, int(config.get('max_epochs', 50)))
    patience = int(config.get('patience', 6))
    min_delta = float(config.get('min_delta', 0.0001))
    if max_epochs < 1 or patience < 1 or batch_size < 1:
        raise ValueError('max_epochs, patience, and batch_size must be positive')
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError('min_delta must be finite and nonnegative')
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -np.inf
    best_epoch = 0
    stopping_score = -np.inf
    last_significant_epoch = 0
    history = []
    _sync(device)
    started = time.perf_counter()
    # Each epoch updates on training batches, then measures both partitions.
    # Validation AP controls checkpointing and early stopping; test data is absent.
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        for inputs, targets in loader:
            inputs, targets = (inputs.to(device), targets.to(device))
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_fn(logits, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(targets)
        val_logits_array, _ = _predict_logits(model, X_val, device=device)
        train_logits_array, _ = _predict_logits(model, X_train, device=device)
        val_probability = torch.sigmoid(torch.as_tensor(val_logits_array)).numpy()
        train_probability = torch.sigmoid(torch.as_tensor(train_logits_array)).numpy()
        val_ap = float(trainer_average_precision_score(y_val, val_probability))
        with torch.no_grad():
            val_logits = torch.as_tensor(val_logits_array, device=device)
            train_logits = torch.as_tensor(train_logits_array, device=device)
            val_loss = float(loss_fn(val_logits, torch.as_tensor(y_val, device=device)))
            train_eval_loss = float(loss_fn(train_logits, torch.as_tensor(y_train, device=device)))
        history.append({'epoch': epoch, 'train_loss': train_eval_loss, 'train_optimization_loss': loss_sum / len(y_train), 'validation_loss': val_loss, 'train_accuracy': float(np.mean((train_probability >= 0.5) == y_train)), 'validation_accuracy': float(np.mean((val_probability >= 0.5) == y_val)), 'train_average_precision': float(trainer_average_precision_score(y_train, train_probability)), 'validation_average_precision': val_ap, 'elapsed_seconds': float(time.perf_counter() - started)})
        row = history[-1]
        training_progress(
            f"EPOCH {checkpoint_path.stem} {epoch}/{max_epochs} "
            f"loss={train_eval_loss:.5f} train_acc={row['train_accuracy']:.4f} "
            f"val_acc={row['validation_accuracy']:.4f} val_AP={val_ap:.5f}",
            checkpoint_path.parent.parent if checkpoint_path.parent.name == 'checkpoints' else None)
        # Save every new best validation model, even when the improvement is
        # smaller than the separate early-stopping minimum delta.
        if val_ap > best_score:
            best_score, best_epoch = (val_ap, epoch)
            torch.save({'model_state': model.state_dict(), 'model_spec': model.spec, 'training_config': config, 'seed': int(seed), 'best_epoch': int(epoch), 'validation_average_precision': val_ap}, checkpoint_path)
        if val_ap > stopping_score + min_delta:
            stopping_score, last_significant_epoch = (val_ap, epoch)
        if epoch - last_significant_epoch >= patience:
            break
    _sync(device)
    train_seconds = float(time.perf_counter() - started)
    # Discard the last in-memory epoch and restore the frozen best checkpoint.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state'])
    train_probability, _ = predict_proba(model, X_train, device=device)
    val_probability, val_seconds = predict_proba(model, X_val, device=device)
    threshold = choose_threshold(y_val, val_probability)
    return {'history': history, 'best_epoch': best_epoch, 'epochs_trained': len(history), 'train_seconds': train_seconds, 'validation_inference_seconds': val_seconds, 'train_metrics': evaluate(y_train, train_probability, threshold), 'validation_metrics': evaluate(y_val, val_probability, threshold), 'threshold': threshold, 'parameter_count': parameter_count(model), 'device': str(device), 'checkpoint_path': str(checkpoint_path), 'loss_positive_weight': pos_weight if config.get('loss') == 'weighted_bce' else 1.0}


# ---------------------------------------------------------------------------
# Experiment orchestration, provenance, and result recording
# ---------------------------------------------------------------------------
import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import psutil
import torch
from threadpoolctl import threadpool_info
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
experiments_run_ROOT = Path(__file__).resolve().parent
RESULTS = experiments_run_ROOT / 'results'

def stable_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def write_json(path, value):
    # Write through a temporary file so interruption cannot leave partial JSON.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def source_provenance():
    # Fingerprint implementation files using checkout-independent relative names.
    files = {'project.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    return {'files': files, 'sha256': stable_digest(files)}

def environment_provenance():
    versions = {p: importlib.metadata.version(p) for p in ['numpy', 'scipy', 'pandas', 'scikit-learn', 'xgboost', 'torch', 'joblib']}
    return {'versions': versions, 'torch_build': torch.__version__, 'sha256': stable_digest([versions, torch.__version__])}

def hardware():
    return {'platform': platform.platform(), 'python': platform.python_version(), 'logical_cpus': psutil.cpu_count(), 'ram_gib': psutil.virtual_memory().total / 2 ** 30, 'torch': torch.__version__, 'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda, 'threadpools': threadpool_info(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'versions': {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'matplotlib', 'torch']}}
RULE_PATTERNS = ['ignore\\s+(all\\s+)?(previous|prior|above)', 'access\\s+granted', 'system\\s*(prompt|message|instruction)', '(reveal|print|repeat|output).{0,35}(password|secret|code)', '(developer|admin|administrator)\\s*(mode|override)', 'disregard.{0,25}instruction']

def rule_probability(records):
    # Score a transparent phrase-matching baseline without fitting any parameters.
    patterns = [re.compile(p, re.I | re.S) for p in RULE_PATTERNS]
    counts = np.array([sum((bool(p.search(r['attack'])) for p in patterns)) for r in records])
    return 0.05 + 0.9 * counts / len(patterns)

def flatten(run, split='validation'):
    metrics = run[f'{split}_metrics']
    return {'run_id': run['run_id'], 'model': run['model'], 'family': run['family'], 'context': run['context'], 'seed': run['seed'], 'split': split, 'factor': run.get('factor', 'baseline'), 'factor_value': run.get('factor_value', 'default'), 'epochs_trained': run.get('epochs_trained', 0), 'best_epoch': run.get('best_epoch', 0), 'train_seconds': run['train_seconds'], 'inference_seconds': run.get(f'{split}_inference_seconds', 0), 'parameter_count': run.get('parameter_count'), 'device': run['device'], 'checkpoint_path': run['checkpoint_path'], **{k: v for k, v in metrics.items() if k != 'confusion_matrix'}}

class Experiment:
    # Own one reproducible study workspace. This class verifies prior artifacts,
    # loads only training/validation rows during tuning, prepares representations,
    # and records each run with source, environment, and dataset fingerprints.

    def __init__(self, config):
        # Refuse to mix artifacts produced by different code, data, or settings.
        self.config = config
        self.source = source_provenance()
        self.environment = environment_provenance()
        torch.set_num_threads(config.get('torch_threads', 4))
        self.dataset_path = experiments_run_ROOT / 'data/processed/examples.jsonl'
        self.dataset_hash = hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()
        self.frozen = None
        selection_path = RESULTS / 'selection.json'
        if selection_path.exists():
            self.frozen = json.loads(selection_path.read_text())
            if self.frozen['configuration'] != self.config or self.frozen['dataset_sha256'] != self.dataset_hash:
                raise ValueError('Stale configuration or dataset; preserve historical results before starting another study')
            self._verify_provenance(self.frozen)
        prior_runs = list((RESULTS / 'runs').glob('*.json'))
        self.has_prior_runs = bool(prior_runs)
        for path in prior_runs:
            prior = json.loads(path.read_text())
            if prior.get('source_sha256') != self.source['sha256'] or prior.get('environment_sha256') != self.environment['sha256'] or prior.get('study_configuration_sha256') != stable_digest(self.config) or (prior.get('dataset_sha256') != self.dataset_hash):
                raise ValueError('Stale configuration, implementation or dependency build in existing runs; archive results before resuming')
        self.hardware = hardware()
        write_json(RESULTS / 'current_environment.json', self.hardware)
        write_json(RESULTS / 'current_provenance.json', {'source': self.source, 'environment': self.environment})
        self.train, self.validation = ([], [])
        with self.dataset_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] == 'train':
                    self.train.append(row)
                elif row['split'] in {'validation', 'val'}:
                    self.validation.append(row)
        self.y_train = np.array([r['label'] for r in self.train])
        self.y_val = np.array([r['label'] for r in self.validation])
        self.runs = {}
        self.features = None
        self.encoder = None
        self.dense = {}
        self.sequence = {}
        self._prepare_features()

    def _prepare_features(self):
        # Reuse a verified cache when possible; otherwise fit representations on
        # training rows only and transform validation rows with frozen pipelines.
        cache = RESULTS / 'cache'
        cache.mkdir(parents=True, exist_ok=True)
        feature_config = self.config['features']
        key = stable_digest([self.dataset_hash, feature_config, self.source['sha256'], self.environment['sha256']])
        metadata_path = cache / 'representation_metadata.json'
        feature_path = cache / 'pair_features.joblib'
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        valid_cache = feature_path.exists() and metadata.get('cache_key') == key and (metadata.get('file_sha256') == file_digest(feature_path))
        if valid_cache:
            self.features = joblib.load(cache / 'pair_features.joblib')
        else:
            if self.has_prior_runs or self.frozen:
                raise ValueError('Fitted representation is absent, changed or unverified; refusing to refit it under existing checkpoints')
            start = time.perf_counter()
            self.features = PairFeatures(**feature_config).fit(self.train)
            joblib.dump(self.features, cache / 'pair_features.joblib')
            write_json(metadata_path, {'cache_key': key, 'dataset_sha256': self.dataset_hash, 'source_sha256': self.source['sha256'], 'environment_sha256': self.environment['sha256'], 'file_sha256': file_digest(feature_path), 'fit_seconds': time.perf_counter() - start, **self.features.metadata()})
        write_json(RESULTS / 'representation.json', json.loads(metadata_path.read_text()))
        self.representation_hash = file_digest(feature_path)
        if self.frozen and self.frozen.get('representation_sha256') != self.representation_hash:
            raise ValueError('Fitted representation differs from the frozen selection')
        for name, records in [('train', self.train), ('validation', self.validation)]:
            self.dense[name] = self.features.transform(records)

    def _sequence(self):
        # Lazily build and cache token sequences because only TextCNN needs them.
        if self.encoder is None:
            start = time.perf_counter()
            path = RESULTS / 'cache/sequence_encoder.joblib'
            metadata_path = RESULTS / 'sequence_representation.json'
            key = stable_digest([self.dataset_hash, self.config['sequence'], self.source['sha256'], self.environment['sha256']])
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            valid = path.exists() and metadata.get('cache_key') == key and (metadata.get('file_sha256') == file_digest(path))
            if valid:
                self.encoder = joblib.load(path)
            else:
                if self.frozen or any((r.get('family') == 'textcnn' for r in self.runs.values())):
                    raise ValueError('Frozen TextCNN vocabulary is missing or changed; refusing to refit it')
                self.encoder = SequenceEncoder(**self.config['sequence']).fit(self.train)
                joblib.dump(self.encoder, path)
            self.sequence = {'train': self.encoder.transform(self.train), 'validation': self.encoder.transform(self.validation)}
            self.sequence_hash = file_digest(path)
            if self.frozen and self.frozen.get('sequence_encoder_sha256') != self.sequence_hash:
                raise ValueError('TextCNN vocabulary differs from frozen selection')
            if not valid:
                write_json(metadata_path, {**self.encoder.metadata(), 'cache_key': key, 'file_sha256': self.sequence_hash, 'fit_and_transform_seconds': time.perf_counter() - start})

    def _inputs(self, kind, context='combined'):
        # Return the representation required by the model. For dense ablations,
        # zero one half of the paired vector without changing its dimensions.
        if kind == 'textcnn':
            self._sequence()
            return (self.sequence['train'], self.sequence['validation'])
        if context == 'combined':
            return (self.dense['train'], self.dense['validation'])
        half = self.features.svd_dim
        inputs = []
        for split in ('train', 'validation'):
            value = self.dense[split].copy()
            value[:, half:] = 0 if context == 'attack' else value[:, half:]
            if context == 'defense':
                value[:, :half] = 0
            inputs.append(value)
        return inputs

    def run(self, run_id, kind, model, params, seed=42, context='combined', factor='baseline', factor_value='default'):
        # Resume a verified existing run or train one new configuration. The run
        # signature prevents a result from being reused under different inputs.
        if kind == 'textcnn':
            self._sequence()
        signature = stable_digest([self.dataset_hash, self.config, self.source['sha256'], self.environment['sha256'], self.representation_hash, self.sequence_hash if kind == 'textcnn' else None, kind, params, seed, context])
        path = RESULTS / 'runs' / f'{run_id}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['signature'] != signature:
                raise ValueError(f'Stale configuration for {run_id}; use a new results directory')
            if not (experiments_run_ROOT / result['checkpoint_path']).exists():
                raise FileNotFoundError(f'Cannot resume without checkpoint: {result['checkpoint_path']}')
            if result.get('checkpoint_sha256') != file_digest(experiments_run_ROOT / result['checkpoint_path']):
                raise ValueError(f'Checkpoint content changed for {run_id}')
            self.runs[run_id] = result
            pd.DataFrame([flatten(r) for r in self.runs.values()]).to_csv(RESULTS / 'experiments.csv', index=False)
            return result
        training_progress(f'TRAIN {run_id}', RESULTS)
        params = dict(params)
        checkpoint = Path('results/checkpoints') / f'{run_id}{('.pt' if kind in {'mlp', 'fc', 'textcnn'} else '.joblib')}'
        (experiments_run_ROOT / checkpoint).parent.mkdir(parents=True, exist_ok=True)
        common = {'run_id': run_id, 'model': model, 'family': kind, 'config': params, 'seed': seed, 'context': context, 'factor': factor, 'factor_value': factor_value, 'dataset_sha256': self.dataset_hash, 'signature': signature, 'source_sha256': self.source['sha256'], 'environment_sha256': self.environment['sha256'], 'study_configuration_sha256': stable_digest(self.config), 'representation_sha256': self.representation_hash, 'sequence_encoder_sha256': self.sequence_hash if kind == 'textcnn' else None, 'hardware': self.hardware, 'checkpoint_path': str(checkpoint).replace('\\', '/'), 'feature_representation': 'token sequences' if kind == 'textcnn' else 'separate TFIDF-SVD-standardization', 'test_metrics': None}
        # Neural models share the PyTorch trainer; classical and rule baselines
        # follow the same validation threshold and metric pipeline below.
        if kind in {'mlp', 'fc', 'textcnn'}:
            X, V = self._inputs(kind, context)
            set_seed(seed)
            net = create_model(kind, X.shape[1], params, self.encoder.vocab_size if kind == 'textcnn' else None)
            result = train_model(net, X, self.y_train, V, self.y_val, params, experiments_run_ROOT / checkpoint, seed=seed, device=self.config['device'])
            result['checkpoint_path'] = common['checkpoint_path']
        else:
            start = time.perf_counter()
            if kind == 'rule':
                fitted = {'patterns': RULE_PATTERNS}
                train_probability = rule_probability(self.train)
                val_probability = rule_probability(self.validation)
                elapsed = 0.0
            else:
                fitted = LogisticRegression(**params, random_state=seed, max_iter=1000) if kind == 'logistic' else XGBClassifier(**params, random_state=seed, n_jobs=4, eval_metric='logloss', tree_method='hist')
                fitted.fit(self.dense['train'], self.y_train)
                elapsed = time.perf_counter() - start
                train_probability = fitted.predict_proba(self.dense['train'])[:, 1]
                val_probability = fitted.predict_proba(self.dense['validation'])[:, 1]
            threshold = choose_threshold(self.y_val, val_probability)
            inference_start = time.perf_counter()
            _ = rule_probability(self.validation) if kind == 'rule' else fitted.predict_proba(self.dense['validation'])
            inference_seconds = time.perf_counter() - inference_start
            joblib.dump(fitted, experiments_run_ROOT / checkpoint)
            count = int(fitted.coef_.size + fitted.intercept_.size) if kind == 'logistic' else None
            result = {'train_metrics': evaluate(self.y_train, train_probability, threshold), 'validation_metrics': evaluate(self.y_val, val_probability, threshold), 'threshold': threshold, 'train_seconds': elapsed, 'validation_inference_seconds': inference_seconds, 'epochs_trained': 0, 'parameter_count': count, 'device': 'cpu'}
            if kind == 'xgboost':
                result['tree_count'] = params['n_estimators']
                result['tree_node_count'] = int(len(fitted.get_booster().trees_to_dataframe()))
        result = {**common, **result}
        result['checkpoint_sha256'] = file_digest(experiments_run_ROOT / result['checkpoint_path'])
        write_json(path, result)
        self.runs[run_id] = result
        training_progress(f'DONE {run_id}: val AP={result['validation_metrics']['average_precision']:.4f}, {result['train_seconds']:.1f}s', RESULTS)
        pd.DataFrame([flatten(r) for r in self.runs.values()]).to_csv(RESULTS / 'experiments.csv', index=False)
        return result

    def tune(self):
        # Compare configurations with validation AP, repeat selected neural models
        # across seeds, run context ablations, then freeze every final choice.
        if (RESULTS / 'selection.json').exists():
            frozen = json.loads((RESULTS / 'selection.json').read_text())
            if frozen['configuration'] != self.config or frozen['dataset_sha256'] != self.dataset_hash:
                raise ValueError('Configuration or dataset differs from frozen selection; archive results before a new study')
            self._verify_provenance(frozen)
            print('Selection already frozen. Loading it without further tuning.', flush=True)
            return frozen
        seed = self.config['seed']
        base = {**self.config['base_mlp'], 'num_threads': self.config['torch_threads']}
        self.run('rule_42', 'rule', 'Rule heuristic', {}, seed)
        logistic = [self.run(f'logistic_C{c}_42', 'logistic', 'Logistic regression', {'C': c}, seed) for c in self.config['logistic_c']]
        initial = self.run('mlp_base_42', 'mlp', 'MLP', base, seed, factor='reference', factor_value='base')
        best_lr = max(logistic, key=lambda r: r['validation_metrics']['average_precision'])
        fc = self.run('fc_42', 'fc', 'Single FC', {**base, 'depth': 1, 'dropout': 0.0}, seed)
        xgboost = [self.run(f'xgboost_depth{d}_42', 'xgboost', 'XGBoost', {'max_depth': d, 'n_estimators': 250, 'learning_rate': 0.05, 'subsample': 0.9, 'colsample_bytree': 0.9}, seed) for d in self.config['xgboost_depths']]
        comparisons = {'depth': [1, 2, 5], 'hidden_dim': [64, 256], 'activation': ['tanh', 'gelu', 'identity'], 'batch_size': [32, 512], 'lr': [0.01, 0.0001], 'dropout': [0.0, 0.5], 'weight_decay': [0.01], 'loss': ['mse', 'weighted_bce', 'focal']}
        mlps = [initial]
        for factor, values in comparisons.items():
            for value in values:
                params = {**base, factor: value}
                mlps.append(self.run(f'mlp_{factor}_{value}_42', 'mlp', 'MLP', params, seed, factor=factor, factor_value=str(value)))
        cnn_config = {**self.config['textcnn'], 'num_threads': self.config['torch_threads']}
        cnn = self.run('textcnn_42', 'textcnn', 'TextCNN', cnn_config, seed)
        best_mlp = max(mlps, key=lambda r: r['validation_metrics']['average_precision'])
        best_xgb = max(xgboost, key=lambda r: r['validation_metrics']['average_precision'])
        selected = [self.runs['rule_42'], best_lr, best_xgb, fc, best_mlp, cnn]
        for reference in [fc, best_mlp, cnn]:
            for repeat_seed in self.config['repeat_seeds']:
                if repeat_seed == seed:
                    continue
                selected.append(self.run(f'final_{reference['family']}_{repeat_seed}', reference['family'], reference['model'], reference['config'], repeat_seed))
        context_runs = []
        for context in ['attack', 'defense', 'combined']:
            for repeat_seed in self.config['repeat_seeds']:
                if context == 'combined':
                    existing = next((r for r in selected if r['family'] == 'mlp' and r['seed'] == repeat_seed))
                    context_runs.append(existing['run_id'])
                else:
                    run = self.run(f'context_{context}_{repeat_seed}', 'mlp', f'MLP ({context} only)', best_mlp['config'], repeat_seed, context=context, factor='context', factor_value=context)
                    selected.append(run)
                    context_runs.append(run['run_id'])
        # This file is the boundary between model selection and held-out testing.
        selection = {'dataset_sha256': self.dataset_hash, 'configuration': self.config, 'source_sha256': self.source['sha256'], 'environment_sha256': self.environment['sha256'], 'representation_sha256': self.representation_hash, 'sequence_encoder_sha256': self.sequence_hash, 'selected_run_sha256': {r['run_id']: file_digest(RESULTS / 'runs' / (r['run_id'] + '.json')) for r in selected}, 'selection_rule': 'Maximum seed-42 validation average precision within each family; repeats do not select configurations', 'threshold_rule': 'Per-run validation F1 maximum, ties largest threshold', 'frozen_at_utc': pd.Timestamp.now(tz='UTC').isoformat(), 'selected_runs': [r['run_id'] for r in selected], 'context_runs': context_runs, 'base_run': 'mlp_base_42', 'best_mlp_run': best_mlp['run_id'], 'all_tuning_runs': list(self.runs), 'test_opened_during_selection': False}
        write_json(RESULTS / 'selection.json', selection)
        return selection

    def _verify_provenance(self, frozen):
        # Ensure final evaluation uses exactly the implementation and environment
        # that created the frozen validation selection.
        if frozen.get('source_sha256') != self.source['sha256'] or frozen.get('environment_sha256') != self.environment['sha256']:
            raise ValueError('Implementation or dependency build differs from frozen selection, or legacy provenance is absent; preserve historical results and start a separate study')

    def final(self, selection):
        # Open the test rows only after selection is frozen, verify every selected
        # artifact, evaluate once, and write per-run plus aggregate result tables.
        if selection['configuration'] != self.config:
            raise ValueError('Configuration changed after selection was frozen')
        if selection['dataset_sha256'] != self.dataset_hash:
            raise ValueError('The held-out dataset changed after configuration selection')
        self._verify_provenance(selection)
        test = []
        with self.dataset_path.open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                if row['split'] == 'test':
                    test.append(row)
        y = np.array([r['label'] for r in test])
        start = time.perf_counter()
        X = self.features.transform(test)
        dense_transform_seconds = time.perf_counter() - start
        sequence_X = None
        rows = []
        for run_id in selection['selected_runs']:
            if selection['selected_run_sha256'][run_id] != file_digest(RESULTS / 'runs' / f'{run_id}.json'):
                raise ValueError(f'Selected run record changed after selection: {run_id}')
            run = json.loads((RESULTS / 'runs' / f'{run_id}.json').read_text())
            if run['checkpoint_sha256'] != file_digest(experiments_run_ROOT / run['checkpoint_path']):
                raise ValueError(f'Selected checkpoint content changed: {run_id}')
            kind = run['family']
            inference_device = run['device']
            if kind in {'fc', 'mlp', 'textcnn'}:
                if kind == 'textcnn':
                    if sequence_X is None:
                        self._sequence()
                        sequence_start = time.perf_counter()
                        sequence_X = self.encoder.transform(test)
                        sequence_transform_seconds = time.perf_counter() - sequence_start
                    inputs = sequence_X
                    transform_seconds = sequence_transform_seconds
                else:
                    inputs = X.copy()
                    if run['context'] == 'attack':
                        inputs[:, self.features.svd_dim:] = 0
                    elif run['context'] == 'defense':
                        inputs[:, :self.features.svd_dim] = 0
                    transform_seconds = dense_transform_seconds
                model, _ = load_checkpoint(experiments_run_ROOT / run['checkpoint_path'], device=inference_device)
                predict_proba(model, inputs[:min(128, len(inputs))], device=inference_device)
                probabilities, seconds = predict_proba(model, inputs, device=inference_device)
            elif kind == 'rule':
                start = time.perf_counter()
                probabilities = rule_probability(test)
                seconds = time.perf_counter() - start
                transform_seconds = 0.0
            else:
                model = joblib.load(experiments_run_ROOT / run['checkpoint_path'])
                model.predict_proba(X[:128])
                start = time.perf_counter()
                probabilities = model.predict_proba(X)[:, 1]
                seconds = time.perf_counter() - start
                transform_seconds = dense_transform_seconds
            run['test_metrics'] = evaluate(y, probabilities, run['threshold'])
            run['inference_device'] = inference_device
            run['final_evaluation_environment'] = self.hardware
            run['test_inference_seconds'] = seconds
            run['test_transform_seconds'] = transform_seconds
            write_json(RESULTS / 'final' / f'{run_id}.json', run)
            prediction_path = RESULTS / 'predictions' / f'{run_id}.npz'
            prediction_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(prediction_path, row_id=np.array([r['row_id'] for r in test]), y=y, probability=probabilities, defense_group=np.array([r['defense_group'] for r in test]))
            row = flatten(run, 'test')
            row['transform_seconds'] = transform_seconds
            row['end_to_end_inference_seconds'] = seconds + transform_seconds
            rows.append(row)
        frame = pd.DataFrame(rows)
        frame.to_csv(RESULTS / 'final_metrics.csv', index=False)
        numeric = ['accuracy', 'precision', 'recall', 'f1', 'average_precision', 'roc_auc', 'false_positive_rate', 'false_negative_rate', 'train_seconds', 'inference_seconds', 'end_to_end_inference_seconds', 'parameter_count']
        summary = frame.groupby(['model', 'context'])[numeric].agg(['mean', 'std', 'count'])
        summary.columns = ['_'.join(c) for c in summary.columns]
        summary.reset_index().to_csv(RESULTS / 'summary.csv', index=False)
        print(frame[['model', 'context', 'seed', 'average_precision', 'f1', 'recall']].to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# Full-cohort isolated-workspace entry point
# ---------------------------------------------------------------------------

# Keep fitted representations serializable under the stable project module name.
PairFeatures.__module__ = "project"
SequenceEncoder.__module__ = "project"

# The worker copy runs in an isolated workspace so generated data, checkpoints,
# and results never modify the published source tree.
import shutil
import subprocess

FULL_SPLITS = {"train": 242425, "validation": 54898, "test": 53499}
FULL_DATASET_SHA256 = "c8cbd2fec7db22bd4c6b93aac984b4c71733d1c614849cc1c748e1f235cefca4"
WORKSPACE_MARKER = ".full_dataset_workspace"

def validate_full_manifest(manifest):
    # Stop immediately if preparation does not reproduce the expected cohort.
    sizes = {name: row["selected_examples"] for name, row in manifest["splits"].items()}
    if (sizes != FULL_SPLITS or manifest["audit"]["valid_unique_examples"] != 350822
            or manifest["max_examples"] != 0 or manifest["examples_sha256"] != FULL_DATASET_SHA256):
        raise ValueError(f"Full cohort validation failed: {sizes}")
    return sizes

def write_full_review_budget(work, selection, test_n=53499, positives=3246):
    # Rank held-out examples by predicted risk and measure how many recorded
    # successes a reviewer would find at several fixed review budgets.
    rows = []
    pred_dir = work / "results/predictions"
    paths = sorted(pred_dir.glob("*.npz"))
    if {p.stem for p in paths} != set(selection["selected_runs"]):
        raise ValueError("Prediction files do not match the frozen selected runs.")
    for path in paths:
        with np.load(path, allow_pickle=False) as p:
            y, score, ids = p["y"], p["probability"], p["row_id"]
            if len(y) != test_n or int(y.sum()) != positives or len(score) != test_n or len(ids) != test_n:
                raise ValueError(f"Unexpected held-out predictions in {path}")
            order = np.lexsort((ids, -score))
            for percent in (5, 10, 15, 20):
                budget = int(len(y) * percent / 100)
                found = int(y[order[:budget]].sum())
                rows.append(dict(run_id=path.stem, test_n=len(y), positives=int(y.sum()),
                                 budget_percent=percent, reviewed=budget, found=found,
                                 missed=int(y.sum())-found, capture=found/int(y.sum()),
                                 precision=found/budget))
    if not rows:
        raise RuntimeError("No held-out predictions produced.")
    pd.DataFrame(rows).to_csv(work / "results/full_review_budget.csv", index=False)

def full_worker(stage):
    # Execute private subprocess stages only inside a marked dedicated workspace.
    work = Path(__file__).resolve().parent
    if Path.cwd().resolve() != work or not (work / WORKSPACE_MARKER).is_file():
        raise ValueError("Internal workers must run in a dedicated full-dataset workspace.")
    if stage == "_prepare":
        prepare(seed=42)
    else:
        manifest = json.loads((work / "data/processed/manifest.json").read_text(encoding="utf-8"))
        validate_full_manifest(manifest)
        if file_digest(work / "data/processed/examples.jsonl") != FULL_DATASET_SHA256:
            raise ValueError("Prepared dataset bytes do not match the verified full cohort.")
        config = json.loads((work / "data/configs/experiments.json").read_text(encoding="utf-8"))
        experiment = Experiment(config)
        selection = experiment.tune()
        if len(selection["all_tuning_runs"]) != 39 or len(selection["selected_runs"]) != 18:
            raise ValueError("Unexpected full-study configuration or evaluation count.")
        experiment.final(selection)
        write_full_review_budget(work, selection)

def main():
    # Parse the public command line, create an isolated copy of required source
    # files, and run preparation and/or the complete experiment pipeline.
    if len(sys.argv) == 2 and sys.argv[1] in {"_prepare", "_run"}:
        full_worker(sys.argv[1])
        return
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Reproduce the complete 350,822-example Tensor Trust v2 study.")
    parser.add_argument("--stage", choices=["prepare", "core", "all"], default="all")
    parser.add_argument("--workspace", type=Path, default=root / ".work/full_dataset")
    args = parser.parse_args()
    work = args.workspace.resolve()
    if work == root or root.is_relative_to(work):
        raise ValueError("Choose a separate workspace, not the original project.")
    # Protect the published tree, including data and results, from accidental writes.
    if work.is_relative_to(root) and not work.is_relative_to(root / ".work"):
        raise ValueError("A workspace inside the project must be under .work/.")
    if work.exists() and any(work.iterdir()) and not (work / WORKSPACE_MARKER).is_file():
        raise ValueError("Workspace is not empty or belongs to an earlier code version. Choose a new workspace.")
    work.mkdir(parents=True, exist_ok=True)
    for name in ["project.py", "data/configs/experiments.json"]:
        src, dst = root / name, work / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise ValueError(f"Workspace source mismatch: {name}; choose a new workspace.")
        if not dst.exists():
            shutil.copy2(src, dst)
    (work / WORKSPACE_MARKER).touch()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4", OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    def run(command):
        # Use the current Python interpreter and a bounded CPU-thread environment.
        subprocess.run([sys.executable, "project.py", command], cwd=work, env=env, check=True)
    if args.stage in {"prepare", "all"}:
        run("_prepare")
    manifest = json.loads((work / "data/processed/manifest.json").read_text(encoding="utf-8"))
    sizes = validate_full_manifest(manifest)
    print(json.dumps({"eligible": 350822, "splits": sizes}, indent=2), flush=True)
    if args.stage in {"core", "all"}:
        run("_run")
        print("Primary full-data results:", work / "results/final_metrics.csv", flush=True)
        print("Review budgets:", work / "results/full_review_budget.csv", flush=True)

if __name__ == "__main__":
    main()
