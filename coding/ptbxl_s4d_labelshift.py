#!/usr/bin/env python3
"""
PhysioDKS-S4D + label-free label-shift adaptation
=================================================
Single-file experiment for the XAI Cardio project (rhythm9, PTB-XL -> Chapman/Ningbo zero-shot).

What is new versus PhysioDKS_IncepSE_CrossDataset_XAI.ipynb
-----------------------------------------------------------
1. Backbone: bidirectional diagonal structured state-space model (S4D; Gu et al., NeurIPS 2022), pure PyTorch,
   no custom CUDA kernels (works on Kaggle / Colab / CPU). Rationale: S4-type backbones are the strongest
   reported backbones on PTB-XL (Mehari & Strodthoff 2023, arXiv:2211.07579 / 2308.15291) and a 2025
   benchmark of ECG foundation models (arXiv:2509.25095) found a compact S4 model ahead of Mamba and
   transformer backbones. The SSM sees the full 10 s record with a global receptive field (rhythm needs
   long context; Inception k=39 at 100 Hz sees only 0.39 s per layer).
   Variants:  'S4D'            raw 12 leads -> 1x1 encoder -> S4D blocks
              'PhysioDKS-S4D'  your PhysioDKS front-end (DKS gate + IN + Lead-SE, interpretable) -> S4D blocks
              'IncepSE'        reference (identical to the notebook) so the paired bootstrap is head-to-head.
2. Label-shift adaptation that uses NO target labels (so it is deployable, unlike oracle thresholds):
     a) per-class bias-corrected vector scaling (a_c * logit + b_c) fitted on PTB-XL fold 9
        (Alexandari et al., ICML 2020: calibration is required for EM prior estimation),
     b) EM prior estimation on the unlabeled target predictions (Saerens et al., Neural Comput. 2002),
        per class (binary, multi-label safe), giving prior-corrected posteriors,
     c) plug-in expected-F1 threshold computed from the corrected posteriors alone (Lipton et al., 2014).
   Reported regimes on Chapman: source thresholds (= your 0.500 setting) | calibrated plug-in (no EM, ablation)
   | EM-adapted plug-in (proposed, label-free) | oracle (analysis only; uses target labels).

Protocol is LOCKED and identical to the notebook: rhythm9 SNOMED map, strat_fold 1-8/9/10, 100 Hz,
Butterworth 0.5-40 Hz zero-phase, per-lead z-score, BCE, AdamW + OneCycle, AMP, grad-clip 1.0, early
stopping on fold-9 macro-AUC. Cache file names match the notebook, so existing ./physiodks_cache is reused.

Usage
-----
  python ptbxl_s4d_labelshift.py --synthetic                      # 1-min self-test, no data needed
  python ptbxl_s4d_labelshift.py --smoke                          # tiny real-data run (numbers meaningless)
  python ptbxl_s4d_labelshift.py                                  # full run, seed 42
  python ptbxl_s4d_labelshift.py --seeds 42 43 44                 # multi-seed (addresses the single-seed limitation)
  python ptbxl_s4d_labelshift.py --ptbxl /kaggle/input/ptb-xl/... --chapman /kaggle/input/chapman/...
Outputs: ./s4d_runs/rhythm9/<mode>/{<model>__seed<k>/, tables/*.csv}
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse, ast, json, math, random, sys, time, warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import butter, resample, sosfiltfilt
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(it, **kw):
        return it

warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

LEADS = ['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']


# =====================================================================================================
# 1. Config
# =====================================================================================================
@dataclass
class Config:
    ptbxl_path: Path = Path('../PTBXL dataset/ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1/')
    chapman_path: Path = Path('../ecg-arrhythmia-1.0.0-chapman/'
                              'a-large-scale-12-lead-electrocardiogram-database-for-arrhythmia-study-1.0.0/')
    cache_dir: Path = Path('./physiodks_cache')        # same as notebook => preprocessed .npy reused
    run_dir: Path = Path('./s4d_runs')
    # signal protocol (LOCKED)
    fs: int = 100
    duration_s: int = 10
    n_leads: int = 12
    bandpass_hz: Tuple[float, float] = (0.5, 40.0)
    filter_order: int = 4
    flat_lead_std_mv: float = 1e-4
    ptbxl_from_500hz: bool = False
    # labels
    min_pos: Dict[str, int] = field(default_factory=lambda: {'train': 50, 'val': 5, 'test': 5, 'ext': 30})
    # training protocol (LOCKED, same as notebook)
    seeds: Tuple[int, ...] = (42,)
    epochs: int = 40
    patience: int = 8
    batch_size: int = 64
    eval_batch_size: int = 256
    max_lr: float = 1e-3
    pct_start: float = 0.2
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    use_amp: bool = True
    num_workers: int = 0
    force_retrain: bool = False
    time_budget_h: Optional[float] = None            # stop training new epochs after this many hours (Kaggle 12 h limit)
    # models
    models: Tuple[str, ...] = ('IncepSE', 'S4D', 'PhysioDKS-S4D')
    reference_model: str = 'IncepSE'
    dropout: float = 0.3
    se_squeeze: str = 'avgstd'
    dks_filters_per_lead: int = 4
    s4_d_model: int = 128
    s4_layers: int = 4
    s4_d_state: int = 64
    s4_block_dropout: float = 0.1
    # evaluation
    n_boot: int = 1000
    boot_seed: int = 2024
    # run modes
    mode: str = 'full'                                # 'full' | 'smoke' | 'synthetic'
    smoke_n: Dict[str, int] = field(default_factory=lambda: {'train': 600, 'val': 200, 'test': 200, 'ext': 800})

    @property
    def n_samples(self) -> int:
        return self.fs * self.duration_s


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
START_TIME = time.time()


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)


# =====================================================================================================
# 2. Labels (identical rhythm9 SNOMED harmonisation as the notebook)
# =====================================================================================================
RHYTHM9_MAP: Dict[str, Dict[str, set]] = {
    'NSR':    {'ptbxl': {'SR'},    'chapman': {'426783006'}},
    'AFIB':   {'ptbxl': {'AFIB'},  'chapman': {'164889003'}},
    'AFL':    {'ptbxl': {'AFLT'},  'chapman': {'164890007'}},
    'RBBB':   {'ptbxl': {'CRBBB'}, 'chapman': {'59118001', '713427006'}},
    'LBBB':   {'ptbxl': {'CLBBB'}, 'chapman': {'164909002', '733534002'}},
    'PAC':    {'ptbxl': {'PAC'},   'chapman': {'284470004', '63593006'}},
    'PVC':    {'ptbxl': {'PVC'},   'chapman': {'427172004', '17338001'}},
    'STach':  {'ptbxl': {'STACH'}, 'chapman': {'427084000'}},
    'SBrady': {'ptbxl': {'SBRAD'}, 'chapman': {'426177001'}},
}
CLASSES_ALL: List[str] = list(RHYTHM9_MAP)
PTBXL_SCP_TO_CLS = {scp: c for c, d in RHYTHM9_MAP.items() for scp in d['ptbxl']}
CHAPMAN_SNOMED_TO_CLS = {code: c for c, d in RHYTHM9_MAP.items() for code in d['chapman']}


def ptbxl_labels(db: pd.DataFrame) -> np.ndarray:
    Y = np.zeros((len(db), len(CLASSES_ALL)), dtype=np.float32)
    for i, codes in enumerate(db.scp_codes.values):
        for code in codes:
            if code in PTBXL_SCP_TO_CLS:
                Y[i, CLASSES_ALL.index(PTBXL_SCP_TO_CLS[code])] = 1.0
    return Y


def chapman_labels(cdf: pd.DataFrame) -> np.ndarray:
    Y = np.zeros((len(cdf), len(CLASSES_ALL)), dtype=np.float32)
    for i, dx in enumerate(cdf.dx.values):
        for code in str(dx).split(','):
            code = code.strip()
            if code in CHAPMAN_SNOMED_TO_CLS:
                Y[i, CLASSES_ALL.index(CHAPMAN_SNOMED_TO_CLS[code])] = 1.0
    return Y


# =====================================================================================================
# 3. Data loading + preprocessing (identical to notebook; same cache file names)
# =====================================================================================================
def parse_wfdb_header(hea_path: Path) -> dict:
    with open(hea_path, 'r', errors='ignore') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    first = lines[0].split()
    n_sig = int(first[1]) if len(first) > 1 else 12
    fs = float(first[2].split('/')[0]) if len(first) > 2 else 500.0
    n_samp = int(first[3]) if len(first) > 3 else 5000
    sig_lines = [ln for ln in lines[1:] if not ln.startswith('#')][:n_sig]
    gains, baselines, leads = [], [], []
    for k, ln in enumerate(sig_lines):
        parts = ln.split()
        g = parts[2].split('/')[0] if len(parts) > 2 else '1000'
        try:
            if '(' in g:
                gains.append(float(g.split('(')[0])); baselines.append(float(g.split('(')[1].rstrip(')')))
            else:
                gains.append(float(g)); baselines.append(float(parts[4]) if len(parts) > 4 else 0.0)
        except ValueError:
            gains.append(1000.0); baselines.append(0.0)
        leads.append(parts[-1] if len(parts) >= 9 else (LEADS[k] if k < len(LEADS) else f'L{k}'))
    if len(leads) != 12:
        leads, gains, baselines = list(LEADS), [1000.0] * 12, [0.0] * 12
    meta = {'record': first[0], 'fs': fs, 'n_samples': n_samp, 'n_sig': n_sig,
            'gains': ';'.join(map(str, gains)), 'baselines': ';'.join(map(str, baselines)), 'leads': ';'.join(leads)}
    for ln in lines:
        if ln.startswith('#') and ':' in ln:
            key, val = ln[1:].split(':', 1)
            meta[key.strip().lower()] = val.strip()
    return meta


def load_chapman_metadata(cfg: Config) -> pd.DataFrame:
    cache_file = cfg.cache_dir / 'chapman_headers.csv'
    if cache_file.exists():
        return pd.read_csv(cache_file, dtype={'record': str, 'dx': str}, keep_default_na=False)
    root = cfg.chapman_path / 'WFDBRecords'
    if not root.exists():
        raise FileNotFoundError(f'Chapman WFDBRecords not found: {root.resolve()} (use --chapman)')
    rows = []
    for p in tqdm(sorted(root.rglob('*.hea')), desc='Chapman headers'):
        try:
            m = parse_wfdb_header(p)
        except Exception:
            continue
        m['rel_path'] = p.relative_to(cfg.chapman_path).with_suffix('').as_posix()
        rows.append(m)
    df = pd.DataFrame(rows)
    for col in ('dx', 'age', 'sex'):
        if col not in df:
            df[col] = ''
    df = df.fillna('')
    df.to_csv(cache_file, index=False)
    return df


def read_wfdb_format16(rec: Path) -> Tuple[np.ndarray, List[str]]:
    """Minimal WFDB reader for single-file format-16 records (all PTB-XL records). Used when the `wfdb`
    package is not installed (e.g. Kaggle with internet off). Returns ([12, T] in mV, lead names)."""
    m = parse_wfdb_header(Path(str(rec) + '.hea'))
    raw = np.fromfile(str(rec) + '.dat', dtype='<i2').reshape(-1, m['n_sig']).T.astype(np.float32)
    g = np.array(m['gains'].split(';'), np.float32)[:, None]
    b = np.array(m['baselines'].split(';'), np.float32)[:, None]
    return (raw - b) / g, m['leads'].split(';')


def read_ptbxl_record(rec: Path) -> Tuple[np.ndarray, List[str]]:
    try:
        import wfdb
    except ImportError:
        return read_wfdb_format16(rec)
    sig, fields = wfdb.rdsamp(str(rec))
    return sig.T.astype(np.float32), list(fields['sig_name'])


class Preprocessor:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.sos = butter(cfg.filter_order, cfg.bandpass_hz, btype='bandpass', fs=cfg.fs, output='sos')
        tag_mode = 'smoke' if cfg.mode == 'smoke' else 'full'
        self.tag = (f'fs{cfg.fs}_bp{cfg.bandpass_hz[0]}-{cfg.bandpass_hz[1]}_o{cfg.filter_order}_'
                    f'{"ptb500" if cfg.ptbxl_from_500hz else "ptb100"}_{tag_mode}')

    @staticmethod
    def resample_fft(sig: np.ndarray, n_out: int) -> np.ndarray:
        T = sig.shape[-1]
        a, b = sig[..., :1], sig[..., -1:]
        detr = sig - (a + (b - a) * (np.arange(T) / (T - 1)))
        out = resample(detr, n_out, axis=-1)
        return (out + (a + (b - a) * (np.arange(n_out) * (T / n_out) / (T - 1)))).astype(np.float32)

    def finalize(self, raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        x = sosfiltfilt(self.sos, raw, axis=-1).astype(np.float32)
        mu, sd = x.mean(-1, keepdims=True), x.std(-1, keepdims=True)
        z = (x - mu) / (sd + 1e-8)
        flat = sd[..., 0] < self.cfg.flat_lead_std_mv
        z[flat] = 0.0
        return z.astype(np.float32), flat

    @staticmethod
    def reorder(sig: np.ndarray, names: Sequence[str]) -> np.ndarray:
        upper = [str(n).strip().upper() for n in names]
        missing = [l for l in LEADS if l.upper() not in upper]
        if missing:
            raise ValueError(f'Leads missing {missing}')
        return sig[[upper.index(l.upper()) for l in LEADS]]

    def _memmap(self, path: Path, n: int) -> np.memmap:
        return np.lib.format.open_memmap(path, mode='w+', dtype=np.float32,
                                         shape=(n, self.cfg.n_leads, self.cfg.n_samples))

    def ptbxl(self, db: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        x_file, q_file = cfg.cache_dir / f'ptbxl_X_{self.tag}.npy', cfg.cache_dir / f'ptbxl_quality_{self.tag}.csv'
        if x_file.exists() and q_file.exists():
            q = pd.read_csv(q_file, index_col='ecg_id')
            if q.index.equals(db.index):
                print(f'  reusing cache {x_file.name}')
                return np.load(x_file), q['ok'].values.astype(bool)
        col = 'filename_hr' if cfg.ptbxl_from_500hz else 'filename_lr'
        tmp = x_file.with_name(x_file.stem + '.tmp.npy')
        X = self._memmap(tmp, len(db))
        n_flat, finite = np.zeros(len(db), int), np.ones(len(db), bool)
        files = db[col].values
        for s in tqdm(range(0, len(db), 512), desc='PTB-XL preprocess'):
            chunk = files[s:s + 512]
            raw = np.zeros((len(chunk), cfg.n_leads, cfg.n_samples), np.float32)
            for j, fn in enumerate(chunk):
                sig, names = read_ptbxl_record(cfg.ptbxl_path / fn)
                sig = self.reorder(sig, names)
                if sig.shape[-1] != cfg.n_samples:
                    sig = self.resample_fft(sig, cfg.n_samples)
                finite[s + j] = np.isfinite(sig).all()
                raw[j] = sig
            z, flat = self.finalize(raw)
            X[s:s + len(chunk)] = z
            n_flat[s:s + len(chunk)] = flat.sum(1)
        X.flush(); del X
        tmp.replace(x_file)
        ok = finite & (n_flat < cfg.n_leads)
        pd.DataFrame({'ok': ok, 'n_flat_leads': n_flat}, index=db.index).to_csv(q_file)
        return np.load(x_file), ok

    def chapman(self, cdf: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        cfg = self.cfg
        x_file, q_file = cfg.cache_dir / f'chapman_X_{self.tag}.npy', cfg.cache_dir / f'chapman_quality_{self.tag}.csv'
        if x_file.exists() and q_file.exists():
            q = pd.read_csv(q_file, dtype={'record': str}, keep_default_na=False)
            if q.record.tolist() == cdf.record.astype(str).tolist():
                print(f'  reusing cache {x_file.name}')
                return np.load(x_file, mmap_mode='r'), q['ok'].astype(str).str.lower().eq('true').values
        tmp = x_file.with_name(x_file.stem + '.tmp.npy')
        X = self._memmap(tmp, len(cdf))
        n_flat, reason = np.zeros(len(cdf), int), np.array([''] * len(cdf), dtype=object)
        rows = list(cdf.itertuples(index=False))
        for s in tqdm(range(0, len(rows), 512), desc='Chapman preprocess'):
            chunk = rows[s:s + 512]
            raw = np.zeros((len(chunk), cfg.n_leads, cfg.n_samples), np.float32)
            for j, row in enumerate(chunk):
                try:
                    val = scipy.io.loadmat(str(cfg.chapman_path / (row.rel_path + '.mat')))['val'].astype(np.float32)
                    g = np.array(str(row.gains).split(';'), np.float32)[:, None]
                    b = np.array(str(row.baselines).split(';'), np.float32)[:, None]
                    sig = self.reorder((val - b) / g, str(row.leads).split(';'))
                    n_nat = int(round(sig.shape[-1] * cfg.fs / float(row.fs)))
                    sig = self.resample_fft(sig, n_nat)
                    if n_nat < cfg.n_samples:
                        sig = np.pad(sig, ((0, 0), (0, cfg.n_samples - n_nat)))
                    sig = sig[:, :cfg.n_samples]
                    if not np.isfinite(sig).all():
                        raise ValueError('non-finite')
                    raw[j] = sig
                except Exception as e:
                    reason[s + j] = f'{type(e).__name__}'
            z, flat = self.finalize(raw)
            X[s:s + len(chunk)] = z
            n_flat[s:s + len(chunk)] = flat.sum(1)
        X.flush(); del X
        tmp.replace(x_file)
        ok = (reason == '') & (n_flat < cfg.n_leads)
        pd.DataFrame({'record': cdf.record.astype(str).values, 'ok': ok, 'n_flat_leads': n_flat,
                      'fail_reason': reason}).to_csv(q_file, index=False)
        return np.load(x_file, mmap_mode='r'), ok


@dataclass
class Data:
    X_src: np.ndarray
    Y_src: np.ndarray
    X_ext: np.ndarray
    Y_ext: np.ndarray
    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    idx_ext: np.ndarray
    classes: List[str]


def select_classes(cfg: Config, Y_src, Y_ext, idx_train, idx_val, idx_test, idx_ext, out_dir: Path):
    counts = pd.DataFrame({'train': Y_src[idx_train].sum(0), 'val': Y_src[idx_val].sum(0),
                           'test': Y_src[idx_test].sum(0), 'ext': Y_ext[idx_ext].sum(0)},
                          index=CLASSES_ALL).astype(int)
    counts['src_prev_%'] = 100 * Y_src[np.r_[idx_train, idx_val, idx_test]].mean(0)
    counts['ext_prev_%'] = 100 * Y_ext[idx_ext].mean(0)
    mp = cfg.min_pos
    counts['selected'] = ((counts.train >= mp['train']) & (counts.val >= mp['val'])
                          & (counts.test >= mp['test']) & (counts.ext >= mp['ext']))
    counts.to_csv(out_dir / 'label_counts.csv')
    print(counts.round(2).to_string())
    keep = [i for i, c in enumerate(CLASSES_ALL) if counts.loc[c, 'selected']]
    return keep, [CLASSES_ALL[i] for i in keep]


def load_real_data(cfg: Config, out_dir: Path) -> Data:
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    db_file = cfg.ptbxl_path / 'ptbxl_database.csv'
    if not db_file.exists():
        raise FileNotFoundError(f'PTB-XL not found: {db_file.resolve()} (use --ptbxl)')
    db = pd.read_csv(db_file, index_col='ecg_id')
    db['scp_codes'] = db['scp_codes'].apply(ast.literal_eval)
    cdf = load_chapman_metadata(cfg)
    if cfg.mode == 'smoke':                                  # same subset rule as the notebook
        rng, f = np.random.default_rng(0), db.strat_fold.values
        pick = lambda pool, n: rng.choice(pool, size=min(n, len(pool)), replace=False)
        keep = np.concatenate([pick(np.where(f <= 8)[0], cfg.smoke_n['train']),
                               pick(np.where(f == 9)[0], cfg.smoke_n['val']),
                               pick(np.where(f == 10)[0], cfg.smoke_n['test'])])
        db = db.iloc[np.sort(keep)]
        cdf = cdf.iloc[np.sort(pick(np.arange(len(cdf)), cfg.smoke_n['ext']))].reset_index(drop=True)
    Y_src, Y_ext = ptbxl_labels(db), chapman_labels(cdf)
    pre = Preprocessor(cfg)
    X_src, ok_src = pre.ptbxl(db)
    X_ext, ok_ext = pre.chapman(cdf)
    fold, pid = db.strat_fold.values, db.patient_id.values
    idx_train = np.where((fold <= 8) & ok_src)[0]
    idx_val = np.where((fold == 9) & ok_src)[0]
    idx_test = np.where((fold == 10) & ok_src)[0]
    idx_ext = np.where(ok_ext)[0]
    pats = [set(pid[i]) for i in (idx_train, idx_val, idx_test)]
    assert not (pats[0] & pats[1] or pats[0] & pats[2] or pats[1] & pats[2]), 'PATIENT LEAKAGE across folds'
    keep, classes = select_classes(cfg, Y_src, Y_ext, idx_train, idx_val, idx_test, idx_ext, out_dir)
    return Data(X_src, Y_src[:, keep], X_ext, Y_ext[:, keep], idx_train, idx_val, idx_test, idx_ext, classes)


def make_synthetic_data(cfg: Config, out_dir: Path) -> Data:
    """Planted-signal ECG surrogate with a deliberate PRIOR SHIFT between source and target.
    Each class adds a lead-specific sinusoid; target priors differ strongly from source priors (like AFL/SBrady).
    Used to verify the whole pipeline, including that EM recovers the true target prior."""
    rng = np.random.default_rng(0)
    n_src, n_ext, C, T = 3000, 2000, len(CLASSES_ALL), cfg.n_samples
    pri_src = np.array([0.6, 0.08, 0.01, 0.03, 0.03, 0.03, 0.05, 0.04, 0.03])[:C]
    pri_ext = np.array([0.2, 0.15, 0.15, 0.05, 0.02, 0.05, 0.04, 0.12, 0.30])[:C]
    t = np.arange(T) / cfg.fs
    freqs = np.linspace(1.5, 18, C)

    def gen(n, pri):
        Y = (rng.random((n, C)) < pri).astype(np.float32)
        X = rng.standard_normal((n, cfg.n_leads, T)).astype(np.float32)
        for c in range(C):
            wave = np.sin(2 * np.pi * freqs[c] * t).astype(np.float32)
            X[Y[:, c] == 1, c % cfg.n_leads] += 0.45 * wave
        return Preprocessor(cfg).finalize(X)[0], Y

    X_src, Y_src = gen(n_src, pri_src)
    X_ext, Y_ext = gen(n_ext, pri_ext)
    fold = rng.integers(1, 11, n_src)
    idx_train, idx_val, idx_test = (np.where(fold <= 8)[0], np.where(fold == 9)[0], np.where(fold == 10)[0])
    idx_ext = np.arange(n_ext)
    keep, classes = select_classes(cfg, Y_src, Y_ext, idx_train, idx_val, idx_test, idx_ext, out_dir)
    return Data(X_src, Y_src[:, keep], X_ext, Y_ext[:, keep], idx_train, idx_val, idx_test, idx_ext, classes)


class ECGDataset(Dataset):
    def __init__(self, X, Y, idx):
        self.X, self.Y, self.idx = X, Y.astype(np.float32), np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        return torch.from_numpy(np.array(self.X[j], dtype=np.float32)), torch.from_numpy(self.Y[j])


def make_loader(cfg, X, Y, idx, bs, shuffle, seed=0):
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ECGDataset(X, Y, idx), batch_size=bs, shuffle=shuffle, num_workers=cfg.num_workers,
                      pin_memory=DEVICE.type == 'cuda', generator=g)


# =====================================================================================================
# 4. Models
# =====================================================================================================
def squeeze_stats(x: torch.Tensor, mode: str) -> torch.Tensor:
    xf = x.float()
    if mode == 'avg':
        return xf.mean(-1)
    return torch.cat([xf.mean(-1), torch.sqrt(xf.var(-1, unbiased=False) + 1e-5)], dim=1)


class SqueezeExcite1D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8, squeeze: str = 'avgstd'):
        super().__init__()
        self.squeeze = squeeze
        self.gate = nn.Sequential(nn.Linear(ch * (2 if squeeze == 'avgstd' else 1), max(ch // reduction, 4)),
                                  nn.ReLU(), nn.Linear(max(ch // reduction, 4), ch), nn.Sigmoid())

    def forward(self, x):
        return x * self.gate(squeeze_stats(x, self.squeeze)).unsqueeze(-1).to(x.dtype)


class ClassifierHead(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, p_drop: float = 0.3):
        super().__init__()
        self.drop, self.fc = nn.Dropout(p_drop), nn.Linear(in_ch, n_classes)

    def forward(self, x):                                       # [B, C, T]
        return self.fc(self.drop(x.mean(-1)))


# ---------- IncepSE (reference, identical to notebook) ----------
class InceptionModule1D(nn.Module):
    def __init__(self, in_ch, nf=32, bottleneck=32, kernel_sizes=(39, 19, 9), use_se=False, se_squeeze='avgstd'):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_ch, bottleneck, 1, bias=False)
        self.se = SqueezeExcite1D(bottleneck, 8, se_squeeze) if use_se else nn.Identity()
        self.convs = nn.ModuleList([nn.Conv1d(bottleneck, nf, k, padding=k // 2, bias=False) for k in kernel_sizes])
        self.pool_branch = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(in_ch, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(kernel_sizes) + 1))

    def forward(self, x):
        z = self.se(self.bottleneck(x))
        return F.relu(self.bn(torch.cat([c(z) for c in self.convs] + [self.pool_branch(x)], 1)))


class InceptionBackbone(nn.Module):
    def __init__(self, in_ch, nf=32, depth=6, use_se=False, se_squeeze='avgstd'):
        super().__init__()
        stages, c = [], in_ch
        for _ in range(depth // 3):
            mods = nn.Sequential(*[InceptionModule1D(c if i == 0 else nf * 4, nf, use_se=use_se, se_squeeze=se_squeeze)
                                   for i in range(3)])
            stages.append(nn.ModuleDict({'mods': mods, 'sc': nn.Sequential(nn.Conv1d(c, nf * 4, 1, bias=False),
                                                                               nn.BatchNorm1d(nf * 4))}))
            c = nf * 4
        self.stages, self.out_channels = nn.ModuleList(stages), c

    def forward(self, x):
        for st in self.stages:
            x = F.relu(st['mods'](x) + st['sc'](x))
        return x


class IncepSE(nn.Module):
    def __init__(self, n_leads, n_classes, p_drop=0.3, se_squeeze='avgstd'):
        super().__init__()
        self.backbone = InceptionBackbone(n_leads, use_se=True, se_squeeze=se_squeeze)
        self.head = ClassifierHead(self.backbone.out_channels, n_classes, p_drop)

    def forward(self, x):
        return self.head(self.backbone(x))

    def gradcam_targets(self):
        return {'final': self.backbone.stages[-1]['mods']}


# ---------- PhysioDKS front-end (identical to notebook Stage 1) ----------
def gaussian_derivative_bank(k: int, m: int) -> np.ndarray:
    sigma = k / 6.0
    u = (np.arange(k) - (k - 1) / 2) / sigma
    g = np.exp(-0.5 * u ** 2)
    herm = [np.ones_like(u), u, u ** 2 - 1, u ** 3 - 3 * u, u ** 4 - 6 * u ** 2 + 3]
    bank = []
    for j in range(m):
        h = herm[j % 5] * g
        if j % 5 > 0:
            h = h - h.mean()
        bank.append(h / (np.linalg.norm(h) + 1e-12))
    return np.stack(bank).astype(np.float32)


class PhysioDKSFilter(nn.Module):
    """[B,12,T] -> [B,12*m,T]: depthwise multi-scale convs -> DKS gate -> InstanceNorm -> Lead-SE."""

    def __init__(self, n_leads=12, m=4, kernel_sizes=(5, 11, 21), reduction=2):
        super().__init__()
        self.n_leads, self.m, self.K, C = n_leads, m, len(kernel_sizes), n_leads * m
        self.kernel_sizes, self.out_channels = tuple(kernel_sizes), C
        self.branches = nn.ModuleList([nn.Conv1d(n_leads, C, k, padding=k // 2, groups=n_leads, bias=False)
                                       for k in kernel_sizes])
        with torch.no_grad():
            for conv, k in zip(self.branches, kernel_sizes):
                conv.weight.copy_(torch.from_numpy(gaussian_derivative_bank(k, m)).repeat(n_leads, 1).unsqueeze(1))
        d = max(C // reduction, 16)
        self.dks_norm = nn.LayerNorm(self.K * C)
        self.dks_mlp = nn.Sequential(nn.Linear(self.K * C, d), nn.ReLU(), nn.Linear(d, self.K * C))
        nn.init.zeros_(self.dks_mlp[-1].weight); nn.init.zeros_(self.dks_mlp[-1].bias)
        self.dks_softmax = nn.Softmax(dim=1)                  # XAI hook point (DKS spectra)
        self.inorm = nn.InstanceNorm1d(C, affine=True)
        self.lead_norm = nn.LayerNorm(C)
        self.lead_gate = nn.Sequential(nn.Linear(C, max(C // 2, 12)), nn.ReLU(),
                                       nn.Linear(max(C // 2, 12), n_leads), nn.Sigmoid())   # XAI hook point (lead gates)

    def forward(self, x):
        B = x.shape[0]
        U = torch.stack([conv(x) for conv in self.branches], 1)                        # [B,K,C,T]
        s = self.dks_norm((0.5 * torch.log(U.float().pow(2).mean(-1) + 1e-6)).flatten(1))
        a = self.dks_softmax(self.dks_mlp(s).float().view(B, self.K, -1))              # [B,K,C]
        V = (U * a.unsqueeze(-1).to(U.dtype)).sum(1)
        e = 0.5 * torch.log(V.float().pow(2).mean(-1) + 1e-6)
        V = self.inorm(V)
        w = self.lead_gate(self.lead_norm(e))                                           # [B,12]
        return V * w.repeat_interleave(self.m, 1).unsqueeze(-1).to(V.dtype)


# ---------- S4D (Gu et al. 2022), bidirectional, pure PyTorch ----------
class S4DKernel(nn.Module):
    """Diagonal SSM convolution kernel K[h, l] = 2 Re( sum_n C_n (exp(dt A_n) - 1)/A_n * exp(dt A_n l) ).
    S4D-Lin init: A_n = -1/2 + i*pi*n.  dt in [1e-3, 1e-1] => memory 10..1000 samples (0.1..10 s at 100 Hz)."""

    def __init__(self, H: int, N: int = 64, dt_min: float = 1e-3, dt_max: float = 1e-1):
        super().__init__()
        self.log_dt = nn.Parameter(torch.rand(H) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min))
        self.C = nn.Parameter(torch.view_as_real(torch.randn(H, N // 2, dtype=torch.cfloat) * 0.5 ** 0.5))
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(H, N // 2)))
        self.A_imag = nn.Parameter(math.pi * torch.arange(N // 2).float().repeat(H, 1))

    def forward(self, L: int) -> torch.Tensor:                 # -> [H, L] float32
        dt = self.log_dt.exp()
        A = -self.log_A_real.exp() + 1j * self.A_imag            # [H, N/2]
        dtA = A * dt[:, None]
        C = torch.view_as_complex(self.C) * (torch.exp(dtA) - 1.0) / A
        vand = torch.exp(dtA[..., None] * torch.arange(L, device=A.device))   # [H, N/2, L]
        return 2 * torch.einsum('hn,hnl->hl', C, vand).real


class S4DBlock(nn.Module):
    """Pre-LN residual block: LN -> bidirectional S4D (FFT conv, FP32) -> GELU -> 1x1 conv GLU -> dropout -> +x.
    LayerNorm (per sample, no running stats) avoids BatchNorm statistics shift between hospitals."""

    def __init__(self, H: int, N: int, p_drop: float):
        super().__init__()
        self.norm = nn.LayerNorm(H)
        self.k_fwd, self.k_bwd = S4DKernel(H, N), S4DKernel(H, N)
        self.D = nn.Parameter(torch.randn(H))
        self.out = nn.Conv1d(H, 2 * H, 1)
        self.drop = nn.Dropout(p_drop)

    @staticmethod
    def _fftconv(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        L = u.shape[-1]
        return torch.fft.irfft(torch.fft.rfft(u, n=2 * L) * torch.fft.rfft(k, n=2 * L), n=2 * L)[..., :L]

    def forward(self, x: torch.Tensor) -> torch.Tensor:        # [B, H, L]
        z = self.norm(x.transpose(1, 2)).transpose(1, 2)
        with torch.autocast(device_type=x.device.type, enabled=False):   # cuFFT fp16 needs power-of-2; keep FP32
            u, L = z.float(), z.shape[-1]
            y = self._fftconv(u, self.k_fwd(L)) + self._fftconv(u.flip(-1), self.k_bwd(L)).flip(-1)
            y = y + u * self.D[:, None]
        y = self.drop(F.gelu(y))
        y = F.glu(self.out(y), dim=1)
        return x + self.drop(y)


class S4DNet(nn.Module):
    def __init__(self, n_leads, n_classes, d_model=128, n_layers=4, d_state=64, p_drop=0.3, block_drop=0.1,
                 frontend: Optional[nn.Module] = None):
        super().__init__()
        self.frontend = frontend
        in_ch = frontend.out_channels if frontend is not None else n_leads
        self.encoder = nn.Conv1d(in_ch, d_model, 1)
        self.blocks = nn.Sequential(*[S4DBlock(d_model, d_state, block_drop) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.head = ClassifierHead(d_model, n_classes, p_drop)

    def features(self, x):
        if self.frontend is not None:
            x = self.frontend(x)                                 # [B, 48, T] lead-grouped (interpretable)
        h = self.blocks(self.encoder(x))                         # [B, H, T] full temporal resolution
        return self.norm(h.transpose(1, 2)).transpose(1, 2)

    def forward(self, x):
        return self.head(self.features(x))

    def gradcam_targets(self):
        t = {'final': self.blocks[-1]}
        if self.frontend is not None:
            t['stage1'] = self.frontend
        return t


MODEL_REGISTRY = {
    'IncepSE': lambda C, cfg: IncepSE(cfg.n_leads, C, cfg.dropout, cfg.se_squeeze),
    'S4D': lambda C, cfg: S4DNet(cfg.n_leads, C, cfg.s4_d_model, cfg.s4_layers, cfg.s4_d_state,
                                 cfg.dropout, cfg.s4_block_dropout),
    'PhysioDKS-S4D': lambda C, cfg: S4DNet(cfg.n_leads, C, cfg.s4_d_model, cfg.s4_layers, cfg.s4_d_state,
                                           cfg.dropout, cfg.s4_block_dropout,
                                           frontend=PhysioDKSFilter(cfg.n_leads, cfg.dks_filters_per_lead)),
}


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def param_groups(model: nn.Module, wd: float) -> List[dict]:
    """No weight decay on biases, norms and SSM kernel parameters (A, dt, C: standard S4 practice)."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_ssm = any(k in n for k in ('log_dt', 'log_A_real', 'A_imag', 'k_fwd.C', 'k_bwd.C'))
        (no_decay if (p.ndim <= 1 or is_ssm) else decay).append(p)
    return [{'params': decay, 'weight_decay': wd}, {'params': no_decay, 'weight_decay': 0.0}]


# =====================================================================================================
# 5. Training
# =====================================================================================================
def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    a = [roc_auc_score(y[:, c], p[:, c]) for c in range(y.shape[1]) if 0 < y[:, c].sum() < len(y)]
    return float(np.mean(a)) if a else float('nan')


@torch.no_grad()
def predict_logits(model, loader, use_amp) -> np.ndarray:
    model.eval()
    out = []
    for xb, _ in loader:
        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
            out.append(model(xb.to(DEVICE, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out)


def train_one(cfg: Config, name: str, seed: int, data: Data, run_dir: Path) -> nn.Module:
    rd = run_dir / f'{name}__seed{seed}'
    rd.mkdir(parents=True, exist_ok=True)
    ckpt = rd / 'best.pt'
    C = len(data.classes)
    seed_everything(seed)
    model = MODEL_REGISTRY[name](C, cfg).to(DEVICE)
    if ckpt.exists() and not cfg.force_retrain:
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE)['model_state'])
        print(f'[{name} s{seed}] loaded checkpoint ({count_params(model):,} params)')
        return model.eval()
    use_amp = cfg.use_amp and DEVICE.type == 'cuda'
    tr = make_loader(cfg, data.X_src, data.Y_src, data.idx_train, cfg.batch_size, True, seed)
    va = make_loader(cfg, data.X_src, data.Y_src, data.idx_val, cfg.eval_batch_size, False)
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.max_lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.max_lr, epochs=cfg.epochs,
                                                steps_per_epoch=len(tr), pct_start=cfg.pct_start)
    try:
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    crit = nn.BCEWithLogitsLoss()
    best, bad, hist = -1.0, 0, []
    print(f'[{name} s{seed}] {count_params(model):,} params | {len(data.idx_train):,} train records | {DEVICE}')
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, yb in tr:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
            loss = crit(logits.float(), yb)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt); scaler.update(); sched.step()
            tot, n = tot + loss.item() * len(xb), n + len(xb)
        val_auc = macro_auc(data.Y_src[data.idx_val], 1 / (1 + np.exp(-predict_logits(model, va, use_amp))))
        hist.append({'epoch': ep, 'train_loss': tot / n, 'val_macro_auc': val_auc, 'sec': time.time() - t0})
        flag = ''
        if val_auc > best:
            best, bad, flag = val_auc, 0, ' *'
            torch.save({'model_state': model.state_dict(), 'epoch': ep, 'val_auc': val_auc,
                        'classes': data.classes}, ckpt)
        else:
            bad += 1
        print(f'  ep {ep:02d} loss {tot / n:.4f} val-AUC {val_auc:.4f} ({time.time() - t0:.0f}s){flag}')
        if bad >= cfg.patience:
            print(f'  early stop (patience {cfg.patience})')
            break
        if cfg.time_budget_h is not None and (time.time() - START_TIME) / 3600 > cfg.time_budget_h:
            print(f'  TIME BUDGET {cfg.time_budget_h} h reached -> stopping; best checkpoint so far is kept')
            break
    pd.DataFrame(hist).to_csv(rd / 'history.csv', index=False)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE)['model_state'])
    return model.eval()


# =====================================================================================================
# 6. Label-free label-shift adaptation
# =====================================================================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def fit_vector_scaling(logits: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Per-class calibration p = sigmoid(a_c * z + b_c), fitted by BCE on the SOURCE validation fold."""
    z, t = torch.tensor(logits, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
    a = torch.ones(z.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(z.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=200, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * z + b, t) + 1e-4 * ((a - 1) ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return a.detach().numpy(), b.detach().numpy()


def em_prior_shift(p: np.ndarray, pi_s: float, n_iter: int = 500, tol: float = 1e-7) -> Tuple[float, np.ndarray]:
    """Saerens-Latinne-Decaestecker EM for a binary class. p: calibrated source-prior posteriors on target.
    Returns estimated target prior and prior-corrected posteriors."""
    pi_s = float(np.clip(pi_s, 1e-6, 1 - 1e-6))
    pi_t, q = pi_s, p
    for _ in range(n_iter):
        w1, w0 = pi_t / pi_s, (1 - pi_t) / (1 - pi_s)
        q = w1 * p / (w1 * p + w0 * (1 - p) + 1e-12)
        new = float(np.clip(q.mean(), 1e-6, 1 - 1e-6))
        if abs(new - pi_t) < tol:
            pi_t = new
            break
        pi_t = new
    return pi_t, q


def plugin_f1_threshold(q: np.ndarray) -> float:
    """Threshold maximising EXPECTED F1 under calibrated posteriors q (no labels):
       E[F1](t) ~ 2 * sum_{q_i>=t} q_i / (#{q_i>=t} + sum_i q_i)."""
    qs = np.sort(q)[::-1]
    tp = np.cumsum(qs)
    k = np.arange(1, len(qs) + 1)
    f1 = 2 * tp / (k + qs.sum())
    return float(qs[int(np.argmax(f1))])


def f1_opt_threshold(y: np.ndarray, p: np.ndarray) -> float:
    if y.sum() == 0:
        return 0.5
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[int(np.argmax(f1[:-1]))]) if len(th) else 0.5


def macro_f1(y, yhat, cls_mask) -> float:
    return float(np.mean([f1_score(y[:, c], yhat[:, c], zero_division=0) for c in cls_mask]))


def evaluate_regimes(name: str, z_val, y_val, z_tgt, y_tgt, classes, dataset: str) -> Tuple[List[dict], List[dict]]:
    """Four thresholding regimes on one target set. Only 'oracle' touches target labels."""
    C = len(classes)
    eval_cls = [c for c in range(C) if 0 < y_tgt[:, c].sum() < len(y_tgt)]
    p_val_raw, p_tgt_raw = sigmoid(z_val), sigmoid(z_tgt)
    a, b = fit_vector_scaling(z_val, y_val)
    p_val_cal, p_tgt_cal = sigmoid(a * z_val + b), sigmoid(a * z_tgt + b)
    pi_s = y_val.mean(0)                                           # prior under which calibration holds

    thr_src = np.array([f1_opt_threshold(y_val[:, c], p_val_raw[:, c]) for c in range(C)])
    yhat_src = p_tgt_raw >= thr_src
    thr_cal = np.array([plugin_f1_threshold(p_tgt_cal[:, c]) for c in range(C)])
    yhat_cal = p_tgt_cal >= thr_cal
    pi_hat, q_tgt = np.zeros(C), np.zeros_like(p_tgt_cal)
    for c in range(C):
        pi_hat[c], q_tgt[:, c] = em_prior_shift(p_tgt_cal[:, c], pi_s[c])
    thr_em = np.array([plugin_f1_threshold(q_tgt[:, c]) for c in range(C)])
    yhat_em = q_tgt >= thr_em
    thr_or = np.array([f1_opt_threshold(y_tgt[:, c], p_tgt_raw[:, c]) for c in range(C)])
    yhat_or = p_tgt_raw >= thr_or

    regimes = {'source_threshold (deployable baseline)': yhat_src,
               'calibrated_plugin (no EM, ablation)': yhat_cal,
               'EM_adapted_plugin (proposed, label-free)': yhat_em,
               'oracle_threshold (analysis only)': yhat_or}
    rows = [{'model': name, 'dataset': dataset, 'regime': r, 'macro_F1': macro_f1(y_tgt, yh, eval_cls),
             **{f'F1_{classes[c]}': f1_score(y_tgt[:, c], yh[:, c], zero_division=0) for c in eval_cls}}
            for r, yh in regimes.items()]
    prior_rows = [{'model': name, 'dataset': dataset, 'class': classes[c], 'prior_source(val)': pi_s[c],
                   'prior_target_true': y_tgt[:, c].mean(), 'prior_target_EM': pi_hat[c],
                   'prior_target_naive(mean p_cal)': p_tgt_cal[:, c].mean(),
                   'abs_err_EM': abs(pi_hat[c] - y_tgt[:, c].mean()),
                   'abs_err_naive': abs(p_tgt_cal[:, c].mean() - y_tgt[:, c].mean())} for c in range(C)]
    return rows, prior_rows


def paired_bootstrap(y, p_a, p_b, n_boot, seed) -> Tuple[float, float, float, float]:
    """Macro-AUC(a) - Macro-AUC(b): point estimate, 95% CI, two-sided bootstrap p."""
    rng = np.random.default_rng(seed)
    d0 = macro_auc(y, p_a) - macro_auc(y, p_b)
    ds = []
    for _ in tqdm(range(n_boot), desc='bootstrap', leave=False):
        i = rng.integers(0, len(y), len(y))
        ds.append(macro_auc(y[i], p_a[i]) - macro_auc(y[i], p_b[i]))
    ds = np.array(ds)
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return d0, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), float(min(p, 1.0))


# =====================================================================================================
# 7. Main
# =====================================================================================================
def parse_args() -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ptbxl', type=Path)
    ap.add_argument('--chapman', type=Path)
    ap.add_argument('--cache_dir', type=Path)
    ap.add_argument('--run_dir', type=Path)
    ap.add_argument('--models', nargs='+', choices=list(MODEL_REGISTRY))
    ap.add_argument('--seeds', nargs='+', type=int)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--batch_size', type=int)
    ap.add_argument('--n_boot', type=int)
    ap.add_argument('--force_retrain', action='store_true')
    ap.add_argument('--smoke', action='store_true', help='tiny real-data subset, 2 epochs (numbers meaningless)')
    ap.add_argument('--synthetic', action='store_true', help='no data needed; end-to-end self-test with planted label shift')
    a = ap.parse_args()
    cfg = Config()
    for k_arg, k_cfg in [('ptbxl', 'ptbxl_path'), ('chapman', 'chapman_path'), ('cache_dir', 'cache_dir'),
                         ('run_dir', 'run_dir'), ('epochs', 'epochs'), ('batch_size', 'batch_size'), ('n_boot', 'n_boot')]:
        if getattr(a, k_arg) is not None:
            setattr(cfg, k_cfg, getattr(a, k_arg))
    if a.models:
        cfg.models = tuple(a.models)
    if a.seeds:
        cfg.seeds = tuple(a.seeds)
    cfg.force_retrain = a.force_retrain
    if a.synthetic or a.smoke:
        cfg.mode = 'synthetic' if a.synthetic else 'smoke'
        cfg.epochs = a.epochs or 3
        cfg.patience, cfg.n_boot = 3, (a.n_boot or 100)
        cfg.min_pos = {'train': 1, 'val': 1, 'test': 1, 'ext': 1}
    return cfg


def main():
    cfg = parse_args()
    run_dir = cfg.run_dir / 'rhythm9' / cfg.mode
    tab_dir = run_dir / 'tables'
    tab_dir.mkdir(parents=True, exist_ok=True)
    print(f'torch {torch.__version__} | device {DEVICE} | mode {cfg.mode} | models {cfg.models} | seeds {cfg.seeds}')
    if cfg.mode != 'full':
        print('#' * 70 + f'\n# {cfg.mode.upper()} MODE: numbers are NOT reportable\n' + '#' * 70)

    data = make_synthetic_data(cfg, tab_dir) if cfg.mode == 'synthetic' else load_real_data(cfg, tab_dir)
    C = len(data.classes)
    print(f'classes ({C}): {data.classes}\nsplit: train {len(data.idx_train):,} | val {len(data.idx_val):,} | '
          f'test {len(data.idx_test):,} | external {len(data.idx_ext):,}')

    # sanity: forward/backward on every model before spending GPU time
    for name in cfg.models:
        m = MODEL_REGISTRY[name](C, cfg)
        out = m(torch.randn(2, cfg.n_leads, cfg.n_samples))
        F.binary_cross_entropy_with_logits(out, torch.zeros_like(out)).backward()
        assert out.shape == (2, C) and all(p.grad is not None for p in m.parameters() if p.requires_grad), name
    print('model sanity checks passed')

    use_amp = cfg.use_amp and DEVICE.type == 'cuda'
    y_val, y_test, y_ext = (data.Y_src[data.idx_val], data.Y_src[data.idx_test], data.Y_ext[data.idx_ext])
    loaders = {'val': make_loader(cfg, data.X_src, data.Y_src, data.idx_val, cfg.eval_batch_size, False),
               'test': make_loader(cfg, data.X_src, data.Y_src, data.idx_test, cfg.eval_batch_size, False),
               'ext': make_loader(cfg, data.X_ext, data.Y_ext, data.idx_ext, cfg.eval_batch_size, False)}
    bench, regimes, priors, probs = [], [], [], {}
    for seed in cfg.seeds:
        for name in cfg.models:
            model = train_one(cfg, name, seed, data, run_dir)
            rd = run_dir / f'{name}__seed{seed}'
            z = {}
            for split, ld in loaders.items():
                z[split] = predict_logits(model, ld, use_amp)
                np.save(rd / f'logits_{split}.npy', z[split])
            probs[(name, seed)] = {k: sigmoid(v) for k, v in z.items()}
            for ds, y, zz in [('PTB-XL test', y_test, z['test']), ('Chapman', y_ext, z['ext'])]:
                p = sigmoid(zz)
                valid = [c for c in range(C) if 0 < y[:, c].sum() < len(y)]
                bench.append({'model': name, 'seed': seed, 'dataset': ds, 'params': count_params(model),
                              'macro_AUC': macro_auc(y, p),
                              'macro_AUPRC': float(np.mean([average_precision_score(y[:, c], p[:, c]) for c in valid])),
                              **{f'AUC_{data.classes[c]}': roc_auc_score(y[:, c], p[:, c]) for c in valid}})
                r, pr = evaluate_regimes(name, z['val'], y_val, zz, y, data.classes, ds)
                for row in r + pr:
                    row['seed'] = seed
                regimes += r; priors += pr
            del model
            if DEVICE.type == 'cuda':
                torch.cuda.empty_cache()

    bench_df, reg_df, pri_df = pd.DataFrame(bench), pd.DataFrame(regimes), pd.DataFrame(priors)
    bench_df.to_csv(tab_dir / 'benchmark.csv', index=False)
    reg_df.to_csv(tab_dir / 'threshold_regimes.csv', index=False)
    pri_df.to_csv(tab_dir / 'prior_estimation.csv', index=False)

    # paired bootstrap vs reference model (same seed, same records)
    sig = []
    if cfg.reference_model in cfg.models:
        for seed in cfg.seeds:
            for name in cfg.models:
                if name == cfg.reference_model:
                    continue
                for ds, y, key in [('PTB-XL test', y_test, 'test'), ('Chapman', y_ext, 'ext')]:
                    d, lo, hi, p = paired_bootstrap(y, probs[(name, seed)][key],
                                                    probs[(cfg.reference_model, seed)][key], cfg.n_boot, cfg.boot_seed)
                    sig.append({'model': name, 'vs': cfg.reference_model, 'seed': seed, 'dataset': ds,
                                'delta_macro_AUC': d, 'CI95_lo': lo, 'CI95_hi': hi, 'p_bootstrap': p})
        pd.DataFrame(sig).to_csv(tab_dir / 'significance_paired_bootstrap.csv', index=False)

    # ---------------- console summary ----------------
    pd.set_option('display.width', 200)
    print('\n=== Ranking (macro AUC / AUPRC), mean over seeds ===')
    print(bench_df.groupby(['dataset', 'model'])[['params', 'macro_AUC', 'macro_AUPRC']].mean().round(4).to_string())
    print('\n=== Chapman macro-F1 by thresholding regime (mean over seeds) ===')
    print(reg_df[reg_df.dataset == 'Chapman'].pivot_table(index='model', columns='regime', values='macro_F1')
          .round(4).to_string())
    print('\n=== Target-prior estimation error on Chapman (mean |abs err| over classes) ===')
    print(pri_df[pri_df.dataset == 'Chapman'].groupby('model')[['abs_err_naive', 'abs_err_EM']].mean().round(4).to_string())
    if sig:
        print('\n=== Paired bootstrap vs reference ===')
        print(pd.DataFrame(sig).round(4).to_string(index=False))
    json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.__dict__.items()},
              open(run_dir / 'config.json', 'w'), indent=2, default=str)
    print(f'\nTables -> {tab_dir.resolve()}')


if __name__ == '__main__':
    main()
