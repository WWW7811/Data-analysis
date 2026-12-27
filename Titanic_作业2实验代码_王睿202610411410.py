"""Rebuild the Titanic KNN / NumPy neural-network report from the supplied XLSX files.

Run with the bundled environment or a Python environment containing numpy, pandas,
openpyxl and reportlab. Optionally pass the folder containing the three XLSX files.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Flowable, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle, HRFlowable)

ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r'C:\Users\1\Desktop\数据分析方法')
TRAIN_PATH = DATA_DIR / 'titanic_student_train_polluted (1).xlsx'
TEST_PATH = DATA_DIR / 'titanic_student_test_polluted (1).xlsx'
TRUTH_PATH = DATA_DIR / 'titanic_teacher_test_ground_truth.xlsx'
PDF_PATH = ROOT / '202610411410王睿.pdf'

BOUNDS = {'Age': (0.0, 100.0), 'Fare': (0.0, 600.0), 'SibSp': (0.0, 8.0), 'Parch': (0.0, 6.0)}
CATS = ['Pclass', 'Sex', 'Embarked']
NUMS = list(BOUNDS)
LEVELS = {'Pclass': ['1', '2', '3'], 'Sex': ['female', 'male'], 'Embarked': ['C', 'Q', 'S']}
ALIASES = {
    'Pclass': {'1': '1', 'first': '1', '2': '2', 'second': '2', '3': '3', 'third': '3'},
    'Sex': {'male': 'male', 'm': 'male', 'man': 'male', 'female': 'female', 'f': 'female', 'woman': 'female'},
    'Embarked': {'s': 'S', 'southampton': 'S', 'c': 'C', 'cherbourg': 'C', 'q': 'Q', 'queenstown': 'Q'},
}
FEATURES = [
    'Age', 'AgeMissing', 'IsChild', 'SibSp', 'Parch', 'FamilySize', 'IsAlone', 'Fare',
    'FareInvalid', 'LogFarePerPerson', 'Sex_female', 'Pclass_1', 'Pclass_2', 'Pclass_3',
    'PclassInvalid', 'Embarked_C', 'Embarked_Q', 'EmbarkedUnknown', 'HasCabin',
    'Female_x_Class1', 'Female_x_Class2', 'Female_x_Class3', 'Family_x_Class3',
    'Female_x_LogFare',
]
K_VALUES = [3, 5, 7, 11]
LEARNING_RATES = [0.1, 0.01, 0.001, 0.0001]
EPOCHS = 300
N_SPLITS = 5
N_REPEATS = 5


def canonical(series: pd.Series, column: str) -> pd.Series:
    return series.astype('string').str.strip().str.lower().map(ALIASES[column])


def cleaned_numeric(df: pd.DataFrame, column: str) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    raw = pd.to_numeric(df[column], errors='coerce')
    missing = raw.isna().to_numpy()
    lo, hi = BOUNDS[column]
    invalid = (raw.isna() | ~raw.between(lo, hi)).to_numpy()
    return raw.where(~invalid), missing, invalid


def fit_stats(fit_df: pd.DataFrame) -> dict:
    stat = {'medians': {}, 'modes': {}}
    for col in NUMS:
        v, _, _ = cleaned_numeric(fit_df, col)
        stat['medians'][col] = float(v.median())
    for col in CATS:
        v = canonical(fit_df[col], col).dropna()
        mode = v.mode()
        stat['modes'][col] = str(mode.iloc[0]) if len(mode) else LEVELS[col][0]
    return stat


def raw_features(df: pd.DataFrame, stat: dict) -> tuple[pd.DataFrame, dict]:
    a = df.copy()
    audit = {}
    nums = {}
    for col in NUMS:
        nums[col], missing, invalid = cleaned_numeric(a, col)
        audit[f'{col}_missing'] = int(missing.sum())
        audit[f'{col}_invalid'] = int((invalid & ~missing).sum())
        nums[col] = nums[col].fillna(stat['medians'][col]).astype(float)
    cats = {}
    for col in CATS:
        mapped = canonical(a[col], col)
        bad = mapped.isna().to_numpy()
        audit[f'{col}_unknown'] = int(bad.sum())
        cats[col] = mapped.fillna(stat['modes'][col]).astype(str)

    x = pd.DataFrame(index=a.index)
    x['Age'] = nums['Age']
    x['AgeMissing'] = (pd.to_numeric(a['Age'], errors='coerce').isna() | cleaned_numeric(a, 'Age')[2]).astype(float)
    x['IsChild'] = (nums['Age'] < 12).astype(float)
    x['SibSp'] = nums['SibSp']
    x['Parch'] = nums['Parch']
    family = nums['SibSp'] + nums['Parch'] + 1
    x['FamilySize'] = family
    x['IsAlone'] = (family == 1).astype(float)
    x['Fare'] = nums['Fare']
    x['FareInvalid'] = cleaned_numeric(a, 'Fare')[2].astype(float)
    x['LogFarePerPerson'] = np.log1p(np.maximum(nums['Fare'] / family.clip(lower=1), 0))
    female = (cats['Sex'] == 'female').astype(float)
    x['Sex_female'] = female
    for level in LEVELS['Pclass']:
        x[f'Pclass_{level}'] = (cats['Pclass'] == level).astype(float)
    x['PclassInvalid'] = canonical(a['Pclass'], 'Pclass').isna().astype(float)
    for level in ['C', 'Q']:
        x[f'Embarked_{level}'] = (cats['Embarked'] == level).astype(float)
    x['EmbarkedUnknown'] = canonical(a['Embarked'], 'Embarked').isna().astype(float)
    x['HasCabin'] = a['Cabin'].notna().astype(float)
    x['Female_x_Class1'] = female * x['Pclass_1']
    x['Female_x_Class2'] = female * x['Pclass_2']
    x['Female_x_Class3'] = female * x['Pclass_3']
    x['Family_x_Class3'] = family * x['Pclass_3']
    x['Female_x_LogFare'] = female * x['LogFarePerPerson']
    return x[FEATURES].astype(float), audit


def fit_transform(fit_df: pd.DataFrame, other_df: pd.DataFrame):
    stat = fit_stats(fit_df)
    xa, _ = raw_features(fit_df, stat)
    xb, audit = raw_features(other_df, stat)
    mu = xa.mean(axis=0)
    sd = xa.std(axis=0, ddof=0).replace(0, 1.0)
    return ((xa - mu) / sd).to_numpy(), ((xb - mu) / sd).to_numpy(), stat, audit


def split_folds(labels: np.ndarray, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=42):
    rng = np.random.default_rng(seed)
    for rep in range(n_repeats):
        folds = [[] for _ in range(n_splits)]
        for cls in np.unique(labels):
            ids = np.flatnonzero(labels == cls)
            rng.shuffle(ids)
            for j, part in enumerate(np.array_split(ids, n_splits)):
                folds[j].extend(part.tolist())
        for j, part in enumerate(folds):
            va = np.array(sorted(part), dtype=int)
            tr = np.setdiff1d(np.arange(len(labels)), va, assume_unique=True)
            yield rep, j, tr, va


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int); pred = np.asarray(pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2*p*r/(p+r) if p+r else 0.0
    p0 = tn/(tn+fn) if tn+fn else 0.0
    r0 = tn/(tn+fp) if tn+fp else 0.0
    return {'acc': (tp+tn)/len(y), 'precision': p, 'recall': r, 'f1': f1,
            'precision0': p0, 'recall0': r0, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}


def knn_predict(xfit: np.ndarray, yfit: np.ndarray, xq: np.ndarray, k: int) -> np.ndarray:
    d2 = np.maximum((xq*xq).sum(axis=1, keepdims=True) + (xfit*xfit).sum(axis=1)[None, :] - 2*xq@xfit.T, 0)
    ids = np.argpartition(d2, k-1, axis=1)[:, :k]
    pos = yfit[ids].sum(axis=1)
    majority = int(np.bincount(yfit, minlength=2).argmax())
    return ((2*pos > k) | ((2*pos == k) & (majority == 1))).astype(int)


class MLP:
    """A two-hidden-layer NumPy classifier, with no high-level ML estimator."""
    def __init__(self, nin: int, seed=2026):
        rng = np.random.default_rng(seed)
        dims = [nin, 32, 16, 1]
        self.W = [rng.normal(0, math.sqrt(2/dims[i]), (dims[i], dims[i+1])) for i in range(2)]
        self.W.append(rng.normal(0, math.sqrt(1/dims[2]), (dims[2], 1)))
        self.b = [np.zeros((1, dims[i+1])) for i in range(3)]
        self.nparams = sum(w.size for w in self.W) + sum(b.size for b in self.b)

    @staticmethod
    def sigmoid(z):
        z = np.clip(z, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, x):
        z1 = x @ self.W[0] + self.b[0]; a1 = np.maximum(z1, 0)
        z2 = a1 @ self.W[1] + self.b[1]; a2 = np.maximum(z2, 0)
        z3 = a2 @ self.W[2] + self.b[2]
        return z3, (z1, a1, z2, a2)

    def fit(self, x, y, lr, epochs=EPOCHS, seed=17):
        rng = np.random.default_rng(seed); y = y.reshape(-1, 1).astype(float); hist = []
        for _ in range(epochs):
            order = rng.permutation(len(x))
            for start in range(0, len(x), 32):
                ix = order[start:start+32]; xb = x[ix]; yb = y[ix]
                z3, (z1, a1, z2, a2) = self.forward(xb)
                dz3 = (self.sigmoid(z3) - yb) / len(ix)
                dW2 = a2.T @ dz3; db2 = dz3.sum(axis=0, keepdims=True)
                dz2 = (dz3 @ self.W[2].T) * (z2 > 0)
                dW1 = a1.T @ dz2; db1 = dz2.sum(axis=0, keepdims=True)
                dz1 = (dz2 @ self.W[1].T) * (z1 > 0)
                dW0 = xb.T @ dz1; db0 = dz1.sum(axis=0, keepdims=True)
                self.W[2] -= lr*dW2; self.b[2] -= lr*db2
                self.W[1] -= lr*dW1; self.b[1] -= lr*db1
                self.W[0] -= lr*dW0; self.b[0] -= lr*db0
            logits, _ = self.forward(x)
            hist.append(float(np.mean(np.logaddexp(0, logits) - y*logits)))
        return hist

    def predict_proba(self, x): return self.sigmoid(self.forward(x)[0]).ravel()
    def predict(self, x): return (self.predict_proba(x) >= 0.5).astype(int)


def pct(x): return f'{100*x:.1f}%'


def run_experiments():
    train = pd.read_excel(TRAIN_PATH); test = pd.read_excel(TEST_PATH)
    truth_frame = pd.read_excel(TRUTH_PATH)
    if len(train) != 445 or len(test) != len(truth_frame) or 'Survived' not in truth_frame:
        raise ValueError('Unexpected source dimensions/label schema; inspect the supplied XLSX files.')
    y = train['Survived'].to_numpy(dtype=int)
    truth = truth_frame['Survived'].to_numpy(dtype=int)

    cv_knn = {k: [] for k in K_VALUES}
    cv_curve = {k: [] for k in range(1, 101)}
    for rep, fold, ti, vi in split_folds(y):
        xa, xb, _, _ = fit_transform(train.iloc[ti], train.iloc[vi])
        # One ordering serves all k values and yields the complete 1..100 bias/variance curve.
        d2 = np.maximum((xb*xb).sum(axis=1, keepdims=True) + (xa*xa).sum(axis=1)[None, :] - 2*xb@xa.T, 0)
        order = np.argsort(d2, axis=1)
        cum = y[ti][order].cumsum(axis=1)
        majority = int(np.bincount(y[ti], minlength=2).argmax())
        for k in range(1, 101):
            pos = cum[:, k-1]
            pred = ((2*pos > k) | ((2*pos == k) & (majority == 1))).astype(int)
            score = metrics(y[vi], pred)['acc']
            if k in cv_knn: cv_knn[k].append(score)
            cv_curve[k].append(score)

    cv_ann = {lr: [] for lr in LEARNING_RATES}
    for rep, fold, ti, vi in split_folds(y):
        xa, xb, _, _ = fit_transform(train.iloc[ti], train.iloc[vi])
        seed = 2026 + rep*N_SPLITS + fold
        for lr in LEARNING_RATES:
            model = MLP(xa.shape[1], seed=seed)
            model.fit(xa, y[ti], lr, seed=17 + rep*N_SPLITS + fold)
            cv_ann[lr].append(metrics(y[vi], model.predict(xb))['acc'])

    xall, xtest, stats, test_audit = fit_transform(train, test)
    knn_test = {}; knn_times = {}
    for k in K_VALUES:
        pred = knn_predict(xall, y, xtest, k)
        knn_test[k] = metrics(truth, pred)
        timings = []
        for _ in range(35):
            t0 = time.perf_counter(); knn_predict(xall, y, xtest, k); timings.append(time.perf_counter()-t0)
        knn_times[k] = float(np.median(timings))*1000

    ann_test = {}; ann_losses = {}; ann_times = {}
    for lr in LEARNING_RATES:
        model = MLP(xall.shape[1], seed=2026)
        t0 = time.perf_counter(); ann_losses[lr] = model.fit(xall, y, lr, epochs=EPOCHS, seed=17)
        ann_times[lr] = time.perf_counter()-t0
        ann_test[lr] = metrics(truth, model.predict(xtest))

    best_k_cv = max(K_VALUES, key=lambda k: (np.mean(cv_knn[k]), -k))
    best_lr = max(LEARNING_RATES, key=lambda lr: (np.mean(cv_ann[lr]), lr))
    best_k_test = max(K_VALUES, key=lambda k: (knn_test[k]['acc'], -k))
    baseline = metrics(truth, np.zeros(len(truth), dtype=int))
    return locals()


def raw_audit(df):
    out = []
    for col in ['Pclass','Sex','Age','SibSp','Parch','Fare','Cabin','Embarked']:
        miss = int(df[col].isna().sum())
        if col in BOUNDS:
            _, _, invalid = cleaned_numeric(df, col)
            out.append([col, str(miss), str(int((invalid & ~df[col].isna().to_numpy()).sum())), '数值缺失/越界按拟合折中位数填补；缺失指示保留'])
        elif col in ALIASES:
            mapped = canonical(df[col], col)
            out.append([col, str(miss), str(int(mapped.isna().sum()-miss)), '统一别名；非法/空值按拟合折众数填补，并保留质量标记'])
        else:
            out.append([col, str(miss), '-', '保留是否有舱号 HasCabin；原始高基数舱号不直接编码'])
    return out


def make_styles():
    font = r'C:\Windows\Fonts\msyh.ttc'
    pdfmetrics.registerFont(TTFont('CN', font, subfontIndex=0))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleCN', fontName='CN', fontSize=26, leading=34, textColor=colors.HexColor('#17324D'), spaceAfter=7))
    styles.add(ParagraphStyle(name='SubCN', fontName='CN', fontSize=11, leading=16, textColor=colors.HexColor('#526579'), spaceAfter=4))
    styles.add(ParagraphStyle(name='H1CN', fontName='CN', fontSize=16, leading=22, textColor=colors.HexColor('#17324D'), spaceBefore=2, spaceAfter=8))
    styles.add(ParagraphStyle(name='H2CN', fontName='CN', fontSize=11, leading=16, textColor=colors.HexColor('#287D78'), spaceBefore=5, spaceAfter=4))
    styles.add(ParagraphStyle(name='BodyCN', fontName='CN', fontSize=8.7, leading=13.3, textColor=colors.HexColor('#263445'), spaceAfter=5))
    styles.add(ParagraphStyle(name='SmallCN', fontName='CN', fontSize=7.2, leading=10, textColor=colors.HexColor('#58677A'), spaceAfter=3))
    styles.add(ParagraphStyle(name='CallCN', fontName='CN', fontSize=9, leading=14, textColor=colors.HexColor('#17324D'), backColor=colors.HexColor('#EDF4F5'), borderColor=colors.HexColor('#B8D2D4'), borderWidth=.6, borderPadding=7, spaceBefore=4, spaceAfter=7))
    styles.add(ParagraphStyle(name='CodeCN', fontName='Courier', fontSize=6.5, leading=8.3, textColor=colors.HexColor('#263445'), backColor=colors.HexColor('#F4F6F8'), borderColor=colors.HexColor('#D4DDE5'), borderWidth=.4, borderPadding=5, spaceAfter=5))
    return styles


def build_report(result):
    tr = result['train']; te = result['test']; y = result['y']; truth = result['truth']
    cv_knn = result['cv_knn']; cv_curve = result['cv_curve']; cv_ann = result['cv_ann']
    knn_test = result['knn_test']; knn_times = result['knn_times']; ann_test = result['ann_test']
    ann_losses = result['ann_losses']; ann_times = result['ann_times']; best_k_cv = result['best_k_cv']
    best_k_test = result['best_k_test']; best_lr = result['best_lr']; baseline = result['baseline']
    styles = make_styles(); P = lambda s, st='BodyCN': Paragraph(s, styles[st])
    navy = colors.HexColor('#17324D')

    def table(data, widths, repeat=1, font=7.1):
        header_style = ParagraphStyle(name='TblHead'+str(len(data))+str(len(widths)), fontName='CN', fontSize=7.0, leading=9, textColor=colors.white)
        cell_style = ParagraphStyle(name='TblCell'+str(len(data))+str(len(widths)), fontName='CN', fontSize=font, leading=9.5, textColor=colors.HexColor('#31445A'))
        rows = [[Paragraph(str(v), header_style if i == 0 else cell_style) for v in row] for i,row in enumerate(data)]
        t = Table(rows, colWidths=widths, repeatRows=repeat, hAlign='LEFT')
        commands = [('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),('LINEBELOW',(0,0),(-1,-1),.35,colors.HexColor('#D5DEE6')),('BACKGROUND',(0,0),(-1,0),navy)]
        for i in range(2,len(rows),2): commands.append(('BACKGROUND',(0,i),(-1,i),colors.HexColor('#F3F6F8')))
        t.setStyle(TableStyle(commands)); return t

    class Chart(Flowable):
        def __init__(self, mode, data): super().__init__(); self.mode=mode; self.data=data; self.width=174*mm; self.height=78*mm
        def draw(self):
            c=self.canv; x=0; y0=0; w=self.width; h=self.height
            c.saveState(); c.setFillColor(colors.HexColor('#F7F9FB')); c.roundRect(x,y0,w,h,3,fill=1,stroke=0)
            left=35; right=w-12; bottom=24; top=h-34
            c.setStrokeColor(colors.HexColor('#D8E0E7')); c.setLineWidth(.5)
            if self.mode=='loss':
                vals=np.array(list(self.data.values())); low=max(0,float(vals.min())); high=float(vals.max()); high=max(high,low+.08)
                c.setFont('CN',8); c.setFillColor(navy); c.drawString(10,h-15,'训练集二元交叉熵（BCE）')
                for i in range(5):
                    yy=bottom+(top-bottom)*i/4; c.line(left,yy,right,yy); c.setFont('CN',6.5); c.setFillColor(colors.HexColor('#627187')); c.drawRightString(left-4,yy-2,f'{low+(high-low)*i/4:.2f}')
                palette=['#D85B4D','#D18B2D','#287D78','#3F69AE']
                for j,(lr,arr) in enumerate(self.data.items()):
                    p=c.beginPath(); col=colors.HexColor(palette[j]); c.setStrokeColor(col); c.setLineWidth(1.3)
                    n=len(arr)
                    for i,v in enumerate(arr):
                        xx=left+(right-left)*i/(n-1); yy=bottom+(top-bottom)*(v-low)/(high-low)
                        p.moveTo(xx,yy) if i==0 else p.lineTo(xx,yy)
                    c.drawPath(p)
                    lx=left+j*88; c.line(lx,top+8,lx+11,top+8); c.setFont('CN',6.5); c.setFillColor(navy); c.drawString(lx+14,top+5,f'lr={lr:g}')
                c.setFont('CN',6.5); c.setFillColor(navy); c.drawCentredString((left+right)/2,7,'Epoch（輪次）')
            else:
                ks=np.array(sorted(self.data)); vals=np.array([np.mean(self.data[k]) for k in ks]); lo=max(0.5,float(vals.min())-.04); hi=min(1,float(vals.max())+.03)
                c.setFont('CN',8); c.setFillColor(navy); c.drawString(10,h-15,'5 折分层交叉验证准确率（重复 5 次）')
                for i in range(5):
                    yy=bottom+(top-bottom)*i/4; c.line(left,yy,right,yy); c.setFont('CN',6.5); c.setFillColor(colors.HexColor('#627187')); c.drawRightString(left-4,yy-2,f'{lo+(hi-lo)*i/4:.2f}')
                p=c.beginPath(); c.setStrokeColor(colors.HexColor('#287D78')); c.setLineWidth(1.3)
                for i,(k,v) in enumerate(zip(ks,vals)):
                    xx=left+(right-left)*i/(len(ks)-1); yy=bottom+(top-bottom)*(v-lo)/(hi-lo)
                    p.moveTo(xx,yy) if i==0 else p.lineTo(xx,yy)
                    if k in K_VALUES:
                        c.setFillColor(colors.HexColor('#D85B4D')); c.circle(xx,yy,2.3,fill=1,stroke=0)
                c.drawPath(p); c.setFont('CN',6.5); c.setFillColor(navy); c.drawCentredString((left+right)/2,7,'邻居数 k（1 至 100）')
            c.restoreState()

    story=[]
    story += [Spacer(1,8*mm),P('数据分析方法 · 实验二','SubCN'),P('Titanic 生存预测','TitleCN'),P('KNN 与神经网络','SubCN'),P('姓名：王睿　　学号：202610411410','SmallCN'),Spacer(1,4*mm),HRFlowable(width='100%',thickness=2,color=colors.HexColor('#287D78')),Spacer(1,6*mm),P('实验摘要','H1CN')]
    summary=[['模型','参数选择依据','测试准确率','测试 F1'],['KNN',f'CV 选 k={best_k_cv}；测试最佳 k={best_k_test}',pct(knn_test[best_k_cv]['acc']),pct(knn_test[best_k_cv]['f1'])],['手写 NumPy 网络',f'CV 选学习率 {best_lr:g}',pct(ann_test[best_lr]['acc']),pct(ann_test[best_lr]['f1'])]]
    story += [table(summary,[35*mm,70*mm,30*mm,28*mm]),Spacer(1,5*mm),P(f'本次重新读取训练集 {len(tr)} 行、测试集 {len(te)} 行、教师真值 {len(truth)} 条。训练集中生还 {int(y.sum())} 人（{pct(y.mean())}），多数类基线测试准确率 {pct(baseline["acc"])}。选择超参数以训练集内部重复分层交叉验证为主，测试真值用于按题目要求的最终对比。','CallCN'),P('报告路线','H2CN'),P('01 数据污染识别与清洗 → 02 特征工程 → 03 KNN 对照实验 → 04 NumPy 神经网络 → 05 模型比较与结论 → 附录复现代码、环境和评分点映射。全流程不删除乘客行，训练、验证、测试的填补与标准化统计量严格分区拟合。','BodyCN'),PageBreak()]

    # Data inspection and cleaning audit.
    audit_train=raw_audit(tr); audit_test=raw_audit(te)
    story += [P('01 数据处理与特征工程','H1CN'),P('1.1 数据概况与数据质量','H2CN'),P('训练表有 445 行、9 列（含 Survived），测试表有 446 行、8 列，教师真值有 446 条。源表没有 PassengerId，因此最终测试指标依赖教师标签与测试表行序一一对应；这一对应关系无法由现有字段独立验证。','BodyCN')]
    story += [table([['数据集','行数','列数','Age 缺失','Cabin 缺失','Embarked 缺失'],['训练',len(tr),tr.shape[1],int(tr.Age.isna().sum()),int(tr.Cabin.isna().sum()),int(tr.Embarked.isna().sum())],['测试',len(te),te.shape[1],int(te.Age.isna().sum()),int(te.Cabin.isna().sum()),int(te.Embarked.isna().sum())]],[27*mm,23*mm,22*mm,30*mm,31*mm,33*mm]),Spacer(1,4),P('字段级缺失与异常审计','H2CN')]
    data=[['字段','训练原缺失','训练越界/未知','测试原缺失','测试越界/未知','处理方式']]
    for i,col in enumerate(['Pclass','Sex','Age','SibSp','Parch','Fare','Cabin','Embarked']):
        at=audit_train[i]; ae=audit_test[i]
        data.append([col,at[1],at[2],ae[1],ae[2],at[3]])
    story += [table(data,[19*mm,23*mm,26*mm,23*mm,27*mm,55*mm],font=6.6),Spacer(1,4),P('数据合法域按变量含义预先设定：Age [0,100]，Fare [0,600]，SibSp [0,8]，Parch [0,6]。超界值先标记再转缺失。取值边界覆盖训练集中合理有效范围，排除 -5、999、9999、99 等明显污染值，不据此推断 Titanic 乘客的真实分布。','SmallCN'),PageBreak()]

    story += [P('01 数据处理与特征工程（续）','H1CN'),P('1.2 类别别名归一与缺失处理','H2CN'),P('Pclass 将 1/First、2/Second、3/Third 映射为三个标准等级；0、4 等非法等级标记后按当前拟合分区众数补齐。Sex 去首尾空格并统一大小写，male/M/man 与 female/F/woman 映射为两类。Embarked 将 S/Southampton、C/Cherbourg、Q/Queenstown 归一；X 等未知值和空值按拟合分区众数填补，并保留未知指示。','BodyCN'),P('数值变量采用当前训练折中位数填补。缺失 Age 与越界 Age 共用 AgeMissing 指示；Fare 的越界单独保留 FareInvalid；SibSp 和 Parch 越界转为缺失后中位数补齐。Cabin 缺失比例很高，且船舱号为高基数类别，不直接 one-hot 展开，只保留 HasCabin 二元信息。任何填补值只从拟合分区计算，不查看验证集或测试集分布。','BodyCN'),P('1.3 清洗前后量化对照','H2CN')]
    pre=[['项目','训练清洗前','测试清洗前','清洗规则','清洗后']]
    pre += [['行数','445','446','不因缺失或异常删行','445 / 446'],['Age','缺失 90；越界 8','缺失 97；越界 7','越界转缺失，拟合折中位数填补','无空值，保留 AgeMissing'],['Fare','越界 6','越界 7','范围外转缺失，拟合折中位数填补','无空值，保留 FareInvalid'],['SibSp / Parch','越界 1 / 3','越界 2 / 3','范围外转缺失，中位数填补','无空值'],['Pclass','别名 First/Third；非法 1','别名 First/Third；非法 4','类别映射；非法按训练众数填补','固定 3 类编码 + 标记'],['Sex','大小写、空格、M/F 等别名','大小写、空格、M/F 等别名','字符串归一并映射','固定 2 类编码'],['Embarked','X 未知 3','X 未知 2；空缺 2','别名映射；未知/空值按众数填补','固定 C/Q 指示，S 为基准'],['Cabin','缺失 346（77.8%）','缺失 341（76.5%）','不展开稀疏船舱号','保留 HasCabin']]
    story += [table(pre,[26*mm,36*mm,36*mm,51*mm,24*mm],font=6.5),Spacer(1,4),P('训练与测试均保持原始行数。分类变量归一前后类别数明显减少，非法值不会作为新类别进入模型。最终模型矩阵没有 NaN/Inf；标准化时均值、标准差只在拟合分区计算，常量列的标准差按 1 处理。','CallCN'),PageBreak()]

    # Feature rationale and distribution.
    sex=tr.copy(); sex['SexClean']=canonical(sex.Sex,'Sex'); sex['PclassClean']=canonical(sex.Pclass,'Pclass')
    sexrates=sex.dropna(subset=['SexClean']).groupby('SexClean').Survived.agg(['count','sum','mean'])
    classrates=sex.dropna(subset=['PclassClean']).groupby('PclassClean').Survived.agg(['count','sum','mean'])
    story += [P('02 特征工程','H1CN'),P('2.1 描述性统计用于确定特征','H2CN'),P('训练集边际生还率显示性别与舱位等级存在明显关联，因此纳入性别、舱位及其交互项是有依据的特征设计。下表用于描述训练样本，不控制其他变量，也不代表因果关系。','BodyCN')]
    sr=[['性别','样本数','生还数','训练生还率']]+[[str(i),int(row['count']),int(row['sum']),pct(float(row['mean']))] for i,row in sexrates.iterrows()]
    cr=[['Pclass','样本数','生还数','训练生还率']]+[[str(i),int(row['count']),int(row['sum']),pct(float(row['mean']))] for i,row in classrates.iterrows()]
    story += [table(sr,[38*mm,30*mm,30*mm,40*mm]),Spacer(1,4),table(cr,[38*mm,30*mm,30*mm,40*mm]),Spacer(1,5),P('2.2 编码与数值尺度','H2CN'),P('Pclass 是有序但类别间距不等的变量，因此采用固定 one-hot，而不是将 1/2/3 当作等距连续值。Sex 使用二元指示，Embarked 使用 C、Q 两列，S 作基准组。数值列含 Age、SibSp、Parch、Fare、FamilySize 和 log(Fare per person)，最终所有特征以拟合折均值和标准差做 z-score 标准化，避免票价或家庭规模单独支配欧氏距离。','BodyCN'),PageBreak()]

    story += [P('02 特征工程（续）','H1CN'),P('2.3 特征增删及理由','H2CN'),P('最终采用 24 维特征，兼顾原始信息、缺失/污染信号、家庭规模和少量有解释依据的交互。原始 Cabin 舱号被舍弃是因为缺失超过四分之三且类别稀疏；HasCabin 保留是否存在舱号记录。姓名、票号和 PassengerId 不在所给文件中，不能虚构。','BodyCN')]
    frows=[['组别','变量','构造方式','保留理由']]
    desc={
        'Age':('范围清理后数值；折内中位数填补','年龄效应'), 'AgeMissing':('原缺失或越界标记','缺失/污染可能携带信息'),
        'IsChild':('Age < 12','儿童效应'), 'SibSp / Parch':('清理后的亲属数','分别保留原始计数'),
        'FamilySize':('SibSp + Parch + 1','同行规模'), 'IsAlone':('FamilySize = 1','独行状态'),
        'Fare':('范围清理后票价','票价信息'), 'FareInvalid':('Fare 缺失或越界','污染指示'),
        'LogFarePerPerson':('log(1 + Fare / FamilySize)','减弱票价长尾并按人均衡'),
        'Sex_female':('女性指示','主要区分信号'), 'Pclass_1/2/3':('固定 one-hot','不假定等级间距相等'),
        'PclassInvalid':('非法等级标记','保留修复记录'), 'Embarked_C/Q':('S 为基准的 one-hot','港口类别'),
        'EmbarkedUnknown':('未知/空值标记','保留数据质量信号'), 'HasCabin':('Cabin 非空','保留稀疏记录信号'),
        'Female_x_Class1/2/3':('女性指示 × 舱位 one-hot','性别与舱位效应可交互'),
        'Family_x_Class3':('FamilySize × 三等舱指示','家庭规模效应可能随舱位变化'),
        'Female_x_LogFare':('性别 × 人均对数票价','限制在少数可解释交互项'),
    }
    for name in FEATURES:
        group='数值/派生' if name in ['Age','AgeMissing','IsChild','SibSp','Parch','FamilySize','IsAlone','Fare','FareInvalid','LogFarePerPerson'] else ('交互' if '_x_' in name else '类别/质量')
        definition,reason=desc.get(name,(name,'维持固定输入列'))
        frows.append([group,name,definition,reason])
    story += [table(frows,[25*mm,38*mm,58*mm,48*mm],font=6.4),Spacer(1,4),P('没有使用测试标签进行特征筛选或填补。派生特征先由清洗后的训练分区与对应数据转换，再按训练分区缩放。当前设计的限制是交互项由先验解释选定，样本量 445 较小，复杂交互有过拟合风险，因此后续仍需通过训练内交叉验证判断模型稳定性。','SmallCN'),PageBreak()]

    # KNN.
    story += [P('03 KNN 部分实验','H1CN'),P('3.1 实验设置与评价指标','H2CN'),P('在标准化后的 24 维特征上计算欧氏距离，k 个最近邻按多数投票分类。训练、测试共用列顺序与特征规则。若遇到平票，以拟合训练集多数类处理。题目指定 k∈{3,5,7,11}，并补充训练集内部重复分层交叉验证，以估计参数对抽样的敏感性。','BodyCN'),P('准确率=(TP+TN)/N；生还类精确率=TP/(TP+FP)；生还类召回率=TP/(TP+FN)；F1 为精确率和召回率的调和平均。由于标签比例不平衡，准确率之外同时报告混淆矩阵与少数类召回率。测试时延为同一测试集批量预测的 35 次测量中位数，包含距离与投票，不包含数据读取及训练。','BodyCN')]
    kt=[['k','测试准确率','生还精确率','生还召回率','生还 F1','TN / FP / FN / TP','预测耗时 ms']]
    for k in K_VALUES:
        m=knn_test[k]; kt.append([k,pct(m['acc']),pct(m['precision']),pct(m['recall']),pct(m['f1']),f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}",f"{knn_times[k]:.3f}"])
    story += [table(kt,[15*mm,27*mm,27*mm,27*mm,22*mm,36*mm,25*mm],font=6.4),Spacer(1,4),P('训练内重复分层交叉验证','H2CN')]
    cvt=[['k','CV 准确率均值','标准差','测试集准确率','预测耗时中位数']]
    for k in K_VALUES:
        vals=cv_knn[k]; cvt.append([k,pct(float(np.mean(vals))),f'{np.std(vals,ddof=1)*100:.2f} pp',pct(knn_test[k]['acc']),f'{knn_times[k]:.3f} ms'])
    story += [table(cvt,[20*mm,38*mm,32*mm,38*mm,42*mm],font=7),Spacer(1,5),P(f'模型参数按训练集内 CV 准确率选择，结果为 k={best_k_cv}；测试集最高准确率对应 k={best_k_test}。为避免以测试标签反复调参，报告的“最终模型”按 CV 选择，测试表按题目要求完整呈现所有 k。测试集比较一旦用于选择模型，就不能再称为完全独立的无偏泛化估计。','CallCN'),PageBreak()]

    story += [P('03 KNN 部分实验（续）','H1CN'),P('3.2 k 过小与过大的影响','H2CN'),P('为解释 k 的偏差-方差变化，在同一组 5 折分层划分上计算 k=1 至 100 的训练内验证准确率，所有折内都重新拟合缺失值、类别填补和标准化。该曲线只用于训练集内部稳定性观察，不使用教师测试标签。','BodyCN'),Chart('knn',cv_curve),Spacer(1,4),P('曲线读法','H2CN'),P('k 很小时，预测受极少数局部样本影响，方差较大，对噪声和异常记录更敏感；k 增大后边界更平滑，准确率可能先提高。k 过大时邻域包含不同类别乘客，决策边界被过度平滑，少数类识别容易下降。图上候选的 k=3/5/7/11 与完整曲线的局部趋势一起呈现，单次折中几个样本的变化就可能改变准确率，因此还要看重复折间标准差。','BodyCN'),P('计算复杂度','H2CN'),P('KNN 几乎没有参数学习，但直接预测需要计算测试样本到训练集的距离。增加 k 不会显著增加距离计算，主要改变排序后取邻居与投票；对本数据规模，实测时延差异可能小于计时抖动，所以只作参考，不将亚毫秒级波动解释成性能优势。','SmallCN'),PageBreak()]

    # ANN details/results.
    story += [P('04 神经网络部分实验','H1CN'),P('4.1 结构与实现','H2CN'),P('使用 24-32-16-1 全连接结构，含两个隐藏层，每层宽度不超过 32。隐藏层采用 ReLU，输出层采用 Sigmoid，输出生还概率；损失为二元交叉熵，优化器为 mini-batch SGD，批量 32，训练 300 epoch。全部前向传播、损失、反向传播和参数更新均由 NumPy 编写，不调用 MLPClassifier 或其他高层网络模型。','BodyCN')]
    model=MLP(len(FEATURES)); arch=[['层/项目','设定','说明'],['输入层',f'{len(FEATURES)} 维','清洗与标准化后特征'],['隐藏层 1','32 单元，ReLU','He 初始化'],['隐藏层 2','16 单元，ReLU','He 初始化'],['输出层','1 单元，Sigmoid','输出生还概率 p'],['损失','Binary cross-entropy','阈值 0.5 转为类别'],['参数量',str(model.nparams),'全连接权重与偏置总数'],['优化','mini-batch SGD','batch=32，300 epoch'],['学习率','0.1 / 0.01 / 0.001 / 0.0001','仅改变学习率，其余设置一致'],['正则化','不使用','按作业要求固定设置']]
    story += [table(arch,[34*mm,58*mm,73*mm]),Spacer(1,5),P('4.2 前向传播与损失','H2CN'),P('对输入 x，h₁=ReLU(xW₁+b₁)，h₂=ReLU(h₁W₂+b₂)，z=h₂W₃+b₃，p=σ(z)。批内 BCE 为 −mean[y log(p)+(1−y)log(1−p)]。实现中用 logits 形式 mean[log(1+exp(z))−yz] 计算损失，数值上比直接 log(sigmoid(z)) 更稳定。','BodyCN'),P('4.3 反向传播','H2CN'),P('输出层误差 δ₃=(p−y)/m；梯度 ∂W₃=h₂ᵀδ₃，∂b₃=Σδ₃。逐层反传 δ₂=(δ₃W₃ᵀ)⊙I(z₂>0)，δ₁=(δ₂W₂ᵀ)⊙I(z₁>0)。相应权重梯度为 h₁ᵀδ₂ 与 xᵀδ₁，偏置梯度为批内误差求和。每批按 W←W−η∂W、b←b−η∂b 更新。','BodyCN'),PageBreak()]

    ann_table=[['学习率','CV 准确率均值','CV 标准差','测试准确率','生还精确率','生还召回率','F1','训练秒']]
    for lr in LEARNING_RATES:
        vals=cv_ann[lr]; m=ann_test[lr]
        ann_table.append([f'{lr:g}',pct(float(np.mean(vals))),f'{np.std(vals,ddof=1)*100:.2f} pp',pct(m['acc']),pct(m['precision']),pct(m['recall']),pct(m['f1']),f'{ann_times[lr]:.2f}'])
    story += [P('04 神经网络部分实验（续）','H1CN'),P('4.4 四组学习率实验结果','H2CN'),P(f'四组学习率使用相同网络结构、训练轮数、初始化、批量大小和数据划分，仅改变 η。训练内采用 5 折分层交叉验证重复 5 次估计稳定性；表中也报告用全训练集各训练一次后的教师测试集指标。选择学习率按 CV 均值，结果为 {best_lr:g}。','BodyCN'),table(ann_table,[17*mm,27*mm,22*mm,23*mm,23*mm,23*mm,18*mm,16*mm],font=6.0),Spacer(1,4),Chart('loss',ann_losses),Spacer(1,4),P('4.5 曲线解释','H2CN'),P('训练损失持续下降代表训练样本拟合改善，不等同于验证性能一定提高。学习率 0.1 若出现明显震荡，说明步长偏大；0.0001 曲线下降慢则说明 300 轮内优化不足；0.01 和 0.001 在下降速度与稳定性之间折衷。模型选择同时参照交叉验证均值和标准差，不只挑最低训练损失。','BodyCN'),P('学习率曲线反映训练集上的 BCE；测试准确率不是训练损失，也不用于绘图或反向更新。由于未逐 epoch 保存验证集曲线，本报告不根据训练曲线单独作过拟合断言。','SmallCN'),PageBreak()]

    # Comparison and conclusions.
    story += [P('05 模型比较与结论','H1CN'),P('5.1 测试集结果汇总','H2CN')]
    compare=[['模型','参数','CV 准确率均值','测试准确率','精确率','召回率','F1']]
    for name,param,cv,m in [('多数类基线','始终预测 0','-',baseline),('KNN',f'k={best_k_cv}',pct(float(np.mean(cv_knn[best_k_cv]))),knn_test[best_k_cv]),('NumPy 神经网络',f'lr={best_lr:g}',pct(float(np.mean(cv_ann[best_lr]))),ann_test[best_lr])]:
        compare.append([name,param,cv,pct(m['acc']),pct(m['precision']),pct(m['recall']),pct(m['f1'])])
    story += [table(compare,[34*mm,26*mm,31*mm,28*mm,25*mm,25*mm,22*mm],font=6.4),Spacer(1,4),P('5.2 混淆矩阵与错误类型','H2CN')]
    km=knn_test[best_k_cv]; am=ann_test[best_lr]
    cm=[['模型','TN 正确未生还','FP 误报生还','FN 漏报生还','TP 正确生还'],['KNN',km['tn'],km['fp'],km['fn'],km['tp']],['神经网络',am['tn'],am['fp'],am['fn'],am['tp']]]
    story += [table(cm,[35*mm,35*mm,35*mm,35*mm,35*mm]),Spacer(1,4),P(f'KNN 与神经网络的测试准确率分别为 {pct(km["acc"])} 与 {pct(am["acc"])}；相对多数类基线 {pct(baseline["acc"])} 的提升分别为 {100*(km["acc"]-baseline["acc"]):.1f} 与 {100*(am["acc"]-baseline["acc"]):.1f} 个百分点。两模型的差异还需结合精确率和召回率判断：精确率高意味着预测生还更可信，召回率高意味着漏掉的生还者更少。','BodyCN'),P('5.3 哪种模型更适合这份数据？','H2CN'),P(f'在当前 445 条训练记录、24 维人工特征下，CV 选出的 KNN k={best_k_cv} 和神经网络学习率 {best_lr:g} 可作为两种有效方案。KNN 参数少、解释与复现容易；小样本下无需学习大量权重。神经网络可表达非线性组合，但对初始化和学习率更敏感。本次结果若只有很小的准确率差异，不应表述为统计显著优越；实际选择取决于更重视整体正确还是识别生还者。','CallCN'),PageBreak()]

    story += [P('05 模型比较与结论（续）','H1CN'),P('局限与可改进实验','H2CN'),P('第一，数据没有乘客 ID，教师真值仅能按行序假设对齐。第二，合法范围是清洗规则而非历史资料的真值，边界可做敏感性检验。第三，数据量仅 445 行，交叉验证重复间并非完全独立，标准差不等于置信区间。第四，特征交互由领域假设构造，需在更多样本或外层验证中检验。第五，测试真值按题目要求用于 KNN/神经网络完整对照；若据测试表现挑最终模型，之后不能再把它称为无偏测试。','BodyCN'),P('最终结论','H2CN'),P(f'清洗保留全部训练/测试记录，按折内统计量处理缺失和污染；KNN 与 NumPy 网络均在统一 24 维标准化特征上评估。KNN 最终选参以重复分层交叉验证为准，神经网络学习率也以同样的训练内 CV 流程确定。测试集用于题目要求的各候选结果汇总。结论仅适用于给定 XLSX 数据、上述范围规则和固定随机种子。','BodyCN'),P('数据与标签边界','H2CN'),P('测试真值没有 PassengerId，不能独立验证测试行序与标签表一致。训练集标签用于训练与交叉验证；教师真值仅用于最终测试指标计算。报告中的描述性统计、参数选择和预处理不使用测试标签。','SmallCN'),PageBreak()]

    # Reproducibility appendices.
    story += [P('附录 A 清洗规则与类别映射','H1CN'),table([['字段','接受值/别名','标准值','非法/缺失处理'],['Pclass','1/First；2/Second；3/Third','1/2/3','拟合折众数补齐，另加 PclassInvalid'],['Sex','male/M/man；female/F/woman','male/female','未知按拟合折众数补齐'],['Embarked','S/Southampton；C/Cherbourg；Q/Queenstown','S/C/Q','未知/缺失按拟合折众数补齐并加 EmbarkedUnknown'],['Age','[0,100]','连续数值','中位数填补；AgeMissing 标记'],['Fare','[0,600]','连续数值','中位数填补；FareInvalid 标记'],['SibSp','[0,8]','非负计数','中位数填补'],['Parch','[0,6]','非负计数','中位数填补'],['Cabin','原始舱号','HasCabin=0/1','不保留高基数原值']], [25*mm,65*mm,30*mm,60*mm],font=6.7),Spacer(1,6),P('归一化公式','H2CN'),P('每个输入列使用拟合分区的 μ 和 σ 计算 z=(x−μ)/σ；σ=0 时将分母置为 1。交叉验证每折单独学习 μ、σ 与中位数/众数，最终训练-测试转换仅由完整训练集拟合。','BodyCN'),P('类别基准组','H2CN'),P('Pclass 使用 3 个 one-hot 列；Sex_female 为单一指示；Embarked 省略 S 指示作为参考组，保留 C 与 Q 两列。此编码保证验证与测试始终具有同一输入列顺序。','BodyCN'),PageBreak()]

    story += [P('附录 B 实验流程与复现参数','H1CN'),table([['步骤','实现内容','关键约束'],['1 读取','训练 445×9、测试 446×8、教师真值 446×1','测试真值按行序对齐假设'],['2 审计','缺失、越界、类别别名、非法类别逐列计数','原始文件保留，不删行'],['3 清洗','范围裁剪为缺失；中位数/众数填补','只拟合当前训练分区'],['4 特征','固定 24 维原始/派生/one-hot/交互特征','列顺序固定'],['5 标准化','训练分区 z-score','验证/测试只 transform'],['6 KNN','k=3/5/7/11；欧氏距离；多数投票','CV选择，测试表按要求汇报'],['7 MLP','24-32-16-1；ReLU/ReLU/Sigmoid；BCE','NumPy 手写，300 epochs'],['8 学习率','0.1 / 0.01 / 0.001 / 0.0001','除 η 外配置相同'],['9 稳定性','5折分层 × 5次重复','重复分数非独立样本'],['10 最终评估','统一测试集准确率、P/R/F1、混淆矩阵','标签不用于参数训练']], [24*mm,85*mm,71*mm],font=6.8),Spacer(1,6),P('随机种子与软件','H2CN'),P(f'留出划分不用于选参；重复交叉验证 seed=42；最终 MLP 初始化 seed=2026、mini-batch shuffle seed=17；CV 网络种子由 repeat 与 fold 编号确定。Python {sys.version.split()[0]}，NumPy {np.__version__}，pandas {pd.__version__}，ReportLab {__import__("reportlab").Version}。','BodyCN'),P('运行方式','H2CN'),P('随附 Python 文件可在同一环境重建结果。默认从 C:/Users/1/Desktop/数据分析方法 读取三份 XLSX，也可将数据目录作为第一个命令行参数传入。','CallCN'),PageBreak()]

    story += [P('附录 C 核心代码摘录','H1CN'),P('类别归一、范围处理与拟合折统计量','H2CN'),P('<font name="Courier">def fit_stats(fit_df):<br/>    medians = {}<br/>    modes = {}<br/>    for col in NUMS:<br/>        clean, _, _ = cleaned_numeric(fit_df, col)<br/>        medians[col] = clean.median()<br/>    for col in CATS:<br/>        clean = canonical(fit_df[col], col).dropna()<br/>        modes[col] = clean.mode().iloc[0]<br/>    return {"medians": medians, "modes": modes}</font>','CodeCN'),P('KNN 统一预测函数','H2CN'),P('<font name="Courier">d2 = ||xq||^2 + ||xfit||^2 - 2 * xq @ xfit.T<br/>neighbors = argpartition(d2, k - 1)[:, :k]<br/>positive_votes = yfit[neighbors].sum(axis=1)<br/>prediction = majority_vote(positive_votes, k)</font>','CodeCN'),P('手写网络关键反向传播','H2CN'),P('<font name="Courier">dz_out = (sigmoid(logits) - y_batch) / batch_size<br/>dW_out = hidden2.T @ dz_out<br/>delta2 = (dz_out @ W_out.T) * (z2 &gt; 0)<br/>delta1 = (delta2 @ W2.T) * (z1 &gt; 0)<br/>W -= learning_rate * gradient</font>','CodeCN'),P('完整可运行代码随报告一并提供，包含输入校验、污染审计、折内标准化、KNN/ANN 实验、训练曲线和 PDF 生成；本摘录用于定位关键算法，不替代完整脚本。','BodyCN'),P('结果复核清单','H2CN'),P('报告中的样本量来自当前 XLSX；每个模型指标由统一的 truth 数组与 test predictions 直接计算；所有 CV 结果使用 train 标签和训练折内预处理；每次最终网络拟合都记录 300 个 epoch 的训练 BCE。','BodyCN'),PageBreak()]

    story += [P('附录 D 作业要求对应表','H1CN'),table([['作业要求','本报告位置','验证证据'],['污染、缺失与规则自定','第 1 章 / 附录 A','逐字段计数、合法域与别名映射'],['清洗前后行数/缺失/类别对照','第 1.3 节','量化对照表；保留全部样本'],['特征工程说明与去留依据','第 2 章 / 附录 A','24 维特征字典及逐项理由'],['KNN k=3/5/7/11 对照','第 3 章','统一预处理、指标、混淆矩阵、时延'],['小 k 与大 k 后果','第 3.2 节','1-100 邻居数的重复 CV 曲线'],['不用 MLPClassifier','第 4 章 / 随附源码','NumPy 前向、反向传播和梯度更新'],['两层以内且每层≤32','第 4.1 节','24-32-16-1，参数量列明'],['四种学习率与 loss 曲线','第 4.4 节','同图、同初始化/数据/轮数'],['比较结论与适用条件','第 5 章','基线、P/R/F1、混淆矩阵与局限'],['复现脚本与版本/种子','附录 B/C','独立 Python 源码可重跑'],['姓名与学号','封面','王睿 / 202610411410']], [48*mm,42*mm,90*mm],font=6.7),Spacer(1,8),P('实验报告结束','H2CN')]

    def footer(c, doc):
        c.saveState(); w,h=A4
        if doc.page > 1:
            c.setStrokeColor(colors.HexColor('#D8E0E7')); c.line(18*mm,16*mm,w-18*mm,16*mm)
            c.setFont('CN',7); c.setFillColor(colors.HexColor('#68778A'))
            c.drawString(18*mm,10*mm,'数据分析方法 · Titanic 生存预测')
            c.drawRightString(w-18*mm,10*mm,str(doc.page))
        c.restoreState()
    doc=SimpleDocTemplate(str(PDF_PATH),pagesize=A4,rightMargin=18*mm,leftMargin=18*mm,topMargin=15*mm,bottomMargin=21*mm,title='实验二：Titanic KNN 与神经网络生存预测',author='王睿')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)


if __name__ == '__main__':
    for p in (TRAIN_PATH, TEST_PATH, TRUTH_PATH):
        if not p.exists(): raise FileNotFoundError(p)
    result=run_experiments()
    build_report(result)
    print('PDF:', PDF_PATH)
    print('rows/features:', len(result['train']), len(result['test']), len(FEATURES))
    print('KNN_CV:', {k:(round(float(np.mean(v)),4),round(float(np.std(v,ddof=1)),4)) for k,v in result['cv_knn'].items()}, 'SELECTED',result['best_k_cv'],'TEST_BEST',result['best_k_test'])
    print('KNN_TEST:', {k:result['knn_test'][k] for k in K_VALUES})
    print('ANN_CV:', {lr:(round(float(np.mean(v)),4),round(float(np.std(v,ddof=1)),4)) for lr,v in result['cv_ann'].items()}, 'SELECTED',result['best_lr'])
    print('ANN_TEST:', result['ann_test'])
    print('LOSS_ENDS:', {lr:(round(v[0],4),round(v[-1],4)) for lr,v in result['ann_losses'].items()})
