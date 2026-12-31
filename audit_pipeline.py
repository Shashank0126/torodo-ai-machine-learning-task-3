import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, recall_score
from patch_features import patch_features

ann = pd.read_csv('annotations.csv')
piv = ann.pivot(index='image_id', columns='inspector', values='label')
meta = ann.groupby('image_id').agg({'batch': 'first', 'entry_method': lambda x: ','.join(sorted(set(x)))})
df = piv.join(meta).sort_index()

unusable = {'patch_0016', 'patch_0102', 'patch_0158'}
gold_dups = {'patch_0049', 'patch_0145', 'patch_0146', 'patch_0261', 'patch_0285', 'patch_0446'}
remove_ids = unusable | gold_dups

df_clean = df.drop(index=list(remove_ids)).copy()

def house_rule(row):
    vals = [v for v in [row['A'], row['B'], row['C']] if pd.notna(v)]
    counts = pd.Series(vals).value_counts()
    if len(counts) == 1 or counts.iloc[0] > counts.iloc[1]:
        return counts.index[0]
    return row['A'] if pd.notna(row['A']) else counts.index[0]

df_clean['house_rule'] = df_clean.apply(house_rule, axis=1)

X = np.vstack([patch_features(os.path.join('images/train', iid + '.png')) for iid in df_clean.index])
y = df_clean['house_rule'].values

clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
probs = cross_val_predict(clf, X, y, cv=skf, method='predict_proba')
clf.fit(X, y)
classes = clf.classes_

class_to_idx = {c: i for i, c in enumerate(classes)}
df_clean['given_prob'] = [probs[i, class_to_idx[y[i]]] for i in range(len(y))]
pred_idx = np.argmax(probs, axis=1)
df_clean['model_pred'] = classes[pred_idx]
df_clean['model_conf'] = probs[np.arange(len(y)), pred_idx]

# Save flagged_contact_sheet.png for top 65 lowest given_prob
flagged = df_clean.sort_values('given_prob').head(65)
fig, axes = plt.subplots(13, 5, figsize=(15, 39))
for idx, (iid, row) in enumerate(flagged.iterrows()):
    ax = axes[idx // 5, idx % 5]
    img = Image.open(os.path.join('images/train', iid + '.png')).convert('L')
    ax.imshow(img, cmap='gray', vmin=0, vmax=255)
    b = row['batch']
    hr = row['house_rule']
    mp = row['model_pred']
    mc = row['model_conf']
    ax.set_title(f"{iid} (B{b})\nHR:{hr} | M:{mp} ({mc:.2f})", fontsize=8)
    ax.axis('off')
plt.tight_layout()
plt.savefig('flagged_contact_sheet.png', dpi=120)
plt.close()
print('Saved flagged_contact_sheet.png')

# Fix Batches 7 and 8 by shifting A by +1 row
df_fixed = df.copy()
for b in [7, 8]:
    mask = df_fixed['batch'] == b
    df_fixed.loc[mask, 'A'] = df_fixed.loc[mask, 'A'].shift(1)

df_fixed_clean = df_fixed.drop(index=list(remove_ids)).copy()
df_fixed_clean['final_label'] = df_fixed_clean.apply(house_rule, axis=1)

# Build label_audit.csv (all removed patches + all 65 flagged patches)
audit_rows = []
for iid in sorted(remove_ids):
    r = df.loc[iid]
    lg = f"A={r['A'] if pd.notna(r['A']) else ''};B={r['B'] if pd.notna(r['B']) else ''};C={r['C'] if pd.notna(r['C']) else ''}"
    hr = house_rule(r)
    reason = 'Unusable dark frame (mean < 5, std < 3)' if iid in unusable else 'Exact pixel duplicate of gold set image'
    audit_rows.append({
        'image_id': iid,
        'labels_given': lg,
        'house_rule_label': hr,
        'model_suggestion': '',
        'model_confidence': '',
        'final_label': '',
        'action': 'removed',
        'reason': reason
    })

for iid, r in flagged.iterrows():
    lg = f"A={r['A'] if pd.notna(r['A']) else ''};B={r['B'] if pd.notna(r['B']) else ''};C={r['C'] if pd.notna(r['C']) else ''}"
    hr = r['house_rule']
    fl = df_fixed_clean.loc[iid, 'final_label']
    if fl != hr:
        action = 'relabelled'
        reason = f"Batch {r['batch']} 1-row shift in Inspector A paper-sheet transcription; aligned A(+1) and re-applied house rule"
    else:
        action = 'kept'
        reason = 'Reviewed by eye; house-rule label matches visual features or minor borderline ambiguity'
    audit_rows.append({
        'image_id': iid,
        'labels_given': lg,
        'house_rule_label': hr,
        'model_suggestion': r['model_pred'],
        'model_confidence': round(float(r['model_conf']), 4),
        'final_label': fl,
        'action': action,
        'reason': reason
    })

pd.DataFrame(audit_rows).to_csv('label_audit.csv', index=False)
print('Saved label_audit.csv with', len(audit_rows), 'rows')

# Save clean_labels.csv
clean_out = df_fixed_clean[['final_label']].reset_index()
clean_out.to_csv('clean_labels.csv', index=False)
print('Saved clean_labels.csv with', len(clean_out), 'rows')

# Evaluate on gold set
gold = pd.read_csv('gold_labels.csv')
X_gold = np.vstack([patch_features(os.path.join('images/gold', iid + '.png')) for iid in gold['image_id']])
y_gold = gold['label'].values

def eval_set(name, X_tr, y_tr):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=42))
    m.fit(X_tr, y_tr)
    yp = m.predict(X_gold)
    mf1 = f1_score(y_gold, yp, average='macro')
    rec = recall_score(y_gold, yp, labels=classes, average=None)
    rec_dict = {c: round(float(r), 4) for c, r in zip(classes, rec)}
    print(f"{name} (n={len(y_tr)}): macro-F1 = {mf1:.4f} | recall = {rec_dict}")

eval_set('(a) House-rule', X, df_clean['house_rule'].values)
unan_mask = df_clean.apply(lambda r: len({v for v in [r['A'], r['B'], r['C']] if pd.notna(v)}) == 1, axis=1)
eval_set('(b) Unanimous-only', X[unan_mask], df_clean.loc[unan_mask, 'house_rule'].values)
eval_set('(c) Cleaned (shift-fixed)', X, df_fixed_clean['final_label'].values)
