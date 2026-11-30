"""Eight-page source-audited nutrition extension report from executed results only."""
from pathlib import Path
from xml.sax.saxutils import escape
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate,Paragraph,Table,TableStyle,Image,Spacer,PageBreak
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'outputs/nutrition_v1';OUT=ROOT/'output/pdf';OUT.mkdir(exist_ok=True)
fonts=next((ROOT/'.venv/lib').glob('python*/site-packages/matplotlib/mpl-data/fonts/ttf'));pdfmetrics.registerFont(TTFont('DV',str(fonts/'DejaVuSans.ttf')));pdfmetrics.registerFont(TTFont('DVB',str(fonts/'DejaVuSans-Bold.ttf')));pdfmetrics.registerFontFamily('DV',normal='DV',bold='DVB',italic='DV',boldItalic='DVB')
NAVY=colors.HexColor('#173e61');TEAL=colors.HexColor('#187b65');LIGHT=colors.HexColor('#edf3f8');W=A4[0]-84
styles=getSampleStyleSheet()
for name,font,size,lead,color in [('B','DV',9.1,13,NAVY),('H','DVB',17,22,NAVY),('S','DVB',11,15,TEAL),('Small','DV',7.8,10.8,NAVY),('C','DV',7.8,10.5,NAVY),('CH','DVB',7.8,10.5,colors.white)]:styles.add(ParagraphStyle(name=name,fontName=font,fontSize=size,leading=lead,textColor=color,spaceAfter=7))
story=[]
def p(t,s='B'):return Paragraph(t,styles[s])
def add(t,s='B'):story.append(p(t,s))
def title(t,desc=''):add(t,'H');add(desc) if desc else None
def tbl(headers,rows,widths=None):
 cells=[[p(escape(str(v)),'CH') for v in headers]]+[[p(escape(str(v)),'C') for v in r] for r in rows];t=Table(cells,colWidths=widths or [W/len(headers)]*len(headers),repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#d6e0e9'))]));story.append(t);story.append(Spacer(1,8))
def im(path,width=W):
 iw,ih=ImageReader(str(path)).getSize();story.append(Image(str(path),width=width,height=width*ih/iw));story.append(Spacer(1,7))
def page():story.append(PageBreak())
def f(x):return f'{float(x):.4f}'
labels={'wheat_protein':'Wheat protein','wheat_moisture':'Wheat moisture','corn_starch':'Corn starch','corn_oil':'Corn oil','tecator_fat':'Tecator meat fat'}
metrics=pd.read_csv(DATA/'metrics.csv');final=metrics[metrics.study=='final'];robust=pd.read_csv(DATA/'robustness_mode/metrics.csv');growth=pd.read_csv(DATA/'learning_curve_summary.csv');nested=pd.read_csv(DATA/'nested_cv_summary.csv');intervals=pd.read_csv(DATA/'conditional_paired_intervals.csv');selection=json.loads((DATA/'selected_pipelines.json').read_text());manifest=json.loads((DATA/'dataset_manifests.json').read_text());meta=json.loads((DATA/'metadata.json').read_text());v=json.loads((DATA/'verification.json').read_text());rv=json.loads((DATA/'robustness_mode/verification.json').read_text())
# 1
add('HyperGrain-AI nutrition extension','H');add('New datasets, new pipelines and actual training results','S');add('NIT Raipur | 30 November 2026 | Research benchmark report','Small')
add('The framework now trains separate models for corn starch, corn oil and chemically measured meat fat, alongside new wheat protein/moisture models. Starch is a carbohydrate component, not total carbohydrate; oil is not relabelled as total fat. Corn and meat data are not combined with wheat.')
add('Matched clean-holdout results','S')
rows=[]
for task,label in labels.items():
 b=final[(final.task==task)&(final.pipeline=='Before: PLSR')].iloc[0];a=final[(final.task==task)&(final.pipeline=='After: OOF ensemble')].iloc[0]
 rows.append([label,str(int(a.training_rows)),f'{int(a.test_rows)} / {int(a.test_groups)}',f(b.Rp2),f(a.Rp2),f(b.RMSEP),f(a.RMSEP)])
tbl(['Task','Train rows','Test rows / groups','Before R2','After R2','Before RMSEP','After RMSEP'],rows,[85,47,73,70,70,83,W-428])
add('Before is a training-CV-tuned PLSR baseline. Wheat retains SNV / original first-derivative preprocessing; new food baselines use raw spectra. After is the training-selected convex out-of-fold ensemble. Both use the same calibration/test IDs within each task. Units are unchanged source composition units; fat is percent by chemical analysis.','Small')
add('What is new in the implementation','S')
tbl(['Component','Implemented improvement'],[
 ['Accuracy pipeline','Ten spectral transforms, fold-local top-50 wavelength selection or PCA/all bands, target normalization, five regression families, and a convex ensemble of three family winners.'],
 ['Robustness pipeline','A separately tuned raw-PCA denoiser followed by spectroscopy preprocessing and regression; selected using clean/noisy training CV with a prespecified clean-error guard.'],
 ['Validation and artifacts','Group-aware nested CV, duplicate-overlap control, stored model objects and raw predictions, paired-bootstrap intervals, real-data learning curves, actual inference command and instrument-transfer experiments.']],[110,W-110])
add('<b>Important:</b> the largest point gains are in the new food benchmarks. The wheat protein uncertainty interval includes no improvement. Clean accuracy does not imply noise immunity, transfer to another instrument, or extrapolation to higher fat concentrations. Those failure cases are shown later.','Small')
page()
# 2
title('1. Dataset provenance and leakage audit')
tbl(['Dataset','Verified contents and protocol'],[
 ['Existing wheat','150 source rows, 141 bands from 950-1650 nm. The frozen 120/30 measured split is retained. Its holdout was exposed in earlier project iterations, so new wheat results are exploratory.'],
 ['Eigenvector / Cargill corn','80 source sample rows, 700 channels at 1100-2498 nm. Main models use m5 spectra only, with a fixed 64/16 split. Labels were read from the MAT archive: Moisture, Oil, Protein, Starch. The freshly downloaded archive matches the earlier unused corn.mat exactly.'],
 ['Tecator meat fat','240 raw records with 100 raw absorbance channels. The supplied 22 PCA columns are excluded. The official source partition has 172 calibration records, 43 interpolation-test records, 8 high-fat extrapolation records and 17 protein-extrapolation records.'],
 ['Tecator duplicate protection','Calibration/test overlap exists. Grouping equal full moisture/fat/protein reference triplets conservatively excludes 14 calibration rows, leaving 158 training rows in 136 proxy groups. All official 43 test rows remain, with 42 proxy groups. No exact training/test spectrum duplicate remains.']],[123,W-123])
add('Why the grouping matters','S')
add('Tecator biological lot IDs are not supplied. Equal reference triplets are a conservative repeat proxy and may merge distinct samples with the same rounded chemistry. Inner/outer CV keeps those groups together. Primary scores average predictions within test proxy groups; row-level predictions and scores are also retained. No difficult test row was removed based on prediction error.')
add('Targets, units and source permissions','S')
add('Corn starch and oil retain the provided composition scale; concentration basis and detailed assays are not specified in the archive. Fat percentages in Tecator are analytically measured. Source datasets have different food matrices and wavelength ranges; a corn/meat model is not a validated wheat starch/fat model.')
add('Source links and hashes','S')
add('<link href="https://eigenvector.com/resources/data-sets/" color="#173e61">Eigenvector data archive: eigenvector.com/resources/data-sets/</link>','Small')
add('<link href="https://lib.stat.cmu.edu/datasets/tecator" color="#173e61">Tecator original source: lib.stat.cmu.edu/datasets/tecator</link>','Small')
download=json.loads((ROOT/'data/external_verified/download_manifest.json').read_text())
for key in ['corn','tecator']:add(escape(key+' SHA-256: '+download[key]['sha256']),'Small')
add('Tecator instrument/company acknowledgement: Tecator Infratec Food and Feed Analyzer, Tecator AB. Its full permission note is preserved in tecator.txt; it requires that note for redistribution and records publication acknowledgement/preprint requests. Corn is downloadable from its publisher, but no general redistribution license was located; an additional raw corn copy is excluded from the new delivery archive.','Small')
page()
# 3
title('2. The new training pipelines')
add('Accuracy mode: all preprocessing, wavelength ranking/PCA, input scaling and target normalization are fitted within each training fold. Group CV selects the best configuration per family. The top three families are refitted and combined with nonnegative weights summing to one. Weights use training out-of-fold predictions with a fixed regularizer, never holdout targets.')
add('Candidate families: PLSR, Ridge, RBF SVR, RBF Kernel Ridge and a dimension-scaled Gaussian process. Feature branches use all transformed channels, the 50 most training-correlated channels, or 10 PCA scores. Multi-view input concatenates smoothed spectra plus first and second channel derivatives. No unmeasured wavelengths are created.')
add('Actual final ensemble members','S')
rows=[]
for task,label in labels.items():
 d=selection[task+'__final']
 for spec,weight in zip(d['ensemble_members'],d['weights']):
  prep=spec['preprocessing'].replace('wheat_first','SG first derivative 11 / degree 2').replace('_',' ')
  rows.append([label,spec['model']+'; '+prep+'; '+spec['features'],f'{weight:.4f}'])
tbl(['Task','Training-selected member','Weight'],rows,[94,W-153,59])
add('Denoised robustness mode','S')
add('A raw-spectrum PCA reconstruction is learned inside training folds before spectroscopy transforms and regression. Rank (3/5/8/12/20), preprocessing and regression parameters are chosen by mean validation MSE over clean, 0.1% and 0.5% Gaussian-noise scenarios. A fixed 1.5x guard limits clean CV error relative to the best clean denoised candidate. This is a separate operating policy, not a test-selected replacement for accuracy mode.','Small')
add('The legacy internal name wheat_first denotes a generic SG(11-point, degree-2, first derivative) transform; applying it to corn does not import wheat data. Derivatives in the new generic pipelines use channel spacing; Tecator channel positions are only nominally known. Exact parameters and fold group IDs are in selected_pipelines.json and the YAML configurations.','Small')
page()
# 4
title('3. Actual predictions on the new targets','Each panel compares models trained only on that food task. Corn main results use m5; meat fat uses the protected interpolation split. No target is inferred by a simulation formula.')
im(DATA/'publication_figures/external_nutrient_predictions.png')
rows=[]
for task in ['corn_starch','corn_oil','tecator_fat']:
 for model,short in [('Before: PLSR','PLSR'),('After: OOF ensemble','Ensemble')]:
  r=final[(final.task==task)&(final.pipeline==model)].iloc[0];rows.append([labels[task],short]+[f(r[m]) for m in ['Rp2','RMSEP','MAE','RPD','RPIQ','Bias']])
tbl(['Task','Model','R2','RMSEP','MAE','RPD','RPIQ','Bias'],rows,[75,65,60,64,64,60,60,W-448])
add('Metric definitions','S')
add('R2 = 1 - squared prediction error / reference variation. RMSEP is root mean squared prediction error; MAE is mean absolute error. Bias is mean(prediction - reference). RPD = sample SD(reference, ddof=1)/RMSEP; RPIQ = reference interquartile range/RMSEP. RPD is not capped. Errors use source content units; fat errors are percentage points. R2 is not classification accuracy.')
add('Holdout interpretation','S')
add('Corn has only 16 test rows per target; Tecator has 43 test spectra in 42 conservative reference groups. Small, same-source benchmarks can yield excellent interpolation scores while still failing outside their training distribution. Raw sample-level predictions, row-level metrics and grouped metrics are exported so those results can be checked.')
add('The wheat updates use the same 30 measured test IDs as earlier work. These five targets were trained separately. Their raw RMSEP values should not be ranked against each other as if the content scales and variances were equal.','Small')
page()
# 5
title('4. Growth with genuinely measured data','Training groups increase; no synthetic training observations are used in these new experiments. Each subset independently repeats pipeline selection using its own calibration labels.')
im(DATA/'publication_figures/real_learning_curves.png')
rows=[]
for task,label in labels.items():
 n=growth[growth.task==task].training_groups.max();g=growth[(growth.task==task)&(growth.training_groups==n)];b=g[g.pipeline=='Before: PLSR'].iloc[0];a=g[g.pipeline=='After: OOF ensemble'].iloc[0]
 rows.append([label,int(n),f'{b.Rp2_mean:.3f} +/- {b.Rp2_std:.3f}',f'{a.Rp2_mean:.3f} +/- {a.Rp2_std:.3f}',f'{a.RMSEP_mean:.3f} +/- {a.RMSEP_std:.3f}'])
tbl(['Task','Largest real group N','Before R2','After R2','After RMSEP'],rows,[94,74,114,114,W-396])
add('Means and sample SD use three controlled subset seeds on the same fixed test groups, not three independently collected test datasets. Wheat sizes are 30/60/90/120; corn sizes 16/32/48/64; Tecator sizes 30/60/90/136 proxy groups. A Tecator group can contain repeated spectra, so its calibration row count can exceed its group count.','Small')
add('Fluctuations and poor small-sample results remain visible. Larger datasets were not manufactured from the other foods. Learning curves measure this benchmark protocol, not a guarantee that every future increase in N improves performance.','Small')
page()
# 6
title('5. Nested validation and uncertainty')
add('Each full process is repeated in three outer calibration-group folds. Preprocessing/model selection and ensemble weights are learned again inside each outer training fold. These are calibration-side CV results, separate from final holdout scores. The optimized inner OOF scores used to select configurations and weights are not unbiased performance estimates.')
rows=[]
for task,label in labels.items():
 g=nested[nested.task==task];b=g[g.pipeline=='Before: PLSR'].iloc[0];a=g[g.pipeline=='After: OOF ensemble'].iloc[0];rows.append([label,f'{b.R2CV_mean:.3f} +/- {b.R2CV_std:.3f}',f'{a.R2CV_mean:.3f} +/- {a.R2CV_std:.3f}',f'{b.RMSECV_mean:.3f}',f'{a.RMSECV_mean:.3f}'])
tbl(['Task','Before CV R2','After CV R2','Before CV RMSE','After CV RMSE'],rows,[94,114,114,94,W-416])
add('Paired holdout-group bootstrap intervals','S')
rows=[]
for _,r in intervals.iterrows():rows.append([labels[r.task],f(r.lower_95),f(r.upper_95),'Includes zero' if r.lower_95<=0<=r.upper_95 else 'Below zero'])
tbl(['Task','95% lower','95% upper','RMSEP after - before'],rows,[118,105,105,W-328])
add('Negative differences favor the new ensemble. These percentile intervals resample test groups with both models paired, conditional on the fitted models and this particular holdout. They do not include training uncertainty, new-instrument variation or dataset-selection effects. The wheat protein interval includes no improvement; point estimates alone do not establish a significant gain. Multiple exploratory comparisons are not a confirmatory trial.','Small')
add('Verification completed','S')
add(f"{escape((ROOT/'outputs/nutrition_tests.txt').read_text().strip())}",'Small')
add(f"Independent audits reconstructed {v['metric_rows_recomputed']} main metric rows, {v['transfer_rows_recomputed']} transfer rows, and {rv['metric_rows_recomputed']} denoised-mode rows from stored predictions/models. Labels and heldout groups are unchanged. All selected model coefficients and PLS diagnostics were finite. There are 80 main fitted artifacts, 20 denoised artifacts and 2 paired transfer maps (102 total).",'Small')
add('Some unselected PLS candidates produced deflation runtime warnings in the search log. The selected saved models and their predictions were explicitly audited for finiteness rather than treating successful script execution as scientific validation.','Small')
page()
# 7
title('6. Clean accuracy versus noise tolerance','An accuracy-optimized pipeline is not automatically noise-robust. This panel retains the unfavorable accuracy-ensemble results and the independently training-selected denoised policy.')
im(DATA/'publication_figures/noise_sensitivity_three_modes.png')
noise=pd.read_csv(DATA/'three_mode_noise_summary.csv');rows=[]
for task,label in labels.items():
 values=[]
 for pipeline in ['Before: PLSR','After: OOF ensemble','Denoised robust pipeline']:
  r=noise[(noise.task==task)&(noise.pipeline==pipeline)&(noise.noise_fraction==.005)].iloc[0];values.append(f(r.RMSEP_mean))
 rows.append([label]+values)
tbl(['Task','PLSR RMSEP','Accuracy RMSEP','Denoised RMSEP'],rows,[127,128,128,W-383])
add('The table uses a fixed simulated Gaussian SD of 0.5% of the fitting spectral range and five corruption seeds. These new nutrition stress tests do not add baseline variation; they should not be mixed numerically with earlier baseline-tilt noise experiments. No noisy copies enter training as new independent observations.','Small')
add('The denoiser reduces noise errors but can lower clean accuracy substantially, particularly for the narrow-range corn targets. Noise magnitudes are exploratory sensitivity settings, not measured instrument repeatability. Choose an operating policy using acquisition knowledge and training validation, not an unknown laboratory target.','Small')
page()
# 8
title('7. Instrument transfer, extrapolation and use')
add('Corn models trained on m5 fail when applied directly to mp5/mp6 spectra. Piecewise direct standardization (PDS) estimates local wavelength-window maps from 64 paired calibration spectra. Window and regularization are selected by training-side spectral reconstruction CV, without test chemistry. The 16 test sample IDs never fit the map.')
transfer=pd.read_csv(DATA/'transfer_metrics.csv');rows=[]
for task in ['corn_starch','corn_oil']:
 for instrument in ['mp5spec','mp6spec']:
  b=transfer[(transfer.task==task)&(transfer.instrument==instrument)&(transfer.method=='Uncorrected secondary instrument')].iloc[0];a=transfer[(transfer.task==task)&(transfer.instrument==instrument)&(transfer.method=='Paired spectral transfer')].iloc[0];r=robust[(robust.task==task)&(robust.study=='paired_transfer_'+instrument)].iloc[0];rows.append([labels[task],instrument,f(b.Rp2),f(a.Rp2),f(r.Rp2)])
tbl(['Task','Secondary device','Uncorrected R2','PDS + accuracy R2','PDS + denoised R2'],rows,[105,83,108,108,W-404])
add('Transfer improves but remains limited. It requires paired spectra and is not zero-shot transfer. Same-grid corn transfer does not validate transferring these models to wheat or another food. Method context: software.eigenvector.com/docarchive/v78/calibration_transfer.html.','Small')
add('High-fat extrapolation remains a failure case','S')
extra=metrics[metrics.study=='fat_extrapolation_E1'];rows=[]
for pipeline in ['Before: PLSR','After: OOF ensemble']:
 r=extra[extra.pipeline==pipeline].iloc[0];rows.append([pipeline,f(r.Rp2),f(r.RMSEP)])
r=robust[robust.study=='fat_extrapolation_E1'].iloc[0];rows.append(['Denoised robust pipeline',f(r.Rp2),f(r.RMSEP)])
tbl(['Tecator E1 (8 rows / 7 groups)','R2','RMSEP (pp)'],rows,[285,113,W-398])
add('Calibration fat ranges from 0.9 to 49.1%; E1 spans 54.74 to 58.50%. Excellent interpolation does not establish extrapolation. No difficult E1 sample was removed, relabelled or clipped. These models are not validated for very high-fat samples.','Small')
add('Reproduce and predict','S')
for command in ['.venv/bin/python scripts/fetch_nutrition_data.py','.venv/bin/python scripts/run_nutrition.py','.venv/bin/python scripts/train_corn_transfer.py','.venv/bin/python scripts/run_nutrition_robust.py','.venv/bin/python scripts/verify_nutrition.py','.venv/bin/python scripts/verify_nutrition_robust.py','.venv/bin/python scripts/nutrition_report.py']:
 add(escape(command),'Small')
add('Completed output directories are immutable. Reproduce in a separate project copy with outputs/nutrition_v1 omitted, retaining the original wheat split manifest. Use requirements-lock.txt. For real input: scripts/predict_nutrition.py --task corn_starch --input spectra.csv --output predictions.csv --mode ensemble (or robust). Supply ordered band_000 ... channels. Corn secondary instruments require --instrument mp5spec/mp6spec and fitted paired maps. Checkpoints, datasets, predictions, raw/grouped scores and configurations are in outputs/nutrition_v1/.','Small')
add('No independently collected external validation, food-to-food transfer, instrument-general guarantee, total-carbohydrate model or first-in-field claim is made. New measured lots and instrument/reference-method metadata are needed before deployment or publication-level claims.','Small')

path=OUT/'HyperGrain_Nutrition_Extension_Report.pdf'
def decorate(c,d):
 c.setStrokeColor(TEAL);c.line(42,A4[1]-30,A4[0]-42,A4[1]-30);c.setFont('DV',7.3);c.setFillColor(NAVY);c.drawString(42,A4[1]-21,'HYPERGRAIN-AI | SOURCE-AUDITED NUTRITION EXTENSION');c.setFillColor(colors.HexColor('#63758b'));c.drawString(42,22,'30 November 2026 | Research benchmarks; external confirmation required');c.drawRightString(A4[0]-42,22,str(d.page))
SimpleDocTemplate(str(path),pagesize=A4,leftMargin=42,rightMargin=42,topMargin=44,bottomMargin=40,title='HyperGrain-AI Nutrition Extension: Pipelines and Training Results').build(story,onFirstPage=decorate,onLaterPages=decorate)
print(path)
