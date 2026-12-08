import fs from 'node:fs/promises';
import path from 'node:path';
import {createRequire} from 'node:module';
const modules=process.env.HYPERGRAIN_NODE_MODULES;
if(!modules)throw Error('Set HYPERGRAIN_NODE_MODULES to the directory containing @oai/artifact-tool');
const resolve=createRequire(path.join(modules,'__presentation_entry__.cjs'));
const {FileBlob,PresentationFile}=await import(resolve.resolve('@oai/artifact-tool'));
await fs.mkdir(path.join(process.cwd(),'.presentation-build'),{recursive:true});
const ROOT=process.cwd();
const presentation=await PresentationFile.importPptx(await FileBlob.load(path.join(ROOT,'presentations/HyperGrain_AI_Minor_Project_Original.pptx')));
const rows=(await fs.readFile(path.join(ROOT,'outputs/band_noise_v2/before_after.csv'),'utf8')).trim().split('\n');
const header=rows.shift().split(',');const data=rows.map(l=>Object.fromEntries(l.split(',').map((v,i)=>[header[i],v])));
const get=(task,N)=>data.find(r=>r.task===task&&+r.nominal_total_N===N&&+r.noise_fraction===.005);
function base(index,title){const s=presentation.slides.getItem(13).duplicate();s.moveTo(index);const snap=s.toSnapshot();for(const sh of snap.shapes)if(!['Title 1','Slide Number Placeholder 7','Footer Placeholder 8'].includes(sh.name))presentation.delete(sh.aid);for(const ch of snap.charts)presentation.delete(ch.aid);const t=s.shapes.getItem('Title 1');t.text=title;t.position={left:200,top:35,width:1020,height:100};t.text.style={typeface:'Times New Roman',fontSize:'36pt',bold:true,color:'#002060',alignment:'center'};return s;}
function text(s,name,t,x,y,w,h,size=23,bold=false,color='#1A1A1A'){const sh=s.shapes.add({name,geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});sh.text=t;sh.text.style={typeface:'Times New Roman',fontSize:Math.round(size*0.75*2)/2+'pt',bold,color,verticalAlignment:'top',insets:{left:0,right:0,top:0,bottom:0}};}
const s=base(14,'Improvements: Noise-Robust Models');
text(s,'Subtitle','Nominal N = 500, 0.5% Gaussian noise plus baseline offset and tilt',64,151,1150,37,25,true,'#203B5C');
const q=v=>Math.round(Number(v)*1e6)/1e6;
const tasks=['wheat_protein','wheat_moisture'];
s.charts.add('bar',{position:{left:64,top:211,width:582,height:330},categories:['Protein','Moisture'],series:[{name:'Before: denoised',values:tasks.map(t=>q(get(t,500).RMSEP_mean_before)),fill:'#203B5C'},{name:'After: improved',values:tasks.map(t=>q(get(t,500).RMSEP_mean_after)),fill:'#2F75B5'}],barOptions:{direction:'column',grouping:'clustered',gapWidth:110},hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Times New Roman',fontSize:'14.5pt'}},title:'RMSEP (reported composition scale)',titleTextStyle:{typeface:'Times New Roman',fontSize:'17.5pt',bold:true,fill:'#203B5C'},yAxis:{min:0,max:1.5,majorUnit:.5,numberFormatCode:'0.0',textStyle:{typeface:'Times New Roman',fontSize:'13.5pt'},majorGridlines:{fill:'#D9D9D9',width:1}},xAxis:{textStyle:{typeface:'Times New Roman',fontSize:'16.0pt'}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.000',textStyle:{typeface:'Times New Roman',fontSize:'14.5pt',bold:true}}});
text(s,'Panel heading','What we implemented',704,207,510,38,27,true,'#002060');
text(s,'preprocessing','11 preprocessing branches\nPCA reconstruction, quadratic EMSC,\ndetrending, Gaussian and median smoothing',704,254,510,104);
text(s,'band-methods','7 band policies\nF-score, mutual information, VIP, interval\nand spaced filters, with an all-band control',704,370,510,100);
text(s,'outcome','RMSEP reduced by 7.2% for protein\nand 2.1% for moisture',704,492,510,62,25,true,'#002060');
text(s,'protocol','Updated protocol: 120 measured training samples and 30 fixed test samples. N=500 adds 350 training copies. Three-fold nested validation repeats selection within training data.',64,577,1152,70,21);
s.speakerNotes.text='Sources: outputs/band_noise_v2/before_after.csv, configs/band_noise.yaml, src/band_noise.py and verification.json. Before is the earlier denoising policy retuned within calibration data and fitted at the same augmentation budget. After uses training CV over 539 candidates. Means reuse 30 fixed test IDs across three training seeds and five noise seeds. Protein retains all 141 bands after PCA20 and first derivative with SVR C=10. Moisture uses PCA8, SNV and 20 spaced bands with Ridge alpha=1. Updated 120/30 results differ from earlier 105/45 SPXY results. Nominal N includes perturbed calibration copies. The previously exposed holdout means this remains exploratory. Method references: https://scikit-learn.org/stable/modules/feature_selection.html and https://doi.org/10.1002/jrs.4886.';
const t=base(15,'Before and After: N Scaling');
text(t,'Subtitle','Test R² at 0.5% noise, with the same 30 measured test samples',64,151,1150,40,25,true,'#203B5C');
const Ns=[150,300,500,750];
function line(name,task,x,min,max,step){t.charts.add('line',{position:{left:x,top:210,width:550,height:336},title:name,titleTextStyle:{typeface:'Times New Roman',fontSize:'19.0pt',bold:true,fill:'#002060'},categories:Ns.map(String),series:[{name:'Before: denoised',values:Ns.map(N=>q(get(task,N).Rp2_mean_before)),line:{fill:'#203B5C',width:3},marker:{symbol:'circle',size:7,fill:'#203B5C'}},{name:'After: improved',values:Ns.map(N=>q(get(task,N).Rp2_mean_after)),line:{fill:'#2F75B5',width:3},marker:{symbol:'square',size:7,fill:'#2F75B5'}}],hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Times New Roman',fontSize:'13.5pt'}},xAxis:{title:{text:'Nominal total N',textStyle:{typeface:'Times New Roman',fontSize:'14.5pt'}},textStyle:{typeface:'Times New Roman',fontSize:'14.5pt'}},yAxis:{title:{text:'Test R²',textStyle:{typeface:'Times New Roman',fontSize:'15.0pt'}},min,max,majorUnit:step,numberFormatCode:'0.00',textStyle:{typeface:'Times New Roman',fontSize:'13.5pt'},majorGridlines:{fill:'#D9D9D9',width:1}},dataLabels:{showValue:false},lineOptions:{smooth:false}});}
line('Protein','wheat_protein',64,.60,.85,.05);line('Moisture','wheat_moisture',666,.92,.95,.01);
text(t,'counts','Measured N stays 150. Nominal N=150 / 300 / 500 / 750 adds 0 / 150 / 350 / 600 training copies.',64,565,1152,43,22,true,'#002060');
text(t,'limits','Higher N does not always improve protein accuracy. At 1% noise, gains largely disappear. Results average repeated simulations on the same holdout and need independent confirmation.',64,614,1152,51,20);
t.speakerNotes.text='Sources: outputs/band_noise_v2/before_after.csv and N_noise_summary.csv at noise_fraction=0.005. Values are means of repeated challenges on the same 30 test parents. Nominal N includes original 150 observations plus augmented training copies, with 120 measured training parents throughout. Actual fitting rows are 120,270,470,720. Gaussian SD=0.5% of measured calibration median spectral range plus baseline offset/tilt SD=0.2%. Separate y-axis scales support within-target comparisons. Earlier SPXY results use a different split. Holdout exposure limits external validity. Full limitations: improvement.md and output/pdf/HyperGrain_Band_Selection_Noise_Report.pdf.';
if(presentation.slides.items.length!==21)throw Error('Expected 21 slides');
for(const i of [14,15]){const im=await presentation.export({slide:presentation.slides.getItem(i),format:'png',scale:1});await fs.writeFile(path.join(ROOT,'.presentation-build',`slide-${i+1}.png`),new Uint8Array(await im.arrayBuffer()));}
await (await PresentationFile.exportPptx(presentation)).save(path.join(ROOT,'.presentation-build/candidate.pptx'));
console.log('Exported 21-slide candidate with native charts');
