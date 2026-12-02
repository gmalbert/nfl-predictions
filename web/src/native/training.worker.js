// The upstream C++ engines execute as browser WebAssembly, without a Python runtime.
const mean=values=>values.reduce((a,b)=>a+b,0)/values.length
const numeric=v=>Number.isFinite(Number(v))?Number(v):0
import {MT19937,stratifiedSplit as split,stratifiedFolds as folds,isotonic,classificationMetrics as metrics} from './training-math.js'
let engines
async function initialize(){const urls=self.engineUrls??['/static/ml/xgboost.mjs','/static/ml/lightgbm.mjs'];engines??=Promise.all(urls.map(url=>import(/* @vite-ignore */ url)));return engines}
async function fit(X,y,params={},engine=0){
 const modules=await initialize()
 if(engine){const model=await modules[1].LGBModel.create({objective:'binary',numRound:150,max_depth:6,learning_rate:.1,verbosity:-1,num_threads:1,...params});try{model.fit(X,y);return model}catch(error){model.dispose();throw error}}
 const {loadXGB,DMatrix,Booster}=modules[0];await loadXGB();const {numRound=150,...settings}=params,dm=new DMatrix(X,{label:y});let booster
 try{booster=new Booster({objective:'binary:logistic',eval_metric:'logloss',max_depth:6,eta:.1,seed:0,nthread:1,verbosity:0,...settings},[dm]);for(let i=0;i<numRound;i++)booster.update(dm,i)}catch(e){booster?.dispose();throw e}finally{dm.dispose()}
 return{predictProba(values){const matrix=new DMatrix(values);try{return booster.predict(matrix)}finally{matrix.dispose()}},featureImportances(){const json=JSON.parse(new TextDecoder().decode(booster.saveModel('json'))),gains=new Array(X[0].length).fill(0),counts=new Array(gains.length).fill(0);for(const tree of json.learner.gradient_booster.model.trees)for(let i=0;i<tree.left_children.length;i++)if(tree.left_children[i]>=0){const feature=tree.split_indices[i];gains[feature]+=tree.loss_changes[i];counts[feature]++}const average=gains.map((g,i)=>counts[i]?g/counts[i]:0),total=average.reduce((a,b)=>a+b,0);return average.map(v=>total?v/total:0)},dispose(){booster.dispose()}}
}
function probabilities(model,X){const p=model.predictProba(X);return Array.from({length:X.length},(_,i)=>Number(p.length===X.length?p[i]:p[i*2+1]))}
async function calibrate(X,y,predictX,count=5,params={},engine=0){const partitions=folds(y,count),all=X.map((_,i)=>i),result=new Array(predictX.length).fill(0);let importances=[];for(let fold=0;fold<partitions.length;fold++){const validation=partitions[fold],excluded=new Set(validation),train=all.filter(i=>!excluded.has(i));const model=await fit(train.map(i=>X[i]),train.map(i=>y[i]),params,engine);try{if(fold===0&&model.featureImportances)importances=model.featureImportances();const calibration=isotonic(probabilities(model,validation.map(i=>X[i])),validation.map(i=>y[i]));probabilities(model,predictX).forEach((p,i)=>{result[i]+=calibration(p)/count})}finally{model.dispose()}}return{probabilities:result,importances}}
async function monteCarlo({rows,target,features,iterations=100,subsetSize=8,seed=42}){
 features=features.filter(key=>rows.some(row=>typeof row[key]==='number'||typeof row[key]==='boolean'));const y=rows.map(row=>numeric(row[target])),partition=split(y),trainRows=partition.train.map(i=>rows[i]),trainY=partition.train.map(i=>y[i]),random=new MT19937(seed,true),results=[];let bestScore=0,bestFeatures=[]
 for(let iteration=0;iteration<iterations;iteration++){const subset=random.sample(features,Math.min(subsetSize,features.length)),X=trainRows.map(row=>subset.map(key=>numeric(row[key]))),foldScores=[];for(const validation of folds(trainY,3)){const excluded=new Set(validation),train=X.map((_,i)=>i).filter(i=>!excluded.has(i));const model=await fit(train.map(i=>X[i]),train.map(i=>trainY[i]),{numRound:100,eta:.3});try{foldScores.push(metrics(validation.map(i=>trainY[i]),probabilities(model,validation.map(i=>X[i])),.5000000000000001))}finally{model.dispose()}}const scores=Object.fromEntries(['accuracy','AUC','F1-score'].map(key=>[key,foldScores.every(s=>s[key]!=null)?mean(foldScores.map(s=>s[key])):null]));results.push({iteration:iteration+1,features:subset,...scores});if(scores.accuracy>bestScore){bestScore=scores.accuracy;bestFeatures=subset}self.postMessage({progress:(iteration+1)/iterations})}
 const X=trainRows.map(row=>bestFeatures.map(key=>numeric(row[key]))),testX=partition.test.map(i=>bestFeatures.map(key=>numeric(rows[i][key]))),testY=partition.test.map(i=>y[i]);let p
 if(target==='underdogWon'){const model=await fit(X,trainY,{numRound:100,eta:.3});try{p=probabilities(model,testX)}finally{model.dispose()}}else p=(await calibrate(X,trainY,testX,3,{numRound:100,eta:.3})).probabilities
 return{bestScore,bestFeatures,results:results.sort((a,b)=>b.accuracy-a.accuracy),accuracy:metrics(testY,p,.5000000000000001).accuracy,meanProbability:mean(p),actualRate:mean(testY),probabilities:p}
}
async function generate({rows,featureLists={}}){
 const definitions=[['spread','spreadCovered','prob_underdogCovered'],['moneyline','underdogWon','prob_underdogWon'],['totals','overHit','prob_overHit']],output=rows.map(row=>({...row})),report={},importances=[],thresholds={},usedFeatureLists={}
 for(let index=0;index<definitions.length;index++){
  const [name,target,probability]=definitions[index],label=['Spread','Moneyline','Totals'][index];const response=await fetch(`/static/files/data_files/best_features_${name}.txt`);if(!response.ok)throw new Error(`Missing ${name} feature list`);const selected=featureLists[name]??await response.text();const features=(Array.isArray(selected)?selected:selected.trim().split(/\r?\n/)).map(s=>s.trim()).filter(key=>rows.some(row=>typeof row[key]==='number'||typeof row[key]==='boolean'));if(!features.length)throw new Error(`No numeric features for ${name}`)
  usedFeatureLists[name]=features;const X=rows.map(row=>features.map(key=>numeric(row[key]))),y=rows.map(row=>numeric(row[target])),eligible=rows.flatMap((row,i)=>row.game_completed!==false&&row.home_score!=null&&row.away_score!=null?[i]:[]),partition=split(eligible.map(i=>y[i])),train=partition.train.map(i=>eligible[i]),test=partition.test.map(i=>eligible[i]),trainX=train.map(i=>X[i]),trainY=train.map(i=>y[i]),positive=trainY.filter(Boolean).length,parameters=name==='moneyline'?{scale_pos_weight:(trainY.length-positive)/positive}:{}
  const xgb=await calibrate(trainX,trainY,X,5,parameters,0),lgb=await calibrate(trainX,trainY,X,5,parameters,1),p=xgb.probabilities.map((v,i)=>(v+lgb.probabilities[i])/2),testY=test.map(i=>y[i]),testP=test.map(i=>p[i]),score=metrics(testY,testP)
  report[`${label} Accuracy`]=score.accuracy;report[`${label} MAE`]=1-score.accuracy
  if(name==='spread'){
   const selected=testP.flatMap((v,i)=>v-.5238>=.02&&v>=.5?[i]:[]),wins=selected.reduce((n,i)=>n+testY[i],0),losses=selected.length-wins
   thresholds[name]=selected.length?Math.min(...selected.map(i=>testP[i])):.5
   report.Spread_EV_Analysis={threshold:thresholds[name],min_edge:.02,bets_triggered:selected.length,total_games:test.length,bet_percentage:selected.length/test.length*100,...(selected.length?{historical_accuracy:wins/selected.length,wins,losses,theoretical_roi_pct:(wins*90.91-losses*100)/selected.length}:{})}
  }else{let best=-1;for(let i=0;i<25;i++){const threshold=.1+i*.02,f1=metrics(testY,testP,threshold)['F1-score'];if(f1>best){best=f1;thresholds[name]=threshold}}}
  report[`Optimal ${label} Threshold`]=thresholds[name]
  xgb.importances.forEach((value,i)=>importances.push({feature:features[i],importance_mean:value,model:name}))
  p.forEach((value,i)=>{output[i][probability]=name==='spread'?1-value:value; if(name==='spread')output[i].predictedSpreadCovered=Number(value>=.5);if(name==='totals')output[i].predictedOverHit=Number(value>=.5)})
  for(const i of test){if(name==='spread')output[i].predictedSpreadCovered=Number(p[i]>=.5);if(name==='totals')output[i].predictedOverHit=Number(p[i]>=.5)}self.postMessage({progress:(index+1)/4})
 }
 const payout=odds=>odds>0?odds:odds<0?10000/Math.abs(odds):0,implied=odds=>odds<0?-odds/(-odds+100):odds>0?100/(odds+100):null
 output.forEach(row=>{
  const away=numeric(row.away_moneyline)>numeric(row.home_moneyline),odds=away?row.away_moneyline:row.home_moneyline,spreadOdds=away?row.away_spread_odds:row.home_spread_odds
  row.ev_spread=row.prob_underdogCovered*90.91-(1-row.prob_underdogCovered)*100
  row.ev_moneyline=odds==null||odds===0?0:row.prob_underdogWon*payout(odds)-(1-row.prob_underdogWon)*100
  row.ev_totals=row.over_odds==null||row.under_odds==null?0:Math.max(row.prob_overHit*payout(row.over_odds)-(1-row.prob_overHit)*100,(1-row.prob_overHit)*payout(row.under_odds)-row.prob_overHit*100)
  row.pred_underdogWon_optimal=Number(row.prob_underdogWon>=thresholds.moneyline&&row.ev_moneyline>0)
  row.pred_spreadCovered_optimal=Number(row.prob_underdogCovered>=thresholds.spread&&row.ev_spread>0)
  row.pred_overHit_optimal=Number(row.prob_overHit>=thresholds.totals&&row.ev_totals>0)
  row.pred_over=Number(row.prob_overHit>=.5)
  row.moneyline_bet_return=row.pred_underdogWon_optimal?(row.underdogWon===1?payout(odds):-100):0
  row.spread_bet_return=row.pred_spreadCovered_optimal?(row.underdogCovered===1?90.91:-100):0
  const totalOutcome=row.pred_over?row.overHit:1-row.overHit,totalOdds=row.pred_over?row.over_odds:row.under_odds
  row.totals_bet_return=row.pred_overHit_optimal?(totalOutcome===1?payout(totalOdds):-100):0
  row.implied_prob_underdog_ml=implied(odds);row.edge_underdog_ml=row.implied_prob_underdog_ml==null?null:row.prob_underdogWon-row.implied_prob_underdog_ml
  row.implied_prob_underdog_spread=implied(spreadOdds);row.edge_underdog_spread=row.implied_prob_underdog_spread==null?null:row.prob_underdogCovered-row.implied_prob_underdog_spread
  row.implied_prob_over=implied(row.over_odds);row.implied_prob_under=implied(row.under_odds)
  row.edge_over=row.implied_prob_over==null?null:row.prob_overHit-row.implied_prob_over;row.edge_under=row.implied_prob_under==null?null:1-row.prob_overHit-row.implied_prob_under
  if(row.game_completed===false){row.moneyline_bet_return=null;row.spread_bet_return=null;row.totals_bet_return=null}
 })
 // The original pipeline searches spread features after saving its predictions.
 const completed=rows.filter(r=>r.game_completed!==false&&r.home_score!=null&&r.away_score!=null),searchFeatures=usedFeatureLists.spread,partition=split(completed.map(r=>numeric(r.spreadCovered))),trainRows=partition.train.map(i=>completed[i]),trainY=trainRows.map(r=>numeric(r.spreadCovered)),random=new MT19937(42,true),scores=[];let bestScore=0,bestFeatures=[]
 for(let iteration=0;iteration<100;iteration++){
  const subset=random.sample(searchFeatures,Math.min(8,searchFeatures.length)),X=trainRows.map(r=>subset.map(key=>numeric(r[key]))),accuracy=[]
  for(const validation of folds(trainY,3)){const excluded=new Set(validation),train=X.map((_,i)=>i).filter(i=>!excluded.has(i)),model=await fit(train.map(i=>X[i]),train.map(i=>trainY[i]),{numRound:100,eta:.3});try{accuracy.push(metrics(validation.map(i=>trainY[i]),probabilities(model,validation.map(i=>X[i])),.5000000000000001).accuracy)}finally{model.dispose()}}
  const score=mean(accuracy);scores.push({iteration:iteration+1,features:subset,accuracy:score});if(score>bestScore){bestScore=score;bestFeatures=subset}self.postMessage({progress:.75+(iteration+1)/400})
 }
 const updatedFeatureLists={...usedFeatureLists,spread:bestFeatures},monteCarlo={parameters:{num_iterations:100,subset_size:8,random_seed:42},results:[{model:'Spread',best_features:bestFeatures,best_score:bestScore,scores_list:scores}]}
 return{rows:output,metrics:report,importances:importances.sort((a,b)=>a.model.localeCompare(b.model)||b.importance_mean-a.importance_mean),featureLists:updatedFeatureLists,monteCarlo}
}
self.onmessage=async({data})=>{try{self.postMessage({result:await(data.task==='monteCarlo'?monteCarlo(data):generate(data))})}catch(error){self.postMessage({error:error.stack||error.message})}}
