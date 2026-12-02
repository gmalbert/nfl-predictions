// Administrative feature searches run in GitHub Actions, never through the public UI.
import {readFile,writeFile,rename,mkdir} from 'node:fs/promises'
import {fileURLToPath,pathToFileURL} from 'node:url'
import path from 'node:path'
import {parseCsv} from '../src/native/data.js'
import {engineerGames} from '../src/native/feature-engineering.js'

const root=fileURLToPath(new URL('../../',import.meta.url)),data=path.join(root,'data_files')
const options=new Map();for(let i=2;i<process.argv.length;i++){const key=process.argv[i];if(['--no-fetch','--dry-run'].includes(key))options.set(key,true);else {if(!['--iterations','--subset-size','--seed'].includes(key)||!process.argv[i+1])throw new Error(`Unknown or incomplete option ${key}`);options.set(key,process.argv[++i])}}
const iterations=Number(options.get('--iterations')??100),subsetSize=Number(options.get('--subset-size')??8),seed=Number(options.get('--seed')??42)
if(!Number.isSafeInteger(iterations)||iterations<1||iterations>500)throw new Error('Iterations must be 1–500')
if(!Number.isSafeInteger(subsetSize)||subsetSize<2||subsetSize>100)throw new Error('Subset size must be 2–100')
if(!Number.isSafeInteger(seed)||seed<0||seed>2147483647)throw new Error('Seed must be 0–2147483647')
const now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear()
let input
if(options.get('--no-fetch'))input=await readFile(path.join(data,'nfl_games_historical.csv'),'utf8')
else {const response=await fetch('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv');if(!response.ok)throw new Error(`NFL source failed (${response.status})`);input=await response.text()}
const source=parseCsv(input).filter(row=>row.season>=2020&&row.season<=season)
if(!source.some(row=>row.season===season))throw new Error(`No ${season} games available from source`)
const rows=engineerGames(source).filter(row=>row.game_completed&&row.home_score!=null&&row.away_score!=null)
if(rows.length<100)throw new Error('Insufficient completed games for feature selection')
// All candidates are available before kickoff. Targets and same-game scores are excluded.
const candidates=[
 'spread_line','away_moneyline','home_moneyline','away_spread_odds','home_spread_odds','total_line','under_odds','over_odds','div_game','temp','wind','away_rest','home_rest','week','season',
 'homeTeamWinPct','awayTeamWinPct','homeTeamCloseGamePct','awayTeamCloseGamePct','homeTeamBlowoutPct','awayTeamBlowoutPct',
 'homeTeamAvgScore','awayTeamAvgScore','homeTeamAvgScoreAllowed','awayTeamAvgScoreAllowed','homeTeamAvgPointDiff','awayTeamAvgPointDiff',
 'homeTeamAvgTotalScore','awayTeamAvgTotalScore','homeTeamGamesPlayed','awayTeamGamesPlayed','homeTeamAvgPointSpread','awayTeamAvgPointSpread',
 'homeTeamAvgTotal','awayTeamAvgTotal','homeTeamFavoredPct','awayTeamFavoredPct','homeTeamSpreadCoveredPct','awayTeamSpreadCoveredPct',
 'homeTeamOverHitPct','awayTeamOverHitPct','homeTeamUnderHitPct','awayTeamUnderHitPct','homeTeamTotalHitPct','awayTeamTotalHitPct',
 'homeTeamLast3WinPct','awayTeamLast3WinPct','homeTeamLast3AvgScore','awayTeamLast3AvgScore','homeTeamLast3AvgScoreAllowed','awayTeamLast3AvgScoreAllowed',
 'homeTeamPointDiffTrend','awayTeamPointDiffTrend','restDaysDiff','homeTeamWellRested','awayTeamWellRested','homeTeamShortRest','awayTeamShortRest',
 'isColdWeather','isWindy','isExtremeWeather','spreadSize','isCloseSpread','isMediumSpread','isLargeSpread',
].filter(key=>rows.some(row=>typeof row[key]==='number'||typeof row[key]==='boolean'))
if(candidates.length<subsetSize)throw new Error('Insufficient numeric feature candidates')
globalThis.self={engineUrls:['xgboost','lightgbm'].map(name=>pathToFileURL(path.join(root,`web/node_modules/@wlearn/${name}/src/index.js`)).href),postMessage(){}}
const {runMonteCarlo}=await import('../src/native/training.worker.js')
const results=[]
for(const [model,target,name]of [['Spread','spreadCovered','spread'],['Moneyline','underdogWon','moneyline'],['Totals','overHit','totals']]){
 console.log(`${model}: ${iterations} searches, ${rows.length} completed games, ${candidates.length} candidates`)
 const result=await runMonteCarlo({rows,target,features:candidates,iterations,subsetSize,seed})
 if(result.bestFeatures.length!==subsetSize||!Number.isFinite(result.bestScore))throw new Error(`Invalid ${model} search result`)
 results.push({model,target,feature_file:`best_features_${name}.txt`,best_features:result.bestFeatures,best_score:result.bestScore,accuracy:result.accuracy,mean_probability:result.meanProbability,actual_rate:result.actualRate,scores_list:result.results})
}
const snapshot={generated_at:new Date().toISOString(),season,training_games:rows.length,latest_game_date:rows.reduce((latest,row)=>row.gameday>latest?row.gameday:latest,''),parameters:{num_iterations:iterations,subset_size:subsetSize,random_seed:seed,cross_validation_folds:3,candidate_features:candidates.length},results}
if(options.get('--dry-run')){console.log(JSON.stringify(snapshot));process.exit(0)}
await mkdir(data,{recursive:true})
const outputs={'monte_carlo_results.json':JSON.stringify(snapshot,null,2),...Object.fromEntries(results.map(result=>[result.feature_file,result.best_features.join('\n')+'\n']))}
for(const [name,contents]of Object.entries(outputs))await writeFile(path.join(data,name+'.tmp'),contents)
for(const name of Object.keys(outputs))await rename(path.join(data,name+'.tmp'),path.join(data,name))
console.log(`Published all three searches for ${season}; latest completed game ${snapshot.latest_game_date}`)
