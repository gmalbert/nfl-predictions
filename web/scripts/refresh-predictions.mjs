// Refresh and publishable-snapshot generation use the same native engine as the UI.
import {readFile,writeFile,mkdir} from 'node:fs/promises'
import {fileURLToPath,pathToFileURL} from 'node:url'
import path from 'node:path'
import {parseCsv,csvText} from '../src/native/data.js'
import {engineerGames} from '../src/native/feature-engineering.js'
import {kickoffUtc} from '../src/native/kickoff.js'
const root=fileURLToPath(new URL('../../',import.meta.url)),data=path.join(root,'data_files'),now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear()
const response=await fetch('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')
if(!response.ok)throw new Error(`NFL data fetch failed (${response.status})`)
const rows=parseCsv(await response.text()).filter(row=>row.season>=2020&&row.season<=season)
if(!rows.some(row=>row.season===season))throw new Error(`Upstream contains no ${season} games`)
await mkdir(data,{recursive:true})
await writeFile(path.join(data,'nfl_games_historical.csv'),csvText(rows,undefined,'\t'))
// The shared parser detects either comma or tab-delimited input.
const scheduled=rows.filter(row=>row.season===season).map(row=>({week:row.week,date:kickoffUtc(row.gameday,row.gametime),home_team:row.home_team,away_team:row.away_team,venue:row.stadium,status:row.home_score!=null&&row.away_score!=null?'STATUS_FINAL':'STATUS_SCHEDULED'}))
await writeFile(path.join(data,`nfl_schedule_${season}.csv`),csvText(scheduled))
const featureLists=Object.fromEntries(await Promise.all(['spread','moneyline','totals'].map(async name=>[name,await readFile(path.join(data,`best_features_${name}.txt`),'utf8')])))
const realFetch=globalThis.fetch
globalThis.fetch=async url=>String(url).startsWith('/static/files/')?new Response(await readFile(path.join(root,'data_files',String(url).split('/data_files/')[1]))):realFetch(url)
let result
globalThis.self={engineUrls:['xgboost','lightgbm'].map(name=>pathToFileURL(path.join(root,`web/node_modules/@wlearn/${name}/src/index.js`)).href),postMessage(message){if(message.error)throw new Error(message.error);if(message.result)result=message.result}}
await import('../src/native/training.worker.js')
console.log(`Generating predictions for ${rows.length} games; ${scheduled.length} in ${season}`)
await self.onmessage({data:{task:'generate',rows:engineerGames(rows),featureLists}})
if(!result?.rows.some(row=>row.season===season&&Number.isFinite(row.prob_underdogWon)))throw new Error('Current season predictions were not produced')
for(const [name,contents]of Object.entries({'nfl_games_historical_with_predictions.csv':csvText(result.rows,undefined,'\t'),'model_metrics.json':JSON.stringify(result.metrics,null,2),'model_feature_importances.csv':csvText(result.importances),'monte_carlo_results.json':JSON.stringify(result.monteCarlo)})){
 const destination=path.join(data,name);await writeFile(destination+'.tmp',contents);const {rename}=await import('node:fs/promises');await rename(destination+'.tmp',destination)
}
console.log(`Updated ${season} predictions: ${scheduled.filter(row=>row.status==='STATUS_FINAL').length} completed, ${scheduled.filter(row=>row.status!=='STATUS_FINAL').length} scheduled`)

