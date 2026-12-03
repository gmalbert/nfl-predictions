// Run from a Sites source checkout. The refresh engine is packaged alongside it.
import {readFile,writeFile,mkdir,copyFile,rename,readdir} from 'node:fs/promises'
import {spawn} from 'node:child_process'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseCsv} from '../src/native/data.js'
import {stagePlays} from './stage-plays.mjs'
const engineRoot=fileURLToPath(new URL('../../',import.meta.url)),site=path.resolve(process.cwd())
const hosting=JSON.parse(await readFile(path.join(site,'.openai/hosting.json'),'utf8'))
if(!hosting.project_id||hosting.static?.directory!=='dist')throw new Error('Run from the selected static Site source checkout')
const deployed=path.join(site,'dist/static/files/data_files'),working=path.join(engineRoot,'data_files')
await mkdir(working,{recursive:true})
for(const name of ['spread','moneyline','totals'])await copyFile(path.join(deployed,`best_features_${name}.txt`),path.join(working,`best_features_${name}.txt`))
await copyFile(path.join(deployed,'monte_carlo_results.json'),path.join(working,'monte_carlo_results.json'))
const repository='https://raw.githubusercontent.com/gmalbert/nfl-predictions/codex/react-cloudflare-migration/data_files/'
const searchResponse=await fetch(repository+'monte_carlo_results.json')
if(!searchResponse.ok)throw new Error('Could not retrieve published GitHub Actions feature search')
const search=await searchResponse.json()
if(search.generated_at&&search.results?.length===3){
 for(const result of search.results){if(!result.best_features?.length||!Number.isFinite(result.best_score))throw new Error('Published feature search is invalid');await writeFile(path.join(working,result.feature_file),result.best_features.join('\n')+'\n')}
 await writeFile(path.join(working,'monte_carlo_results.json'),JSON.stringify(search,null,2))
}
await new Promise((resolve,reject)=>{const child=spawn(process.execPath,[path.join(engineRoot,'web/scripts/refresh-predictions.mjs')],{stdio:'inherit'});child.on('error',reject);child.on('exit',code=>code===0?resolve():reject(new Error(`Refresh failed (${code}); published data left intact`)))})
for(const name of ['players.csv','player_passing_stats.csv','player_rushing_stats.csv','player_receiving_stats.csv'])await copyFile(path.join(deployed,name),path.join(working,name))
const models=path.join(engineRoot,'player_props/models');await mkdir(models,{recursive:true})
for(const name of await readdir(path.join(site,'dist/static/files/player_props/models')))if(name.endsWith('.json'))await copyFile(path.join(site,'dist/static/files/player_props/models',name),path.join(models,name))
await new Promise((resolve,reject)=>{const child=spawn(process.execPath,[path.join(engineRoot,'web/scripts/refresh-player-data.mjs')],{stdio:'inherit'});child.on('error',reject);child.on('exit',code=>code===0?resolve():reject(new Error(`Player/play refresh failed (${code}); published data left intact`)))})
const now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear()
const predictions=parseCsv(await readFile(path.join(working,'nfl_games_historical_with_predictions.csv'),'utf8')),schedule=parseCsv(await readFile(path.join(working,`nfl_schedule_${season}.csv`),'utf8'))
if(!schedule.length||predictions.filter(row=>row.season===season).length!==schedule.length)throw new Error('Schedule and prediction coverage differ')
for(const row of predictions)for(const key of ['prob_underdogWon','prob_underdogCovered','prob_overHit'])if(!Number.isFinite(row[key])||row[key]<0||row[key]>1)throw new Error(`Invalid probability ${row.game_id}: ${key}`)
// No published files are replaced until fetch, training, and validation succeed.
const playerFiles=(await readdir(working)).filter(name=>/^player.*\.(csv|json)$/.test(name))
for(const name of ['nfl_games_historical.csv','nfl_games_historical_with_predictions.csv',`nfl_schedule_${season}.csv`,'model_metrics.json','model_feature_importances.csv','monte_carlo_results.json',...['spread','moneyline','totals'].map(name=>`best_features_${name}.txt`),...playerFiles]){
 const target=path.join(deployed,name);await copyFile(path.join(working,name),target+'.tmp');await rename(target+'.tmp',target)
}
const manifestPath=path.join(site,'dist/static/manifest.json'),manifest=JSON.parse(await readFile(manifestPath,'utf8'))
manifest.predictionsModified=Date.now()/1000;manifest.refreshedAt=new Date().toISOString()
const plays=await stagePlays(path.join(working,'nfl_play_by_play_historical.csv.gz'),path.join(site,'dist/static/plays'),{preserveOtherSeasons:true});manifest.plays=plays.files
for(const name of playerFiles)if(!manifest.files.includes(`data_files/${name}`))manifest.files.push(`data_files/${name}`)
for(const key of ['files','home'])if(Array.isArray(manifest[key])&&!manifest[key].includes(`data_files/nfl_schedule_${season}.csv`))manifest[key].push(`data_files/nfl_schedule_${season}.csv`)
await writeFile(manifestPath,JSON.stringify(manifest))
console.log(`Verified snapshot refresh: ${season}, ${schedule.length} games, ${manifest.refreshedAt}`)
