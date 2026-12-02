import {mkdir, readdir, stat, copyFile, readFile, writeFile, rm} from 'node:fs/promises'
import {createReadStream,createWriteStream} from 'node:fs'
import {createGunzip,createGzip} from 'node:zlib'
import {createInterface} from 'node:readline'
import {once} from 'node:events'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {parseCsv,csvText} from '../src/native/data.js'
const root=fileURLToPath(new URL('../../',import.meta.url)),web=path.join(root,'web'),pub=path.join(web,'public/static'),files=path.join(pub,'files'),data=path.join(root,'data_files')
const now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear()
const predictions=parseCsv(await readFile(path.join(data,'nfl_games_historical_with_predictions.csv'),'utf8'))
const schedule=parseCsv(await readFile(path.join(data,`nfl_schedule_${season}.csv`),'utf8'))
if(schedule.length&&predictions.filter(row=>row.season===season).length!==schedule.length)throw new Error(`Predictions do not cover the ${season} schedule. Run npm run refresh-data before building.`)
await mkdir(files,{recursive:true})
const published=[]
async function copyTree(source,relative){for(const entry of await readdir(source,{withFileTypes:true})){const target=path.join(source,entry.name),name=`${relative}/${entry.name}`;if(entry.isDirectory()){if(entry.name==='logos')await copyTree(target,name);continue}if(!/\.(csv|json|txt|png|ico|xml)$/i.test(entry.name)||(await stat(target)).size>=25*1024*1024)continue;const out=path.join(files,name);await mkdir(path.dirname(out),{recursive:true});await copyFile(target,out);published.push(name)}}
await copyTree(data,'data_files')
await mkdir(path.join(files,'player_props/models'),{recursive:true})
for(const name of await readdir(path.join(root,'player_props/models')))if(name.endsWith('.json')){await copyFile(path.join(root,'player_props/models',name),path.join(files,'player_props/models',name));published.push(`player_props/models/${name}`)}
const actuals=new Map(),groups={passing:{passing_yards:'passing_yards',pass_tds:'passing_tds',completions:'completions',attempts:'attempts'},rushing:{rushing_yards:'rushing_yards',rush_tds:'rushing_tds'},receiving:{receiving_yards:'receiving_yards',rec_tds:'receiving_tds',receptions:'receptions'}}
for(const [group,fields]of Object.entries(groups))for(const row of parseCsv(await readFile(path.join(data,`player_${group}_stats.csv`),'utf8'))){const key=[row.season,row.week,row.player_name].join('|');const current=actuals.get(key)??{season:row.season,week:row.week,player_name:row.player_name};for(const [from,to]of Object.entries(fields))current[to]=(current[to]??0)+Number(row[from]??0);actuals.set(key,current)}
await writeFile(path.join(files,'data_files/weekly_actuals.csv'),csvText([...actuals.values()],['season','week','player_name',...Object.values(groups).flatMap(Object.values)]))
const plays=path.join(pub,'plays');await mkdir(plays,{recursive:true});const source=path.join(data,'nfl_play_by_play_historical.csv.gz'),sourceStat=await stat(source);let archive
try{archive=JSON.parse(await readFile(path.join(plays,'index.json'),'utf8'))}catch{}
if(!archive||archive.signature?.[0]!==sourceStat.size){
 const names=[],sample=[],columns=['season','week','game_date','game_id','play_id','season_type','home_team','away_team','posteam','defteam','game_seconds_remaining','qtr','down','ydstogo','yardline_100','play_type','yards_gained','desc','epa','wp','posteam_score','defteam_score','score_differential','pass_attempt','rush_attempt','complete_pass','interception','fumble_lost','td_prob','touchdown','field_goal_result'];let header,indexes,output,count=0,maxSeason=0
 async function finish(){if(output){output.end();await once(output,'end')}}
 for await(const line of createInterface({input:createReadStream(source).pipe(createGunzip()),crlfDelay:Infinity})){
  if(!header){header=line.split('\t');indexes=columns.map(c=>header.indexOf(c));continue}
  if(count%50000===0){await finish();const name=`plays-${String(names.length).padStart(2,'0')}.dat`;names.push(name);output=createGzip({level:4});output.pipe(createWriteStream(path.join(plays,name)));output.write(columns.join('\t')+'\n')}
  const values=line.split('\t'),selected=indexes.map(i=>i<0?'':values[i]),season=Number(selected[0]);if(season>maxSeason){maxSeason=season;sample.length=0}if(season===maxSeason&&sample.length<200)sample.push(selected.join('\t'));if(!output.write(selected.join('\t')+'\n'))await once(output,'drain');count++
 }
 await finish();const sampleOutput=createGzip();sampleOutput.pipe(createWriteStream(path.join(plays,'sample.dat')));sampleOutput.end(columns.join('\t')+'\n'+sample.join('\n'));await once(sampleOutput,'end');archive={files:names,signature:[sourceStat.size],rows:count};await writeFile(path.join(plays,'index.json'),JSON.stringify(archive))
}
await mkdir(path.join(pub,'ml'),{recursive:true})
for(const name of ['xgboost','lightgbm'])await copyFile(path.join(web,`node_modules/@wlearn/${name}/dist/${name}.mjs`),path.join(pub,`ml/${name}.mjs`))
// Remove the superseded executable Python assets from every generated build.
await rm(path.join(pub,'runtime'),{recursive:true,force:true})
async function cleanPython(folder){for(const entry of await readdir(folder,{withFileTypes:true})){const target=path.join(folder,entry.name);if(entry.isDirectory())await cleanPython(target);else if(/\.(py|pyc|whl)$/.test(entry.name))await rm(target)}}
await cleanPython(files)
await writeFile(path.join(pub,'manifest.json'),JSON.stringify({files:published,common:[],home:published.filter(n=>n.startsWith('data_files/')),historical:[],props:published.filter(n=>n.includes('player')||n.includes('schedule')),parlay:[],performance:published.filter(n=>n.includes('accuracy_results')||n.includes('player_props_predictions_week')),plays:archive.files,predictionsModified:(await stat(path.join(data,'nfl_games_historical_with_predictions.csv'))).mtimeMs/1000}))
console.log(`Staged native dashboard data: ${published.length} assets, ${archive.rows} plays`)
