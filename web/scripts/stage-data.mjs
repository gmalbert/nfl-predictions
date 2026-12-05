import {stagePlays} from './stage-plays.mjs'
import {resolvePlayArchive} from './play-archive.mjs'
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
const playSource=process.env.NFL_PLAY_ARCHIVE_PATH
  ? path.resolve(process.env.NFL_PLAY_ARCHIVE_PATH)
  : await resolvePlayArchive({dataDir:data,cacheDir:path.join(web,'.cache','play-by-play')})
const archive=await stagePlays(playSource,path.join(pub,'plays'))
await mkdir(path.join(pub,'ml'),{recursive:true})
for(const name of ['xgboost','lightgbm'])await copyFile(path.join(web,`node_modules/@wlearn/${name}/dist/${name}.mjs`),path.join(pub,`ml/${name}.mjs`))
// Remove the superseded executable Python assets from every generated build.
await rm(path.join(pub,'runtime'),{recursive:true,force:true})
async function cleanPython(folder){for(const entry of await readdir(folder,{withFileTypes:true})){const target=path.join(folder,entry.name);if(entry.isDirectory())await cleanPython(target);else if(/\.(py|pyc|whl)$/.test(entry.name))await rm(target)}}
await cleanPython(files)
await writeFile(path.join(pub,'manifest.json'),JSON.stringify({files:published,common:[],home:published.filter(n=>n.startsWith('data_files/')),historical:[],props:published.filter(n=>n.includes('player')||n.includes('schedule')),parlay:[],performance:published.filter(n=>n.includes('accuracy_results')||n.includes('player_props_predictions_week')),plays:archive.files,predictionsModified:(await stat(path.join(data,'nfl_games_historical_with_predictions.csv'))).mtimeMs/1000}))
console.log(`Staged native dashboard data: ${published.length} assets, ${archive.rows} plays`)
