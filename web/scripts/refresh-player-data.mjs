import {readFile,writeFile,rename,mkdir} from 'node:fs/promises'
import {createReadStream,createWriteStream,existsSync} from 'node:fs'
import {createGunzip,createGzip} from 'node:zlib'
import {Readable} from 'node:stream'
import {createInterface} from 'node:readline'
import {once} from 'node:events'
import {fileURLToPath} from 'node:url'
import path from 'node:path'
import {parseCsv,csvText} from '../src/native/data.js'
import {propFeatures,predictPropModel,mean} from '../src/native/props-model.js'
const root=fileURLToPath(new URL('../../',import.meta.url)),data=path.join(root,'data_files'),now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear(),today=now.toISOString().slice(0,10)
const base='https://github.com/nflverse/nflverse-data/releases/download'
const metadata={season,refreshedAt:now.toISOString(),sources:[]}
async function fetchText(url){const response=await fetch(url);if(!response.ok)throw new Error(`${url}: ${response.status}`);metadata.sources.push(url);return response.text()}
async function save(name,content){const destination=path.join(data,name);await writeFile(destination+'.tmp',content);await rename(destination+'.tmp',destination)}
await mkdir(data,{recursive:true})
const [weeklyText,playersText,gamesText]=await Promise.all([fetchText(`${base}/stats_player/stats_player_week_${season}.csv`),fetchText(`${base}/players/players.csv`),fetchText('https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv')])
const weekly=parseCsv(weeklyText).filter(row=>row.season===season&&row.season_type==='REG'),games=parseCsv(gamesText).filter(row=>row.season===season),gameMap=new Map(games.map(game=>[game.game_id,game]))
if(!weekly.length||!games.length)throw new Error('No current-season weekly statistics or games returned')
const players=parseCsv(playersText),identities=new Map(players.map(player=>[player.gsis_id,player]))
// Weekly rows supply the current official position and name, avoiding stale metadata.
for(const row of weekly){const player=identities.get(row.player_id);if(player){player.position=row.position;player.display_name=row.player_display_name;player.short_name=row.player_name;player.latest_team=row.team}else{const newPlayer={gsis_id:row.player_id,short_name:row.player_name,display_name:row.player_display_name,position:row.position,last_name:String(row.player_display_name).split(' ').at(-1),latest_team:row.team};players.push(newPlayer);identities.set(row.player_id,newPlayer)}}
await save('players.csv',csvText(players))
const definitions={passing:{activity:'attempts',stats:{passing_yards:'passing_yards',pass_tds:'passing_tds',completions:'completions',attempts:'attempts',interceptions:'passing_interceptions'}},rushing:{activity:'carries',stats:{rushing_yards:'rushing_yards',rush_tds:'rushing_tds',rush_attempts:'carries'}},receiving:{activity:'targets',stats:{receiving_yards:'receiving_yards',receptions:'receptions',rec_tds:'receiving_tds',targets:'targets'}}}
const stats={}
for(const [group,definition]of Object.entries(definitions)){
 const current=weekly.filter(row=>Number(row[definition.activity])>0).map(row=>{const game=gameMap.get(row.game_id),date=game?.gameday;if(!game||!date)throw new Error(`Missing game ${row.game_id}`);const result={player_id:row.player_id,player_name:row.player_name,game_id:row.game_id,season,week:row.week,team:row.team,opponent:row.opponent_team,game_date:date,is_home:Number(row.team===game.home_team),opponent_def_rank:16,days_rest:7};for(const [to,from]of Object.entries(definition.stats))result[to]=Number(row[from]??0);if(group==='passing')result.completion_pct=result.attempts?100*result.completions/result.attempts:0;if(group==='rushing')result.ypc=result.rush_attempts?result.rushing_yards/result.rush_attempts:0;if(group==='receiving'){result.ypr=result.receptions?result.receiving_yards/result.receptions:0;result.catch_rate=result.targets?100*result.receptions/result.targets:0}return result})
 const histories=new Map();for(const row of current.sort((a,b)=>a.game_date.localeCompare(b.game_date)||a.week-b.week)){const previous=histories.get(row.player_id)??[];for(const key of Object.keys(definition.stats))for(const n of [3,5,10])row[`${key}_L${n}`]=previous.length?mean(previous.slice(-n),key):null;histories.set(row.player_id,[...previous,row])}
 const name=`player_${group}_stats.csv`;let old=[];try{old=parseCsv(await readFile(path.join(data,name),'utf8')).filter(row=>row.season!==season)}catch{}
 stats[group]=current;const combined=[...old,...current],columns=[...new Set(combined.flatMap(Object.keys))];await save(name,csvText(combined,columns));console.log(`${group}: ${current.length} ${season} player-game rows`)
}
const lines={passing_yards:{elite_qb:275,star_qb:250,good_qb:225,starter:200},passing_tds:{elite_qb:2.5,star_qb:1.5,good_qb:1.5,starter:.5},rushing_yards:{elite_rb:75,star_rb:55,good_rb:40,starter:24},rushing_tds:{elite_rb:1.5,star_rb:.5,good_rb:.5,anytime:.5},receiving_yards:{elite_wr:70,star_wr:50,good_wr:35,starter:27},receiving_tds:{elite_wr:1.5,star_wr:.5,good_wr:.5,anytime:.5},receptions:{elite_wr:7.5,star_wr:5.5,good_wr:4.5,starter:3.5}}
const eligible={QB:['passing_yards','passing_tds'],RB:['rushing_yards','rushing_tds','receptions'],WR:['receiving_yards','receiving_tds','receptions'],TE:['receiving_yards','receiving_tds','receptions']},modelCache=new Map()
const statistic=prop=>({passing_tds:'pass_tds',rushing_tds:'rush_tds',receiving_tds:'rec_tds'}[prop]??prop)
function tier(prop,rows){const average=mean(rows.slice(0,8),statistic(prop));const values=Object.keys(lines[prop]);const bounds={passing_yards:[280,250,220],passing_tds:[2,1.5,1],rushing_yards:[80,60,45],rushing_tds:[1,.7,.4],receiving_yards:[75,55,40],receiving_tds:[1,.7,.4],receptions:[7.5,5.5,4.5]}[prop];return values[bounds.findIndex(value=>average>=value)<0?3:bounds.findIndex(value=>average>=value)]}
async function model(prop,type){const key=`${prop}_${type}`;if(!modelCache.has(key)){try{modelCache.set(key,JSON.parse(await readFile(path.join(root,`player_props/models/${key}.json`),'utf8')))}catch{modelCache.set(key,null)}}return modelCache.get(key)}
async function predictionsFor(game){const output=[];for(const team of [game.home_team,game.away_team]){
 const opponent=team===game.home_team?game.away_team:game.home_team,prior=weekly.filter(row=>row.team===team&&gameMap.get(row.game_id)?.gameday<game.gameday),recentWeeks=[...new Set(prior.map(row=>row.week))].sort((a,b)=>b-a).slice(0,3),active=new Set(prior.filter(row=>recentWeeks.includes(row.week)).map(row=>row.player_id))
 for(const id of active){const player=identities.get(id);for(const prop of eligible[player?.position]??[]){const group=prop.startsWith('passing')?'passing':prop.startsWith('rushing')?'rushing':'receiving',history=stats[group].filter(row=>row.player_id===id&&row.team===team&&row.game_date<game.gameday).sort((a,b)=>b.game_date.localeCompare(a.game_date));if(history.length<3)continue;const type=tier(prop,history),tree=await model(prop,type);if(!tree)continue;const stat=statistic(prop),features=propFeatures(history,stat,prop),against=stats[group].filter(row=>row.game_date<game.gameday),yards=group==='passing'?'passing_yards':group==='rushing'?'rushing_yards':'receiving_yards',allowances=new Map();for(const row of against){const key=`${row.opponent}|${row.game_id}`;allowances.set(key,(allowances.get(key)||0)+Number(row[yards]||0))}const defense=new Map();for(const [key,total]of allowances){const opp=key.split('|')[0];defense.set(opp,[...(defense.get(opp)||[]),total])}const ranking=[...defense].map(([opp,values])=>[opp,values.reduce((a,b)=>a+b,0)/values.length]).sort((a,b)=>a[1]-b[1]);features.opponent_def_rank=Math.max(1,ranking.findIndex(([opp])=>opp===opponent)+1)||16;features.is_home=Number(team===game.home_team);features.days_rest=Math.round((Date.parse(game.gameday)-Date.parse(history[0].game_date))/86400000)
 let probability=predictPropModel(tree,features);const line=lines[prop][type];if(['elite_rb','star_rb','elite_wr','star_wr'].includes(type)&&features[`${stat}_L5`]>line*1.3)probability=Math.max(probability,.75);else if(features[`${stat}_L5`]<line*.6)probability=Math.min(probability,.25);if(probability>.45&&probability<.55)continue;const recent=mean(history.slice(0,3),stat),older=mean(history.slice(3,6),stat),trend=recent>older*1.1?'🔥':recent<older*.9?'❄️':'➡️';output.push({season,week:game.week,game_id:game.game_id,game_date:game.gameday,player_id:id,player_name:player.short_name,display_name:player.display_name,position:player.position,team,opponent,is_home:features.is_home,prop_type:prop,line_type:type,line_value:line,prob_over:probability,prob_under:1-probability,recommendation:probability>=.5?'OVER':'UNDER',confidence:Math.max(probability,1-probability),opponent_def_rank:features.opponent_def_rank,avg_L3:features[`${stat}_L3`],avg_L5:features[`${stat}_L5`],avg_L10:features[`${stat}_L10`],trend,weather_adjusted:false,weather_conditions:'Not applied',injury_note:'',prediction_origin:game.home_score!=null?'retrospective_model_evaluation':'published_upcoming_model_prediction',generated_at:metadata.refreshedAt})}
 }}return output}
const byWeek=new Map(),upcoming=[]
for(const game of games){const inNextWeek=game.gameday>=today&&Date.parse(game.gameday)-Date.parse(today)<7*86400000;if(game.home_score==null&&!inNextWeek)continue;const rows=await predictionsFor(game);if(game.home_score!=null)byWeek.set(game.week,[...(byWeek.get(game.week)??[]),...rows]);else upcoming.push(...rows)}
if(!upcoming.length)throw new Error('No current upcoming player predictions generated')
await save('player_props_predictions.csv',csvText(upcoming))
for(const [week,rows]of byWeek)if(rows.length)await save(`player_props_predictions_${season}_week${week}.csv`,csvText(rows))
metadata.latestWeek=Math.max(...weekly.map(row=>row.week));metadata.latestStatsDate=stats.passing.map(row=>row.game_date).sort().at(-1);metadata.upcomingPredictions=upcoming.length
if(!process.argv.includes('--skip-pbp')){
 const url=`${base}/pbp/play_by_play_${season}.csv.gz`,response=await fetch(url);if(!response.ok)throw new Error(`Play-by-play fetch failed ${response.status}`);metadata.sources.push(url)
 const archive=path.join(data,'nfl_play_by_play_historical.csv.gz'),temporary=archive+'.tmp',gzip=createGzip({level:4}),destination=createWriteStream(temporary);gzip.pipe(destination);let columns,count=0,latest=''
 async function emit(text){if(!gzip.write(text+'\n'))await once(gzip,'drain')}
 if(existsSync(archive)){for await(const line of createInterface({input:createReadStream(archive).pipe(createGunzip()),crlfDelay:Infinity})){if(!columns){columns=line.split('\t');await emit(line);continue}const values=line.split('\t');if(Number(values[columns.indexOf('season')])!==season)await emit(line)}}
 let header
 for await(const line of createInterface({input:Readable.fromWeb(response.body).pipe(createGunzip()),crlfDelay:Infinity})){
  if(!header){header=line;if(!columns){columns=parseCsv(header+'\n').length?Object.keys(parseCsv(header+'\n')[0]):header.split(',');await emit(columns.join('\t'))}continue}
  const row=parseCsv(header+'\n'+line)[0];if(!row||Number(row.season)!==season)continue;const value=columns.map(key=>row[key]??'').map(value=>String(value).replaceAll('\t',' ').replaceAll('\r',' ').replaceAll('\n',' '));await emit(value.join('\t'));latest=String(row.game_date)>latest?String(row.game_date):latest;count++
 }
 if(!count)throw new Error('No current-season play-by-play rows fetched');gzip.end();await once(destination,'finish');await rename(temporary,archive);metadata.latestPlayDate=latest;metadata.currentSeasonPlays=count;console.log(`Play-by-play refreshed: ${count} ${season} plays through ${latest}`)
}
await save('player_data_metadata.json',JSON.stringify(metadata,null,2));console.log(`Refreshed ${season} players through Week ${metadata.latestWeek}: ${upcoming.length} upcoming props; ${byWeek.size} historical weeks`)
