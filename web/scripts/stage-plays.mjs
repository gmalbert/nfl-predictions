import {mkdir,readFile,writeFile,stat,readdir,rm} from 'node:fs/promises'
import {createReadStream,createWriteStream} from 'node:fs'
import {createGunzip,createGzip,gzipSync} from 'node:zlib'
import {createInterface} from 'node:readline'
import {once} from 'node:events'
import path from 'node:path'
export async function stagePlays(source,directory,{preserveOtherSeasons=false}={}){
 await mkdir(directory,{recursive:true});const signature=await stat(source);let previous
 try{previous=JSON.parse(await readFile(path.join(directory,'index.json'),'utf8'))}catch{}
 if(!preserveOtherSeasons&&previous?.stageVersion===3&&previous.signature?.[0]===signature.size&&previous.signature?.[1]===signature.mtimeMs)return previous
 const columns=['season','week','game_date','game_id','play_id','season_type','home_team','away_team','posteam','defteam','game_seconds_remaining','qtr','down','ydstogo','yardline_100','play_type','yards_gained','desc','epa','wp','posteam_score','defteam_score','score_differential','pass_attempt','rush_attempt','complete_pass','interception','fumble_lost','td_prob','touchdown','field_goal_result']
 const names=[],sample=new Map(),counts={},seen=new Set();let header,indexes,output,destination,outputSeason,count=0
 async function finish(){if(output){const done=Promise.all([once(output,'end'),once(destination,'finish')]);output.end();await done}}
 for await(const line of createInterface({input:createReadStream(source).pipe(createGunzip()),crlfDelay:Infinity})){
  if(!header){header=line.split('\t');indexes=columns.map(c=>header.indexOf(c));continue}
  const values=line.split('\t'),selected=indexes.map(i=>i<0?'':values[i]),season=Number(selected[0]);if(!Number.isFinite(season))continue
  if(!output||count%50000===0||season!==outputSeason){await finish();outputSeason=season;const name=`plays-${season}-${String(names.length).padStart(3,'0')}.dat`;names.push(name);output=createGzip({level:4});destination=createWriteStream(path.join(directory,name));output.pipe(destination);output.write(columns.join('\t')+'\n')}
  seen.add(season);counts[season]=(counts[season]??0)+1;const date=String(selected[2]);if(!sample.has(date))sample.set(date,[]);if(sample.get(date).length<150)sample.get(date).push(selected.join('\t'));if(sample.size>8)sample.delete([...sample.keys()].sort()[0]);if(!output.write(selected.join('\t')+'\n'))await once(output,'drain');count++
 }
 await finish();if(!count)throw new Error('Play archive contains no rows')
 await writeFile(path.join(directory,'sample.dat'),gzipSync(columns.join('\t')+'\n'+[...sample.entries()].sort((a,b)=>b[0].localeCompare(a[0])).flatMap(([,rows])=>rows).join('\n')))
 const retained=preserveOtherSeasons?(previous?.files??[]).filter(name=>!Array.from(seen).some(season=>name.startsWith(`plays-${season}-`))):[]
 const seasonRows={...(preserveOtherSeasons?previous?.seasonRows:{}),...counts},files=[...retained,...names]
 const archive={files,rows:Object.values(seasonRows).reduce((a,b)=>a+b,0),seasonRows,stageVersion:3,signature:[signature.size,signature.mtimeMs],sampleLatestDate:[...sample.keys()].sort().at(-1)}
 for(const name of files)if((await stat(path.join(directory,name))).size>25*1024*1024)throw new Error(`${name} exceeds asset limit`)
 for(const name of await readdir(directory))if(/^plays-.*\.dat$/.test(name)&&!files.includes(name))await rm(path.join(directory,name))
 await writeFile(path.join(directory,'index.json'),JSON.stringify(archive));return archive
}
