import React, { useEffect, useMemo, useState } from 'react'
import {createPortal} from 'react-dom'
import {loadCsv, loadPlays, downloadCsv} from './data.js'
import {Control,Table,Alert,Footer} from './secondary-ui.jsx'

const displayColumns=['game_date','week','season','home_team','away_team','posteam','defteam','game_seconds_remaining','qtr','down','ydstogo','yardline_100','play_type','yards_gained','desc','epa','wp','posteam_score','defteam_score','score_differential','pass_attempt','rush_attempt','complete_pass','interception','fumble_lost','td_prob','touchdown','field_goal_result']
const labels=['Game Date','Week','Season','Home Team','Away Team','Offense','Defense','Time Left (s)','Qtr','Down','To Go','Yardline','Play Type','Yards','Play Description','EPA','Win Prob','Off Score','Def Score','Score Diff','Pass?','Rush?','Complete?','INT?','Fumble?','TD Prob','TD?','FG Result']
const unique=(rows,key)=>[...new Set(rows.map(r=>r[key]).filter(v=>v!==null&&v!==undefined&&v!==''))].sort((a,b)=>typeof a==='number'?a-b:String(a).localeCompare(String(b)))
const numeric=[['ydstogo','Yards To Go'],['yardline_100','Yardline (distance from opponent endzone)'],['score_differential','Score Differential'],['posteam_score','Offense Team Score'],['defteam_score','Defense Team Score'],['epa','Expected Points Added (EPA)']]

export function filterHistorical(rows,filters,presets,now=new Date()) {
 const today=now.toISOString().slice(0,10)
 return rows.filter(r=>{
  if(String(r.game_date).slice(0,10)>today)return false
  for(const key of ['season','posteam','defteam','qtr','play_type'])if(filters[key]?.length&&!filters[key].includes(r[key]))return false
  const downs=presets.short?[3]:filters.down
  if(downs?.length&&!downs.includes(r.down))return false
  if((filters.pass_only||presets.pass)&&r.pass_attempt!==1)return false
  for(const [key] of numeric){const range=key==='yardline_100'&&presets.red?[0,20]:key==='ydstogo'&&presets.short?[0,3]:filters[key];if(range&&(r[key]==null||r[key]<range[0]||r[key]>range[1]))return false}
  return true
 }).sort((a,b)=>String(b.game_date).localeCompare(String(a.game_date)))
}

export function HistoricalPage({sidebarTarget}) {
 const [rows,setRows]=useState([]),[seasons,setSeasons]=useState([]),[full,setFull]=useState(false),[busy,setBusy]=useState(true),[error,setError]=useState(''),[filters,setFilters]=useState({}),[presets,setPresets]=useState({}),[page,setPage]=useState(1),[size,setSize]=useState(50)
 useEffect(()=>{let alive=true;Promise.all([loadPlays(false),loadCsv('data_files/nfl_games_historical_with_predictions.csv')]).then(([r,g])=>{if(alive){setRows(r);setSeasons(unique(g,'season'));setBusy(false)}}).catch(e=>{if(alive){setError(e.message);setBusy(false)}});return()=>{alive=false}},[])
 const options=useMemo(()=>Object.fromEntries(['season','posteam','defteam','down','qtr','play_type'].map(k=>[k,k==='season'&&seasons.length?seasons:unique(rows,k).filter(v=>!['qtr','down'].includes(k)||v>0)])),[rows,seasons])
 const bounds=useMemo(()=>Object.fromEntries(numeric.map(([k])=>{let min=Infinity,max=-Infinity;for(const r of rows)if(typeof r[k]==='number'){min=Math.min(min,r[k]);max=Math.max(max,r[k])}return[k,Number.isFinite(min)?[min,max]:null]})),[rows])
 const filtered=useMemo(()=>filterHistorical(rows,{...bounds,...filters},presets),[rows,filters,presets,bounds]);const pages=Math.max(1,Math.ceil(filtered.length/size));const selectedPage=Math.min(page,pages);const visible=filtered.slice((selectedPage-1)*size,selectedPage*size)
 const set=(key,value)=>{setFilters(f=>({...f,[key]:value}));setPage(1)}
 const multi=(key,label)=><Control label={label} kind="multiselect" options={options[key]??[]} value={(filters[key]??[]).map(v=>options[key].indexOf(v))} onChange={indices=>set(key,indices.map(i=>options[key][i]))}/>
 const range=(key,label)=>bounds[key]&&<Control label={label} kind="range" min={bounds[key][0]} max={bounds[key][1]} step={key==='epa'?0.01:1} value={filters[key]??bounds[key]} onChange={v=>set(key,v)} />
 const sidebar=<div className="stack"><h3>Quick Presets</h3>{[['red','Red Zone'],['short','3rd & Short'],['pass','Pass Attempts Only']].map(([k,l])=><Control key={k} label={l} kind="checkbox" value={!!presets[k]} onChange={v=>{setPresets(p=>({...p,[k]:v}));setPage(1)}}/>)}<button className="button" onClick={()=>setPresets({})}>Reset Presets</button><h2>🔍 Filters</h2><button className="button" onClick={()=>{setFilters({});setPage(1)}}>🔄 Reset All Filters</button><hr/><h3>Season / Year</h3>{multi('season','Season (Year)')}<h3>Teams</h3>{multi('posteam','Offense Team')}{multi('defteam','Defense Team')}<hr/><h3>Game Context</h3>{multi('down','Down')}{multi('qtr','Quarter')}<hr/><h3>Play Type</h3>{multi('play_type','Play Type')}<Control label="Pass Attempts Only" kind="checkbox" value={!!filters.pass_only} onChange={v=>set('pass_only',v)}/><hr/><h3>Field Position &amp; Yards</h3>{numeric.slice(0,2).map(([k,l])=><React.Fragment key={k}>{range(k,l)}</React.Fragment>)}<hr/><h3>Score</h3>{numeric.slice(2,5).map(([k,l])=><React.Fragment key={k}>{range(k,l)}</React.Fragment>)}<hr/><h3>Advanced Metrics</h3>{range('epa','Expected Points Added (EPA)')}</div>
 const columns=displayColumns.filter(k=>rows.some(r=>k in r));const config=Object.fromEntries(columns.map(k=>[k,{label:labels[displayColumns.indexOf(k)],...(['pass_attempt','rush_attempt','complete_pass','interception','fumble_lost','touchdown'].includes(k)?{kind:'CheckboxColumn'}:k==='game_date'?{kind:'DateColumn',format:'MM/DD/YYYY'}:k==='epa'?{format:'%.2f'}:k==='wp'||k==='td_prob'?{format:'%.1f%%'}:{})}]))
 return <><h1>📊 Historical Data &amp; Filters</h1><p>Historical play-by-play data and game summaries</p>{sidebarTarget?createPortal(sidebar,sidebarTarget):sidebar}{busy&&<Alert>Loading historical play-by-play…</Alert>}{error&&<Alert tone="error">{error}</Alert>}{!full&&<button className="button" disabled={busy} onClick={async()=>{setBusy(true);try{setRows(await loadPlays(true));setFull(true)}catch(e){setError(e.message)}finally{setBusy(false)}}}>Load full historical play-by-play data</button>}{full&&<Alert tone="success">Loaded {rows.length.toLocaleString()} play-by-play rows</Alert>}<Control label="Rows per page" options={[50,100,250,500]} value={[50,100,250,500].indexOf(size)} onChange={v=>{setSize([50,100,250,500][v]);setPage(1)}}/>{filtered.length>0?<><Control label="Page" kind="number_input" min={1} max={pages} step={1} value={selectedPage} onChange={setPage}/><p>Showing rows {((selectedPage-1)*size+1).toLocaleString()} to {Math.min(selectedPage*size,filtered.length).toLocaleString()} of {filtered.length.toLocaleString()}</p><Table rows={visible} columns={columns} config={config}/><button className="button" onClick={()=>downloadCsv(visible,`nfl_historical_data_${new Date().toISOString().slice(0,10).replaceAll('-','')}.csv`,columns)}>📥 Export Filtered Data</button></>:<><Alert>No rows match the current filters. Adjust filters or load the full dataset.</Alert><Table rows={[]} columns={columns} config={config} height={200}/></>}<Footer/></>
}
