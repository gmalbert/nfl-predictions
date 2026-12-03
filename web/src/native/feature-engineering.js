// The original game model's feature definitions, evaluated entirely in JavaScript.
// Role-specific averages intentionally count only prior home or prior away games.
const numeric = value => value == null || value === '' ? NaN : Number(value)
const validMean = values => {const valid=values.filter(Number.isFinite);return valid.length?valid.reduce((sum,value)=>sum+value,0)/valid.length:NaN}
const dates = value => {const time=Date.parse(value);return Number.isFinite(time)?time:NaN}
const roleFeatures = {
  WinPct: role=>`${role}Win`, CloseGamePct:()=> 'isCloseGame', BlowoutPct:()=> 'isBlowout',
  AvgScore:role=>`${role}_score`, AvgScoreAllowed:role=>`${role==='home'?'away':'home'}_score`,
  AvgPointDiff:()=> 'pointDiff', AvgTotalScore:()=> 'totalScore', AvgPointSpread:()=> 'spread_line',
  AvgTotal:()=> 'total', FavoredPct:role=>`${role}Favored`, SpreadCoveredPct:()=> 'spreadCovered',
  OverHitPct:()=> 'overHit', UnderHitPct:()=> 'underHit', TotalHitPct:()=> 'totalHit',
}
function targets(row) {
  const home=numeric(row.home_score),away=numeric(row.away_score),spread=numeric(row.spread_line),line=numeric(row.total_line),total=numeric(row.total),diff=home-away,size=Math.abs(spread)
  const homeFavored=Number(spread>0),awayFavored=Number(spread<0)
  const covered=Number(homeFavored===1&&diff>spread||awayFavored===1&&-diff>size)
  return {...row,gameLineAccuracy:Math.abs(diff)/size,overUnderAccuracy:Math.abs(total-(home+away))/Math.abs(total),homeWin:Number(home>away),awayWin:Number(away>home),isCloseGame:Number(Math.abs(diff)<=3),isBlowout:Number(Math.abs(diff)>=20),totalScore:home+away,pointDiff:Math.abs(diff),homeFavored,awayFavored,spreadCovered:covered,favoriteCovered:covered,underdogCovered:Number(homeFavored===1&&-diff+spread>=0||awayFavored===1&&diff-spread>=0),underdogWon:Number(homeFavored===1&&away>home||awayFavored===1&&home>away),overHit:Number(home+away>line),underHit:Number(line>home+away),totalHit:Number(line===home+away),total_line_diff:line-(home+away),spreadSize:size,isCloseSpread:Number(size<=3),isMediumSpread:Number(size>3&&size<=7),isLargeSpread:Number(size>7)}
}
function newHistory(){return {rows:[],totals:new Map(),counts:new Map()}}
function add(history,row) {history.rows.push(row);for(const [key,value] of Object.entries(row)){if(typeof value==='number'&&Number.isFinite(value)){history.totals.set(key,(history.totals.get(key)||0)+value);history.counts.set(key,(history.counts.get(key)||0)+1)}}}
function roleHistory(map,team){if(!map.has(team))map.set(team,newHistory());return map.get(team)}
export function engineerGames(input) {
  const rows=input.map(row=>({...targets(row),game_completed:row.home_score!=null&&row.away_score!=null})), home=new Map(),away=new Map(),teams=new Map()
  const order=rows.map((row,index)=>({row,index,time:dates(row.gameday)})).sort((a,b)=>Number.isNaN(a.time)-Number.isNaN(b.time)||a.time-b.time||a.index-b.index)
  let cursor=0
  while(cursor<order.length){
    let end=cursor+1
    while(end<order.length&&order[end].time===order[cursor].time)end++
    const knownDate=Number.isFinite(order[cursor].time)
    for(let i=cursor;i<end;i++){
      const row=order[i].row
      for(const [role,map] of [['home',home],['away',away]]){
        const team=row[`${role}_team`],history=knownDate?roleHistory(map,team):newHistory(),prefix=`${role}Team`
        for(const [feature,column] of Object.entries(roleFeatures)) {const key=column(role);row[prefix+feature]=history.rows.length?(history.totals.get(key)||0)/(history.counts.get(key)||NaN):0}
        row[prefix+'GamesPlayed']=history.rows.length
        for(const [feature,key] of [['Last3WinPct',`${role}Win`],['Last3AvgScore',`${role}_score`],['Last3AvgScoreAllowed',`${role==='home'?'away':'home'}_score`]]) row[prefix+feature]=history.rows.length?validMean(history.rows.slice(-3).map(r=>numeric(r[key]))):0
        const games=knownDate?(teams.get(team)||[]):[]
        const diffs=games.slice(-3).map(r=>r.home_team===team?numeric(r.home_score)-numeric(r.away_score):numeric(r.away_score)-numeric(r.home_score))
        row[prefix+'PointDiffTrend']=games.length>=3?validMean(diffs.slice(1).map((value,n)=>value-diffs[n])):0
      }
      const hr=numeric(row.home_rest),ar=numeric(row.away_rest),temp=numeric(row.temp),wind=numeric(row.wind)
      Object.assign(row,{restDaysDiff:hr-ar,homeTeamWellRested:Number(hr>=10),awayTeamWellRested:Number(ar>=10),homeTeamShortRest:Number(hr<=6),awayTeamShortRest:Number(ar<=6),isColdWeather:Number(temp<=32),isWindy:Number(wind>=15),isExtremeWeather:Number(temp<=25||wind>=20)})
    }
    // Batch equal kickoff dates so no row can observe another row on its own date.
    if(knownDate)for(let i=cursor;i<end;i++) {const row=order[i].row;if(!row.game_completed)continue;add(roleHistory(home,row.home_team),row);add(roleHistory(away,row.away_team),row);for(const team of new Set([row.home_team,row.away_team])){if(!teams.has(team))teams.set(team,[]);teams.get(team).push(row)}}
    cursor=end
  }
  const columns=new Set(rows.flatMap(row=>Object.keys(row)))
  const numericColumns=[...columns].filter(key=>rows.some(row=>typeof row[key]==='number')&&rows.every(row=>row[key]==null||typeof row[key]==='number'))
  for(const row of rows)for(const key of numericColumns)if(!Number.isFinite(row[key])&&!['home_score','away_score'].includes(key))row[key]=0
  return rows
}
