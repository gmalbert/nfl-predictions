const number=value=>value!=null&&value!==''&&Number.isFinite(Number(value))?Number(value):null
const selected=value=>value===true||value===1||value==='True'||value==='true'
export const completedGames=rows=>rows.filter(row=>number(row.home_score)!=null&&number(row.away_score)!=null&&row.game_completed!==false)
const tier=p=>p>=.75?'75%+':p>=.7?'70–75%':p>=.65?'65–70%':p>=.6?'60–65%':p>=.55?'55–60%':'Below 55%'
function settle(row,type,pick,odds,margin,confidence){
 if(odds==null||odds===0||!Number.isFinite(margin))return null
 const profit=margin>0?(odds>0?odds:10000/Math.abs(odds)):margin<0?-100:0
 return {gameId:row.game_id,season:Number(row.season),week:Number(row.week),date:row.gameday,matchup:`${row.away_team} @ ${row.home_team}`,type,pick,odds,confidence,confidenceTier:tier(confidence),result:margin>0?'Win':margin<0?'Loss':'Push',profit,stake:100}
}
export function buildGameBets(rows){
 const bets=[]
 for(const row of completedGames(rows)){
  const home=number(row.home_score),away=number(row.away_score),spread=number(row.spread_line),line=number(row.total_line),homeOdds=number(row.home_moneyline),awayOdds=number(row.away_moneyline)
  const awayUnderdog=spread!=null&&spread!==0?spread>0:homeOdds!=null&&awayOdds!=null?awayOdds>homeOdds:null
  const underdog=awayUnderdog?row.away_team:row.home_team,margin=awayUnderdog?away-home:home-away
  if(selected(row.pred_underdogWon_optimal)&&awayUnderdog!=null){const bet=settle(row,'Moneyline',underdog,awayUnderdog?awayOdds:homeOdds,margin,number(row.prob_underdogWon));if(bet)bets.push(bet)}
  if(selected(row.pred_spreadCovered_optimal)&&awayUnderdog!=null&&spread!=null&&spread!==0){const odds=number(awayUnderdog?row.away_spread_odds:row.home_spread_odds)??-110,bet=settle(row,'Spread',`${underdog} +${Math.abs(spread)}`,odds,margin+Math.abs(spread),number(row.prob_underdogCovered));if(bet)bets.push(bet)}
  if(selected(row.pred_overHit_optimal)&&line!=null){const over=selected(row.pred_over),probability=number(row.prob_overHit),odds=number(over?row.over_odds:row.under_odds),bet=settle(row,'Totals',`${over?'Over':'Under'} ${line}`,odds,over?home+away-line:line-home-away,probability==null?null:over?probability:1-probability);if(bet)bets.push(bet)}
 }
 return bets
}
function summarizeBets(details){const wins=details.filter(row=>row.result==='Win').length,losses=details.filter(row=>row.result==='Loss').length,pushes=details.filter(row=>row.result==='Push').length,profit=details.reduce((sum,row)=>sum+row.profit,0),stake=details.reduce((sum,row)=>sum+row.stake,0);return {bets:details.length,wins,losses,pushes,winRate:wins+losses?wins/(wins+losses):0,roi:stake?profit/stake:0,profit,units:profit/100}}
export function gameForecasts(rows){
 const forecasts=[]
 for(const row of completedGames(rows)){
  const spread=number(row.spread_line),line=number(row.total_line),home=number(row.home_score),away=number(row.away_score),homeOdds=number(row.home_moneyline),awayOdds=number(row.away_moneyline)
  const awayUnderdog=spread!=null&&spread!==0?spread>0:homeOdds!=null&&awayOdds!=null?awayOdds>homeOdds:null
  const underdogMargin=awayUnderdog?away-home:home-away
  for(const [type,probability,outcome]of [
   ['Moneyline',number(row.prob_underdogWon),awayUnderdog==null?null:underdogMargin],
   ['Spread',number(row.prob_underdogCovered),spread==null||spread===0?null:underdogMargin+Math.abs(spread)],
   ['Totals',number(row.prob_overHit),line==null?null:home+away-line],
  ]){if(probability==null||outcome==null||outcome===0)continue;const positive=probability>=.5;forecasts.push({gameId:row.game_id,season:Number(row.season),week:Number(row.week),date:row.gameday,matchup:`${row.away_team} @ ${row.home_team}`,type,confidence:positive?probability:1-probability,hit:positive?outcome>0:outcome<0})}
 }
 return forecasts
}
export function summarizeGamePerformance(rows){
 const done=completedGames(rows),details=buildGameBets(done),forecasts=gameForecasts(done),summary=summarizeBets(details)
 const group=key=>[...new Set(details.map(row=>row[key]))].map(value=>({[key]:value,...summarizeBets(details.filter(row=>row[key]===value))}))
 const weeks=[...new Set(done.map(row=>Number(row.week)))].sort((a,b)=>a-b)
 const weekly=weeks.map(week=>{const f=forecasts.filter(row=>row.week===week),b=details.filter(row=>row.week===week);return {week,...summarizeBets(b),games:done.filter(row=>Number(row.week)===week).length,forecastCount:f.length,accuracy:f.length?f.filter(row=>row.hit).length/f.length:0}})
 return {...summary,completedGames:done.length,forecastCount:forecasts.length,accuracy:forecasts.length?forecasts.filter(row=>row.hit).length/forecasts.length:0,weekly,byType:group('type'),byConfidence:group('confidenceTier'),details,forecasts}
}
export function summarizeGames(rows,{season,week,threshold=0}={}){
 const filtered=rows.filter(row=>(season==null||Number(row.season)===Number(season))&&(week==null||week==='all'||Number(row.week)===Number(week)))
 if(!threshold)return summarizeGamePerformance(filtered)
 const all=summarizeGamePerformance(filtered),details=all.details.filter(row=>row.confidence>=threshold)
 return {...all,...summarizeBets(details),details}
}
