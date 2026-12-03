import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFile} from 'node:fs/promises'
import {parseCsv} from '../src/native/data.js'
import {summarizeGames,summarizeGamePerformance} from '../src/native/game-performance.js'
test('season and pending-game isolation with market-odds settlement and pushes',()=>{
 const completed={game_id:'2026_01_A_B',season:2026,week:1,gameday:'2026-09-10',home_team:'B',away_team:'A',home_score:24,away_score:21,spread_line:3,total_line:44,home_moneyline:-170,away_moneyline:150,away_spread_odds:-105,over_odds:-110,under_odds:-110,pred_underdogWon_optimal:1,pred_spreadCovered_optimal:1,pred_overHit_optimal:1,pred_over:1,prob_underdogWon:.6,prob_underdogCovered:.6,prob_overHit:.6,game_completed:true}
 const summary=summarizeGames([completed,{...completed,season:2025,home_score:7},{...completed,home_score:null,away_score:null,game_completed:false}],{season:2026})
 assert.equal(summary.completedGames,1);assert.equal(summary.bets,3);assert.equal(summary.wins,1);assert.equal(summary.losses,1);assert.equal(summary.pushes,1)
 assert.equal(summary.winRate,.5);assert.ok(Math.abs(summary.profit-(-100+10000/110))<1e-10);assert.ok(Math.abs(summary.roi-summary.profit/300)<1e-10)
 assert.equal(summary.forecastCount,2);assert.equal(summary.weekly.length,1);assert.equal(summary.byType.length,3)
})
test('published current season supplies completed-game performance and settled backtest data',async()=>{
 const predictions=parseCsv(await readFile(new URL('../../data_files/nfl_games_historical_with_predictions.csv',import.meta.url),'utf8'))
 const now=new Date(),season=now.getMonth()<2?now.getFullYear()-1:now.getFullYear(),summary=summarizeGames(predictions,{season})
 assert.ok(summary.completedGames>0);assert.ok(summary.forecastCount>0);assert.ok(summary.bets>0);assert.ok(Number.isFinite(summary.accuracy));assert.ok(Number.isFinite(summary.roi))
 assert.equal(summary.details.every(row=>row.season===season),true)
 console.log(JSON.stringify({season,games:summary.completedGames,forecasts:summary.forecastCount,bets:summary.bets,weeks:summary.weekly.length,roi:summary.roi}))
})
