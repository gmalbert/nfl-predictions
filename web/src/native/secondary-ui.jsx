import React from 'react'
import { Nodes } from '../views.jsx'

export function Control({label,kind='selectbox',value,onChange,options=[],...props}) {
  const nativeKind=kind==='selectbox'?'select':kind==='number_input'?'number':kind
  return <Nodes nodes={[{type:'widget',id:label,label,kind:nativeKind,value,options:options.map(String),...props}]} actions={{event:(_,v)=>onChange(v)}} />
}
export function Grid({children}) { return <div className="columns" style={{gridTemplateColumns:`repeat(${React.Children.count(children)},minmax(0,1fr))`}}>{children}</div> }
export function Metric({label,value}) { return <div className="metric"><span>{label}</span><strong>{value}</strong></div> }
export function Table({rows,columns=Object.keys(rows[0]??{}),height=600,config={}}) {
  return <Nodes nodes={[{type:'table',columns,rows:rows.map(r=>columns.map(c=>r[c]??null)),indexes:[],styles:[],height,config}]} />
}
export function Chart({data,layout}) { return <Nodes nodes={[{type:'plot',figure:{data,layout}}]} /> }
export function Alert({children,tone='info'}) {return <div className={`alert ${tone}`}>{children}</div>}
export function Footer() {return <div style={{textAlign:'center',padding:'20px 0',borderTop:'1px solid #e0e0e0',marginTop:40}}><p style={{fontSize:14,color:'#666'}}>Powered by <a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer">Betting Oracle</a></p><p style={{fontSize:12,color:'#888'}}>Sports Prediction Analytics</p><a href="https://www.betting-oracle.com" target="_blank" rel="noreferrer"><img src="https://raw.githubusercontent.com/gmalbert/betting-oracle/main/data_files/logo.png" alt="Betting Oracle Logo" style={{height:60}} /></a></div>}
